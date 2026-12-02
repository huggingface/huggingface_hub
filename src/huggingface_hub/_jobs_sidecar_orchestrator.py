# Copyright 2026-present, the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stdlib-only orchestrator executed inside a lightweight `cpu-basic` Job for HF Jobs sidecars.

IMPORTANT: This module MUST NOT import `huggingface_hub` or any third-party packages. It is
serialized directly into the orchestrator Job (`python:3.12-slim`) and also imported by unit tests.
"""

from __future__ import annotations

import base64
import concurrent.futures
import email.utils
import http.client
import json
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from typing import Any


TERMINAL_STAGES = frozenset({"COMPLETED", "CANCELED", "ERROR", "DELETED"})
MAIN_JOB_ID_PREFIX = "[sidecars] main_job_id="
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_RETRY_AFTER_SECS = 60.0
_SIGTERM_HTTP_TIMEOUT_SECS = 1.5


class _TransientHubError(RuntimeError):
    """Retryable Hub API or network error (5xx, 429, 408, timeouts, connection errors)."""


class _PermanentHubError(RuntimeError):
    """Non-retryable Hub API error (e.g. 400, 401, 403, 404, 422)."""


def _log(message: str) -> None:
    print(f"[sidecars] {message}", flush=True)


def _parse_retry_after(headers: Any) -> float | None:
    """Parse an HTTP `Retry-After` header (seconds or HTTP-date) into a capped delay."""
    if headers is None:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    raw_str = str(raw).strip()
    try:
        delay = float(raw_str)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(raw_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delay = (dt - datetime.now(timezone.utc)).total_seconds()
        except Exception:
            return None
    if delay <= 0:
        return 0.0
    return min(delay, _MAX_RETRY_AFTER_SECS)


class _HubJobsClient:
    """Minimal stdlib HTTP client for the HF Jobs REST API."""

    def __init__(self, endpoint: str, namespace: str, token: str, request_timeout: float = 30.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.namespace = namespace
        self._token = token
        self.request_timeout = request_timeout

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "User-Agent": "huggingface-hub-sidecar-orchestrator",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _request_json(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        *,
        max_retries: int = 4,
        retry_on_network_or_5xx: bool = True,
        retry_on_429: bool = True,
        timeout: float | None = None,
    ) -> tuple[Any, dict[str, str]]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = self._headers(json_body=payload is not None)
        req_timeout = self.request_timeout if timeout is None else timeout
        last_error: Exception | None = None
        for attempt in range(max_retries):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    return (json.loads(raw) if raw.strip() else None), resp_headers
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code == 429 and retry_on_429 and attempt + 1 < max_retries:
                    delay = _parse_retry_after(exc.headers)
                    time.sleep(min(2.0**attempt, 8.0) if delay is None else delay)
                    continue
                if (
                    exc.code != 429
                    and exc.code in _RETRYABLE_STATUS_CODES
                    and retry_on_network_or_5xx
                    and attempt + 1 < max_retries
                ):
                    time.sleep(min(2.0**attempt, 8.0))
                    continue
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                err_cls = _TransientHubError if exc.code in _RETRYABLE_STATUS_CODES else _PermanentHubError
                raise err_cls(f"HTTP {exc.code} on {method} {url}: {body or exc.reason}") from exc
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                json.JSONDecodeError,
                TimeoutError,
                OSError,
            ) as exc:
                last_error = exc
                if retry_on_network_or_5xx and attempt + 1 < max_retries:
                    time.sleep(min(2.0**attempt, 8.0))
                    continue
                raise _TransientHubError(f"Network/response error on {method} {url}: {exc}") from exc
        raise _TransientHubError(f"Request failed on {method} {url}: {last_error}")

    def create_job(self, job_spec: dict[str, Any]) -> dict[str, Any]:
        # POST /api/jobs is not idempotent: retry only 429 (rejected before creation), never timeout/5xx.
        url = f"{self.endpoint}/api/jobs/{urllib.parse.quote(self.namespace, safe='')}"
        data, _ = self._request_json("POST", url, job_spec, retry_on_network_or_5xx=False, retry_on_429=True)
        return data

    def list_group_jobs(
        self,
        group_label_key: str,
        group_id: str,
        *,
        timeout: float | None = None,
        max_retries: int = 4,
    ) -> dict[str, dict[str, Any]]:
        """Fetch all Jobs in the sidecar group in O(1) paginated API call(s)."""
        query = urllib.parse.urlencode([("label", f"{group_label_key}={group_id}")])
        url: str | None = f"{self.endpoint}/api/jobs/{urllib.parse.quote(self.namespace, safe='')}?{query}"
        jobs_by_id: dict[str, dict[str, Any]] = {}
        while url:
            data, headers = self._request_json("GET", url, timeout=timeout, max_retries=max_retries)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "id" in item:
                        jobs_by_id[str(item["id"])] = item
            link = headers.get("link", "")
            match = _LINK_NEXT_RE.search(link)
            url = match.group(1) if match else None
        return jobs_by_id

    def cancel_job(self, job_id: str, *, timeout: float | None = None, max_retries: int = 4) -> bool:
        url = f"{self.endpoint}/api/jobs/{urllib.parse.quote(self.namespace, safe='')}/{urllib.parse.quote(job_id, safe='')}/cancel"
        try:
            self._request_json("POST", url, timeout=timeout, max_retries=max_retries)
            return True
        except Exception as exc:
            _log(f"Warning: failed to cancel job {job_id}: {exc}")
            return False

    def fetch_tail_logs(
        self,
        job_id: str,
        tail: int = 40,
        read_timeout: float = 4.0,
        total_timeout: float = 5.0,
    ) -> list[str]:
        """Best-effort fetch of the last `tail` log lines from the SSE `/logs` stream."""
        url = (
            f"{self.endpoint}/api/jobs/{urllib.parse.quote(self.namespace, safe='')}/"
            f"{urllib.parse.quote(job_id, safe='')}/logs?tail={tail}"
        )
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        lines: list[str] = []
        deadline = time.monotonic() + total_timeout
        try:
            with urllib.request.urlopen(req, timeout=min(read_timeout, total_timeout)) as resp:
                while time.monotonic() < deadline:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: {"):
                        continue
                    try:
                        event = json.loads(line[len("data: ") :])
                    except json.JSONDecodeError:
                        continue
                    text = event.get("data")
                    if isinstance(text, str) and not text.startswith("===== Job started"):
                        lines.append(text)
        except Exception:
            # SSE streams stay open for running jobs and end on read timeout or wall-clock deadline.
            pass
        return lines[-tail:]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable HTTP redirects so health-check probes never forward auth headers to another host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _probe_health(
    host: str,
    healthcheck: dict[str, Any],
    *,
    expose_url: str | None = None,
    token: str | None = None,
) -> tuple[bool, str]:
    """Run one health check probe (`http` or `tcp`) against `host` or an authenticated `expose_url`."""
    kind = healthcheck["kind"]
    port = int(healthcheck["port"])
    timeout = float(healthcheck.get("probe_timeout_secs", 5.0))
    if kind == "tcp":
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True, f"tcp://{host}:{port} reachable"
        except OSError as exc:
            return False, str(exc)
    if kind == "http":
        path = str(healthcheck.get("path", "/"))
        if not path.startswith("/"):
            path = "/" + path
        if expose_url is not None:
            url = f"{expose_url.rstrip('/')}{path}"
            headers = {"Authorization": f"Bearer {token}"} if token else {}
        else:
            url = f"http://{host}:{port}{path}"
            headers = {}
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if 200 <= status < 300:
                    return True, f"{url} -> {status}"
                return False, f"{url} -> HTTP {status}"
        except urllib.error.HTTPError as exc:
            return False, f"{url} -> HTTP {exc.code}"
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            return False, f"{url} -> {exc}"
    return False, f"Unknown healthcheck kind: {kind}"


def _find_expose_url_for_port(expose_urls: list[str], port: int) -> str | None:
    marker = f"--{port}."
    for url in expose_urls:
        if marker in url:
            return url
    return expose_urls[0] if len(expose_urls) == 1 else None


def _job_stage(job: dict[str, Any] | None) -> str:
    if not job:
        return "UNKNOWN"
    status = job.get("status")
    if isinstance(status, dict) and isinstance(status.get("stage"), str):
        return status["stage"]
    return "UNKNOWN"


def _job_message(job: dict[str, Any] | None) -> str:
    if not job:
        return ""
    status = job.get("status")
    if isinstance(status, dict) and isinstance(status.get("message"), str):
        return status["message"]
    return ""


def _cancel_jobs_parallel(
    client: _HubJobsClient,
    job_ids: list[str],
    *,
    timeout: float | None = None,
    max_retries: int = 4,
) -> tuple[list[str], list[str]]:
    unique_ids = list(dict.fromkeys(jid for jid in job_ids if jid))
    if not unique_ids:
        return [], []
    succeeded: list[str] = []
    failed: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(unique_ids))) as pool:
        future_to_id = {
            pool.submit(client.cancel_job, jid, timeout=timeout, max_retries=max_retries): jid for jid in unique_ids
        }
        for fut, jid in future_to_id.items():
            if fut.result():
                succeeded.append(jid)
            else:
                failed.append(jid)
    return succeeded, failed


def _dump_failure_logs(client: _HubJobsClient, name: str, job_id: str) -> None:
    lines = client.fetch_tail_logs(job_id, tail=40)
    if not lines:
        return
    _log(f"--- tail logs for sidecar '{name}' ({job_id}) ---")
    for line in lines:
        print(f"  [{name}] {line}", flush=True)
    _log(f"--- end tail logs for '{name}' ---")


def run_orchestrator(
    manifest: dict[str, Any],
    *,
    token: str,
    child_secrets: dict[str, Any] | None = None,
    network_prefix: str | None = None,
    probe_host_override: str | None = None,
    poll_interval_secs: float = 3.0,
    heartbeat_interval_secs: float = 25.0,
    install_signal_handlers: bool = True,
) -> int:
    """Execute the full sidecar lifecycle and return the orchestrator exit code."""
    endpoint = str(manifest["endpoint"])
    namespace = str(manifest["namespace"])
    group_id = str(manifest["group_id"])
    group_label_key = str(manifest.get("group_label_key", "hf-sidecar-group"))
    role_label_key = str(manifest.get("role_label_key", "hf-sidecar-role"))
    sidecars: list[dict[str, Any]] = list(manifest["sidecars"])
    main_spec: dict[str, Any] = dict(manifest["main"]["spec"])
    child_secrets = child_secrets or {}
    sidecar_secrets: dict[str, dict[str, Any]] = dict(child_secrets.get("sidecars") or {})
    main_secrets: dict[str, Any] = dict(child_secrets.get("main") or {})
    if main_secrets:
        main_spec["secrets"] = main_secrets

    prefix = network_prefix if network_prefix is not None else os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
    client = _HubJobsClient(endpoint=endpoint, namespace=namespace, token=token)

    sidecar_jobs: dict[str, str] = {}  # instance_name -> job_id
    tracked_jobs_lock = threading.RLock()
    cancelled_ids: set[str] = set()
    sidecar_meta: dict[str, dict[str, Any]] = {sc["name"]: sc for sc in sidecars}
    main_job_id: str | None = None
    main_startup_timeout = float(manifest["main"].get("startup_timeout_secs", 900.0))
    terminated_by_signal = threading.Event()
    cleanup_lock = threading.RLock()
    fast_cleanup_in_progress = False
    active_cleanup_exclude_ids: set[str] = set()
    active_submit_thread: threading.Thread | None = None
    cleaned_up = False

    def _is_orchestrator_job(job: dict[str, Any]) -> bool:
        labels = job.get("labels")
        return isinstance(labels, dict) and labels.get(role_label_key) == "orchestrator"

    def _belongs_to_run(job: dict[str, Any]) -> bool:
        labels = job.get("labels")
        return isinstance(labels, dict) and labels.get(group_label_key) == group_id

    def _snapshot_tracked_ids(exclude: set[str]) -> list[str]:
        with tracked_jobs_lock:
            skip = exclude | cancelled_ids
            ids = [jid for jid in sidecar_jobs.values() if jid not in skip]
            if main_job_id and main_job_id not in skip:
                ids.append(main_job_id)
        return list(dict.fromkeys(ids))

    def _record_cancelled(job_ids: list[str]) -> None:
        if job_ids:
            with tracked_jobs_lock:
                cancelled_ids.update(job_ids)

    def _log_cleanup_failures(failed: list[str]) -> None:
        if failed:
            _log(f"ERROR: failed to cancel {len(failed)} job(s): {', '.join(failed)}.")

    def cleanup_all(*, exclude_ids: set[str] | None = None, fast: bool = False) -> tuple[int, list[str]]:
        nonlocal cleaned_up, active_cleanup_exclude_ids
        if fast:
            # On SIGTERM the platform grace period is ~2s: fire tracked cancels immediately
            # (even if normal teardown is already blocked inside a slow list call), while
            # sweeping the group label concurrently to catch any untracked/in-flight jobs.
            exclude = set(exclude_ids or set()) | active_cleanup_exclude_ids
            tracked = _snapshot_tracked_ids(exclude)
            succeeded: list[str] = []
            failed: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(2, len(tracked) + 1))) as pool:
                list_future = pool.submit(
                    client.list_group_jobs,
                    group_label_key,
                    group_id,
                    timeout=_SIGTERM_HTTP_TIMEOUT_SECS,
                    max_retries=1,
                )
                future_to_id = {
                    pool.submit(client.cancel_job, jid, timeout=_SIGTERM_HTTP_TIMEOUT_SECS, max_retries=1): jid
                    for jid in tracked
                }
                for fut, jid in future_to_id.items():
                    if fut.result():
                        succeeded.append(jid)
                    else:
                        failed.append(jid)
                _record_cancelled(succeeded)
                try:
                    live = list_future.result()
                except Exception:
                    live = {}
                with tracked_jobs_lock:
                    skip_extra = exclude | set(tracked) | cancelled_ids
                extra_ids = [
                    jid
                    for jid, job in live.items()
                    if jid not in skip_extra
                    and _belongs_to_run(job)
                    and not _is_orchestrator_job(job)
                    and _job_stage(job) not in TERMINAL_STAGES
                ]
                if extra_ids:
                    extra_ok, extra_failed = _cancel_jobs_parallel(
                        client, extra_ids, timeout=_SIGTERM_HTTP_TIMEOUT_SECS, max_retries=1
                    )
                    _record_cancelled(extra_ok)
                    succeeded.extend(extra_ok)
                    failed.extend(extra_failed)
            return len(succeeded), failed

        with cleanup_lock:
            if cleaned_up:
                return 0, []
            exclude = set(exclude_ids or set())
            active_cleanup_exclude_ids = set(exclude)
            try:
                tracked = _snapshot_tracked_ids(exclude)
                # Normal teardown: cancel all non-terminal non-orchestrator jobs in this run's
                # unique group label (catches any untracked/ghost jobs) plus any tracked jobs
                # not yet visible in list.
                try:
                    live = client.list_group_jobs(group_label_key, group_id, timeout=15.0, max_retries=2)
                    with tracked_jobs_lock:
                        skip_live = exclude | cancelled_ids
                    tracked_set = set(tracked)
                    active_to_cancel = [
                        jid
                        for jid, job in live.items()
                        if jid not in skip_live
                        and (_belongs_to_run(job) or jid in tracked_set)
                        and not _is_orchestrator_job(job)
                        and _job_stage(job) not in TERMINAL_STAGES
                    ]
                    for jid in tracked:
                        if jid not in live and jid not in skip_live:
                            active_to_cancel.append(jid)
                except Exception:
                    active_to_cancel = tracked
                succeeded, failed = _cancel_jobs_parallel(client, active_to_cancel)
                _record_cancelled(succeeded)
                if not failed:
                    cleaned_up = True
                return len(succeeded), failed
            finally:
                active_cleanup_exclude_ids = set()

    if install_signal_handlers and threading.current_thread() is threading.main_thread():

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            nonlocal fast_cleanup_in_progress
            terminated_by_signal.set()
            if fast_cleanup_in_progress:
                return
            fast_cleanup_in_progress = True
            try:
                _log("Received termination signal; canceling active group jobs...")
                count, failed = cleanup_all(fast=True)
                submit_thread = active_submit_thread
                if submit_thread is not None and submit_thread.is_alive():
                    submit_thread.join(timeout=_SIGTERM_HTTP_TIMEOUT_SECS)
                _log(f"Canceled {count} job(s) on signal.")
                _log_cleanup_failures(failed)
            finally:
                fast_cleanup_in_progress = False
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        # 1. Submit all sidecars in parallel.
        _log(f"group={group_id} submitting {len(sidecars)} sidecar(s)...")

        def _submit_sidecar(sc: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
            if terminated_by_signal.is_set():
                return sc["name"], None
            spec = dict(sc["spec"])
            sc_sec = sidecar_secrets.get(sc["name"])
            if sc_sec:
                spec["secrets"] = sc_sec
            info = client.create_job(spec)
            jid = str(info["id"])
            with tracked_jobs_lock:
                sidecar_jobs[sc["name"]] = jid
            # If SIGTERM arrived while this POST was in flight, cancel immediately in case cleanup_all already ran.
            if terminated_by_signal.is_set():
                if client.cancel_job(jid, timeout=_SIGTERM_HTTP_TIMEOUT_SECS, max_retries=1):
                    _record_cancelled([jid])
            return sc["name"], info

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(1, len(sidecars)))) as pool:
            futures = [pool.submit(_submit_sidecar, sc) for sc in sidecars]
            errors: list[str] = []
            logged_expose_urls: set[str] = set()
            sidecar_expose_urls: dict[str, list[str]] = {}
            for fut in concurrent.futures.as_completed(futures):
                try:
                    sc_name, info = fut.result()
                    if info is None:
                        continue
                    jid = str(info["id"])
                    expose_urls = (info.get("status") or {}).get("exposeUrls") or []
                    if expose_urls:
                        sidecar_expose_urls[sc_name] = list(expose_urls)
                        logged_expose_urls.add(sc_name)
                    expose_suffix = f" expose={','.join(expose_urls)}" if expose_urls else ""
                    _log(f"started sidecar '{sc_name}' id={jid} url={endpoint}/jobs/{namespace}/{jid}{expose_suffix}")
                except Exception as exc:
                    errors.append(str(exc))
            if terminated_by_signal.is_set():
                return 143
            if errors:
                _log(f"ERROR: failed to submit sidecar(s): {'; '.join(errors)}")
                cancelled, failed = cleanup_all()
                _log(f"Canceled {cancelled} sidecar(s) after submission failure.")
                _log_cleanup_failures(failed)
                return 1

        # 2. Wait for all sidecars to reach RUNNING and pass health checks.
        submit_time = time.monotonic()
        last_heartbeat = submit_time
        running_since: dict[str, float] = {}
        healthy: set[str] = set()
        reported_ignored_dead: set[str] = set()
        last_probe_at: dict[str, float] = {}
        last_probe_err: dict[str, str] = {}
        consecutive_poll_errors = 0

        def _check_sidecar_deadlines_on_poll_error(now: float) -> tuple[bool, float | None]:
            min_remaining: float | None = None
            for sc in sidecars:
                name = sc["name"]
                if name in healthy:
                    continue
                jid = sidecar_jobs[name]
                if name not in running_since:
                    startup_timeout = float(sc.get("startup_timeout_secs", 300.0))
                    elapsed = now - submit_time
                    if elapsed > startup_timeout:
                        _log(
                            f"ERROR: sidecar '{name}' ({jid}) timed out waiting to start "
                            f"(last status unavailable due to Hub API errors after {int(elapsed)}s "
                            f"> startup_timeout={int(startup_timeout)}s)."
                        )
                        cancelled, failed = cleanup_all()
                        _log(f"Canceled {cancelled} sidecar(s).")
                        _log_cleanup_failures(failed)
                        return True, None
                    remaining = startup_timeout - elapsed
                else:
                    readiness_timeout = float(sc.get("readiness_timeout_secs", 600.0))
                    ready_elapsed = now - running_since[name]
                    if ready_elapsed > readiness_timeout:
                        err_hint = f" (last probe: {last_probe_err[name]})" if name in last_probe_err else ""
                        _log(
                            f"ERROR: sidecar '{name}' ({jid}) failed readiness check after "
                            f"{int(ready_elapsed)}s > readiness_timeout={int(readiness_timeout)}s{err_hint}."
                        )
                        cancelled, failed = cleanup_all()
                        _log(f"Canceled {cancelled} sidecar(s).")
                        _log_cleanup_failures(failed)
                        _dump_failure_logs(client, name, jid)
                        return True, None
                    remaining = readiness_timeout - ready_elapsed
                min_remaining = remaining if min_remaining is None else min(min_remaining, remaining)
            return False, min_remaining

        while len(healthy) < len(sidecars):
            if terminated_by_signal.is_set():
                return 143

            try:
                jobs_by_id = client.list_group_jobs(group_label_key, group_id)
                if consecutive_poll_errors:
                    _log(f"Hub API polling recovered after {consecutive_poll_errors} transient failure(s).")
                    consecutive_poll_errors = 0
            except _TransientHubError as exc:
                consecutive_poll_errors += 1
                timed_out, min_remaining = _check_sidecar_deadlines_on_poll_error(time.monotonic())
                if timed_out:
                    return 1
                backoff = min(poll_interval_secs * (2 ** min(consecutive_poll_errors - 1, 4)), 60.0)
                if min_remaining is not None:
                    backoff = max(0.05, min(backoff, min_remaining))
                if consecutive_poll_errors == 1 or consecutive_poll_errors % 5 == 0:
                    _log(
                        f"Warning: transient Hub API error while waiting for sidecars "
                        f"(attempt {consecutive_poll_errors}, retrying in {backoff:.1f}s): {exc}"
                    )
                time.sleep(backoff)
                continue

            now = time.monotonic()
            due_probes: list[tuple[str, str, dict[str, Any], str | None]] = []

            for sc in sidecars:
                name = sc["name"]
                jid = sidecar_jobs[name]
                job = jobs_by_id.get(jid)
                stage = _job_stage(job)

                if stage in TERMINAL_STAGES:
                    on_exit = sc.get("on_exit", "fail")
                    fast_ignored_complete = (
                        on_exit == "ignore" and stage == "COMPLETED" and sc.get("healthcheck") is None
                    )
                    if on_exit == "ignore" and (name in healthy or fast_ignored_complete):
                        healthy.add(name)
                        if name not in reported_ignored_dead:
                            reported_ignored_dead.add(name)
                            _log(f"Sidecar '{name}' ({jid}) exited with stage={stage} (on_exit=ignore; continuing).")
                        continue
                    msg = _job_message(job)
                    detail = f" ({msg})" if msg else ""
                    phase = "while waiting for other sidecars" if name in healthy else "before becoming ready"
                    _log(f"ERROR: sidecar '{name}' ({jid}) exited {phase}: stage={stage}{detail}")
                    cancelled, failed = cleanup_all(exclude_ids={jid})
                    _log(f"Canceled {cancelled} remaining sidecar(s).")
                    _log_cleanup_failures(failed)
                    _dump_failure_logs(client, name, jid)
                    return 1

                if name in healthy:
                    continue

                if stage != "RUNNING":
                    if name not in running_since:
                        startup_timeout = float(sc.get("startup_timeout_secs", 300.0))
                        elapsed = now - submit_time
                        if elapsed > startup_timeout:
                            _log(
                                f"ERROR: sidecar '{name}' ({jid}) timed out waiting to start "
                                f"(still '{stage}' after {int(elapsed)}s > startup_timeout={int(startup_timeout)}s)."
                            )
                            cancelled, failed = cleanup_all()
                            _log(f"Canceled {cancelled} sidecar(s).")
                            _log_cleanup_failures(failed)
                            return 1
                    continue

                # Sidecar is RUNNING.
                expose_urls = ((job or {}).get("status") or {}).get("exposeUrls") or []
                if expose_urls:
                    sidecar_expose_urls[name] = list(expose_urls)
                if name not in running_since:
                    running_since[name] = now
                    if expose_urls and name not in logged_expose_urls:
                        logged_expose_urls.add(name)
                        _log(f"sidecar '{name}' exposed at {', '.join(expose_urls)}")
                    hc = sc.get("healthcheck")
                    if hc:
                        if sc.get("probe_mode") == "expose":
                            matched = _find_expose_url_for_port(sidecar_expose_urls.get(name, []), int(hc["port"]))
                            target = f"{matched}{hc.get('path', '')}" if matched else f"exposed port {hc['port']}"
                        else:
                            target = f"{hc['kind']}://{prefix}{sc['probe_alias']}:{hc['port']}{hc.get('path', '')}"
                        _log(f"sidecar '{name}' is RUNNING (probing {target})")
                    else:
                        _log(f"sidecar '{name}' is RUNNING (no healthcheck configured; marking ready)")
                        healthy.add(name)
                        continue

                hc = sc.get("healthcheck")
                if not hc:
                    healthy.add(name)
                    continue

                interval = float(hc.get("interval_secs", 2.0))
                if now - last_probe_at.get(name, 0.0) >= interval:
                    last_probe_at[name] = now
                    host = probe_host_override or f"{prefix}{sc['probe_alias']}"
                    expose_url: str | None = None
                    if sc.get("probe_mode") == "expose" and probe_host_override is None:
                        expose_url = _find_expose_url_for_port(sidecar_expose_urls.get(name, []), int(hc["port"]))
                        if expose_url is None:
                            last_probe_err[name] = f"waiting for exposed URL on port {hc['port']}"
                            continue
                    due_probes.append((name, host, hc, expose_url))

            # Run due health probes concurrently so many replicas don't serialize probe timeouts.
            if due_probes:
                if len(due_probes) == 1:
                    p_name, p_host, p_hc, p_expose = due_probes[0]
                    probe_results = [
                        (p_name, _probe_health(p_host, p_hc, expose_url=p_expose, token=token if p_expose else None))
                    ]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(due_probes))) as pool:
                        probe_futs = [
                            (
                                p_name,
                                pool.submit(
                                    _probe_health,
                                    p_host,
                                    p_hc,
                                    expose_url=p_expose,
                                    token=token if p_expose else None,
                                ),
                            )
                            for p_name, p_host, p_hc, p_expose in due_probes
                        ]
                        probe_results = [(p_name, fut.result()) for p_name, fut in probe_futs]
                for p_name, (ok, detail) in probe_results:
                    if ok:
                        _log(f"sidecar '{p_name}' is healthy ({detail})")
                        healthy.add(p_name)
                    else:
                        last_probe_err[p_name] = detail

            # Check readiness timeouts after probes complete.
            now = time.monotonic()
            for sc in sidecars:
                name = sc["name"]
                if name in healthy or name not in running_since:
                    continue
                readiness_timeout = float(sc.get("readiness_timeout_secs", 600.0))
                ready_elapsed = now - running_since[name]
                if ready_elapsed > readiness_timeout:
                    jid = sidecar_jobs[name]
                    err_hint = f" (last probe: {last_probe_err[name]})" if name in last_probe_err else ""
                    _log(
                        f"ERROR: sidecar '{name}' ({jid}) failed readiness check after "
                        f"{int(ready_elapsed)}s > readiness_timeout={int(readiness_timeout)}s{err_hint}."
                    )
                    # Cancel first so billing stops immediately and the SSE log stream closes.
                    cancelled, failed = cleanup_all()
                    _log(f"Canceled {cancelled} sidecar(s).")
                    _log_cleanup_failures(failed)
                    _dump_failure_logs(client, name, jid)
                    return 1

            if len(healthy) < len(sidecars):
                if heartbeat_interval_secs > 0 and now - last_heartbeat >= heartbeat_interval_secs:
                    last_heartbeat = now
                    parts: list[str] = []
                    for sc in sidecars:
                        sc_name = sc["name"]
                        if sc_name in healthy:
                            parts.append(f"{sc_name}=healthy")
                        else:
                            sc_job = jobs_by_id.get(sidecar_jobs[sc_name])
                            st = _job_stage(sc_job)
                            if st == "RUNNING":
                                err = last_probe_err.get(sc_name)
                                parts.append(f"{sc_name}={st} ({err})" if err else f"{sc_name}={st}")
                            else:
                                msg = _job_message(sc_job)
                                parts.append(f"{sc_name}={st} ({msg})" if msg else f"{sc_name}={st}")
                    _log(f"waiting ({int(now - submit_time)}s): {', '.join(parts)}")
                time.sleep(poll_interval_secs)

        # 3. Launch main Job in a worker thread so SIGTERM during POST /api/jobs does not drop the response
        # before the newly created Job ID can be cancelled.
        if terminated_by_signal.is_set():
            return 143
        _log("All sidecars ready; starting main job...")
        main_submit_time = time.monotonic()
        main_error: list[BaseException] = []

        def _submit_main() -> None:
            nonlocal main_job_id
            try:
                info = client.create_job(main_spec)
            except BaseException as exc:
                main_error.append(exc)
                return
            jid = str(info["id"])
            with tracked_jobs_lock:
                main_job_id = jid
            if terminated_by_signal.is_set():
                if client.cancel_job(jid, timeout=_SIGTERM_HTTP_TIMEOUT_SECS, max_retries=1):
                    _record_cancelled([jid])

        main_submit_thread = threading.Thread(target=_submit_main, daemon=False)
        active_submit_thread = main_submit_thread
        main_submit_thread.start()
        try:
            main_submit_thread.join()
        finally:
            active_submit_thread = None
        if terminated_by_signal.is_set():
            return 143
        if main_error:
            raise main_error[0]
        assert main_job_id is not None
        main_url = f"{endpoint}/jobs/{namespace}/{main_job_id}"
        print(f"{MAIN_JOB_ID_PREFIX}{main_job_id} url={main_url}", flush=True)

        # 4. Supervise main Job and sidecars until main finishes or a required sidecar dies.
        consecutive_poll_errors = 0
        main_running_since: float | None = None
        while True:
            if terminated_by_signal.is_set():
                return 143

            try:
                jobs_by_id = client.list_group_jobs(group_label_key, group_id)
                if consecutive_poll_errors:
                    _log(f"Hub API polling recovered after {consecutive_poll_errors} transient failure(s).")
                    consecutive_poll_errors = 0
            except _TransientHubError as exc:
                consecutive_poll_errors += 1
                now = time.monotonic()
                if main_running_since is None:
                    elapsed = now - main_submit_time
                    if elapsed > main_startup_timeout:
                        _log(
                            f"ERROR: main job {main_job_id} timed out waiting to start "
                            f"(last status unavailable due to Hub API errors after {int(elapsed)}s "
                            f"> main_startup_timeout={int(main_startup_timeout)}s)."
                        )
                        cancelled, failed = cleanup_all()
                        _log(f"Canceled {cancelled} active job(s) (main + sidecars).")
                        _log_cleanup_failures(failed)
                        return 1
                    remaining_main: float | None = main_startup_timeout - elapsed
                else:
                    remaining_main = None
                backoff = min(poll_interval_secs * (2 ** min(consecutive_poll_errors - 1, 4)), 60.0)
                if remaining_main is not None:
                    backoff = max(0.05, min(backoff, remaining_main))
                if consecutive_poll_errors == 1 or consecutive_poll_errors % 5 == 0:
                    _log(
                        f"Warning: transient Hub API error while supervising main job "
                        f"(attempt {consecutive_poll_errors}, retrying in {backoff:.1f}s): {exc}"
                    )
                time.sleep(backoff)
                continue

            now = time.monotonic()
            main_job = jobs_by_id.get(main_job_id)
            main_stage = _job_stage(main_job)

            if main_stage in TERMINAL_STAGES:
                msg = _job_message(main_job)
                detail = f" ({msg})" if msg else ""
                cancelled, failed = cleanup_all(exclude_ids={main_job_id})
                if failed:
                    _log(
                        f"ERROR: main job {main_job_id} finished with stage={main_stage}{detail}, "
                        f"canceled {cancelled} sidecar(s), but failed to cancel {len(failed)} job(s): "
                        f"{', '.join(failed)}."
                    )
                    return 1
                _log(
                    f"Main job {main_job_id} finished with stage={main_stage}{detail}; canceled {cancelled} sidecar(s)."
                )
                return 0 if main_stage == "COMPLETED" else 1

            if main_stage == "RUNNING":
                if main_running_since is None:
                    main_running_since = now
            elif main_running_since is None:
                elapsed = now - main_submit_time
                if elapsed > main_startup_timeout:
                    _log(
                        f"ERROR: main job {main_job_id} timed out waiting to start "
                        f"(still '{main_stage}' after {int(elapsed)}s > main_startup_timeout={int(main_startup_timeout)}s)."
                    )
                    cancelled, failed = cleanup_all()
                    _log(f"Canceled {cancelled} active job(s) (main + sidecars).")
                    _log_cleanup_failures(failed)
                    return 1

            for name, jid in sidecar_jobs.items():
                sc_job = jobs_by_id.get(jid)
                sc_stage = _job_stage(sc_job)
                if sc_stage not in TERMINAL_STAGES:
                    continue
                on_exit = sidecar_meta[name].get("on_exit", "fail")
                if on_exit == "ignore":
                    if name not in reported_ignored_dead:
                        reported_ignored_dead.add(name)
                        _log(f"Sidecar '{name}' ({jid}) exited with stage={sc_stage} (on_exit=ignore; continuing).")
                    continue
                msg = _job_message(sc_job)
                detail = f" ({msg})" if msg else ""
                _log(
                    f"ERROR: sidecar '{name}' ({jid}) exited unexpectedly with stage={sc_stage}{detail}; aborting run."
                )
                cancelled, failed = cleanup_all(exclude_ids={jid})
                _log(f"Canceled {cancelled} active job(s) (main + remaining sidecars).")
                _log_cleanup_failures(failed)
                _dump_failure_logs(client, name, jid)
                return 1

            time.sleep(poll_interval_secs)
    except SystemExit:
        raise
    except Exception as exc:
        _log(f"ERROR: unexpected orchestrator failure: {exc}")
        cancelled, failed = cleanup_all()
        _log(f"Canceled {cancelled} active job(s).")
        _log_cleanup_failures(failed)
        return 1


def _main() -> None:
    raw_manifest = os.environ.get("HF_ORCHESTRATOR_MANIFEST")
    token = os.environ.get("HF_ORCHESTRATOR_TOKEN")
    if not raw_manifest or not token:
        _log("ERROR: missing HF_ORCHESTRATOR_MANIFEST or HF_ORCHESTRATOR_TOKEN.")
        sys.exit(2)
    manifest = json.loads(zlib.decompress(base64.b64decode(raw_manifest)).decode("utf-8"))
    raw_secrets = os.environ.get("HF_ORCHESTRATOR_SECRETS")
    child_secrets = json.loads(raw_secrets) if raw_secrets else {}
    poll_interval = float(manifest.get("poll_interval_secs", 3.0))
    exit_code = run_orchestrator(manifest, token=token, child_secrets=child_secrets, poll_interval_secs=poll_interval)
    sys.exit(exit_code)


if __name__ == "__main__":
    _main()
