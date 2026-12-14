import multiprocessing
import os
import sys
import time
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from _pytest.monkeypatch import MonkeyPatch

from huggingface_hub import constants
from huggingface_hub.utils import _xet
from huggingface_hub.utils._xet import (
    XetConnectionInfo,
    XetSessionHolder,
    XetTokenType,
    is_valid_xet_hash,
    parse_xet_file_data_from_response,
    xet_connection_info_refresh_url,
)


pytestmark = pytest.mark.xet


@pytest.mark.parametrize(
    ("xet_hash", "expected"),
    [
        ("63bed80836ee0758c8fd4f8975d59bb0b864263ee2753547c358e8a37cde8758", True),
        ("63BED80836EE0758C8FD4F8975D59BB0B864263EE2753547C358E8A37CDE8758", True),
        ("****************************************************************", False),
        ("", False),
        ("abc", False),
        ("g" * 64, False),
    ],
)
def test_is_valid_xet_hash(xet_hash: str, expected: bool) -> None:
    assert is_valid_xet_hash(xet_hash) is expected


def test_parse_valid_headers_file_info() -> None:
    mock_response = MagicMock()
    mock_response.headers = {
        "X-Xet-Hash": "sha256:abcdef",
        "X-Xet-Refresh-Route": "/api/refresh",
    }
    mock_response.links = {}

    file_data = parse_xet_file_data_from_response(mock_response)

    assert file_data is not None
    assert file_data.refresh_route == "/api/refresh"
    assert file_data.file_hash == "sha256:abcdef"


def test_parse_valid_headers_file_info_with_link() -> None:
    mock_response = MagicMock()
    mock_response.headers = {
        "X-Xet-Hash": "sha256:abcdef",
    }
    mock_response.links = {
        "xet-auth": {"url": "/api/refresh"},
    }

    file_data = parse_xet_file_data_from_response(mock_response)

    assert file_data is not None
    assert file_data.refresh_route == "/api/refresh"
    assert file_data.file_hash == "sha256:abcdef"


def test_parse_invalid_headers_file_info() -> None:
    mock_response = MagicMock()
    mock_response.headers = {"X-foo": "bar"}
    mock_response.links = {}
    assert parse_xet_file_data_from_response(mock_response) is None


@pytest.mark.parametrize(
    "refresh_route, expected_refresh_route",
    [
        (
            "/api/refresh",
            "/api/refresh",
        ),
        (
            "https://huggingface.co/api/refresh",
            "https://xet.example.com/api/refresh",
        ),
    ],
)
def test_parse_header_file_info_with_endpoint(refresh_route: str, expected_refresh_route: str) -> None:
    mock_response = MagicMock()
    mock_response.headers = {
        "X-Xet-Hash": "sha256:abcdef",
        "X-Xet-Refresh-Route": refresh_route,
    }
    mock_response.links = {}

    file_data = parse_xet_file_data_from_response(mock_response, endpoint="https://xet.example.com")

    assert file_data is not None
    assert file_data.refresh_route == expected_refresh_route
    assert file_data.file_hash == "sha256:abcdef"


def test_parse_valid_headers_full() -> None:
    mock_response = MagicMock()
    mock_response.headers = {
        "X-Xet-Refresh-Route": "/api/refresh",
        "X-Xet-Hash": "sha256:abcdef",
    }
    mock_response.links = {}

    file_metadata = parse_xet_file_data_from_response(mock_response)
    assert file_metadata is not None
    assert file_metadata.refresh_route == "/api/refresh"
    assert file_metadata.file_hash == "sha256:abcdef"


def test_env_var_hf_hub_disable_xet() -> None:
    """Test that setting HF_HUB_DISABLE_XET results in is_xet_available() returning False."""
    from huggingface_hub.utils._runtime import is_xet_available

    monkeypatch = MonkeyPatch()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_DISABLE_XET", True)

    assert not is_xet_available()


# ---------------------------------------------------------------------------
# Fork-safety tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="os.fork() not available on Windows")
def test_xet_session_holder_fork_safety_unit():
    """Unit test: XetSessionHolder detects fork and creates a fresh session in child.

    Uses os.fork() directly. The child process writes a pass/fail byte to a
    pipe and exits; the parent reads it and asserts success.
    """
    mock_parent = MagicMock(name="parent_session")
    mock_child = MagicMock(name="child_session")
    sessions = [mock_parent, mock_child]

    holder = XetSessionHolder()

    with patch("hf_xet.XetConfig"), patch("hf_xet.XetSession", side_effect=sessions):
        # Create session in the parent.
        parent_session = holder.get()
        assert parent_session is mock_parent
        parent_pid = os.getpid()
        assert holder._session_pid == parent_pid

        r_fd, w_fd = os.pipe()
        child_pid = os.fork()

        if child_pid == 0:
            # ---- child process ----
            os.close(r_fd)
            try:
                child_session = holder.get()
                ok = (
                    child_session is mock_child  # fresh session created
                    and holder._session_pid == os.getpid()  # PID updated
                    and holder._session_pid != parent_pid  # different from parent
                )
                os.write(w_fd, b"SUCCESS" if ok else b"FAILURE")
            except Exception:
                os.write(w_fd, b"FAILURE")
            finally:
                os.close(w_fd)
                os._exit(0)
        else:
            # ---- parent process ----
            os.close(w_fd)
            result = os.read(r_fd, 7)
            os.close(r_fd)
            os.waitpid(child_pid, 0)
            assert result == b"SUCCESS", "Child process reported fork-safety failure"


def _worker_get_session_pid(_):
    """Multiprocessing worker: create a XetSessionHolder and return its session PID."""
    holder = XetSessionHolder()
    with patch("hf_xet.XetConfig"), patch("hf_xet.XetSession", return_value=MagicMock(name="worker_session")):
        holder.get()
        return holder._session_pid


@pytest.mark.skipif(sys.platform == "win32", reason="fork start method not available on Windows")
def test_xet_session_holder_fork_safety_multiprocessing():
    """Integration test: XetSessionHolder works correctly in multiprocessing fork workers.

    Simulates a workload where the parent creates a session and then forks worker processes.
    Each worker must get its own fresh session rather than the inherited (broken) one.
    """
    holder = XetSessionHolder()

    with patch("hf_xet.XetConfig"), patch("hf_xet.XetSession", return_value=MagicMock(name="parent_session")):
        holder.get()
        parent_pid = os.getpid()
        assert holder._session_pid == parent_pid

    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=2) as pool:
        worker_pids = pool.map(_worker_get_session_pid, range(2))

    # Each worker must have recorded its own PID (not the parent's).
    for wpid in worker_pids:
        assert wpid != parent_pid, f"Worker used parent's session PID {parent_pid}"
        assert wpid is not None


@pytest.mark.parametrize(
    "kwargs, expected_suffix",
    [
        (
            {"token_type": XetTokenType.WRITE, "repo_id": "user/mymodel", "repo_type": "model", "revision": "main"},
            "/api/models/user/mymodel/xet-write-token/main",
        ),
        (
            {"token_type": XetTokenType.WRITE, "repo_id": "user/mymodel", "repo_type": "model", "revision": None},
            "/api/models/user/mymodel/xet-write-token/None",
        ),
        (
            {"token_type": XetTokenType.WRITE, "repo_id": "user/mybucket", "repo_type": "bucket", "revision": None},
            "/api/buckets/user/mybucket/xet-write-token",
        ),
        (
            {
                "token_type": XetTokenType.WRITE,
                "repo_id": "user/mybucket",
                "repo_type": "bucket",
                "revision": "some-rev",
            },
            "/api/buckets/user/mybucket/xet-write-token/some-rev",
        ),
        (
            {"token_type": XetTokenType.READ, "repo_id": "user/myds", "repo_type": "dataset", "revision": "v1"},
            "/api/datasets/user/myds/xet-read-token/v1",
        ),
    ],
)
def test_xet_connection_info_refresh_url(kwargs, expected_suffix):
    endpoint = "https://huggingface.co"
    url = xet_connection_info_refresh_url(**kwargs, endpoint=endpoint)
    assert url == endpoint + expected_suffix


def test_xet_connection_info_refreshed_ahead_of_expiration(monkeypatch: MonkeyPatch) -> None:
    """A token close to expiry is refreshed by one worker while the others keep using the cached one."""
    monkeypatch.setattr(_xet, "XET_CONNECTION_INFO_CACHE", {})
    monkeypatch.setattr(_xet, "_XET_CONNECTION_INFO_KEY_LOCKS", {})
    url = "https://huggingface.co/api/models/user/repo/xet-read-token/main"
    new_token_headers = {
        constants.HUGGINGFACE_HEADER_X_XET_ENDPOINT: "https://cas.example",
        constants.HUGGINGFACE_HEADER_X_XET_ACCESS_TOKEN: "new",
        constants.HUGGINGFACE_HEADER_X_XET_EXPIRATION: str(int(time.time()) + 15 * 60),
    }
    monkeypatch.setattr(
        _xet,
        "http_backoff",
        lambda method, url, **kwargs: httpx2.Response(
            200, headers=new_token_headers, request=httpx2.Request(method, url)
        ),
    )

    # Cached token still valid for 3 min: within the refresh period, but usable
    cache_key = _xet._cache_key(url, {})
    cached = XetConnectionInfo(access_token="cached", expiration_unix_epoch=int(time.time()) + 3 * 60, endpoint="x")
    _xet.XET_CONNECTION_INFO_CACHE[cache_key] = cached

    # Another worker is refreshing it => don't wait, use the cached token
    with _xet._key_lock(cache_key):
        assert _xet._fetch_xet_connection_info_with_url(url, {}) is cached

    # Nobody is refreshing it => refresh it now
    assert _xet._fetch_xet_connection_info_with_url(url, {}).access_token == "new"
