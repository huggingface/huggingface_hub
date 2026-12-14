"""Pytest plugin redacting Hugging Face tokens from test reports.

A test failing inside a Hub call (gated repo, 401, network error) has the token in the locals of `huggingface_hub`
frames (`token=...`, `headers={"authorization": "Bearer hf_..."}`). With `pytest --showlocals` (or `-l`), these values
end up in the terminal output, JUnit XML reports or CI artifacts. This plugin replaces tokens with `hf_***` in failure
reports and captured output, before pytest prints or serializes them.

Registered through the `pytest11` entry point, so it is active in any test suite running with `huggingface_hub`
installed (including downstream libraries) and never imported outside pytest. Disable it with
`-p no:huggingface_hub`. If plugin autoload is disabled (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`), enable it with
`-p huggingface_hub`.
"""

import dataclasses
import os
import re
from typing import Any

import pytest


# User access tokens (`hf_` + 34 alphanumeric chars), OAuth tokens, OIDC-exchanged JWTs and legacy org tokens.
_TOKEN_PATTERN = re.compile(r"\b(?:hf_jwt_eyJ[\w.-]+|(?:hf_(?:oauth_)?|api_org_)[A-Za-z0-9]{30,})")
_REDACTED = "hf_***"


def _redact_str(value: str) -> str:
    if "hf_" in value or "api_org_" in value:  # fast path: substring checks are much cheaper than the regex
        value = _TOKEN_PATTERN.sub(_REDACTED, value)
    # Also redact the configured token as-is, in case it doesn't match the usual format.
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_token and len(env_token) >= 8 and env_token in value:
        value = value.replace(env_token, _REDACTED)
    return value


def _redact(obj: Any, _seen: set | None = None) -> Any:
    """Redact tokens in strings, lists, tuples, dicts and pytest's (dataclass) repr objects, in place when possible."""
    if isinstance(obj, str):
        return _redact_str(obj)
    if _seen is None:
        _seen = set()
    if id(obj) in _seen:
        return obj
    _seen.add(id(obj))
    if isinstance(obj, list):
        obj[:] = [_redact(item, _seen) for item in obj]
        return obj
    if isinstance(obj, tuple):
        return tuple(_redact(item, _seen) for item in obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            obj[key] = _redact(value, _seen)
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            value = getattr(obj, field.name, None)
            new_value = _redact(value, _seen)
            if new_value is not value:
                object.__setattr__(obj, field.name, new_value)
    return obj


def _redact_report(report: Any) -> None:
    if report.longrepr is not None:
        report.longrepr = _redact(report.longrepr)
    report.sections = [(title, _redact_str(content)) for title, content in report.sections]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    _redact_report(outcome.get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    _redact_report(outcome.get_result())
