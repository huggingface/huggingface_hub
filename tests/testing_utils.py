import os
import shutil
import stat
import time
import uuid
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Optional, Union
from unittest.mock import Mock, patch

import httpx2

from huggingface_hub import HfApi


def repo_name(id: Optional[str] = None, prefix: str = "repo") -> str:
    """
    Return a readable pseudo-unique repository name for tests.

    Example:
    ```py
    >>> repo_name()
    repo-2fe93f-16599646671840

    >>> repo_name("my-space", prefix='space')
    space-my-space-16599481979701
    """
    if id is None:
        id = uuid.uuid4().hex[:6]
    ts = int(time.time() * 10e3)
    return f"{prefix}-{id}-{ts}"


def create_xet_v2_repo(api: HfApi, repo_type: str = "model") -> str:
    """Create a Xet V2 repo on staging (large files stored by Xet hash, without sha256) and return its id.

    `create_repo` has no parameter for it (yet): the storage version is a hidden field of the create endpoint.
    The caller is responsible for deleting the repo.
    """
    response = httpx2.post(
        f"{api.endpoint}/api/repos/create",
        json={"name": repo_name(prefix=repo_type), "type": repo_type, "storageVersion": 2},
        headers=api._build_hf_headers(),
    )
    response.raise_for_status()
    return response.json()["name"]


def wait_for_bucket_files(api: HfApi, bucket_id: str, paths: list[str]) -> None:
    """Wait up to ~10s until `paths` are listed in the bucket: listings are read from replicas and can lag behind writes."""
    for _ in range(10):
        if set(paths) <= {f.path for f in api.list_bucket_tree(bucket_id, recursive=True)}:
            return
        time.sleep(1)


class RequestWouldHangIndefinitelyError(Exception):
    pass


class OfflineSimulationMode(Enum):
    CONNECTION_FAILS = 0
    CONNECTION_TIMES_OUT = 1
    HF_HUB_OFFLINE_SET_TO_1 = 2


@contextmanager
def offline(mode=OfflineSimulationMode.CONNECTION_FAILS, timeout=1e-16):
    """
    Simulate offline mode.

    There are three offline simulation modes:

    CONNECTION_FAILS (default mode): a ConnectionError is raised for each network call.
        Connection errors are created by mocking socket.socket
    CONNECTION_TIMES_OUT: the connection hangs until it times out.
        The default timeout value is low (1e-16) to speed up the tests.
        Timeout errors are created by mocking httpx2.request
    HF_HUB_OFFLINE_SET_TO_1: the HF_HUB_OFFLINE_SET_TO_1 environment variable is set to 1.
        This makes the http/ftp calls of the library instantly fail and raise an OfflineModeEnabled error.
    """
    import socket

    # Store the original httpx2.request to avoid recursion
    original_httpx2_request = httpx2.request

    def timeout_request(method, url, **kwargs):
        # Change the url to an invalid url so that the connection hangs
        invalid_url = "https://10.255.255.1"
        if kwargs.get("timeout") is None:
            raise RequestWouldHangIndefinitelyError(
                f"Tried a call to {url} in offline mode with no timeout set. Please set a timeout."
            )
        kwargs["timeout"] = timeout
        try:
            return original_httpx2_request(method, invalid_url, **kwargs)
        except Exception as e:
            # The following changes in the error are just here to make the offline timeout error prettier
            if hasattr(e, "request"):
                e.request.url = url
            if hasattr(e, "args") and e.args:
                max_retry_error = e.args[0]
                if hasattr(max_retry_error, "args"):
                    max_retry_error.args = (max_retry_error.args[0].replace("10.255.255.1", f"OfflineMock[{url}]"),)
                e.args = (max_retry_error,)
            raise

    def offline_socket(*args, **kwargs):
        raise socket.error("Offline mode is enabled.")

    def build_offline_client(exc_factory):
        # Build a fake `httpx2.Client` whose every HTTP method fails. We patch the cached `_GLOBAL_CLIENT`
        # so that EVERY caller of `get_session()` is offline,
        client = Mock()

        def fail(*args, **kwargs):
            raise exc_factory()

        for method in ("request", "stream", "send", "get", "post", "head", "put", "patch", "delete"):
            setattr(client, method, fail)
        return client

    if mode is OfflineSimulationMode.CONNECTION_FAILS:
        # inspired from https://stackoverflow.com/a/18601897
        offline_client = build_offline_client(lambda: httpx2.ConnectError("Connection failed"))
        with patch("socket.socket", offline_socket):
            with patch("huggingface_hub.utils._http._GLOBAL_CLIENT", offline_client):
                yield
    elif mode is OfflineSimulationMode.CONNECTION_TIMES_OUT:
        # inspired from https://stackoverflow.com/a/904609
        offline_client = build_offline_client(lambda: httpx2.ConnectTimeout("Connection timed out"))
        # `.request` keeps the "hangs until timeout" behavior so the no-timeout guard is still exercised.
        offline_client.request = timeout_request
        with patch("httpx2.request", timeout_request):
            with patch("huggingface_hub.utils._http._GLOBAL_CLIENT", offline_client):
                yield
    elif mode is OfflineSimulationMode.HF_HUB_OFFLINE_SET_TO_1:
        with patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            yield
    else:
        raise ValueError("Please use a value from the OfflineSimulationMode enum.")


def set_write_permission_and_retry(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree_with_retry(path: Union[str, Path]) -> None:
    shutil.rmtree(path, onerror=set_write_permission_and_retry)
