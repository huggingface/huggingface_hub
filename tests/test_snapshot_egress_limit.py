"""Regression test: snapshot_download must propagate EgressLimitError."""

from unittest.mock import patch

import httpx
import pytest

from huggingface_hub import snapshot_download
from huggingface_hub.errors import EgressLimitError, HfHubHTTPError
from huggingface_hub.utils import LocalEntryNotFoundError


def test_snapshot_download_propagates_egress_limit_error(tmp_path):
    """A 402 egress limit on repo_info is not reported as a connection problem."""
    response = httpx.Response(402, request=httpx.Request("GET", "https://huggingface.co/api/models/user/repo"))
    error = EgressLimitError("Egress allowance exceeded.", response=response)
    assert isinstance(error, HfHubHTTPError)

    with patch("huggingface_hub._snapshot_download.HfApi.repo_info", side_effect=error):
        with pytest.raises(EgressLimitError, match="Egress allowance exceeded."):
            snapshot_download("user/repo", cache_dir=tmp_path)

    # The old behavior wrapped it in LocalEntryNotFoundError.
    assert not issubclass(EgressLimitError, LocalEntryNotFoundError)
