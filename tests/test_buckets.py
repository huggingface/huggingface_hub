# coding=utf-8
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
import json
import os
import stat
import time
import warnings
from collections.abc import Iterator
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from huggingface_hub import HfApi
from huggingface_hub._buckets import BucketFile, BucketInfo, FilterMatcher, SyncOperation, SyncPlan, _execute_plan
from huggingface_hub._jobs_api import _derive_job_volume_name
from huggingface_hub.errors import BucketBatchError, BucketNotFoundError, EntryNotFoundError, HfHubHTTPError

from .testing_constants import ENDPOINT_STAGING, ENTERPRISE_ORG, ENTERPRISE_TOKEN, OTHER_TOKEN, TOKEN, USER
from .testing_utils import repo_name


pytestmark = pytest.mark.xet


def bucket_name() -> str:
    return repo_name(prefix="bucket")


@pytest.fixture(scope="module")
def api():
    return HfApi(endpoint=ENDPOINT_STAGING, token=TOKEN)


@pytest.fixture(scope="module")
def api_other():
    return HfApi(endpoint=ENDPOINT_STAGING, token=OTHER_TOKEN)


@pytest.fixture(scope="module")
def api_enterprise():
    return HfApi(endpoint=ENDPOINT_STAGING, token=ENTERPRISE_TOKEN)


@pytest.fixture(scope="module")
def api_unauth():
    return HfApi(endpoint=ENDPOINT_STAGING, token=False)


def _init_bucket(api: HfApi, bucket_id: str, private: bool = False) -> str:
    bucket = api.create_bucket(bucket_id, private=private)
    api.batch_bucket_files(
        bucket.bucket_id,
        add=[
            (b"content", "file.txt"),
            (b"content", "sub/file.txt"),
            (b"binary", "binary.bin"),
            (b"binary", "sub/binary.bin"),
        ],
    )
    return bucket.bucket_id


@pytest.fixture(scope="module")
def bucket_read(api: HfApi) -> Iterator[str]:
    """Bucket for read-only tests."""
    bucket_id = f"{USER}/{bucket_name()}"
    try:
        yield _init_bucket(api, bucket_id)
    finally:
        api.delete_bucket(bucket_id, missing_ok=True)


@pytest.fixture(scope="module")
def bucket_read_private(api: HfApi) -> Iterator[str]:
    """Private bucket for read-only tests."""
    bucket_id = f"{USER}/{bucket_name()}"
    try:
        yield _init_bucket(api, bucket_id, private=True)
    finally:
        api.delete_bucket(bucket_id, missing_ok=True)


@pytest.fixture(scope="function")
def bucket_write(api: HfApi) -> Iterator[str]:
    """Bucket for read-write tests (rebuilt every test)."""
    bucket_id = api.create_bucket(bucket_name()).bucket_id
    yield bucket_id
    api.delete_bucket(bucket_id, missing_ok=True)


@pytest.fixture(scope="function")
def bucket_write_2(api: HfApi) -> Iterator[str]:
    """Second bucket for read-write tests (rebuilt every test)."""
    bucket_id = api.create_bucket(bucket_name()).bucket_id
    yield bucket_id
    api.delete_bucket(bucket_id, missing_ok=True)


@pytest.fixture(scope="function")
def new_bucket_id(api: HfApi) -> Iterator[str]:
    """Id of a bucket that doesn't exist yet. Deleted at the end of the test if the test created it."""
    bucket_id = f"{USER}/{bucket_name()}"
    yield bucket_id
    api.delete_bucket(bucket_id, missing_ok=True)


def test_create_bucket(api: HfApi, new_bucket_id: str):
    bucket_id = new_bucket_id
    bucket_url = api.create_bucket(bucket_id)
    assert bucket_url.bucket_id == bucket_id

    # Cannot create a bucket with the same name
    with pytest.raises(HfHubHTTPError) as exc_info:
        api.create_bucket(bucket_id)
    assert exc_info.value.response.status_code == 409

    # Use exists_ok
    bucket_url_2 = api.create_bucket(bucket_id, exist_ok=True)
    assert bucket_url == bucket_url_2


@pytest.fixture(scope="function")
def new_enterprise_bucket_id(api_enterprise: HfApi) -> Iterator[str]:
    """Same as `new_bucket_id` but in the enterprise org."""
    bucket_id = f"{ENTERPRISE_ORG}/{bucket_name()}"
    yield bucket_id
    api_enterprise.delete_bucket(bucket_id, missing_ok=True)


def test_create_bucket_enterprise_org(api_enterprise: HfApi, api_other: HfApi, new_enterprise_bucket_id: str):
    bucket_id = new_enterprise_bucket_id
    bucket_url = api_enterprise.create_bucket(bucket_id)
    assert bucket_url.bucket_id == bucket_id

    # Bucket is private by default in this enterprise org
    bucket = api_enterprise.bucket_info(bucket_id)
    assert bucket.private

    # Cannot access it from other user
    with pytest.raises(HfHubHTTPError):
        api_other.bucket_info(bucket_id)


def test_create_bucket_implicit_namespace(api: HfApi, new_bucket_id: str):
    name = new_bucket_id.split("/")[1]
    bucket_url = api.create_bucket(name)
    assert bucket_url.bucket_id == new_bucket_id


def test_create_bucket_with_visibility(api: HfApi, new_bucket_id: str):
    bucket_url = api.create_bucket(new_bucket_id, visibility="private")
    assert api.bucket_info(bucket_url.bucket_id).private


def test_bucket_info(api: HfApi, api_other: HfApi, api_unauth: HfApi, bucket_read: str):
    # Can access bucket
    info = api.bucket_info(bucket_read)
    assert isinstance(info, BucketInfo)
    assert info.id == bucket_read
    assert info.private is False

    # Accessible to other users
    info_other = api_other.bucket_info(bucket_read)
    assert info_other.id == bucket_read
    assert info_other.private is False

    # Accessible to unauthenticated users
    info_unauth = api_unauth.bucket_info(bucket_read)
    assert info_unauth.id == bucket_read
    assert info_unauth.private is False


def test_cannot_bucket_info_with_implicit_namespace(api: HfApi, bucket_read: str):
    with pytest.raises(HfHubHTTPError) as exc_info:
        api.bucket_info(bucket_read.split("/")[1])
    assert exc_info.value.response.status_code == 404


def test_bucket_info_private(api: HfApi, api_other: HfApi, api_unauth: HfApi, bucket_read_private: str):
    info = api.bucket_info(bucket_read_private)
    assert info.id == bucket_read_private
    assert info.private is True

    with pytest.raises(HfHubHTTPError):
        api_other.bucket_info(bucket_read_private)

    with pytest.raises(HfHubHTTPError):
        api_unauth.bucket_info(bucket_read_private)


def test_list_buckets_return_type(api: HfApi, bucket_read: str):
    bucket_ids = set()
    for bucket in api.list_buckets():
        assert isinstance(bucket, BucketInfo)
        bucket_ids.add(bucket.id)
    assert bucket_read in bucket_ids


def test_list_buckets_with_private(
    api: HfApi, api_other: HfApi, api_unauth: HfApi, bucket_read: str, bucket_read_private: str
):
    # List buckets with main user (defaults to "me" namespace)
    bucket_ids = {bucket.id for bucket in api.list_buckets()}
    assert bucket_read in bucket_ids
    assert bucket_read_private in bucket_ids

    # Other user lists their own buckets by default => doesn't see main user's buckets
    bucket_ids_other = {bucket.id for bucket in api_other.list_buckets()}
    assert bucket_read not in bucket_ids_other
    assert bucket_read_private not in bucket_ids_other

    # Other user can list main user's public buckets by passing namespace
    bucket_ids_other_ns = {bucket.id for bucket in api_other.list_buckets(namespace=USER)}
    assert bucket_read in bucket_ids_other_ns
    assert bucket_read_private not in bucket_ids_other_ns

    # Unauthenticated user can list main user's public buckets by passing namespace
    bucket_ids_unauth = {bucket.id for bucket in api_unauth.list_buckets(namespace=USER)}
    assert bucket_read in bucket_ids_unauth
    assert bucket_read_private not in bucket_ids_unauth


def test_delete_bucket(api: HfApi, bucket_write: str):
    api.delete_bucket(bucket_write)

    with pytest.raises(BucketNotFoundError):
        api.bucket_info(bucket_write)


def test_delete_bucket_missing_ok(api: HfApi):
    # Deleting a non-existing bucket should raise 404
    with pytest.raises(BucketNotFoundError):
        api.delete_bucket(f"{USER}/{bucket_name()}")

    # Deleting a non-existing bucket with missing_ok=True should not raise an error
    api.delete_bucket(f"{USER}/{bucket_name()}", missing_ok=True)


def test_delete_bucket_cannot_do_implicit_namespace(api: HfApi):
    with pytest.raises(HfHubHTTPError) as exc_info:
        api.delete_bucket(bucket_name())
    assert exc_info.value.response.status_code == 404


def test_move_bucket_rename(api: HfApi, bucket_write: str, new_bucket_id: str):
    """Test renaming a bucket within the same namespace."""
    api.move_bucket(from_id=bucket_write, to_id=new_bucket_id)

    # New bucket should exist
    info = api.bucket_info(new_bucket_id)
    assert info.id == new_bucket_id


def test_update_bucket_settings(api: HfApi, bucket_write: str):
    assert api.bucket_info(bucket_write).private is False

    api.update_bucket_settings(bucket_write, private=True)
    assert api.bucket_info(bucket_write).private is True

    api.update_bucket_settings(bucket_write, private=False)
    assert api.bucket_info(bucket_write).private is False


def test_update_bucket_description(api: HfApi, bucket_write: str):
    assert api.bucket_info(bucket_write).description is None

    api.update_bucket_settings(bucket_write, description="My bucket")
    info = api.bucket_info(bucket_write)
    assert info.description == "My bucket"
    assert info.private is False  # visibility untouched

    api.update_bucket_settings(bucket_write, description="")
    assert api.bucket_info(bucket_write).description is None


def test_list_bucket_tree_on_public_bucket(api: HfApi, bucket_read: str):
    tree = list(api.list_bucket_tree(bucket_read))
    assert len(tree) == 4

    for entry in tree:
        assert entry.type == "file"
        assert entry.size > 0
        assert entry.xet_hash is not None
        assert entry.mtime is not None

    assert {entry.path for entry in tree} == {"file.txt", "sub/file.txt", "binary.bin", "sub/binary.bin"}


def test_list_bucket_tree_on_private_bucket(api: HfApi, api_other: HfApi, api_unauth: HfApi, bucket_read_private: str):
    assert len(list(api.list_bucket_tree(bucket_read_private))) == 4

    with pytest.raises(BucketNotFoundError):
        list(api_other.list_bucket_tree(bucket_read_private))

    with pytest.raises(HfHubHTTPError) as exc_info:
        list(api_unauth.list_bucket_tree(bucket_read_private))
    assert exc_info.value.response.status_code == 401


def test_download_bucket_files_skips_missing_first_file(api: HfApi, bucket_read: str, tmp_path):
    """Test that download_bucket_files works when the first file in the list is missing.

    This is a regression test for a bug where the code used files[0][0] to fetch
    Xet connection metadata, which would fail if that file was missing (and skipped).
    """
    # Request a non-existent file first, followed by a valid file
    files = [
        ("non_existent_file.txt", str(tmp_path / "non_existent.txt")),
        ("file.txt", str(tmp_path / "file.txt")),
    ]

    # Should emit a warning for the missing file but not raise an error
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        api.download_bucket_files(bucket_read, files)

        # Verify warning was issued for missing file (ignore unrelated deprecation warnings)
        not_found_warnings = [x for x in w if "non_existent_file.txt" in str(x.message)]
        assert len(not_found_warnings) == 1
        assert "not found" in str(not_found_warnings[0].message).lower()

    # Valid file should be downloaded
    assert (tmp_path / "file.txt").exists()
    assert (tmp_path / "file.txt").read_bytes() == b"content"

    # Missing file should not be created
    assert not (tmp_path / "non_existent.txt").exists()


def test_download_bucket_files_raises_on_missing_when_requested(api: HfApi, bucket_read: str, tmp_path):
    """Test that download_bucket_files raises when raise_on_missing_files=True."""
    files = [
        ("non_existent_file.txt", str(tmp_path / "non_existent.txt")),
        ("file.txt", str(tmp_path / "file.txt")),
    ]

    with pytest.raises(EntryNotFoundError) as exc_info:
        api.download_bucket_files(bucket_read, files, raise_on_missing_files=True)

    assert "non_existent_file.txt" in str(exc_info.value)


def test_copy_files_bucket_to_same_bucket_file(api: HfApi, bucket_write: str, tmp_path):
    api.batch_bucket_files(bucket_write, add=[(b"bucket-content", "source.txt")])

    mtime = 1700000000.123
    with patch("huggingface_hub._buckets.time.time", return_value=mtime):
        api.copy_files(
            f"hf://buckets/{bucket_write}/source.txt",
            f"hf://buckets/{bucket_write}/copied.txt",
        )

    copied = next(entry for entry in api.list_bucket_tree(bucket_write) if entry.path == "copied.txt")
    assert copied.mtime == datetime.fromtimestamp(mtime, tz=timezone.utc)

    output_path = tmp_path / "copied.txt"
    api.download_bucket_files(bucket_write, [("copied.txt", str(output_path))])
    assert output_path.read_bytes() == b"bucket-content"


def test_copy_files_bucket_to_different_bucket_folder(api: HfApi, bucket_write: str, bucket_write_2: str, tmp_path):
    api.batch_bucket_files(bucket_write, add=[(b"a", "logs/a.txt"), (b"b", "logs/sub/b.txt"), (b"c", "other/c.txt")])
    time.sleep(1)  # hub-ci: give the server time to propagate the write before reading it back

    api.copy_files(
        f"hf://buckets/{bucket_write}/logs",
        f"hf://buckets/{bucket_write_2}/backup/",
    )

    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "backup/a.txt" in destination_files
    assert "backup/sub/b.txt" in destination_files
    assert "backup/c.txt" not in destination_files

    # Check exact content
    a_path = tmp_path / "a.txt"
    b_path = tmp_path / "b.txt"
    api.download_bucket_files(bucket_write_2, [("backup/a.txt", str(a_path)), ("backup/sub/b.txt", str(b_path))])
    assert a_path.read_bytes() == b"a"
    assert b_path.read_bytes() == b"b"


def test_copy_files_repo_to_bucket_with_revision(api: HfApi, bucket_write: str, repo_factory, tmp_path):
    repo_id = repo_factory().repo_id
    branch = "copy-files-branch"
    api.upload_file(repo_id=repo_id, path_in_repo="main.txt", path_or_fileobj=b"main")
    api.create_branch(repo_id=repo_id, branch=branch)
    api.upload_file(repo_id=repo_id, path_in_repo="nested/from-branch.txt", path_or_fileobj=b"branch", revision=branch)

    api.copy_files(
        f"hf://{repo_id}@{branch}/nested/from-branch.txt",
        f"hf://buckets/{bucket_write}/from-repo.txt",
    )

    output_path = tmp_path / "from-repo.txt"
    api.download_bucket_files(bucket_write, [("from-repo.txt", str(output_path))])
    assert output_path.read_bytes() == b"branch"


def test_copy_files_bucket_to_repo_raises(api: HfApi, bucket_write: str, repo_factory):
    repo_id = repo_factory().repo_id
    api.batch_bucket_files(bucket_write, add=[(b"x", "x.txt")])
    with pytest.raises(ValueError, match="Bucket-to-repo copy is not supported"):
        api.copy_files(f"hf://buckets/{bucket_write}/x.txt", f"hf://{repo_id}/x.txt")


def test_copy_files_folder_to_nonexistent_dest(api: HfApi, bucket_write: str, bucket_write_2: str):
    """source=folder, dest doesn't exist => files copied under dest path."""
    api.batch_bucket_files(bucket_write, add=[(b"a", "folder/a.txt"), (b"b", "folder/sub/b.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/folder",
        f"hf://buckets/{bucket_write_2}/target-folder",
    )

    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "target-folder/a.txt" in destination_files
    assert "target-folder/sub/b.txt" in destination_files


def test_copy_files_folder_to_existing_folder_dest(api: HfApi, bucket_write: str, bucket_write_2: str):
    """source=folder, dest is an existing folder => source folder nested under dest (like `cp -r`)."""
    api.batch_bucket_files(bucket_write, add=[(b"a", "folder/a.txt"), (b"b", "folder/sub/b.txt")])
    api.batch_bucket_files(bucket_write_2, add=[(b"existing", "target-folder/existing.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/folder",
        f"hf://buckets/{bucket_write_2}/target-folder",
    )

    # Like `cp -r folder target-folder` when target-folder exists: nests as target-folder/folder/...
    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "target-folder/existing.txt" in destination_files
    assert "target-folder/folder/a.txt" in destination_files
    assert "target-folder/folder/sub/b.txt" in destination_files


def test_copy_files_folder_contents_to_existing_folder_with_trailing_slash(
    api: HfApi, bucket_write: str, bucket_write_2: str
):
    """source=folder/ (trailing slash), dest exists => copy contents, no nesting (rsync semantics)."""
    api.batch_bucket_files(bucket_write, add=[(b"a", "folder/a.txt"), (b"b", "folder/sub/b.txt")])
    api.batch_bucket_files(bucket_write_2, add=[(b"existing", "target-folder/existing.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/folder/",
        f"hf://buckets/{bucket_write_2}/target-folder",
    )

    # Trailing slash on source = "copy contents of folder" => no nesting
    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "target-folder/existing.txt" in destination_files
    assert "target-folder/a.txt" in destination_files
    assert "target-folder/sub/b.txt" in destination_files
    assert "target-folder/folder/a.txt" not in destination_files


def test_copy_files_file_to_existing_file_dest(api: HfApi, bucket_write: str, bucket_write_2: str, tmp_path):
    """source=file, dest is an existing file => must work (overwrite)."""
    api.batch_bucket_files(bucket_write, add=[(b"new-content", "source.txt")])
    api.batch_bucket_files(bucket_write_2, add=[(b"old-content", "dest.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/source.txt",
        f"hf://buckets/{bucket_write_2}/dest.txt",
    )

    output_path = tmp_path / "dest.txt"
    api.download_bucket_files(bucket_write_2, [("dest.txt", str(output_path))])
    assert output_path.read_bytes() == b"new-content"


def test_copy_files_file_to_nonexistent_dest(api: HfApi, bucket_write: str, bucket_write_2: str, tmp_path):
    """source=file, dest doesn't exist => must work (creates file)."""
    api.batch_bucket_files(bucket_write, add=[(b"content", "source.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/source.txt",
        f"hf://buckets/{bucket_write_2}/new-file.txt",
    )

    output_path = tmp_path / "new-file.txt"
    api.download_bucket_files(bucket_write_2, [("new-file.txt", str(output_path))])
    assert output_path.read_bytes() == b"content"


def test_copy_files_file_to_folder_dest(api: HfApi, bucket_write: str, bucket_write_2: str, tmp_path):
    """source=file, dest is a folder (trailing '/') => file added to folder."""
    api.batch_bucket_files(bucket_write, add=[(b"content", "source.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/source.txt",
        f"hf://buckets/{bucket_write_2}/folder/",
    )

    output_path = tmp_path / "source.txt"
    api.download_bucket_files(bucket_write_2, [("folder/source.txt", str(output_path))])
    assert output_path.read_bytes() == b"content"


def test_copy_files_folder_to_existing_folder_with_trailing_slash(api: HfApi, bucket_write: str, bucket_write_2: str):
    """source=folder, dest is existing folder with trailing '/' => source folder nested (like `cp -r`)."""
    api.batch_bucket_files(bucket_write, add=[(b"a", "logs/a.txt"), (b"b", "logs/sub/b.txt")])
    api.batch_bucket_files(bucket_write_2, add=[(b"existing", "backup/existing.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/logs",
        f"hf://buckets/{bucket_write_2}/backup/",
    )

    # Like `cp -r logs backup/` when backup/ exists: nests as backup/logs/...
    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "backup/existing.txt" in destination_files
    assert "backup/logs/a.txt" in destination_files
    assert "backup/logs/sub/b.txt" in destination_files


def test_copy_files_folder_to_nonexistent_dest_with_trailing_slash(api: HfApi, bucket_write: str, bucket_write_2: str):
    """source=folder, dest doesn't exist but has trailing '/' => rename semantics (no nesting)."""
    api.batch_bucket_files(bucket_write, add=[(b"a", "logs/a.txt"), (b"b", "logs/sub/b.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/logs",
        f"hf://buckets/{bucket_write_2}/new-backup/",
    )

    # Like `cp -r logs new-backup/` when new-backup/ doesn't exist:
    # in Unix this errors, but in object storage we create it with rename semantics.
    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "new-backup/a.txt" in destination_files
    assert "new-backup/sub/b.txt" in destination_files


def test_copy_files_folder_to_bucket_root(api: HfApi, bucket_write: str, bucket_write_2: str):
    """source=folder, dest is bucket root => source folder nested at root (like `cp -r models /`)."""
    api.batch_bucket_files(bucket_write, add=[(b"a", "models/a.txt"), (b"b", "models/sub/b.txt")])

    api.copy_files(
        f"hf://buckets/{bucket_write}/models",
        f"hf://buckets/{bucket_write_2}/",
    )

    # Bucket root always "exists" as a directory, so nesting applies
    destination_files = {entry.path for entry in api.list_bucket_tree(bucket_write_2)}
    assert "models/a.txt" in destination_files
    assert "models/sub/b.txt" in destination_files


@pytest.mark.parametrize(
    "source, destination, expected_content_type",
    [
        # Source path determines content type
        ("photo.jpg", "data/img001", "image/jpeg"),
        ("document.pdf", "blob", "application/pdf"),
        # Fallback to destination when source is bytes
        (b"raw", "output.png", "image/png"),
        (b"raw", "data.json", "application/json"),
        # Fallback to destination when source has no extension
        ("no_ext_file", "target.html", "text/html"),
        # Source takes priority over destination
        ("audio.mp3", "target.wav", "audio/mpeg"),
        # None when neither source nor destination have a guessable type
        (b"raw", "blob", None),
        ("no_ext", "no_ext_dest", None),
    ],
)
def test_bucket_add_file_content_type(source, destination, expected_content_type, tmp_path):
    """Test that _BucketAddFile resolves content_type correctly."""
    from huggingface_hub._buckets import _BucketAddFile

    # If source is a str path, create a temp file so os.path.getmtime works
    if isinstance(source, str):
        path = tmp_path / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
        source = str(path)

    entry = _BucketAddFile(source=source, destination=destination)
    assert entry.content_type == expected_content_type


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode is not derived on Windows")
def test_bucket_add_file_mode(tmp_path):
    """Test that _BucketAddFile derives the POSIX mode from local files, following symlinks."""
    from huggingface_hub._buckets import _BucketAddFile

    script = tmp_path / "run.sh"
    script.write_text("#!/bin/sh")
    script.chmod(0o755)
    link = tmp_path / "link.sh"
    link.symlink_to(script)

    assert _BucketAddFile(source=script, destination="run.sh").mode == 0o100755
    assert _BucketAddFile(source=str(link), destination="link.sh").mode == 0o100755  # symlink followed
    assert _BucketAddFile(source=script, destination="run.sh", mode=0o644).mode == 0o644  # explicit mode wins
    assert _BucketAddFile(source=b"raw", destination="raw.bin").mode is None


def test_batch_bucket_files_sends_mode(tmp_path):
    from huggingface_hub._buckets import _BucketAddFile

    api = HfApi(endpoint="https://hub.example", token="hf_fake")
    ops = [
        _BucketAddFile(source=b"a", destination="a.sh", xet_hash="hash-a", size=1, mode=0o100755),
        _BucketAddFile(source=b"b", destination="b.txt", xet_hash="hash-b", size=1),
    ]
    with patch("huggingface_hub.hf_api.http_backoff") as mock_backoff:
        mock_backoff.return_value.status_code = 200
        mock_backoff.return_value.json.return_value = {"failed": []}
        api._batch_bucket_files("user/bucket", add=ops)

    lines = [json.loads(line) for line in mock_backoff.call_args.kwargs["content"].decode().splitlines()]
    assert lines[0]["type"] == "addFile" and lines[0]["mode"] == 0o100755
    assert "mode" not in lines[1]


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes are not applied on Windows")
@pytest.mark.parametrize("size", [0, 7])
def test_download_bucket_files_applies_remote_mode(tmp_path, size):
    # A script uploaded as 0o751 must still be runnable after `hf buckets cp` / `sync`.
    def fake_download(xet_info, dest):
        with open(dest, "wb") as f:
            f.write(b"x" * size)

    group = MagicMock()
    group.__enter__.return_value.start_download_file.side_effect = fake_download
    session = MagicMock()
    session.new_file_download_group.return_value = group
    remote = BucketFile(type="file", path="run.sh", size=size, xetHash="abc", mode=0o100751)
    unknown = BucketFile(type="file", path="plain.txt", size=size, xetHash="abc")
    dest, plain = tmp_path / "run.sh", tmp_path / "plain.txt"
    api = HfApi(endpoint="https://hub.example", token="hf_fake")

    with (
        patch("huggingface_hub.utils._xet.get_xet_session", return_value=session),
        patch.object(HfApi, "get_bucket_file_metadata"),
    ):
        api.download_bucket_files("user/bucket", [(remote, dest), (unknown, plain)])

    assert stat.S_IMODE(os.stat(dest).st_mode) == 0o751
    # Without a remote mode the file keeps the default one.
    assert stat.S_IMODE(os.stat(plain).st_mode) != 0o751


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes are not applied on Windows")
def test_download_bucket_files_mode_keeps_owner_read_write(tmp_path):
    # A remote mode of 0o444 / 0o000 must not leave the downloaded file unreadable or impossible to overwrite.
    def fake_download(xet_info, dest):
        with open(dest, "wb") as f:
            f.write(b"data")

    group = MagicMock()
    group.__enter__.return_value.start_download_file.side_effect = fake_download
    session = MagicMock()
    session.new_file_download_group.return_value = group
    ro = BucketFile(type="file", path="ro.txt", size=4, xetHash="abc", mode=0o100444)
    none = BucketFile(type="file", path="none.txt", size=4, xetHash="abc", mode=0o100000)
    api = HfApi(endpoint="https://hub.example", token="hf_fake")

    with (
        patch("huggingface_hub.utils._xet.get_xet_session", return_value=session),
        patch.object(HfApi, "get_bucket_file_metadata"),
    ):
        api.download_bucket_files("user/bucket", [(ro, tmp_path / "ro.txt"), (none, tmp_path / "none.txt")])

    assert stat.S_IMODE(os.stat(tmp_path / "ro.txt").st_mode) == 0o644
    assert stat.S_IMODE(os.stat(tmp_path / "none.txt").st_mode) == 0o600
    assert (tmp_path / "none.txt").read_bytes() == b"data"


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes are not applied on Windows")
def test_download_bucket_files_chmod_failure_is_not_fatal(tmp_path):
    group = MagicMock()
    group.__enter__.return_value.start_download_file.side_effect = lambda xet_info, dest: open(dest, "wb").close()
    session = MagicMock()
    session.new_file_download_group.return_value = group
    remote = BucketFile(type="file", path="run.sh", size=0, xetHash="abc", mode=0o100755)
    api = HfApi(endpoint="https://hub.example", token="hf_fake")

    with (
        patch("huggingface_hub.utils._xet.get_xet_session", return_value=session),
        patch.object(HfApi, "get_bucket_file_metadata"),
        patch("huggingface_hub.hf_api.os.chmod", side_effect=PermissionError("not owner")),
    ):
        api.download_bucket_files("user/bucket", [(remote, tmp_path / "run.sh")])

    assert (tmp_path / "run.sh").exists()


def test_bucket_file_mode():
    entry = {"type": "file", "path": "run.sh", "size": 1, "xetHash": "abc"}
    assert BucketFile(**entry, mode=0o100755).mode == 0o100755
    assert BucketFile(**entry).mode is None


@pytest.mark.parametrize("mode_header, expected_mode", [("33261", 0o100755), (None, None)])
def test_get_bucket_file_metadata_mode(mode_header, expected_mode):
    api = HfApi(endpoint="https://hub.example", token="hf_fake")
    headers = {"X-Xet-Hash": "abc", "X-Linked-Size": "12", "X-Xet-Refresh-Route": "https://hub.example/refresh"}
    if mode_header is not None:
        headers["X-File-Mode"] = mode_header
    with patch("huggingface_hub.hf_api._httpx2_follow_hub_redirects_with_backoff") as mock_request:
        mock_request.return_value.headers = headers
        mock_request.return_value.links = {}
        mock_request.return_value.is_redirect = True
        metadata = api.get_bucket_file_metadata("user/bucket", "run.sh")

    assert metadata.size == 12
    assert metadata.xet_file_data.file_hash == "abc"
    assert metadata.mode == expected_mode


def test_download_file_should_truncate_existing_one(api: HfApi, bucket_write: str, tmp_path):
    """Regression test for  https://github.com/huggingface/huggingface_hub/issues/3995.

    Before this change if the local file was large than the remote one, only the first bytes of the local
    file were updated, leaving a corrupted file.
    """
    file_path = tmp_path / "file.txt"
    file_path.write_text("1234567890")

    # Upload local file by path
    api.batch_bucket_files(bucket_write, add=[(file_path, "file.txt")])

    # Overwrite local file with larger content
    file_path.write_text("a" * 40)

    # Download from bucket should restore original content
    api.download_bucket_files(bucket_write, files=[("file.txt", str(file_path))])
    assert file_path.read_text() == "1234567890"


# -- sync_job_volume --


def test_sync_job_volume(api: HfApi, tmp_path):
    # Create local folder
    (tmp_path / "hello.txt").write_text("hi")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "file.txt").write_text("nested")

    # Sync it
    volume = api.sync_job_volume(tmp_path, "/inputs")
    assert volume.type == "bucket"
    assert volume.source == f"{USER}/jobs-artifacts"
    assert volume.mount_path == "/inputs"
    assert volume.read_only is True
    assert volume.path == _derive_job_volume_name(tmp_path)

    # All files are uploaded
    files = {
        entry.path
        for entry in api.list_bucket_tree(volume.source, prefix=volume.path, recursive=True)
        if isinstance(entry, BucketFile)
    }
    assert files == {f"{volume.path}/hello.txt", f"{volume.path}/nested/file.txt"}

    # Re-syncing the same directory reuses the same remote folder
    assert api.sync_job_volume(tmp_path, "/inputs").path == volume.path


def test_sync_job_volume_empty_dir_uploads_placeholder(api: HfApi, tmp_path):
    remote_name = repo_name(prefix="empty-volume")
    volume = api.sync_job_volume(tmp_path, "/outputs", remote_name=remote_name, read_only=False)

    assert volume.path == remote_name
    assert volume.read_only is False
    files = {
        entry.path
        for entry in api.list_bucket_tree(volume.source, prefix=volume.path, recursive=True)
        if isinstance(entry, BucketFile)
    }
    assert files == {f"{volume.path}/.keep"}


def test_execute_plan_rejects_path_traversal(tmp_path):
    # A crafted plan must not touch files outside the destination via a traversing op path.
    dest = tmp_path / "dest"
    dest.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me")
    api = MagicMock()
    plan = SyncPlan(
        source="hf://buckets/user/bucket",
        dest=str(dest),
        timestamp="2026-01-01T00:00:00+00:00",
        operations=[SyncOperation(action="delete", path="../outside.txt", size=7)],
    )
    with pytest.raises(ValueError, match="Invalid filename"):
        _execute_plan(plan, api)
    assert outside.exists()  # not deleted


def test_execute_plan_download_keeps_remote_mtime(tmp_path):
    # Downloaded files must carry the remote mtime, otherwise a sync back to the bucket re-uploads them all.
    dest = tmp_path / "dest"
    remote_mtime = datetime(2026, 11, 23, 22, 11, 41, tzinfo=timezone.utc)

    def fake_download(bucket_id, files):
        for _, local_file in files:
            with open(local_file, "w") as f:
                f.write("content")

    api = MagicMock()
    api.download_bucket_files.side_effect = fake_download
    plan = SyncPlan(
        source="hf://buckets/user/bucket",
        dest=str(dest),
        timestamp="2026-01-01T00:00:00+00:00",
        operations=[
            SyncOperation(
                action="download",
                path="sub/file.txt",
                size=7,
                reason="new file",
                remote_mtime=remote_mtime.isoformat(),
            ),
            SyncOperation(action="download", path="no_mtime.txt", size=7, reason="new file"),
        ],
    )

    _execute_plan(plan, api)

    assert os.path.getmtime(dest / "sub" / "file.txt") == remote_mtime.timestamp()
    # Without a remote mtime the file keeps the download time
    assert os.path.getmtime(dest / "no_mtime.txt") > remote_mtime.timestamp()


@pytest.mark.parametrize(
    "kwargs, path, expected",
    [
        # Case-sensitive on every platform (fnmatch.fnmatch ignores case on Windows)
        ({"exclude_patterns": ["*.LOG"]}, "debug.log", True),
        ({"exclude_patterns": ["*.log"]}, "debug.log", False),
        ({"include_patterns": ["Data/*"]}, "data/x.bin", False),
        ({"filter_rules": [("-", "*.TMP")]}, "a.tmp", True),
        # Backslashes in patterns are treated as path separators
        ({"include_patterns": ["data\\*"]}, "data/x.bin", True),
        ({"filter_rules": [("-", "logs\\*")]}, "logs/a.txt", False),
        # A trailing slash matches everything under that folder, like in `upload_folder` and `snapshot_download`
        ({"exclude_patterns": [".venv/"]}, ".venv/bin/python", False),
        ({"exclude_patterns": [".venv/"]}, "src/.venv/bin/python", True),
        ({"exclude_patterns": ["outputs/"]}, "outputs/a/b.bin", False),
        ({"exclude_patterns": ["outputs/"]}, "train.py", True),
        ({"include_patterns": ["logs/"]}, "logs/a.txt", True),
        ({"include_patterns": ["logs/"]}, "train.py", False),
        ({"filter_rules": [("-", "logs/")]}, "logs/a.txt", False),
        ({"exclude_patterns": ["logs\\"]}, "logs/a.txt", False),
    ],
)
def test_filter_matcher(kwargs, path, expected):
    assert FilterMatcher(**kwargs).matches(path) is expected


def test_batch_bucket_files_raises_on_failed_operations(api: HfApi, bucket_write: str, mocker):
    api.batch_bucket_files(bucket_write, add=[(b"content", "file.txt")])
    xet_hash = next(iter(api.list_bucket_tree(bucket_write))).xet_hash
    bogus_copy = ("bucket", bucket_write, "0" * 64, "bogus.txt")

    with pytest.raises(BucketBatchError) as exc_info:
        api.batch_bucket_files(bucket_write, copy=[("bucket", bucket_write, xet_hash, "copy.txt"), bogus_copy])
    assert exc_info.value.response.status_code == 200
    assert [failure["path"] for failure in exc_info.value.failures] == ["bogus.txt"]
    assert {file.path for file in api.list_bucket_tree(bucket_write)} == {"file.txt", "copy.txt"}

    with pytest.raises(BucketBatchError) as exc_info:
        api.batch_bucket_files(bucket_write, copy=[bogus_copy])
    assert exc_info.value.response.status_code == 422

    mocker.patch("huggingface_hub.hf_api._BUCKET_BATCH_ADD_CHUNK_SIZE", 1)  # one request per operation
    with pytest.raises(BucketBatchError) as exc_info:
        api.batch_bucket_files(bucket_write, copy=[bogus_copy, ("bucket", bucket_write, xet_hash, "copy2.txt")])
    assert [failure["path"] for failure in exc_info.value.failures] == ["bogus.txt"]
    assert {file.path for file in api.list_bucket_tree(bucket_write)} == {"file.txt", "copy.txt", "copy2.txt"}
