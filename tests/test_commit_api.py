from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from huggingface_hub._commit_api import (
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    _CopySource,
    _fetch_upload_modes,
    _prepare_commit_payload,
    _set_xet_upload_result,
    _upload_files,
    _warn_on_overwriting_operations,
    _xet_sha256_arg,
)
from huggingface_hub.hf_api import RepoFile


class TestCommitOperationDelete:
    def test_implicit_file(self):
        assert not CommitOperationDelete(path_in_repo="path/to/file").is_folder
        assert not CommitOperationDelete(path_in_repo="path/to/file.md").is_folder

    def test_implicit_folder(self):
        assert CommitOperationDelete(path_in_repo="path/to/folder/").is_folder
        assert CommitOperationDelete(path_in_repo="path/to/folder.md/").is_folder

    def test_explicit_file(self):
        # Weird case: if user explicitly set as file (`is_folder`=False) but path has a
        # trailing "/" => user input has priority
        assert not CommitOperationDelete(path_in_repo="path/to/folder/", is_folder=False).is_folder
        assert not CommitOperationDelete(path_in_repo="path/to/folder.md/", is_folder=False).is_folder

    def test_explicit_folder(self):
        # No need for the trailing "/" is `is_folder` explicitly passed
        assert CommitOperationDelete(path_in_repo="path/to/folder", is_folder=True).is_folder
        assert CommitOperationDelete(path_in_repo="path/to/folder.md", is_folder=True).is_folder

    def test_is_folder_wrong_value(self):
        with pytest.raises(ValueError):
            CommitOperationDelete(path_in_repo="path/to/folder", is_folder="any value")


class TestCommitOperationPathInRepo:
    valid_values = {  # key is input, value is expected validated output
        "file.txt": "file.txt",
        ".file.txt": ".file.txt",
        "/file.txt": "file.txt",
        "./file.txt": "file.txt",
    }
    invalid_values = [
        ".",
        "..",
        "../file.txt",
        # a ".." segment anywhere in the path is rejected, whether or not it would
        # resolve back inside the repo root
        "a/../file.txt",
        "a/b/../../c/file.txt",
        "a/../../file.txt",
        "a/b/../../../file.txt",
    ]

    def test_path_in_repo_valid(self) -> None:
        for input, expected in self.valid_values.items():
            assert CommitOperationAdd(path_in_repo=input, path_or_fileobj=b"").path_in_repo == expected
            assert CommitOperationDelete(path_in_repo=input).path_in_repo == expected

    def test_path_in_repo_invalid(self) -> None:
        for input in self.invalid_values:
            with pytest.raises(ValueError):
                CommitOperationAdd(path_in_repo=input, path_or_fileobj=b"")
            with pytest.raises(ValueError):
                CommitOperationDelete(path_in_repo=input)


class TestCommitOperationForbiddenPathInRepo:
    """Commit operations must throw an error on files in the .git/ or .cache/huggingface/ folders.

    Server would error anyway so it's best to prevent early.
    """

    INVALID_PATHS_IN_REPO = {
        ".git",
        ".git/path/to/file",
        "./.git/path/to/file",
        "subfolder/path/.git/to/file",
        "./subfolder/path/.git/to/file",
        ".cache/huggingface",
        "./.cache/huggingface/path/to/file",
        "./subfolder/path/.cache/huggingface/to/file",
    }

    VALID_PATHS_IN_REPO = {
        ".gitignore",
        "path/to/.gitignore",
        "path/to/something.git",
        "path/to/something.git/more",
        "path/to/something.huggingface/more",
        "huggingface",
        ".huggingface",
        "./.huggingface/path/to/file",
        "./subfolder/path/huggingface/to/file",
        "./subfolder/path/.huggingface/to/file",
    }

    def test_cannot_update_file_in_git_folder(self):
        for path in self.INVALID_PATHS_IN_REPO:
            with pytest.raises(ValueError):
                CommitOperationAdd(path_in_repo=path, path_or_fileobj=b"content")
            with pytest.raises(ValueError):
                CommitOperationDelete(path_in_repo=path)

    def test_valid_path_in_repo_containing_git(self):
        for path in self.VALID_PATHS_IN_REPO:
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=b"content")
            CommitOperationDelete(path_in_repo=path)


class TestWarnOnOverwritingOperations:
    add_file_ab = CommitOperationAdd(path_in_repo="a/b.txt", path_or_fileobj=b"data")
    add_file_abc = CommitOperationAdd(path_in_repo="a/b/c.md", path_or_fileobj=b"data")
    add_file_abd = CommitOperationAdd(path_in_repo="a/b/d.md", path_or_fileobj=b"data")
    update_file_abc = CommitOperationAdd(path_in_repo="a/b/c.md", path_or_fileobj=b"updated data")
    delete_file_abc = CommitOperationDelete(path_in_repo="a/b/c.md")
    delete_folder_a = CommitOperationDelete(path_in_repo="a/")
    delete_folder_e = CommitOperationDelete(path_in_repo="e/")

    def test_no_overwrite(self) -> None:
        _warn_on_overwriting_operations(
            [
                self.add_file_ab,
                self.add_file_abc,
                self.add_file_abd,
                self.delete_folder_e,
            ]
        )

    def test_add_then_update_file(self) -> None:
        with pytest.warns(UserWarning):
            _warn_on_overwriting_operations([self.add_file_abc, self.update_file_abc])

    def test_add_then_delete_file(self) -> None:
        with pytest.warns(UserWarning):
            _warn_on_overwriting_operations([self.add_file_abc, self.delete_file_abc])

    def test_add_then_delete_folder(self) -> None:
        with pytest.warns(UserWarning):
            _warn_on_overwriting_operations([self.add_file_abc, self.delete_folder_a])

        with pytest.warns(UserWarning):
            _warn_on_overwriting_operations([self.add_file_ab, self.delete_folder_a])

    def test_delete_file_then_add(self) -> None:
        _warn_on_overwriting_operations([self.delete_file_abc, self.add_file_abc])

    def test_delete_folder_then_add(self) -> None:
        _warn_on_overwriting_operations([self.delete_folder_a, self.add_file_ab, self.add_file_abc])


XET_HASH = "ab" * 32


class TestXetV2UploadMode:
    """Large files of Xet V2 repos: "xet" upload mode, committed by their Xet hash."""

    def test_preupload_asks_for_xet_mode(self) -> None:
        op = CommitOperationAdd(path_in_repo="model.bin", path_or_fileobj=b"x" * 100)
        response = MagicMock()
        response.json.return_value = {
            "files": [{"path": "model.bin", "uploadMode": "xet", "shouldIgnore": False, "xetHash": XET_HASH}]
        }
        with (
            patch("huggingface_hub._commit_api.is_xet_available", return_value=True),
            patch("huggingface_hub._commit_api.http_backoff", return_value=response) as mock_post,
            patch("huggingface_hub._commit_api.hf_raise_for_status"),
        ):
            _fetch_upload_modes([op], repo_type="model", repo_id="user/repo", headers={}, revision="main")

        assert mock_post.call_args.kwargs["json"]["supportsXetUploadMode"] is True
        assert op._upload_mode == "xet"
        assert op._remote_oid == XET_HASH  # compared to the local Xet hash to skip unchanged files

    def test_preupload_without_hf_xet(self) -> None:
        op = CommitOperationAdd(path_in_repo="model.bin", path_or_fileobj=b"x" * 100)
        response = MagicMock()
        response.json.return_value = {"files": [{"path": "model.bin", "uploadMode": "lfs", "shouldIgnore": False}]}
        with (
            patch("huggingface_hub._commit_api.is_xet_available", return_value=False),
            patch("huggingface_hub._commit_api.http_backoff", return_value=response) as mock_post,
            patch("huggingface_hub._commit_api.hf_raise_for_status"),
        ):
            _fetch_upload_modes([op], repo_type="model", repo_id="user/repo", headers={}, revision="main")

        assert "supportsXetUploadMode" not in mock_post.call_args.kwargs["json"]

    def test_upload_and_commit_xet_file(self) -> None:
        hf_xet = pytest.importorskip("hf_xet")
        op = CommitOperationAdd(path_in_repo="model.bin", path_or_fileobj=b"x" * 100)
        op._upload_mode = "xet"

        assert _xet_sha256_arg(op) == hf_xet.SKIP_SHA256
        _set_xet_upload_result(op, SimpleNamespace(hash=XET_HASH, sha256=None))
        assert op._local_oid == XET_HASH

        payload = list(_prepare_commit_payload([op], files_to_copy={}, commit_message="Upload"))
        assert payload[1] == {
            "key": "lfsFile",
            "value": {"path": "model.bin", "algo": "xet", "oid": XET_HASH, "size": 100},
        }

    def test_lfs_upload_keeps_sha256(self) -> None:
        hf_xet = pytest.importorskip("hf_xet")
        op = CommitOperationAdd(path_in_repo="model.bin", path_or_fileobj=b"x" * 100)
        op._upload_mode = "lfs"
        assert _xet_sha256_arg(op) not in (hf_xet.SKIP_SHA256, hf_xet.COMPUTE_SHA256)  # already known for bytes

    def test_copy_xet_v2_file(self) -> None:
        # A Xet file of a Xet V2 repo has a Xet hash and no LFS info (no sha256)
        src = RepoFile(path="model.bin", size=100, oid="1" * 40, xetHash=XET_HASH)
        copy = CommitOperationCopy(src_path_in_repo="model.bin", path_in_repo="copy.bin")
        files_to_copy = {_CopySource(None, None, "model.bin", None): src}

        payload = list(_prepare_commit_payload([copy], files_to_copy=files_to_copy, commit_message="Copy"))
        assert payload[1] == {
            "key": "lfsFile",
            "value": {"path": "copy.bin", "algo": "xet", "oid": XET_HASH, "size": 100},
        }

    def test_lfs_fallback_refuses_xet_mode(self) -> None:
        op = CommitOperationAdd(path_in_repo="model.bin", path_or_fileobj=b"x" * 100)
        op._upload_mode = "xet"
        with (
            patch("huggingface_hub._commit_api.is_xet_available", return_value=False),
            pytest.raises(ValueError, match="Xet V2"),
        ):
            _upload_files(additions=[op], repo_type="model", repo_id="user/repo", headers={})
