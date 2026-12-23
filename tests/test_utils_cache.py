import logging
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from huggingface_hub import list_cached_files
from huggingface_hub._snapshot_download import snapshot_download
from huggingface_hub.utils import DeleteCacheStrategy, HFCacheInfo, _cache_manager, _format_size, scan_cache_dir
from huggingface_hub.utils._cache_manager import CacheNotFound, _try_delete_path

from .testing_utils import rmtree_with_retry


# On production server to avoid recreating them all the time
MODEL_ID = "hf-internal-testing/hfh_ci_scan_repo_a"
MODEL_PATH = "models--hf-internal-testing--hfh_ci_scan_repo_a"

DATASET_ID = "hf-internal-testing/hfh_ci_scan_dataset_b"
DATASET_PATH = "datasets--hf-internal-testing--hfh_ci_scan_dataset_b"

REPO_A_MAIN_HASH = "c0d57e03d9f128062eadb6665618982db612b2e3"
REPO_A_PR_1_HASH = "1a665a9d28a66b1d0f8edd9359fc824aacc63234"
REPO_A_OTHER_HASH = "f95875cd910793299a545417cc4b3c9055202883"
REPO_A_MAIN_README_BLOB_HASH = "fffc22b462ba2368b09b4d38527760051c9090a9"
REPO_B_MAIN_HASH = "f1cdcd4641b3ea2dfa8d4333dba1ea3b532735e1"

REF_1_NAME = "refs/pr/1"


class TestMissingCacheUtils:
    @pytest.mark.parametrize("scan", [scan_cache_dir, list_cached_files])
    def test_cache_dir_is_missing(self, tmp_path, scan) -> None:
        """Directory to scan does not exist raises CacheNotFound."""
        with pytest.raises(CacheNotFound):
            scan(tmp_path / "does_not_exist")

    @pytest.mark.parametrize("scan", [scan_cache_dir, list_cached_files])
    def test_cache_dir_is_a_file(self, tmp_path, scan) -> None:
        """Directory to scan is a file raises ValueError."""
        file_path = tmp_path / "file.txt"
        file_path.touch()
        with pytest.raises(ValueError):
            scan(file_path)


class TestListCachedFiles:
    @pytest.mark.parametrize("use_default_cache", [False, True])
    def test_inventory_without_blob_metadata(self, tmp_path, monkeypatch, use_default_cache) -> None:
        for prefix in ("models", "datasets"):
            repo = tmp_path / f"{prefix}--org--repo"
            snapshot = repo / "snapshots" / "aaa"
            (snapshot / "nested" / "empty").mkdir(parents=True)
            (snapshot / "nested" / "config.json").write_text("{}")
            (snapshot / ".gitattributes").touch()
            (repo / "snapshots" / "bbb").mkdir()
            (repo / "blobs").mkdir()
            (repo / "blobs" / "unreferenced").touch()
        (tmp_path / "models--marker-only").mkdir()
        (tmp_path / "unrelated--directory").mkdir()
        (tmp_path / "models--not-a-directory").touch()
        original_stat = os.stat
        original_scandir = os.scandir

        def checked_stat(path, *args, **kwargs):
            path = Path(path)
            assert "blobs" not in path.parts
            assert path.name not in {"config.json", ".gitattributes"}
            return original_stat(path, *args, **kwargs)

        def checked_scandir(path):
            assert "blobs" not in Path(path).parts
            assert Path(path).name != "unrelated--directory"
            return original_scandir(path)

        monkeypatch.setattr(os, "stat", checked_stat)
        monkeypatch.setattr(os, "scandir", checked_scandir)
        readlink = Mock(side_effect=AssertionError("File symlinks must not be resolved"))
        monkeypatch.setattr(os, "readlink", readlink)
        monkeypatch.setattr(_cache_manager, "HF_HUB_CACHE", str(tmp_path))

        inventory = list_cached_files() if use_default_cache else list_cached_files(str(tmp_path))

        assert inventory == {
            repo_type: {"org/repo": {"aaa": [".gitattributes", "nested/config.json"], "bbb": []}}
            for repo_type in ("model", "dataset")
        }
        readlink.assert_not_called()

    def test_symlink_entries_are_not_followed(self, tmp_path, monkeypatch) -> None:
        snapshot = tmp_path / "models--org--repo" / "snapshots" / "aaa"
        snapshot.mkdir(parents=True)
        entries = []
        for name in ("dangling.bin", "directory-link"):
            entry = Mock()
            entry.name = name
            entry.path = str(snapshot / name)
            entry.is_dir.return_value = False
            entry.is_file.return_value = False
            entry.is_symlink.return_value = True
            entries.append(entry)
        original_scandir = os.scandir

        def scandir(path):
            if Path(path) == snapshot:
                return nullcontext(iter(entries))
            return original_scandir(path)

        monkeypatch.setattr(os, "scandir", scandir)
        readlink = Mock(side_effect=AssertionError("Symlink targets must not be read"))
        monkeypatch.setattr(os, "readlink", readlink)
        assert list_cached_files(tmp_path) == {"model": {"org/repo": {"aaa": ["dangling.bin", "directory-link"]}}}
        for entry in entries:
            entry.is_dir.assert_called_once_with(follow_symlinks=False)
            entry.is_file.assert_called_once_with(follow_symlinks=False)
        readlink.assert_not_called()

    def test_unreadable_snapshot_is_not_silently_omitted(self, tmp_path, monkeypatch) -> None:
        snapshot = tmp_path / "models--org--repo" / "snapshots" / "aaa"
        snapshot.mkdir(parents=True)
        original_scandir = os.scandir

        def scandir(path):
            if Path(path) == snapshot:
                raise PermissionError("unreadable snapshot")
            return original_scandir(path)

        monkeypatch.setattr(os, "scandir", scandir)
        with pytest.raises(PermissionError, match="unreadable snapshot"):
            list_cached_files(tmp_path)

    def test_real_symlinks_are_listed_without_traversing_targets(self, tmp_path) -> None:
        repo = tmp_path / "models--org--repo"
        snapshot = repo / "snapshots" / "aaa"
        snapshot.mkdir(parents=True)
        blobs = repo / "blobs"
        blobs.mkdir()
        (blobs / "weights").write_bytes(b"weights")
        try:
            (snapshot / "model.bin").symlink_to(Path("../../blobs/weights"))
            (snapshot / "missing.bin").symlink_to(Path("../../blobs/missing"))
            (snapshot / "directory-link").symlink_to(Path("../../blobs"), target_is_directory=True)
        except OSError as error:
            if os.name == "nt" and error.winerror == 1314:
                pytest.skip("Creating symlinks requires privileges on Windows")
            raise

        assert list_cached_files(tmp_path) == {
            "model": {"org/repo": {"aaa": ["directory-link", "missing.bin", "model.bin"]}}
        }


@pytest.mark.production
class TestValidCacheUtils:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path) -> None:
        """Set up a clean cache for tests that will remain valid in all tests."""
        # Download latest main
        snapshot_download(repo_id=MODEL_ID, repo_type="model", cache_dir=tmp_path)

        # Download latest commit which is same as `main`
        snapshot_download(repo_id=MODEL_ID, revision=REPO_A_MAIN_HASH, repo_type="model", cache_dir=tmp_path)

        # Download the first commit
        snapshot_download(repo_id=MODEL_ID, revision=REPO_A_OTHER_HASH, repo_type="model", cache_dir=tmp_path)

        # Download from a PR
        snapshot_download(repo_id=MODEL_ID, revision="refs/pr/1", repo_type="model", cache_dir=tmp_path)

        # Download a Dataset repo from "main"
        snapshot_download(repo_id=DATASET_ID, revision="main", repo_type="dataset", cache_dir=tmp_path)

    @pytest.mark.skipif(os.name == "nt", reason="Windows cache is tested separately")
    def test_scan_cache_on_valid_cache_unix(self, tmp_path) -> None:
        """Scan the cache dir without warnings (on unix-based platform).

        This test is duplicated and adapted for Windows in `test_scan_cache_on_valid_cache_windows`.
        Note: Please make sure to update both if any change is made.
        """
        report = scan_cache_dir(tmp_path)

        # Check general information about downloaded snapshots
        assert report.size_on_disk == 3766
        assert len(report.repos) == 2  # Model and dataset
        assert len(report.warnings) == 0  # Repos are valid

        repo_a = [repo for repo in report.repos if repo.repo_id == MODEL_ID][0]

        # Check repo A general information
        repo_a_path = tmp_path / MODEL_PATH
        assert repo_a.repo_id == MODEL_ID
        assert repo_a.repo_type == "model"
        assert repo_a.repo_path == repo_a_path

        # 4 downloads but 3 revisions because "main" and REPO_A_MAIN_HASH are the same
        assert len(repo_a.revisions) == 3
        assert {rev.commit_hash for rev in repo_a.revisions} == {
            REPO_A_MAIN_HASH,
            REPO_A_PR_1_HASH,
            REPO_A_OTHER_HASH,
        }

        # Repo size on disk is less than sum of revisions !
        assert repo_a.size_on_disk == 1501
        assert sum(rev.size_on_disk for rev in repo_a.revisions) == 4463

        # Repo nb files is less than sum of revisions !
        assert repo_a.nb_files == 3
        assert sum(rev.nb_files for rev in repo_a.revisions) == 6

        # 2 REFS in the repo: "main" and "refs/pr/1"
        # We could have added a tag as well
        assert set(repo_a.refs.keys()) == {"main", REF_1_NAME}
        assert repo_a.refs["main"].commit_hash == REPO_A_MAIN_HASH
        assert repo_a.refs[REF_1_NAME].commit_hash == REPO_A_PR_1_HASH

        # Check "main" revision information
        main_revision = repo_a.refs["main"]
        main_revision_path = repo_a_path / "snapshots" / REPO_A_MAIN_HASH

        assert main_revision.commit_hash == REPO_A_MAIN_HASH
        assert main_revision.snapshot_path == main_revision_path
        assert main_revision.refs == {"main"}

        # Same nb of files and size on disk that the sum
        assert main_revision.nb_files == len(main_revision.files)
        assert main_revision.size_on_disk == sum(file.size_on_disk for file in main_revision.files)

        # Check readme file from "main" revision
        main_readme_file = [file for file in main_revision.files if file.file_name == "README.md"][0]
        main_readme_file_path = main_revision_path / "README.md"
        main_readme_blob_path = repo_a_path / "blobs" / REPO_A_MAIN_README_BLOB_HASH

        assert main_readme_file.file_name == "README.md"
        assert main_readme_file.file_path == main_readme_file_path
        assert main_readme_file.blob_path == main_readme_blob_path

        # Check readme file from "refs/pr/1" revision
        pr_1_revision = repo_a.refs[REF_1_NAME]
        pr_1_revision_path = repo_a_path / "snapshots" / REPO_A_PR_1_HASH
        pr_1_readme_file = [file for file in pr_1_revision.files if file.file_name == "README.md"][0]
        pr_1_readme_file_path = pr_1_revision_path / "README.md"

        # file_path in "refs/pr/1" revision is different from "main" but same blob path
        assert pr_1_readme_file.file_path == pr_1_readme_file_path  # different
        assert pr_1_readme_file.blob_path == main_readme_blob_path  # same

    @pytest.mark.skipif(os.name != "nt", reason="Windows cache is tested separately")
    def test_scan_cache_on_valid_cache_windows(self, tmp_path) -> None:
        """Scan the cache dir without warnings (on Windows).

        Windows tests do not use symlinks which leads to duplication in the cache.
        This test is duplicated from `test_scan_cache_on_valid_cache_unix` with a few
        tweaks specific to windows.
        Note: Please make sure to update both if any change is made.
        """
        report = scan_cache_dir(tmp_path)

        # Check general information about downloaded snapshots
        assert report.size_on_disk == 6728
        assert len(report.repos) == 2  # Model and dataset
        assert len(report.warnings) == 0  # Repos are valid

        repo_a = [repo for repo in report.repos if repo.repo_id == MODEL_ID][0]

        # Check repo A general information
        repo_a_path = tmp_path / MODEL_PATH
        assert repo_a.repo_id == MODEL_ID
        assert repo_a.repo_type == "model"
        assert repo_a.repo_path == repo_a_path

        # 4 downloads but 3 revisions because "main" and REPO_A_MAIN_HASH are the same
        assert len(repo_a.revisions) == 3
        assert {rev.commit_hash for rev in repo_a.revisions} == {
            REPO_A_MAIN_HASH,
            REPO_A_PR_1_HASH,
            REPO_A_OTHER_HASH,
        }

        # Repo size on disk is equal to the sum of revisions (no symlinks)
        assert repo_a.size_on_disk == 4463  # Windows-specific
        assert sum(rev.size_on_disk for rev in repo_a.revisions) == 4463

        # Repo nb files is equal to the sum of revisions !
        assert repo_a.nb_files == 6  # Windows-specific
        assert sum(rev.nb_files for rev in repo_a.revisions) == 6

        # 2 REFS in the repo: "main" and "refs/pr/1"
        # We could have added a tag as well
        REF_1_NAME = "refs/pr/1"
        assert set(repo_a.refs.keys()) == {"main", REF_1_NAME}
        assert repo_a.refs["main"].commit_hash == REPO_A_MAIN_HASH
        assert repo_a.refs[REF_1_NAME].commit_hash == REPO_A_PR_1_HASH

        # Check "main" revision information
        main_revision = repo_a.refs["main"]
        main_revision_path = repo_a_path / "snapshots" / REPO_A_MAIN_HASH

        assert main_revision.commit_hash == REPO_A_MAIN_HASH
        assert main_revision.snapshot_path == main_revision_path
        assert main_revision.refs == {"main"}

        # Same nb of files and size on disk that the sum
        assert main_revision.nb_files == len(main_revision.files)
        assert main_revision.size_on_disk == sum(file.size_on_disk for file in main_revision.files)

        # Check readme file from "main" revision
        main_readme_file = [file for file in main_revision.files if file.file_name == "README.md"][0]
        main_readme_file_path = main_revision_path / "README.md"
        main_readme_blob_path = repo_a_path / "blobs" / REPO_A_MAIN_README_BLOB_HASH

        assert main_readme_file.file_name == "README.md"
        assert main_readme_file.file_path == main_readme_file_path
        assert main_readme_file.blob_path == main_readme_file_path  # Windows-specific: no blob file
        assert not main_readme_blob_path.exists()  # Windows-specific

        # Check readme file from "refs/pr/1" revision
        pr_1_revision = repo_a.refs[REF_1_NAME]
        pr_1_revision_path = repo_a_path / "snapshots" / REPO_A_PR_1_HASH
        pr_1_readme_file = [file for file in pr_1_revision.files if file.file_name == "README.md"][0]
        pr_1_readme_file_path = pr_1_revision_path / "README.md"

        # file_path in "refs/pr/1" revision is different from "main"
        # Windows-specific: even blob path is different
        assert pr_1_readme_file.file_path == pr_1_readme_file_path
        assert pr_1_readme_file.blob_path != main_readme_file.blob_path  # Windows-specific: different as well


class TestIgnoredCacheFiles:
    def test_ignore_os_metadata_files_in_cache_structure(self, tmp_path) -> None:
        repo_path = tmp_path / "models--foo--bar"
        refs_path = repo_path / "refs"
        snapshots_path = repo_path / "snapshots"
        revision_path = snapshots_path / "123"
        revision_path.mkdir(parents=True)
        refs_path.mkdir()
        (refs_path / "main").write_text("123")

        ignored_files = [".DS_Store", "Thumbs.db", "desktop.ini"]
        for filename in ignored_files:
            (tmp_path / filename).touch()
            (refs_path / filename).touch()
            (snapshots_path / filename).touch()

        report = scan_cache_dir(tmp_path)

        assert len(report.warnings) == 0
        assert len(report.repos) == 1


class TestCacheBlobMetadata:
    @pytest.mark.parametrize("with_shared_store", [False, True])
    def test_cache_total_reuses_scanned_file_sizes(self, tmp_path, monkeypatch, with_shared_store) -> None:
        repo_path = tmp_path / "models--foo--bar"
        revision_path = repo_path / "snapshots" / "aaa"
        revision_path.mkdir(parents=True)
        file_path = revision_path / "model.bin"
        file_path.write_bytes(b"weights")
        if with_shared_store:
            store = tmp_path / "blobs"
            payload = store / "aa" / ("aa" * 32)
            payload.parent.mkdir(parents=True)
            payload.write_bytes(b"orphaned weights")
            (store / ".huggingface-shared-blobs").write_text("1\n")
        original_scan = _cache_manager._scan_cached_repo
        original_stat = Path.stat
        scanned = False

        def scan_repo(path):
            nonlocal scanned
            repo = original_scan(path)
            scanned = True
            return repo

        def checked_stat(path, *args, **kwargs):
            if scanned and path == file_path:
                pytest.fail("Cache total must reuse the size collected during the repo scan")
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(_cache_manager, "_scan_cached_repo", scan_repo)
        monkeypatch.setattr(Path, "stat", checked_stat)
        report = scan_cache_dir(tmp_path)

        assert report.warnings == []
        assert report.size_on_disk == len(b"weights") + (len(b"orphaned weights") if with_shared_store else 0)
        assert next(iter(report.repos)).size_on_disk == len(b"weights")

    def test_shared_blob_metadata_is_reused_across_revisions(self, tmp_path, monkeypatch) -> None:
        repo_path = tmp_path / "models--foo--bar"
        blob_path = repo_path / "blobs" / "shared"
        blob_path.parent.mkdir(parents=True)
        blob_path.write_bytes(b"shared weights")
        blob_stat = blob_path.stat()
        for commit in ("aaa", "bbb", "ccc"):
            revision_path = repo_path / "snapshots" / commit / "nested"
            revision_path.mkdir(parents=True)
            try:
                (revision_path / "model.bin").symlink_to(Path("../../../blobs/shared"))
            except OSError as error:
                if os.name == "nt" and error.winerror == 1314:
                    pytest.skip("Creating symlinks requires privileges on Windows")
                raise

        stat_calls = 0
        original_stat = Path.stat

        def counted_stat(path, *args, **kwargs):
            nonlocal stat_calls
            if path == blob_path:
                stat_calls += 1
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", counted_stat)
        report = scan_cache_dir(tmp_path)

        # One existence check and one metadata read,
        # regardless of how many revisions reference the blob.
        assert stat_calls == 2
        assert report.warnings == []
        assert report.size_on_disk == blob_stat.st_size
        repo = next(iter(report.repos))
        assert repo.nb_files == 1
        assert repo.size_on_disk == blob_stat.st_size
        assert len(repo.revisions) == 3
        for revision in repo.revisions:
            assert revision.size_on_disk == blob_stat.st_size
            file = next(iter(revision.files))
            assert file.blob_path == blob_path
            assert file.blob_last_accessed == blob_stat.st_atime
            assert file.blob_last_modified == blob_stat.st_mtime

        blob_path.unlink()
        report = scan_cache_dir(tmp_path)
        assert not report.repos
        assert len(report.warnings) == 1
        assert str(report.warnings[0]) == f"Blob missing (broken symlink): {blob_path}"


@pytest.mark.production
class TestCorruptedCacheUtils:
    repo_path: Path
    refs_path: Path
    snapshots_path: Path

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path) -> None:
        """Set up a clean cache for tests that will get corrupted/modified in tests."""
        # Download latest main
        snapshot_download(repo_id=MODEL_ID, repo_type="model", cache_dir=tmp_path)

        self.repo_path = tmp_path / MODEL_PATH
        self.refs_path = self.repo_path / "refs"
        self.snapshots_path = self.repo_path / "snapshots"

    def test_repo_path_not_valid_dir(self, tmp_path) -> None:
        """Test if found a not valid path in cache dir."""
        # Case 1: a file
        repo_path = tmp_path / "a_file_that_should_not_be_there.txt"
        repo_path.touch()

        report = scan_cache_dir(tmp_path)
        assert len(report.repos) == 1  # Scan still worked !

        assert len(report.warnings) == 1
        assert str(report.warnings[0]) == f"Repo path is not a directory: {repo_path}"

        # Case 2: a folder with wrong naming
        os.remove(repo_path)
        repo_path = tmp_path / "a_folder_that_should_not_be_there"
        repo_path.mkdir()

        report = scan_cache_dir(tmp_path)
        assert len(report.repos) == 1  # Scan still worked !

        assert len(report.warnings) == 1
        assert str(report.warnings[0]) == f"Repo path is not a valid HuggingFace cache directory: {repo_path}"

        # Case 3: good naming but not a dataset/model/space
        rmtree_with_retry(repo_path)
        repo_path = tmp_path / "not-models--t5-small"
        repo_path.mkdir()

        report = scan_cache_dir(tmp_path)
        assert len(report.repos) == 1  # Scan still worked !

        assert len(report.warnings) == 1
        assert (
            str(report.warnings[0])
            == f"Repo type must be one of ['datasets', 'kernels', 'models', 'spaces'], found `not-models` ({repo_path})."
        )

    def test_snapshots_path_not_found(self, tmp_path) -> None:
        """Test if snapshots directory is missing in cached repo."""
        rmtree_with_retry(self.snapshots_path)

        report = scan_cache_dir(tmp_path)
        assert len(report.repos) == 0  # Failed

        assert len(report.warnings) == 1
        assert str(report.warnings[0]) == f"Snapshots dir doesn't exist in cached repo: {self.snapshots_path}"

    def test_file_in_snapshots_dir(self, tmp_path) -> None:
        """Test if snapshots directory contains a file."""
        wrong_file_path = self.snapshots_path / "should_not_be_there"
        wrong_file_path.touch()

        report = scan_cache_dir(tmp_path)
        assert len(report.repos) == 0  # Failed

        assert len(report.warnings) == 1
        assert str(report.warnings[0]) == f"Snapshots folder corrupted. Found a file: {wrong_file_path}"

    def test_snapshot_with_no_blob_files(self, tmp_path) -> None:
        """Test if a snapshot directory (e.g. a cached revision) is empty."""
        for revision_path in self.snapshots_path.glob("*"):
            # Delete content of the revision
            rmtree_with_retry(revision_path)
            revision_path.mkdir()

        # Scan
        report = scan_cache_dir(tmp_path)

        # Get single repo
        assert len(report.warnings) == 0  # Did not fail
        assert len(report.repos) == 1
        repo_report = list(report.repos)[0]

        # Repo report is empty
        assert repo_report.size_on_disk == 0
        assert len(repo_report.revisions) == 1
        revision_report = list(repo_report.revisions)[0]

        # No files in revision so last_modified is the one from the revision folder
        assert revision_report.nb_files == 0
        assert revision_report.last_modified == revision_path.stat().st_mtime

    def test_repo_with_no_snapshots(self, tmp_path) -> None:
        """Test if the snapshot directory exists but is empty."""
        rmtree_with_retry(self.refs_path)
        rmtree_with_retry(self.snapshots_path)
        self.snapshots_path.mkdir()

        # Snapshot the repo folder stats before scanning. On Python 3.12,
        # `scan_cache_dir` globs `*/blobs/*.incomplete`, which reads the
        # repo folder and updates its `st_atime`; capturing it before the
        # scan matches the atime `scan_cache_dir` records internally.
        pre_scan_stat = self.repo_path.stat()

        # Scan
        report = scan_cache_dir(tmp_path)

        # Get single repo
        assert len(report.warnings) == 0  # Did not fail
        assert len(report.repos) == 1
        repo_report = list(report.repos)[0]

        # No revisions in repos so last_modified is the one from the repo folder
        assert repo_report.size_on_disk == 0
        assert len(repo_report.revisions) == 0
        assert repo_report.last_modified == pre_scan_stat.st_mtime
        assert repo_report.last_accessed == pre_scan_stat.st_atime

    def test_ref_to_missing_revision(self, tmp_path) -> None:
        """Test if a `refs` points to a missing revision."""
        new_ref = self.repo_path / "refs" / "not_main"
        with new_ref.open("w") as f:
            f.write("revision_hash_that_does_not_exist")

        report = scan_cache_dir(tmp_path)
        assert len(report.repos) == 0  # Failed

        assert len(report.warnings) == 1
        assert (
            str(report.warnings[0])
            == "Reference(s) refer to missing commit hashes: {'revision_hash_that_does_not_exist': {'not_main'}} "
            + f"({self.repo_path})."
        )

    @pytest.mark.skipif(os.name == "nt", reason="Last modified/last accessed work a bit differently on Windows.")
    def test_scan_cache_last_modified_and_last_accessed(self, tmp_path) -> None:
        """Scan the last_modified and last_accessed properties when scanning."""
        # Make a first scan
        report_1 = scan_cache_dir(tmp_path)

        # Values from first report
        repo_1 = list(report_1.repos)[0]
        revision_1 = list(repo_1.revisions)[0]
        readme_file_1 = [file for file in revision_1.files if file.file_name == "README.md"][0]
        another_file_1 = [file for file in revision_1.files if file.file_name == ".gitattributes"][0]

        # Comparison of last_accessed/last_modified between file and repo
        assert readme_file_1.blob_last_accessed <= repo_1.last_accessed
        assert readme_file_1.blob_last_modified <= repo_1.last_modified
        assert revision_1.last_modified == repo_1.last_modified

        # Write new readme, then set its timestamps explicitly: sleeping and relying on the
        # filesystem's (coarse) clock is flaky on CI
        readme_file_1.file_path.write_text("modified readme")
        new_last_modified = int(readme_file_1.blob_last_modified) + 10
        new_last_accessed = new_last_modified + 10
        os.utime(readme_file_1.file_path, (new_last_accessed, new_last_modified))

        # Re-scan
        report_2 = scan_cache_dir(tmp_path)

        # Values from second report
        repo_2 = list(report_2.repos)[0]
        revision_2 = list(repo_2.revisions)[0]
        readme_file_2 = [file for file in revision_2.files if file.file_name == "README.md"][0]
        another_file_2 = [file for file in revision_1.files if file.file_name == ".gitattributes"][0]

        # Report 1 is not updated when cache changes
        assert repo_1.last_accessed < repo_2.last_accessed
        assert repo_1.last_modified < repo_2.last_modified

        # "Another_file.md" did not change
        assert another_file_1 == another_file_2

        # Readme.md has been modified and then accessed more recently
        assert readme_file_2.blob_last_modified == new_last_modified
        assert readme_file_2.blob_last_accessed == new_last_accessed

        # Comparison of last_accessed/last_modified between file and repo
        assert readme_file_2.blob_last_accessed == repo_2.last_accessed
        assert readme_file_2.blob_last_modified == repo_2.last_modified
        assert revision_2.last_modified == repo_2.last_modified


class TestDeleteRevisionsDryRun:
    cache_info: Mock  # Mocked HFCacheInfo

    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        """Set up fake cache scan report."""
        repo_A_path = Path("repo_A")
        blobs_path = repo_A_path / "blobs"
        snapshots_path = repo_A_path / "snapshots_path"

        # Define blob files
        main_only_file = Mock()
        main_only_file.blob_path = blobs_path / "main_only_hash"
        main_only_file.size_on_disk = 1

        detached_only_file = Mock()
        detached_only_file.blob_path = blobs_path / "detached_only_hash"
        detached_only_file.size_on_disk = 10

        pr_1_only_file = Mock()
        pr_1_only_file.blob_path = blobs_path / "pr_1_only_hash"
        pr_1_only_file.size_on_disk = 100

        detached_and_pr_1_only_file = Mock()
        detached_and_pr_1_only_file.blob_path = blobs_path / "detached_and_pr_1_only_hash"
        detached_and_pr_1_only_file.size_on_disk = 1000

        shared_file = Mock()
        shared_file.blob_path = blobs_path / "shared_file_hash"
        shared_file.size_on_disk = 10000

        # Define revisions
        repo_A_rev_main = Mock()
        repo_A_rev_main.commit_hash = "repo_A_rev_main"
        repo_A_rev_main.snapshot_path = snapshots_path / "repo_A_rev_main"
        repo_A_rev_main.files = {main_only_file, shared_file}
        repo_A_rev_main.refs = {"main"}

        repo_A_rev_detached = Mock()
        repo_A_rev_detached.commit_hash = "repo_A_rev_detached"
        repo_A_rev_detached.snapshot_path = snapshots_path / "repo_A_rev_detached"
        repo_A_rev_detached.files = {
            detached_only_file,
            detached_and_pr_1_only_file,
            shared_file,
        }
        repo_A_rev_detached.refs = {}

        repo_A_rev_pr_1 = Mock()
        repo_A_rev_pr_1.commit_hash = "repo_A_rev_pr_1"
        repo_A_rev_pr_1.snapshot_path = snapshots_path / "repo_A_rev_pr_1"
        repo_A_rev_pr_1.files = {
            pr_1_only_file,
            detached_and_pr_1_only_file,
            shared_file,
        }
        repo_A_rev_pr_1.refs = {"refs/pr/1"}

        # Define repo
        repo_A = Mock()
        repo_A.repo_path = Path("repo_A")
        repo_A.revisions = {repo_A_rev_main, repo_A_rev_detached, repo_A_rev_pr_1}

        # Define cache
        cache_info = Mock()
        cache_info.repos = [repo_A]
        cache_info.cache_dir = None
        self.cache_info = cache_info

    def test_delete_detached_revision(self) -> None:
        strategy = HFCacheInfo.delete_revisions(self.cache_info, "repo_A_rev_detached")
        expected = DeleteCacheStrategy(
            expected_freed_size=10,
            blobs={
                # "shared_file_hash" and "detached_and_pr_1_only_hash" are not deleted
                Path("repo_A/blobs/detached_only_hash"),
            },
            refs=set(),  # No ref deleted since detached
            repos=set(),  # No repo deleted as other revisions exist
            snapshots={Path("repo_A/snapshots_path/repo_A_rev_detached")},
        )
        assert strategy == expected

    def test_delete_pr_1_revision(self) -> None:
        strategy = HFCacheInfo.delete_revisions(self.cache_info, "repo_A_rev_pr_1")
        expected = DeleteCacheStrategy(
            expected_freed_size=100,
            blobs={
                # "shared_file_hash" and "detached_and_pr_1_only_hash" are not deleted
                Path("repo_A/blobs/pr_1_only_hash")
            },
            refs={Path("repo_A/refs/refs/pr/1")},  # Ref is deleted !
            repos=set(),  # No repo deleted as other revisions exist
            snapshots={Path("repo_A/snapshots_path/repo_A_rev_pr_1")},
        )
        assert strategy == expected

    def test_delete_pr_1_and_detached(self) -> None:
        strategy = HFCacheInfo.delete_revisions(self.cache_info, "repo_A_rev_detached", "repo_A_rev_pr_1")
        expected = DeleteCacheStrategy(
            expected_freed_size=1110,
            blobs={
                Path("repo_A/blobs/detached_only_hash"),
                Path("repo_A/blobs/pr_1_only_hash"),
                # blob shared in both revisions and only those two
                Path("repo_A/blobs/detached_and_pr_1_only_hash"),
            },
            refs={Path("repo_A/refs/refs/pr/1")},
            repos=set(),
            snapshots={
                Path("repo_A/snapshots_path/repo_A_rev_detached"),
                Path("repo_A/snapshots_path/repo_A_rev_pr_1"),
            },
        )
        assert strategy == expected

    def test_delete_all_revisions(self) -> None:
        strategy = HFCacheInfo.delete_revisions(
            self.cache_info, "repo_A_rev_detached", "repo_A_rev_pr_1", "repo_A_rev_main"
        )
        expected = DeleteCacheStrategy(
            # Sum of the unique blob sizes: the freed size is computed per blob.
            expected_freed_size=11111,
            blobs=set(),
            refs=set(),
            repos={Path("repo_A")},  # No remaining revisions: full repo is deleted
            snapshots=set(),
        )
        assert strategy == expected

    def test_delete_unknown_revision(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="huggingface_hub"):
            strategy = HFCacheInfo.delete_revisions(self.cache_info, "repo_A_rev_detached", "abcdef123456789")

        # Expected is same strategy as without "abcdef123456789"
        expected = HFCacheInfo.delete_revisions(self.cache_info, "repo_A_rev_detached")
        assert strategy == expected

        # Expect a warning message
        records = [r for r in caplog.records if r.name.startswith("huggingface_hub")]
        assert len(records) == 1
        assert records[0].levelname == "WARNING"
        assert records[0].message == "Revision(s) not found - cannot delete them: abcdef123456789"


class TestDeleteFilesDryRun:
    cache_info: Mock  # Mocked HFCacheInfo

    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        """Set up fake cache scan report: two revisions sharing one blob."""
        repo_A_path = Path("repo_A")

        def make_file(revision: str, name: str, blob: str, size: int) -> Mock:
            file = Mock()
            file.file_path = repo_A_path / "snapshots" / revision / name
            file.blob_path = repo_A_path / "blobs" / blob
            file.size_on_disk = size
            return file

        self.main_shared = make_file("rev_main", "shared.bin", "shared_hash", 10)
        self.main_only = make_file("rev_main", "main_only.bin", "main_only_hash", 100)
        self.main_direct = make_file("rev_main", "direct.bin", "direct.bin", 1000)
        self.main_direct.blob_path = self.main_direct.file_path  # no symlink: data lives in the snapshot
        self.detached_shared = make_file("rev_detached", "shared.bin", "shared_hash", 10)

        rev_main = Mock()
        rev_main.files = {self.main_shared, self.main_only, self.main_direct}
        rev_detached = Mock()
        rev_detached.files = {self.detached_shared}

        repo_A = Mock()
        repo_A.revisions = {rev_main, rev_detached}

        cache_info = Mock()
        cache_info.repos = [repo_A]
        cache_info.cache_dir = None
        self.cache_info = cache_info

    def test_delete_files_keeps_shared_blob(self) -> None:
        strategy = HFCacheInfo.delete_files(self.cache_info, self.main_shared, self.main_only, self.main_direct)
        expected = DeleteCacheStrategy(
            expected_freed_size=1100,
            blobs={Path("repo_A/blobs/main_only_hash")},  # "shared_hash" still used by the detached revision
            refs=set(),
            repos=set(),
            snapshots=set(),
            files={
                Path("repo_A/snapshots/rev_main/shared.bin"),
                Path("repo_A/snapshots/rev_main/main_only.bin"),
                Path("repo_A/snapshots/rev_main/direct.bin"),
            },
        )
        assert strategy == expected

    def test_delete_files_in_all_revisions_frees_blob(self) -> None:
        strategy = HFCacheInfo.delete_files(self.cache_info, self.main_shared, self.detached_shared)
        assert strategy.expected_freed_size == 10
        assert strategy.blobs == {Path("repo_A/blobs/shared_hash")}


class TestDeleteStrategyExecute:
    def test_execute(self, tmp_path) -> None:
        # Repo folders
        repo_A_path = tmp_path / "repo_A"
        repo_A_path.mkdir()
        repo_B_path = tmp_path / "repo_B"
        repo_B_path.mkdir()

        # Refs files in repo_B
        refs_main_path = repo_B_path / "refs" / "main"
        refs_main_path.parent.mkdir(parents=True)
        refs_main_path.touch()
        refs_pr_1_path = repo_B_path / "refs" / "refs" / "pr" / "1"
        refs_pr_1_path.parent.mkdir(parents=True)
        refs_pr_1_path.touch()

        # Blobs files in repo_B
        (repo_B_path / "blobs").mkdir()
        blob_1 = repo_B_path / "blobs" / "blob_1"
        blob_2 = repo_B_path / "blobs" / "blob_2"
        blob_3 = repo_B_path / "blobs" / "blob_3"
        blob_1.touch()
        blob_2.touch()
        blob_3.touch()

        # Snapshot folders in repo_B
        snapshot_1 = repo_B_path / "snapshots" / "snapshot_1"
        snapshot_2 = repo_B_path / "snapshots" / "snapshot_2"

        snapshot_1.mkdir(parents=True)
        snapshot_2.mkdir()
        file_1 = snapshot_1 / "file_1"
        file_2 = snapshot_1 / "file_2"
        file_1.touch()
        file_2.touch()

        # Execute deletion
        # Delete repo_A + keep only blob_1, main ref, snapshot_1 and file_1 in repo_B.
        DeleteCacheStrategy(
            expected_freed_size=123456,
            blobs={blob_2, blob_3},
            refs={refs_pr_1_path},
            repos={repo_A_path},
            snapshots={snapshot_2},
            files={file_2},
        ).execute()

        # Repo A deleted
        assert not repo_A_path.exists()
        assert repo_B_path.exists()

        # Only `blob` 1 remains
        assert blob_1.exists()
        assert not blob_2.exists()
        assert not blob_3.exists()

        # Only ref `main` remains
        assert refs_main_path.exists()
        assert not refs_pr_1_path.exists()

        # Only `snapshot_1` remains, without `file_2`
        assert snapshot_1.exists()
        assert not snapshot_2.exists()
        assert file_1.exists()
        assert not file_2.exists()


class TestTryDeletePath:
    def test_delete_path_on_file_success(self, tmp_path) -> None:
        """Successfully delete a local file."""
        file_path = tmp_path / "file.txt"
        file_path.touch()
        _try_delete_path(file_path, path_type="TYPE")
        assert not file_path.exists()

    def test_delete_path_on_folder_success(self, tmp_path) -> None:
        """Successfully delete a local folder."""
        dir_path = tmp_path / "something"
        subdir_path = dir_path / "bar"
        subdir_path.mkdir(parents=True)  # subfolder

        file_path_1 = dir_path / "file.txt"  # file at root
        file_path_1.touch()

        file_path_2 = subdir_path / "config.json"  # file in subfolder
        file_path_2.touch()

        _try_delete_path(dir_path, path_type="TYPE")

        assert not dir_path.exists()
        assert not subdir_path.exists()
        assert not file_path_1.exists()
        assert not file_path_2.exists()

    def test_delete_path_on_missing_file(self, caplog, tmp_path) -> None:
        """Try to delete a missing file."""
        file_path = tmp_path / "file.txt"

        with caplog.at_level(logging.WARNING, logger="huggingface_hub"):
            _try_delete_path(file_path, path_type="TYPE")

        # Assert warning message with traceback for debug purposes
        output = [r.getMessage() for r in caplog.records if r.name.startswith("huggingface_hub")]
        assert len(output) > 0
        assert any(f"Couldn't delete TYPE: file not found ({file_path})" in log for log in output)

    def test_delete_path_on_missing_folder(self, caplog, tmp_path) -> None:
        """Try to delete a missing folder."""
        dir_path = tmp_path / "folder"

        with caplog.at_level(logging.WARNING, logger="huggingface_hub"):
            _try_delete_path(dir_path, path_type="TYPE")

        # Assert warning message with traceback for debug purposes
        output = [r.getMessage() for r in caplog.records if r.name.startswith("huggingface_hub")]
        assert len(output) > 0
        assert any(f"Couldn't delete TYPE: file not found ({dir_path})" in log for log in output)

    @pytest.mark.skipif(os.name == "nt", reason="Permissions are handled differently on Windows.")
    def test_delete_path_on_local_folder_with_wrong_permission(self, caplog, tmp_path) -> None:
        """Try to delete a local folder that is protected."""
        dir_path = tmp_path / "something"
        dir_path.mkdir()
        file_path_1 = dir_path / "file.txt"  # file at root
        file_path_1.touch()
        dir_path.chmod(444)  # Read-only folder

        with caplog.at_level(logging.WARNING, logger="huggingface_hub"):
            _try_delete_path(dir_path, path_type="TYPE")

        # Folder still exists (couldn't be deleted)
        assert dir_path.is_dir()

        # Assert warning message with traceback for debug purposes
        records = [r for r in caplog.records if r.name.startswith("huggingface_hub")]
        assert len(records) == 1
        formatter = logging.Formatter("%(levelname)s:%(name)s:%(message)s")
        assert formatter.format(records[0]).startswith(
            "WARNING:huggingface_hub.utils._cache_manager:Couldn't delete TYPE:"
            f" permission denied ({dir_path})\nTraceback (most recent call last):"
        )

        # For proper cleanup
        dir_path.chmod(509)


class TestStringFormatters:
    SIZES = {
        16.0: "16.0",
        1000.0: "1.0K",
        1024 * 1024 * 1024: "1.1G",  # not 1.0GiB
    }

    SINCE = {
        1: "a few seconds ago",
        15: "a few seconds ago",
        25: "25 seconds ago",
        80: "1 minute ago",
        1000: "17 minutes ago",
        4000: "1 hour ago",
        8000: "2 hours ago",
        3600 * 24 * 13: "2 weeks ago",
        3600 * 24 * 30 * 8.2: "8 months ago",
        3600 * 24 * 365: "1 year ago",
        3600 * 24 * 365 * 9.6: "10 years ago",
    }

    def test_format_size(self) -> None:
        """Test `_format_size` formatter."""
        for size, expected in self.SIZES.items():
            assert _format_size(size) == expected, f"Wrong formatting for {size} == '{expected}'"
