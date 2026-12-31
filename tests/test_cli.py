import json
import os
import re
import sys
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Generator, Optional
from unittest.mock import ANY, Mock, patch

import click
import httpx2
import pytest
from click.testing import CliRunner, Result

from huggingface_hub import HfApi, InferenceCatalogModel, InferenceEndpointHardware, constants
from huggingface_hub._dataset_viewer import DatasetParquetEntry
from huggingface_hub._jobs_api import JobInfo, JobOwner, _create_job_spec, _derive_job_volume_name
from huggingface_hub._space_api import Volume
from huggingface_hub.cli import _skills, extensions, system
from huggingface_hub.cli._cli_utils import RepoType, _get_huggingface_hub_update_command, parse_volumes
from huggingface_hub.cli._output import OutputFormat, out
from huggingface_hub.cli._uv_script_header import UvScriptHeader, load_uv_script, parse_uv_script_header
from huggingface_hub.cli.cache import CacheDeletionCounts
from huggingface_hub.cli.download import download
from huggingface_hub.cli.hf import app
from huggingface_hub.cli.hf import main as hf_main
from huggingface_hub.cli.inference_endpoints import _build_custom_image
from huggingface_hub.cli.jobs import _get_jobs_stats_rows, _parse_and_sync_job_volumes, _parse_namespace_from_job_id
from huggingface_hub.cli.resource_groups import _parse_spend_limits, _parse_users
from huggingface_hub.cli.skills import build_skill_md
from huggingface_hub.cli.upload import _resolve_upload_paths, upload
from huggingface_hub.errors import CLIError, DeviceCodeError, HfUriError, RevisionNotFoundError
from huggingface_hub.hf_api import ModelInfo
from huggingface_hub.utils import (
    CachedFileInfo,
    CachedRepoInfo,
    CachedRevisionInfo,
    HFCacheInfo,
    SoftTemporaryDirectory,
)
from huggingface_hub.utils._verification import FolderVerification

from .conftest import RepoFactory
from .testing_constants import DUMMY_MODEL_ID, ENTERPRISE_ORG, ENTERPRISE_RESOURCE_GROUP_ID, ENTERPRISE_TOKEN, TOKEN
from .testing_utils import repo_name


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _make_revision(
    commit_hash: str, *, refs: set[str] | None = None, files: frozenset[CachedFileInfo] = frozenset()
) -> CachedRevisionInfo:
    return CachedRevisionInfo(
        commit_hash=commit_hash,
        snapshot_path=Path(f"/tmp/{commit_hash}"),
        size_on_disk=0,
        files=files,
        refs=frozenset(refs or set()),
        last_modified=0.0,
    )


def _mock_strategy() -> Mock:
    """Mocked `DeleteCacheStrategy` with no target paths (nothing left to check after `execute()`)."""
    empty = frozenset()
    return Mock(files=empty, repos=empty, snapshots=empty, refs=empty, blobs=empty)


def _make_repo(repo_id: str, *, revisions: list[CachedRevisionInfo]) -> CachedRepoInfo:
    return CachedRepoInfo(
        repo_id=repo_id,
        repo_type="model",
        repo_path=Path(f"/tmp/{repo_id.replace('/', '_')}"),
        size_on_disk=0,
        nb_files=0,
        revisions=frozenset(revisions),
        last_accessed=0.0,
        last_modified=0.0,
    )


class TestCacheCommand:
    def test_ls_table_output(self, runner: CliRunner) -> None:
        repo = _make_repo("user/model", revisions=[_make_revision("a" * 40, refs={"main"})])
        entries = [(repo, None)]
        repo_refs_map = {repo: frozenset({"main"})}

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir"),
            patch(
                "huggingface_hub.cli.cache.collect_cache_entries",
                return_value=(entries, repo_refs_map),
            ),
        ):
            result = runner.invoke(app, ["cache", "ls"])

        assert result.exit_code == 0
        stdout = result.stdout
        assert "model/user/model" in stdout
        assert "main" in stdout

    def test_ls_json_with_filter_and_revisions(self, runner: CliRunner) -> None:
        revision = _make_revision("b" * 40, refs={"main"})
        repo = _make_repo("user/model", revisions=[revision])
        entries = [(repo, revision)]
        repo_refs_map = {repo: frozenset({"main"})}

        def true_filter(repo: CachedRepoInfo, revision_obj: Optional[CachedRevisionInfo], now: float) -> bool:
            return True

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir"),
            patch(
                "huggingface_hub.cli.cache.collect_cache_entries",
                return_value=(entries, repo_refs_map),
            ),
            patch(
                "huggingface_hub.cli.cache.compile_cache_filter",
                return_value=true_filter,
            ) as compile_mock,
        ):
            result = runner.invoke(
                app,
                ["cache", "ls", "--revisions", "--filter", "size>1", "--format", "json"],
            )

        assert result.exit_code == 0
        compile_mock.assert_called_once_with("size>1", repo_refs_map)
        payload = json.loads(result.stdout)
        assert payload and payload[0]["revision"] == revision.commit_hash

    def test_ls_quiet_revisions(self, runner: CliRunner) -> None:
        revision = _make_revision("c" * 40, refs=set())
        repo = _make_repo("user/model", revisions=[revision])
        entries = [(repo, revision)]
        repo_refs_map = {repo: frozenset()}

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir"),
            patch(
                "huggingface_hub.cli.cache.collect_cache_entries",
                return_value=(entries, repo_refs_map),
            ),
        ):
            result = runner.invoke(app, ["cache", "ls", "--revisions", "--format", "quiet"])

        assert result.exit_code == 0
        assert result.stdout.strip() == revision.commit_hash

    def test_ls_with_sort(self, runner: CliRunner) -> None:
        repo1 = _make_repo("user/model1", revisions=[_make_revision("d" * 40)])
        repo2 = _make_repo("user/model2", revisions=[_make_revision("e" * 40)])
        repo3 = _make_repo("user/model3", revisions=[_make_revision("f" * 40)])
        entries = [(repo1, None), (repo2, None), (repo3, None)]
        repo_refs_map = {repo1: frozenset(), repo2: frozenset(), repo3: frozenset()}

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir"),
            patch(
                "huggingface_hub.cli.cache.collect_cache_entries",
                return_value=(entries, repo_refs_map),
            ),
        ):
            result = runner.invoke(app, ["cache", "ls", "--sort", "name:desc", "--limit", "2"])

        assert result.exit_code == 0
        stdout = result.stdout

        # Check alphabetical order
        assert stdout.index("model3") < stdout.index("model2")  # descending order

        # Check limit of 2 entries
        assert "model1" not in stdout

    @pytest.mark.parametrize("commit_hash", ["c" * 40, "c" * 64])
    def test_rm_revision_executes_strategy(self, runner: CliRunner, commit_hash: str) -> None:
        revision = _make_revision(commit_hash)
        repo = _make_repo("user/model", revisions=[revision])

        repo_lookup = {"model/user/model": repo}
        revision_lookup = {revision.commit_hash.lower(): (repo, revision)}

        strategy = _mock_strategy()
        strategy.expected_freed_size_str = "0B"

        hf_cache_info = Mock()
        hf_cache_info.delete_revisions.return_value = strategy

        counts = CacheDeletionCounts(repo_count=0, partial_revision_count=1, total_revision_count=1)

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir", return_value=hf_cache_info),
            patch("huggingface_hub.cli.cache.build_cache_index", return_value=(repo_lookup, revision_lookup)),
            patch(
                "huggingface_hub.cli.cache.summarize_deletions",
                return_value=counts,
            ),
            patch("huggingface_hub.cli.cache.print_cache_selected_revisions") as print_mock,
        ):
            result = runner.invoke(app, ["cache", "rm", revision.commit_hash, "--yes"])

        assert result.exit_code == 0
        hf_cache_info.delete_revisions.assert_called_once_with(revision.commit_hash)
        strategy.execute.assert_called_once_with()
        print_mock.assert_called_once()

    def test_rm_hf_uri_executes_strategy(self, runner: CliRunner) -> None:
        revision = _make_revision("c" * 40)
        repo = _make_repo("openai-community/gpt2", revisions=[revision])

        repo_lookup = {"model/openai-community/gpt2": repo}
        revision_lookup = {}

        strategy = _mock_strategy()
        strategy.expected_freed_size_str = "0B"

        hf_cache_info = Mock()
        hf_cache_info.delete_revisions.return_value = strategy

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir", return_value=hf_cache_info),
            patch("huggingface_hub.cli.cache.build_cache_index", return_value=(repo_lookup, revision_lookup)),
            patch("huggingface_hub.cli.cache.print_cache_selected_revisions"),
        ):
            result = runner.invoke(app, ["cache", "rm", "hf://models/openai-community/gpt2", "--yes"])

        assert result.exit_code == 0
        hf_cache_info.delete_revisions.assert_called_once_with(revision.commit_hash)
        strategy.execute.assert_called_once_with()

    @pytest.mark.parametrize("target", ["hf://models/user/model/config.json", " hf://models/user/model/config.json "])
    def test_rm_file_uri_executes_strategy(self, runner: CliRunner, target: str) -> None:
        commit_hash = "c" * 40
        file = CachedFileInfo(
            file_name="config.json",
            file_path=Path(f"/tmp/{commit_hash}/config.json"),
            blob_path=Path("/tmp/blobs/abc"),
            size_on_disk=0,
            blob_last_accessed=0.0,
            blob_last_modified=0.0,
        )
        revision = _make_revision(commit_hash, files=frozenset({file}))
        repo = _make_repo("user/model", revisions=[revision])

        strategy = _mock_strategy()
        strategy.expected_freed_size_str = "0B"

        hf_cache_info = Mock()
        hf_cache_info.delete_files.return_value = strategy

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir", return_value=hf_cache_info),
            patch("huggingface_hub.cli.cache.build_cache_index", return_value=({"model/user/model": repo}, {})),
        ):
            result = runner.invoke(app, ["cache", "rm", target, "--yes"])

        assert result.exit_code == 0
        assert f"model/user/model@{commit_hash}/config.json" in result.output
        hf_cache_info.delete_files.assert_called_once_with(file)
        strategy.execute.assert_called_once_with()

    @pytest.mark.parametrize(
        "targets, message",
        [
            (["hf://models/openai-community/gpt2@main"], "Revisions in hf:// URIs are not supported"),
            (["hf://models/openai-community/gpt2@main/config.json"], "Revisions in hf:// URIs are not supported"),
            (["hf://models/openai-community/gpt2/config.json", "model/openai-community/gpt2"], "cannot be mixed"),
        ],
    )
    def test_rm_hf_uri_rejects_invalid_targets(self, runner: CliRunner, targets: list[str], message: str) -> None:
        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir"),
            patch("huggingface_hub.cli.cache.build_cache_index", return_value=({}, {})),
        ):
            result = runner.invoke(app, ["cache", "rm", *targets])

        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert message in str(result.exception)

    def test_rm_hf_uri_rejects_buckets(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir"),
            patch("huggingface_hub.cli.cache.build_cache_index", return_value=({}, {})),
        ):
            result = runner.invoke(app, ["cache", "rm", "hf://buckets/openai-community/gpt2"])

        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "Only repository hf:// URIs are supported" in str(result.exception)

    def test_rm_dry_run_skips_execute(self, runner: CliRunner) -> None:
        revision = _make_revision("d" * 40)
        repo = _make_repo("user/model", revisions=[revision])
        repo_lookup = {"model/user/model": repo}
        revision_lookup = {revision.commit_hash.lower(): (repo, revision)}

        strategy = _mock_strategy()
        strategy.expected_freed_size_str = "0B"

        hf_cache_info = Mock()
        hf_cache_info.delete_revisions.return_value = strategy

        counts = CacheDeletionCounts(repo_count=0, partial_revision_count=1, total_revision_count=1)

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir", return_value=hf_cache_info),
            patch("huggingface_hub.cli.cache.build_cache_index", return_value=(repo_lookup, revision_lookup)),
            patch(
                "huggingface_hub.cli.cache.summarize_deletions",
                return_value=counts,
            ),
            patch("huggingface_hub.cli.cache.print_cache_selected_revisions"),
        ):
            result = runner.invoke(app, ["cache", "rm", revision.commit_hash, "--dry-run"])

        assert result.exit_code == 0
        hf_cache_info.delete_revisions.assert_called_once_with(revision.commit_hash)
        strategy.execute.assert_not_called()

    @pytest.mark.skipif(os.name == "nt", reason="Permissions are handled differently on Windows.")
    def test_rm_permission_error_fails_nonzero(self, runner: CliRunner, tmp_path: Path) -> None:
        repo_dir = tmp_path / "models--user--readonly-model"
        blobs_dir = repo_dir / "blobs"
        refs_dir = repo_dir / "refs"
        snapshot_dir = repo_dir / "snapshots" / ("a" * 40)
        blobs_dir.mkdir(parents=True)
        refs_dir.mkdir(parents=True)
        snapshot_dir.mkdir(parents=True)
        blob = blobs_dir / "deadbeef"
        blob.write_bytes(b"hello")
        (refs_dir / "main").write_text("a" * 40)
        (snapshot_dir / "config.json").symlink_to(blob)

        # Make repo_dir and blobs_dir read-only so deletion fails with PermissionError
        blobs_dir.chmod(0o555)
        repo_dir.chmod(0o555)
        try:
            result = runner.invoke(
                app,
                ["cache", "rm", "model/user/readonly-model", "--cache-dir", str(tmp_path), "--yes"],
            )
            assert result.exit_code != 0
            assert "Deleted" not in result.output
            assert repo_dir.exists()
        finally:
            repo_dir.chmod(0o755)
            blobs_dir.chmod(0o755)

    def test_prune_dry_run(self, runner: CliRunner) -> None:
        referenced = _make_revision("e" * 40, refs={"main"})
        detached = _make_revision("f" * 40, refs=set())
        repo = _make_repo("user/model", revisions=[referenced, detached])

        hf_cache_info = Mock()
        hf_cache_info.repos = frozenset({repo})

        strategy = _mock_strategy()
        strategy.expected_freed_size = 0
        strategy.expected_freed_size_str = "0B"
        hf_cache_info.delete_revisions.return_value = strategy

        counts = CacheDeletionCounts(repo_count=0, partial_revision_count=1, total_revision_count=1)

        hf_cache_info.incomplete_files = frozenset()
        hf_cache_info.incomplete_size_on_disk = 0
        hf_cache_info.cache_dir = None

        with (
            patch("huggingface_hub.cli.cache.scan_cache_dir", return_value=hf_cache_info),
            patch(
                "huggingface_hub.cli.cache.summarize_deletions",
                return_value=counts,
            ),
            patch("huggingface_hub.cli.cache.print_cache_selected_revisions") as print_mock,
        ):
            result = runner.invoke(app, ["cache", "prune", "--dry-run"])

        assert result.exit_code == 0
        hf_cache_info.delete_revisions.assert_called_once_with(detached.commit_hash)
        strategy.execute.assert_not_called()
        print_mock.assert_called_once()

    def test_prune_deletes_incomplete_files(self, runner: CliRunner) -> None:
        # Build a minimal cache dir with an orphaned `.incomplete` file and no revisions.
        with SoftTemporaryDirectory() as tmp_dir:
            cache_dir = Path(tmp_dir)
            repo_dir = cache_dir / "models--user--model"
            (repo_dir / "snapshots").mkdir(parents=True)
            (repo_dir / "refs").mkdir()
            blobs_dir = repo_dir / "blobs"
            blobs_dir.mkdir()
            incomplete = blobs_dir / ("a" * 64 + ".incomplete")
            incomplete.write_bytes(b"partial download")

            result = runner.invoke(app, ["cache", "prune", "--cache-dir", str(cache_dir), "--yes"])

            assert result.exit_code == 0
            assert "1 incomplete download(s)" in result.output
            assert not incomplete.exists()

    def test_ls_hints_incomplete_files(self, runner: CliRunner) -> None:
        with SoftTemporaryDirectory() as tmp_dir:
            cache_dir = Path(tmp_dir)
            repo_dir = cache_dir / "models--user--model"
            (repo_dir / "snapshots").mkdir(parents=True)
            blobs_dir = repo_dir / "blobs"
            blobs_dir.mkdir()
            (blobs_dir / ("a" * 64 + ".incomplete")).write_bytes(b"partial download")

            result = runner.invoke(app, ["cache", "ls", "--cache-dir", str(cache_dir)])

            assert result.exit_code == 0
            assert "1 incomplete download(s)" in result.output
            assert "hf cache prune" in result.output

    def test_verify_success(self, runner: CliRunner) -> None:
        repo_id = "user/model"
        verified_path = Path("/tmp/cache/user/model")
        result_obj = FolderVerification(
            revision="main",
            checked_count=1,
            mismatches=[],
            missing_paths=[],
            extra_paths=[],
            verified_path=verified_path,
        )

        with patch("huggingface_hub.cli.cache.get_hf_api") as get_api_mock:
            api = get_api_mock.return_value
            api.verify_repo_checksums.return_value = result_obj
            result = runner.invoke(app, ["cache", "verify", repo_id])

        assert result.exit_code == 0
        assert "Verified" in result.stdout
        assert "user/model" in result.stdout
        get_api_mock.assert_called_once()
        api.verify_repo_checksums.assert_called_once_with(
            repo_id=repo_id,
            repo_type="model",
            revision=None,
            cache_dir=None,
            local_dir=None,
            token=None,
        )

    def test_verify_reports_mismatch(self, runner: CliRunner) -> None:
        repo_id = "user/model"
        result_obj = FolderVerification(
            revision="main",
            checked_count=1,
            mismatches=[{"path": "pytorch_model.bin", "expected": "dead", "actual": "beef", "algorithm": "sha256"}],
            missing_paths=[],
            extra_paths=[],
            verified_path=Path("/tmp/cache/user/model"),
        )

        with patch("huggingface_hub.cli.cache.get_hf_api") as get_api_mock:
            api = get_api_mock.return_value
            api.verify_repo_checksums.return_value = result_obj
            result = runner.invoke(app, ["cache", "verify", repo_id])

        assert result.exit_code == 1
        assert "Checksum verification failed" in result.stdout
        assert "pytorch_model.bin" in result.stdout
        assert "expected" in result.stdout
        assert "Verification failed" in result.output

    def test_verify_reports_missing_local_file(self, runner: CliRunner) -> None:
        commit_hash = "4" * 40
        repo_id = "user/model"
        file_name = "config.json"

        with SoftTemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            snapshot_path = base / "snapshots" / commit_hash
            snapshot_path.mkdir(parents=True)

            blob_dir = base / "blobs"
            blob_dir.mkdir()

            blob_path = blob_dir / ("a" * 64)
            blob_path.write_bytes(b"hello")

            file_path = snapshot_path / file_name
            file_path.touch()

            file_info = CachedFileInfo(
                file_name=file_name,
                file_path=file_path,
                blob_path=blob_path,
                size_on_disk=blob_path.stat().st_size,
                blob_last_accessed=0.0,
                blob_last_modified=0.0,
            )
            revision = CachedRevisionInfo(
                commit_hash=commit_hash,
                snapshot_path=snapshot_path,
                size_on_disk=blob_path.stat().st_size,
                files=frozenset({file_info}),
                refs=frozenset({"main"}),
                last_modified=0.0,
            )
            repo = CachedRepoInfo(
                repo_id=repo_id,
                repo_type="model",
                repo_path=base,
                size_on_disk=blob_path.stat().st_size,
                nb_files=1,
                revisions=frozenset({revision}),
                last_accessed=0.0,
                last_modified=0.0,
            )
            hf_cache_info = HFCacheInfo(
                size_on_disk=blob_path.stat().st_size,
                repos=frozenset({repo}),
                incomplete_files=frozenset(),
                warnings=[],
            )

            with (
                patch("huggingface_hub.cli.cache.scan_cache_dir", return_value=hf_cache_info),
                patch("huggingface_hub.cli.cache.get_hf_api") as get_api_mock,
            ):
                api = get_api_mock.return_value
                api.list_repo_tree.return_value = [
                    SimpleNamespace(path=file_name, blob_id="unused", lfs=None),
                    SimpleNamespace(
                        path="missing.txt",
                        blob_id="blobid",
                        lfs=None,
                    ),
                ]
                result = runner.invoke(app, ["cache", "verify", repo.cache_id])

        assert result.exit_code == 1
        assert "missing locally" in result.output
        assert "Verification failed" in result.output


class TestUploadCommand:
    def test_upload_basic(self, runner: CliRunner) -> None:
        with SoftTemporaryDirectory() as tmp_dir:
            folder = Path(tmp_dir) / "my-folder"
            folder.mkdir()
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=(folder.as_posix(), ".", None),
                ) as resolve_mock,
                patch("huggingface_hub.cli.upload.get_hf_api") as api_cls,
            ):
                api = api_cls.return_value
                api.create_repo.return_value = Mock(repo_id=DUMMY_MODEL_ID)
                api.upload_folder.return_value = "uploaded"
                result = runner.invoke(app, ["upload", DUMMY_MODEL_ID, "my-folder"])
        assert result.exit_code == 0
        assert "uploaded" in result.stdout
        resolve_mock.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            local_path="my-folder",
            path_in_repo=None,
            include=None,
        )
        api_cls.assert_called_once_with(token=None)
        api.create_repo.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            repo_type="model",
            exist_ok=True,
            private=None,
            space_sdk=None,
        )
        api.upload_folder.assert_called_once_with(
            folder_path=folder.as_posix(),
            path_in_repo=".",
            repo_id=DUMMY_MODEL_ID,
            repo_type="model",
            revision=None,
            commit_message=None,
            commit_description=None,
            create_pr=False,
            allow_patterns=None,
            ignore_patterns=None,
            delete_patterns=None,
        )

    def test_upload_with_all_options(self, runner: CliRunner) -> None:
        with SoftTemporaryDirectory() as tmp_dir:
            folder = Path(tmp_dir) / "my-file"
            folder.mkdir()
            returned_paths = (folder.as_posix(), "data/", ["*.json", "*.yaml"])
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=returned_paths,
                ) as resolve_mock,
                patch("huggingface_hub.cli.upload.get_hf_api") as api_cls,
                patch("huggingface_hub.cli.upload.CommitScheduler") as scheduler_cls,
                patch("huggingface_hub.cli.upload.time.sleep", side_effect=KeyboardInterrupt),
            ):
                api = api_cls.return_value
                scheduler = scheduler_cls.return_value
                scheduler.repo_id = DUMMY_MODEL_ID
                result = runner.invoke(
                    app,
                    [
                        "upload",
                        DUMMY_MODEL_ID,
                        "my-file",
                        "data/",
                        "--repo-type",
                        "dataset",
                        "--revision",
                        "v1.0.0",
                        "--include",
                        "*.json",
                        "--include",
                        "*.yaml",
                        "--exclude",
                        "*.log",
                        "--exclude",
                        "*.txt",
                        "--delete",
                        "*.config",
                        "--delete",
                        "*.secret",
                        "--commit-message",
                        "My commit message",
                        "--commit-description",
                        "My commit description",
                        "--create-pr",
                        "--every",
                        "5",
                        "--token",
                        "my-token",
                        "--format",
                        "quiet",
                    ],
                )
        assert result.exit_code == 0
        assert "Stopped scheduled commits." in result.stdout
        resolve_mock.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            local_path="my-file",
            path_in_repo="data/",
            include=["*.json", "*.yaml"],
        )
        api_cls.assert_called_once_with(token="my-token")
        scheduler_cls.assert_called_once_with(
            folder_path=folder.as_posix(),
            repo_id=DUMMY_MODEL_ID,
            repo_type="dataset",
            revision="v1.0.0",
            allow_patterns=["*.json", "*.yaml"],
            ignore_patterns=["*.log", "*.txt"],
            path_in_repo="data/",
            private=None,
            every=5,
            hf_api=api,
        )
        scheduler.stop.assert_called_once_with()

    @pytest.mark.parametrize(
        "path_in_repo, expected_path_in_repo",
        [
            ("model.safetensors", ""),  # default: file lands at the root
            ("weights/model.safetensors", "weights"),  # explicit destination folder
            ("weights/", "weights"),  # destination folder with a trailing slash
        ],
    )
    def test_upload_single_file_with_every(
        self, runner: CliRunner, path_in_repo: str, expected_path_in_repo: str
    ) -> None:
        """A scheduled single file is watched through its parent folder, so patterns use the file name."""
        with SoftTemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "models" / "model.safetensors"
            file_path.parent.mkdir()
            file_path.write_bytes(b"weights")
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=(file_path.as_posix(), path_in_repo, None),
                ),
                patch("huggingface_hub.cli.upload.get_hf_api") as api_cls,
                patch("huggingface_hub.cli.upload.CommitScheduler") as scheduler_cls,
                patch("huggingface_hub.cli.upload.time.sleep", side_effect=KeyboardInterrupt),
            ):
                result = runner.invoke(
                    app, ["upload", DUMMY_MODEL_ID, file_path.as_posix(), "--every", "5", "--format", "quiet"]
                )
        assert result.exit_code == 0
        assert "Scheduled uploads keep the local file name" not in result.stderr
        scheduler_cls.assert_called_once_with(
            folder_path=file_path.parent.as_posix(),
            repo_id=DUMMY_MODEL_ID,
            repo_type="model",
            revision=None,
            allow_patterns=["model.safetensors"],
            ignore_patterns=[],
            path_in_repo=expected_path_in_repo,
            private=None,
            every=5,
            hf_api=api_cls.return_value,
        )

    def test_upload_single_file_with_every_warns_on_rename(self, runner: CliRunner) -> None:
        """Scheduled uploads keep the local file name, so a differing destination name warns."""
        with SoftTemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "models" / "model.safetensors"
            file_path.parent.mkdir()
            file_path.write_bytes(b"weights")
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=(file_path.as_posix(), "adapter_model.safetensors", None),
                ),
                patch("huggingface_hub.cli.upload.get_hf_api"),
                patch("huggingface_hub.cli.upload.CommitScheduler") as scheduler_cls,
                patch("huggingface_hub.cli.upload.time.sleep", side_effect=KeyboardInterrupt),
            ):
                result = runner.invoke(
                    app, ["upload", DUMMY_MODEL_ID, file_path.as_posix(), "--every", "5", "--format", "quiet"]
                )
        assert result.exit_code == 0
        assert "Scheduled uploads keep the local file name" in result.stderr
        # Only the directory part is kept: never the destination file name, nor a slice of it.
        assert scheduler_cls.call_args.kwargs["path_in_repo"] == ""

    def test_every_must_be_positive(self) -> None:
        class _PatchedBadParameter(click.BadParameter):
            def __init__(self, message: str, *, param_name: Optional[str] = None, **kwargs: object) -> None:
                super().__init__(message, **kwargs)

        with (
            patch("huggingface_hub.cli.upload.click.BadParameter", _PatchedBadParameter),
            patch("huggingface_hub.cli.upload.get_hf_api") as api_cls,
        ):
            with pytest.raises(click.BadParameter, match="--every must be a positive value"):
                upload(repo_id=DUMMY_MODEL_ID, every=0)

            with pytest.raises(click.BadParameter, match="--every must be a positive value"):
                upload(repo_id=DUMMY_MODEL_ID, every=-10)
        api_cls.assert_not_called()

    def test_every_as_int(self, runner: CliRunner) -> None:
        with SoftTemporaryDirectory() as tmp_dir:
            folder = Path(tmp_dir)
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=(folder.as_posix(), ".", None),
                ),
                patch("huggingface_hub.cli.upload.get_hf_api"),
                patch("huggingface_hub.cli.upload.CommitScheduler") as scheduler_cls,
                patch("huggingface_hub.cli.upload.time.sleep", side_effect=KeyboardInterrupt),
            ):
                result = runner.invoke(app, ["upload", DUMMY_MODEL_ID, ".", "--every", "10"])
        assert result.exit_code == 0
        assert scheduler_cls.call_args.kwargs["every"] == pytest.approx(10)

    def test_every_as_float(self, runner: CliRunner) -> None:
        with SoftTemporaryDirectory() as tmp_dir:
            folder = Path(tmp_dir)
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=(folder.as_posix(), ".", None),
                ),
                patch("huggingface_hub.cli.upload.get_hf_api"),
                patch("huggingface_hub.cli.upload.CommitScheduler") as scheduler_cls,
                patch("huggingface_hub.cli.upload.time.sleep", side_effect=KeyboardInterrupt),
            ):
                result = runner.invoke(app, ["upload", DUMMY_MODEL_ID, ".", "--every", "0.5"])
        assert result.exit_code == 0
        assert scheduler_cls.call_args.kwargs["every"] == pytest.approx(0.5)

    def test_upload_with_hf_uri(self, runner: CliRunner) -> None:
        """An hf:// URI provides the repo type and path in repo; the resolver gets the URI path."""
        with SoftTemporaryDirectory() as tmp_dir:
            file = Path(tmp_dir) / "model.safetensors"
            file.write_text("weights")
            with (
                patch(
                    "huggingface_hub.cli.upload._resolve_upload_paths",
                    return_value=(file.as_posix(), "weights/model.safetensors", None),
                ) as resolve_mock,
                patch("huggingface_hub.cli.upload.get_hf_api") as api_cls,
            ):
                api = api_cls.return_value
                api.create_repo.return_value = Mock(repo_id="Wauplin/my-cool-dataset")
                api.upload_file.return_value = "uploaded-url"
                result = runner.invoke(
                    app,
                    ["upload", "hf://datasets/Wauplin/my-cool-dataset/weights/model.safetensors", file.as_posix()],
                )
        assert result.exit_code == 0, result.output
        # `path_in_repo` is read from the URI and forwarded to the path resolver.
        assert resolve_mock.call_args.kwargs["path_in_repo"] == "weights/model.safetensors"
        api.create_repo.assert_called_once_with(
            repo_id="Wauplin/my-cool-dataset",
            repo_type="dataset",
            exist_ok=True,
            private=None,
            space_sdk=None,
        )
        api.upload_file.assert_called_once_with(
            path_or_fileobj=file.as_posix(),
            path_in_repo="weights/model.safetensors",
            repo_id="Wauplin/my-cool-dataset",
            repo_type="dataset",
            revision=None,
            commit_message=None,
            commit_description=None,
            create_pr=False,
        )

    def test_upload_hf_uri_with_repo_type_raises(self) -> None:
        with pytest.raises(CLIError, match="'--repo-type' cannot be used with an 'hf://' URI"):
            upload(repo_id="hf://datasets/foo/bar", repo_type=RepoType.dataset)

    def test_upload_hf_uri_rejects_buckets(self) -> None:
        with pytest.raises(CLIError, match="Buckets are not supported"):
            upload(repo_id="hf://buckets/foo/bar")

    def test_upload_hf_uri_malformed_raises(self) -> None:
        """A string with the 'hf://' prefix that fails to parse surfaces the precise HfUriError."""
        with pytest.raises(HfUriError):
            upload(repo_id="hf://datasets/missing-name")

    def test_upload_hf_uri_conflicting_path_raises(self) -> None:
        with pytest.raises(CLIError, match="Cannot combine a path"):
            upload(repo_id="hf://datasets/foo/bar/data/train.csv", local_path="./train.csv", path_in_repo="other.csv")

    def test_upload_single_file_to_folder_destinations(self) -> None:
        """Trailing slash on hf:// URI or path_in_repo, or '.', places a single file inside that folder."""
        with SoftTemporaryDirectory() as tmp_dir:
            file = Path(tmp_dir) / "model.bin"
            file.write_text("weights")
            for args, expected in [
                ({"repo_id": "hf://user/repo/weights/", "local_path": file.as_posix()}, "weights/model.bin"),
                (
                    {"repo_id": "user/repo", "local_path": file.as_posix(), "path_in_repo": "weights/"},
                    "weights/model.bin",
                ),
                ({"repo_id": "user/repo", "local_path": file.as_posix(), "path_in_repo": "."}, "model.bin"),
            ]:
                with (
                    patch("huggingface_hub.cli.upload.get_hf_api") as api_cls,
                    patch("huggingface_hub.cli.upload.out"),
                ):
                    api = api_cls.return_value
                    api.create_repo.return_value = Mock(repo_id="user/repo")
                    upload(**args)
                assert api.upload_file.call_args.kwargs["path_in_repo"] == expected


class TestResolveUploadPaths:
    def test_upload_with_wildcard(self) -> None:
        local_path, path_in_repo, include = _resolve_upload_paths(
            repo_id=DUMMY_MODEL_ID, local_path="*.safetensors", path_in_repo=None, include=None
        )
        assert local_path == "."
        assert path_in_repo == "."
        assert include == ["*.safetensors"]

        local_path, path_in_repo, include = _resolve_upload_paths(
            repo_id=DUMMY_MODEL_ID, local_path="subdir/*.safetensors", path_in_repo=None, include=None
        )
        assert local_path == "."
        assert path_in_repo == "."
        assert include == ["subdir/*.safetensors"]

        with pytest.raises(ValueError):
            _resolve_upload_paths(
                repo_id=DUMMY_MODEL_ID,
                local_path="*.safetensors",
                path_in_repo=None,
                include=["*.json"],
            )

        with pytest.raises(ValueError):
            _resolve_upload_paths(
                repo_id=DUMMY_MODEL_ID,
                local_path="*.safetensors",
                path_in_repo="models/",
                include=None,
            )

    def test_upload_existing_path_with_glob_characters(self) -> None:
        with tmp_current_directory() as cache_dir:
            (Path(cache_dir) / "model [v2].safetensors").write_text("content")
            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-repo", local_path="model [v2].safetensors", path_in_repo=None, include=None
            )
            assert (local_path, path_in_repo, include) == ("model [v2].safetensors", "model [v2].safetensors", None)

            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-repo",
                local_path="model [v2].safetensors",
                path_in_repo="weights.safetensors",
                include=None,
            )
            assert (local_path, path_in_repo, include) == ("model [v2].safetensors", "weights.safetensors", None)

    def test_upload_implicit_local_path_when_folder_exists(self) -> None:
        with tmp_current_directory() as cache_dir:
            folder_path = Path(cache_dir) / "my-cool-model"
            folder_path.mkdir()
            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-cool-model", local_path=None, path_in_repo=None, include=None
            )
        assert local_path == "my-cool-model"
        assert path_in_repo == "."
        assert include is None

    def test_upload_implicit_local_path_when_file_exists(self) -> None:
        with tmp_current_directory() as cache_dir:
            file_path = Path(cache_dir) / "my-cool-model"
            file_path.write_text("content")
            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-cool-model", local_path=None, path_in_repo=None, include=None
            )
        assert local_path == "my-cool-model"
        assert path_in_repo == "my-cool-model"
        assert include is None

    def test_upload_implicit_local_path_when_org_repo(self) -> None:
        with tmp_current_directory() as cache_dir:
            folder_path = Path(cache_dir) / "my-cool-model"
            folder_path.mkdir()
            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-cool-org/my-cool-model", local_path=None, path_in_repo=None, include=None
            )
        assert local_path == "my-cool-model"
        assert path_in_repo == "."
        assert include is None

    def test_upload_implicit_local_path_otherwise(self) -> None:
        with tmp_current_directory():
            with pytest.raises(ValueError):
                _resolve_upload_paths(repo_id="my-cool-model", local_path=None, path_in_repo=None, include=None)

    def test_upload_explicit_local_path_to_folder_implicit_path_in_repo(self) -> None:
        with tmp_current_directory() as cache_dir:
            folder_path = Path(cache_dir) / "path" / "to" / "folder"
            folder_path.mkdir(parents=True, exist_ok=True)
            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-repo", local_path="./path/to/folder", path_in_repo=None, include=None
            )
        assert local_path == "./path/to/folder"
        assert path_in_repo == "."
        assert include is None

    def test_upload_explicit_local_path_to_file_implicit_path_in_repo(self) -> None:
        with tmp_current_directory() as cache_dir:
            file_path = Path(cache_dir) / "path" / "to" / "file.txt"
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("content")
            local_path, path_in_repo, include = _resolve_upload_paths(
                repo_id="my-repo", local_path="./path/to/file.txt", path_in_repo=None, include=None
            )
        assert local_path == "./path/to/file.txt"
        assert path_in_repo == "file.txt"
        assert include is None

    def test_upload_explicit_paths(self) -> None:
        local_path, path_in_repo, include = _resolve_upload_paths(
            repo_id="my-repo", local_path="./path/to/folder", path_in_repo="data/", include=None
        )
        assert local_path == "./path/to/folder"
        assert path_in_repo == "data/"
        assert include is None


class TestUploadImpl:
    @pytest.fixture(autouse=True)
    def _quiet_mode(self):
        out.set_mode(OutputFormat.quiet)

    def test_upload_folder_mock(self, *_: object) -> None:
        api = Mock()
        api.create_repo.return_value = Mock(repo_id="my-model")
        api.upload_folder.return_value = "done"
        with SoftTemporaryDirectory() as cache_dir:
            cache_path = cache_dir.absolute().as_posix()
            local_dir = Path(cache_path)
            (local_dir / "config.json").write_text("{}")
            with (
                patch("huggingface_hub.cli.upload.get_hf_api", return_value=api),
                patch("builtins.print") as print_mock,
            ):
                upload(
                    repo_id="my-model",
                    local_path=cache_path,
                    include=["*.json"],
                    delete=["*.json"],
                    private=True,
                )
        api.create_repo.assert_called_once_with(
            repo_id="my-model",
            repo_type="model",
            exist_ok=True,
            private=True,
            space_sdk=None,
        )
        api.upload_folder.assert_called_once_with(
            folder_path=cache_path,
            path_in_repo=".",
            repo_id="my-model",
            repo_type="model",
            revision=None,
            commit_message=None,
            commit_description=None,
            create_pr=False,
            allow_patterns=["*.json"],
            ignore_patterns=None,
            delete_patterns=["*.json"],
        )
        print_mock.assert_called_once_with("done", flush=True)

    def test_upload_file_mock(self, *_: object) -> None:
        api = Mock()
        api.create_repo.return_value = Mock(repo_id="my-dataset")
        api.upload_file.return_value = "uploaded"
        with SoftTemporaryDirectory() as cache_dir:
            file_path = Path(cache_dir) / "file.txt"
            file_path.write_text("content")
            with (
                patch("huggingface_hub.cli.upload.get_hf_api", return_value=api),
                patch("builtins.print") as print_mock,
            ):
                upload(
                    repo_id="my-dataset",
                    repo_type=RepoType.dataset,
                    local_path=str(file_path),
                    path_in_repo="logs/file.txt",
                    create_pr=True,
                )
        api.create_repo.assert_called_once_with(
            repo_id="my-dataset",
            repo_type="dataset",
            exist_ok=True,
            private=None,
            space_sdk=None,
        )
        api.upload_file.assert_called_once_with(
            path_or_fileobj=str(file_path),
            path_in_repo="logs/file.txt",
            repo_id="my-dataset",
            repo_type="dataset",
            revision=None,
            commit_message=None,
            commit_description=None,
            create_pr=True,
        )
        print_mock.assert_called_once_with("uploaded", flush=True)

    def test_upload_file_no_revision_mock(self, *_: object) -> None:
        api = Mock()
        api.create_repo.return_value = Mock(repo_id="my-model")
        with SoftTemporaryDirectory() as cache_dir:
            file_path = Path(cache_dir) / "file.txt"
            file_path.write_text("content")
            with (
                patch("huggingface_hub.cli.upload.get_hf_api", return_value=api),
                patch("builtins.print"),
            ):
                upload(
                    repo_id="my-model",
                    local_path=str(file_path),
                    path_in_repo="logs/file.txt",
                )
        api.repo_info.assert_not_called()

    def test_upload_file_with_revision_mock(self, *_: object) -> None:
        api = Mock()
        api.create_repo.return_value = Mock(repo_id="my-model")
        api.repo_info.side_effect = RevisionNotFoundError("revision not found", response=Mock())
        with SoftTemporaryDirectory() as cache_dir:
            file_path = Path(cache_dir) / "file.txt"
            file_path.write_text("content")
            with (
                patch("huggingface_hub.cli.upload.get_hf_api", return_value=api),
                patch("builtins.print"),
            ):
                upload(
                    repo_id="my-model",
                    revision="my-branch",
                    local_path=str(file_path),
                    path_in_repo="logs/file.txt",
                )
        api.repo_info.assert_called_once_with(repo_id="my-model", repo_type="model", revision="my-branch")
        api.create_branch.assert_called_once_with(
            repo_id="my-model", repo_type="model", branch="my-branch", exist_ok=True
        )

    def test_upload_file_revision_and_create_pr_mock(self, *_: object) -> None:
        api = Mock()
        api.create_repo.return_value = Mock(repo_id="my-model")
        with SoftTemporaryDirectory() as cache_dir:
            file_path = Path(cache_dir) / "file.txt"
            file_path.write_text("content")
            with (
                patch("huggingface_hub.cli.upload.get_hf_api", return_value=api),
                patch("builtins.print"),
            ):
                upload(
                    repo_id="my-model",
                    revision="my-branch",
                    local_path=str(file_path),
                    path_in_repo="logs/file.txt",
                    create_pr=True,
                )
        api.repo_info.assert_not_called()
        api.create_branch.assert_not_called()

    def test_upload_missing_path(self, *_: object) -> None:
        api = Mock()
        with pytest.raises(FileNotFoundError):
            with patch("huggingface_hub.cli.upload.get_hf_api", return_value=api):
                upload(
                    repo_id="my-model",
                    local_path="/path/to/missing_file",
                    path_in_repo="logs/file.txt",
                )
        api.create_repo.assert_not_called()


class TestDownloadCommand:
    def test_download_basic(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock,
            patch("huggingface_hub.cli.download.hf_hub_download") as download_mock,
        ):
            result = runner.invoke(app, ["download", DUMMY_MODEL_ID])
        assert result.exit_code == 0
        assert "path" in result.stdout
        download_mock.assert_not_called()
        snapshot_mock.assert_called_once()
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == DUMMY_MODEL_ID
        assert kwargs["repo_type"] == "model"
        assert kwargs["revision"] is None
        assert kwargs["allow_patterns"] is None
        assert kwargs["ignore_patterns"] is None
        assert kwargs["force_download"] is False
        assert kwargs["cache_dir"] is None
        assert kwargs["local_dir"] is None
        assert kwargs["token"] is None
        assert kwargs["library_name"] == "huggingface-cli"
        assert kwargs["max_workers"] == 8

    def test_download_with_all_options(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock,
            patch("huggingface_hub.cli.download.hf_hub_download") as download_mock,
        ):
            result = runner.invoke(
                app,
                [
                    "download",
                    DUMMY_MODEL_ID,
                    "--repo-type",
                    "dataset",
                    "--revision",
                    "v1.0.0",
                    "--include",
                    "*.json",
                    "--include",
                    "*.yaml",
                    "--exclude",
                    "*.log",
                    "--exclude",
                    "*.txt",
                    "--force-download",
                    "--cache-dir",
                    "/tmp",
                    "--token",
                    "my-token",
                    "--format",
                    "quiet",
                    "--max-workers",
                    "4",
                ],
            )
        assert result.exit_code == 0
        download_mock.assert_not_called()
        snapshot_mock.assert_called_once()
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == DUMMY_MODEL_ID
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["revision"] == "v1.0.0"
        assert kwargs["allow_patterns"] == ["*.json", "*.yaml"]
        assert kwargs["ignore_patterns"] == ["*.log", "*.txt"]
        assert kwargs["force_download"] is True
        assert kwargs["cache_dir"] == "/tmp"
        assert kwargs["token"] == "my-token"
        assert kwargs["library_name"] == "huggingface-cli"
        assert kwargs["max_workers"] == 4

    def test_download_subfolder_via_cli(self, runner: CliRunner) -> None:
        """Test that `hf download repo_id subfolder/` works via CLI."""
        with (
            patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock,
            patch("huggingface_hub.cli.download.hf_hub_download") as download_mock,
        ):
            result = runner.invoke(
                app,
                ["download", DUMMY_MODEL_ID, "art/", "--repo-type", "dataset"],
            )
        assert result.exit_code == 0
        assert "path" in result.stdout
        download_mock.assert_not_called()
        snapshot_mock.assert_called_once()
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == DUMMY_MODEL_ID
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["allow_patterns"] == ["art/**"]
        assert kwargs["ignore_patterns"] is None

    def test_download_without_args_prints_help(self, runner: CliRunner) -> None:
        """`hf download` without args should print help (like groups do), not error out."""
        result = runner.invoke(app, ["download"])
        assert result.exit_code == 0
        assert "Usage:" in result.stdout and "download [OPTIONS] REPO_ID" in result.stdout
        assert "Download files from the Hub." in result.stdout


class TestDownloadImpl:
    @pytest.fixture(autouse=True)
    def _quiet_mode(self):
        out.set_mode(OutputFormat.quiet)

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_file_from_revision(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        mock_download.return_value = "file-path"
        with patch("builtins.print") as print_mock:
            download(
                repo_id="author/model",
                filenames=["config.json"],
                repo_type=RepoType.model,
                revision="main",
            )
        print_mock.assert_called_once_with("file-path", flush=True)
        mock_download.assert_called_once_with(
            repo_id="author/model",
            repo_type="model",
            revision="main",
            filename="config.json",
            cache_dir=None,
            force_download=False,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            dry_run=False,
        )
        mock_snapshot.assert_not_called()

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_multiple_files(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        mock_snapshot.return_value = "folder-path"
        with patch("builtins.print") as print_mock:
            download(
                repo_id="author/model",
                filenames=["README.md", "config.json"],
                repo_type=RepoType.model,
                force_download=True,
                max_workers=4,
            )
        print_mock.assert_called_once_with("folder-path", flush=True)
        mock_download.assert_not_called()
        mock_snapshot.assert_called_once_with(
            repo_id="author/model",
            repo_type="model",
            revision=None,
            allow_patterns=["README.md", "config.json"],
            ignore_patterns=None,
            force_download=True,
            cache_dir=None,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            max_workers=4,
            dry_run=False,
        )

    @patch("huggingface_hub.cli.download.snapshot_download")
    def test_download_with_patterns(self, mock_snapshot: Mock) -> None:
        with patch("builtins.print"):
            download(
                repo_id="author/model",
                filenames=[],
                repo_type=RepoType.model,
                include=["*.json"],
                exclude=["data/*"],
                force_download=True,
            )
        mock_snapshot.assert_called_once_with(
            repo_id="author/model",
            repo_type="model",
            revision=None,
            allow_patterns=["*.json"],
            ignore_patterns=["data/*"],
            force_download=True,
            cache_dir=None,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            max_workers=8,
            dry_run=False,
        )

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_with_ignored_patterns(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        mock_snapshot.return_value = "folder-path"
        with (
            patch("builtins.print") as print_mock,
            warnings.catch_warnings(record=True) as caught,
        ):
            download(
                repo_id="author/model",
                filenames=["README.md", "config.json"],
                repo_type=RepoType.model,
                include=["*.json"],
                exclude=["data/*"],
                force_download=True,
            )
        print_mock.assert_called_once_with("folder-path", flush=True)
        warning_messages = [str(w.message) for w in caught]
        assert warning_messages == [
            "Ignoring `--include` since filenames have been explicitly set.",
            "Ignoring `--exclude` since filenames have been explicitly set.",
        ]
        mock_download.assert_not_called()
        mock_snapshot.assert_called_once_with(
            repo_id="author/model",
            repo_type="model",
            revision=None,
            allow_patterns=["README.md", "config.json"],
            ignore_patterns=None,
            force_download=True,
            cache_dir=None,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            max_workers=8,
            dry_run=False,
        )

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_subfolder(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        """Test that a subfolder path (ending with /) is converted to an include pattern."""
        mock_snapshot.return_value = "folder-path"
        with patch("builtins.print") as print_mock:
            download(
                repo_id="author/dataset",
                filenames=["art/"],
                repo_type=RepoType.dataset,
            )
        print_mock.assert_called_once_with("folder-path", flush=True)
        mock_download.assert_not_called()
        mock_snapshot.assert_called_once_with(
            repo_id="author/dataset",
            repo_type="dataset",
            revision=None,
            allow_patterns=["art/**"],
            ignore_patterns=None,
            force_download=False,
            cache_dir=None,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            max_workers=8,
            dry_run=False,
        )

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_subfolder_with_files(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        """Test downloading a subfolder along with specific files."""
        mock_snapshot.return_value = "folder-path"
        with patch("builtins.print") as print_mock:
            download(
                repo_id="author/model",
                filenames=["art/", "config.json"],
                repo_type=RepoType.model,
            )
        print_mock.assert_called_once_with("folder-path", flush=True)
        mock_download.assert_not_called()
        mock_snapshot.assert_called_once_with(
            repo_id="author/model",
            repo_type="model",
            revision=None,
            allow_patterns=["config.json", "art/**"],
            ignore_patterns=None,
            force_download=False,
            cache_dir=None,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            max_workers=8,
            dry_run=False,
        )

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_multiple_subfolders(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        """Test downloading multiple subfolders at once."""
        mock_snapshot.return_value = "folder-path"
        with patch("builtins.print") as print_mock:
            download(
                repo_id="author/model",
                filenames=["art/", "data/images/"],
                repo_type=RepoType.model,
            )
        print_mock.assert_called_once_with("folder-path", flush=True)
        mock_download.assert_not_called()
        mock_snapshot.assert_called_once_with(
            repo_id="author/model",
            repo_type="model",
            revision=None,
            allow_patterns=["art/**", "data/images/**"],
            ignore_patterns=None,
            force_download=False,
            cache_dir=None,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            max_workers=8,
            dry_run=False,
        )

    def test_download_subfolder_with_include_raises_error(self) -> None:
        """Test that combining subfolder with --include raises an error."""
        with pytest.raises(CLIError, match="Cannot combine subfolder argument"):
            download(
                repo_id="author/model",
                filenames=["art/"],
                repo_type=RepoType.model,
                include=["*.json"],
            )

    def test_download_subfolder_with_exclude_raises_error(self) -> None:
        """Test that combining subfolder with --exclude raises an error."""
        with pytest.raises(CLIError, match="Cannot combine subfolder argument"):
            download(
                repo_id="author/model",
                filenames=["art/"],
                repo_type=RepoType.model,
                exclude=["*.bin"],
            )

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_hf_uri_single_file(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        """An hf:// URI carrying a type, revision and file path resolves to a single-file download."""
        mock_download.return_value = "file-path"
        download(repo_id="hf://datasets/author/dataset@refs/pr/3/data/train.csv")
        mock_snapshot.assert_not_called()
        mock_download.assert_called_once_with(
            repo_id="author/dataset",
            repo_type="dataset",
            revision="refs/pr/3",
            filename="data/train.csv",
            cache_dir=None,
            force_download=False,
            token=None,
            local_dir=None,
            library_name="huggingface-cli",
            dry_run=False,
        )

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_hf_uri_full_repo(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        """An hf:// URI without a path resolves to a full-repo snapshot download."""
        mock_snapshot.return_value = "folder-path"
        download(repo_id="hf://spaces/author/space")
        mock_download.assert_not_called()
        assert mock_snapshot.call_args.kwargs["repo_id"] == "author/space"
        assert mock_snapshot.call_args.kwargs["repo_type"] == "space"
        assert mock_snapshot.call_args.kwargs["revision"] is None

    @patch("huggingface_hub.cli.download.snapshot_download")
    @patch("huggingface_hub.cli.download.hf_hub_download")
    def test_download_hf_uri_subfolder(self, mock_download: Mock, mock_snapshot: Mock) -> None:
        """A trailing '/' in the URI path denotes a subfolder and resolves to a snapshot download."""
        mock_snapshot.return_value = "folder-path"
        download(repo_id="hf://datasets/author/dataset/data/")
        mock_download.assert_not_called()
        assert mock_snapshot.call_args.kwargs["repo_id"] == "author/dataset"
        assert mock_snapshot.call_args.kwargs["allow_patterns"] == ["data/**"]

    def test_download_hf_uri_malformed_raises(self) -> None:
        """A string with the 'hf://' prefix that fails to parse surfaces the precise HfUriError."""
        with pytest.raises(HfUriError):
            download(repo_id="hf://datasets/missing-name")

    def test_download_hf_uri_with_revision_raises(self) -> None:
        with pytest.raises(CLIError, match="'--revision' cannot be used with an 'hf://' URI"):
            download(repo_id="hf://datasets/author/dataset@v1.0", revision="v1.0")

    def test_download_hf_uri_with_filenames_raises(self) -> None:
        with pytest.raises(CLIError, match="Cannot combine a file path"):
            download(repo_id="hf://datasets/author/dataset/data/train.csv", filenames=["other.csv"])

    def test_download_hf_uri_rejects_buckets(self) -> None:
        with pytest.raises(CLIError, match="Buckets are not supported"):
            download(repo_id="hf://buckets/author/bucket")


class TestTagCommands:
    def test_tag_create_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                ["repos", "tag", "create", DUMMY_MODEL_ID, "1.0", "-m", "My tag message"],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.create_tag.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            tag="1.0",
            tag_message="My tag message",
            revision=None,
            repo_type="model",
        )

    def test_tag_create_with_all_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                [
                    "repos",
                    "tag",
                    "create",
                    DUMMY_MODEL_ID,
                    "1.0",
                    "--message",
                    "My tag message",
                    "--revision",
                    "v1.0.0",
                    "--token",
                    "my-token",
                    "--repo-type",
                    "dataset",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        api.create_tag.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            tag="1.0",
            tag_message="My tag message",
            revision="v1.0.0",
            repo_type="dataset",
        )

    def test_tag_list_basic(self, runner: CliRunner) -> None:
        refs = Mock(tags=[Mock(name="v1")])
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_repo_refs.return_value = refs
            result = runner.invoke(app, ["repos", "tag", "list", DUMMY_MODEL_ID])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.list_repo_refs.assert_called_once_with(repo_id=DUMMY_MODEL_ID, repo_type="model")

    def test_tag_delete_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                ["repos", "tag", "delete", DUMMY_MODEL_ID, "1.0"],
                input="y\n",
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.delete_tag.assert_called_once_with(repo_id=DUMMY_MODEL_ID, tag="1.0", repo_type="model")


class TestBranchCommands:
    def test_branch_create_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["repos", "branch", "create", DUMMY_MODEL_ID, "dev"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.create_branch.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            branch="dev",
            revision=None,
            repo_type="model",
            exist_ok=False,
        )

    def test_branch_create_with_all_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                [
                    "repos",
                    "branch",
                    "create",
                    DUMMY_MODEL_ID,
                    "dev",
                    "--repo-type",
                    "dataset",
                    "--revision",
                    "v1.0.0",
                    "--token",
                    "my-token",
                    "--exist-ok",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        api.create_branch.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            branch="dev",
            revision="v1.0.0",
            repo_type="dataset",
            exist_ok=True,
        )

    def test_branch_delete_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["repos", "branch", "delete", DUMMY_MODEL_ID, "dev"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.delete_branch.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            branch="dev",
            repo_type="model",
        )

    def test_branch_delete_with_all_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                [
                    "repos",
                    "branch",
                    "delete",
                    DUMMY_MODEL_ID,
                    "dev",
                    "--repo-type",
                    "dataset",
                    "--token",
                    "my-token",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        api.delete_branch.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            branch="dev",
            repo_type="dataset",
        )


class TestRepoCreateCommand:
    def test_repo_create_with_space_options(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.repos.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.create_repo.return_value = Mock(repo_id="user/my-space")
            result = runner.invoke(
                app,
                [
                    "repos",
                    "create",
                    "my-space",
                    "--type",
                    "space",
                    "--sdk",
                    "gradio",
                    "--flavor",
                    "t4-medium",
                    "--sleep-time",
                    "3600",
                    "--secrets",
                    "HF_TOKEN=secret_val",
                    "--volume",
                    "hf://org/gpt2:/model",
                    "-e",
                    "THEME=dark",
                    "-e",
                    "DEBUG=1",
                    "--private",
                ],
            )
        assert result.exit_code == 0
        api.create_repo.assert_called_once_with(
            repo_id="my-space",
            repo_type="space",
            visibility="private",
            token=None,
            exist_ok=False,
            resource_group_id=None,
            region=None,
            space_sdk="gradio",
            space_hardware="t4-medium",
            space_sleep_time=3600,
            space_secrets=[{"key": "HF_TOKEN", "value": "secret_val"}],
            space_variables=[{"key": "THEME", "value": "dark"}, {"key": "DEBUG", "value": "1"}],
            space_volumes=[Volume(type="model", source="org/gpt2", mount_path="/model", read_only=None, path=None)],
            space_template=None,
        )

    def test_repo_create_without_space_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.create_repo.return_value = Mock(repo_id="user/my-model")
            result = runner.invoke(app, ["repos", "create", "my-model"])
        assert result.exit_code == 0
        api.create_repo.assert_called_once_with(
            repo_id="my-model",
            repo_type="model",
            visibility=None,
            token=None,
            exist_ok=False,
            resource_group_id=None,
            region=None,
            space_sdk=None,
            space_hardware=None,
            space_sleep_time=None,
            space_secrets=None,
            space_variables=None,
            space_volumes=None,
            space_template=None,
        )


class TestRepoDuplicateCommand:
    def test_repo_duplicate_implicit_namespace(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.duplicate_repo.return_value = Mock(repo_id="user/my-model")
            result = runner.invoke(app, ["repos", "duplicate", DUMMY_MODEL_ID, "--type", "dataset", "--private"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.duplicate_repo.assert_called_once_with(
            from_id=DUMMY_MODEL_ID,
            to_id=None,
            repo_type="dataset",
            visibility="private",
            token=None,
            exist_ok=False,
            resource_group_id=None,
            space_hardware=None,
            space_sleep_time=None,
            space_secrets=None,
            space_variables=None,
            space_volumes=None,
        )

    def test_repo_duplicate_explicit_namespace(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.duplicate_repo.return_value = Mock(repo_id="myorg/my-copy")
            result = runner.invoke(
                app,
                [
                    "repos",
                    "duplicate",
                    DUMMY_MODEL_ID,
                    "myorg/my-copy",
                    "--type",
                    "space",
                    "--exist-ok",
                    "--resource-group-id",
                    "66670e5163145ca562cb1988",
                    "--token",
                    "my-token",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        api.duplicate_repo.assert_called_once_with(
            from_id=DUMMY_MODEL_ID,
            to_id="myorg/my-copy",
            repo_type="space",
            visibility=None,
            token="my-token",
            exist_ok=True,
            resource_group_id="66670e5163145ca562cb1988",
            space_hardware=None,
            space_sleep_time=None,
            space_secrets=None,
            space_variables=None,
            space_volumes=None,
        )

    def test_repo_duplicate_with_space_options(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.repos.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.duplicate_repo.return_value = Mock(repo_id="myorg/dev")
            result = runner.invoke(
                app,
                [
                    "repos",
                    "duplicate",
                    "SpacesExamples/xxx",
                    "myorg/dev",
                    "--type",
                    "space",
                    "--flavor",
                    "l4x4",
                    "--volume",
                    "hf://org/gpt2:/model",
                    "--sleep-time",
                    "3600",
                    "--secrets",
                    "HF_TOKEN=hf_secret123",
                    "-e",
                    "THEME=dark",
                    "--private",
                ],
            )
        assert result.exit_code == 0
        api.duplicate_repo.assert_called_once_with(
            from_id="SpacesExamples/xxx",
            to_id="myorg/dev",
            repo_type="space",
            visibility="private",
            token=None,
            exist_ok=False,
            resource_group_id=None,
            space_hardware="l4x4",
            space_sleep_time=3600,
            space_secrets=[{"key": "HF_TOKEN", "value": "hf_secret123"}],
            space_variables=[{"key": "THEME", "value": "dark"}],
            space_volumes=[Volume(type="model", source="org/gpt2", mount_path="/model", read_only=None, path=None)],
        )

    def test_repo_duplicate_secret_from_env(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.repos.get_hf_api") as api_cls,
            patch(
                "huggingface_hub.cli._cli_utils._get_extended_environ",
                return_value={"MY_SECRET": "env_value"},
            ),
        ):
            api = api_cls.return_value
            api.duplicate_repo.return_value = Mock(repo_id="user/copy")
            result = runner.invoke(
                app,
                [
                    "repos",
                    "duplicate",
                    "owner/repo",
                    "--type",
                    "space",
                    "--secrets",
                    "MY_SECRET",
                ],
            )
        assert result.exit_code == 0
        api.duplicate_repo.assert_called_once_with(
            from_id="owner/repo",
            to_id=None,
            repo_type="space",
            visibility=None,
            token=None,
            exist_ok=False,
            resource_group_id=None,
            space_hardware=None,
            space_sleep_time=None,
            space_secrets=[{"key": "MY_SECRET", "value": "env_value"}],
            space_variables=None,
            space_volumes=None,
        )


class TestRepoMoveCommand:
    def test_repo_move_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["repos", "move", DUMMY_MODEL_ID, "new-id"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.move_repo.assert_called_once_with(
            from_id=DUMMY_MODEL_ID,
            to_id="new-id",
            repo_type="model",
        )

    def test_repo_move_with_all_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                [
                    "repos",
                    "move",
                    DUMMY_MODEL_ID,
                    "new-id",
                    "--repo-type",
                    "dataset",
                    "--token",
                    "my-token",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        api.move_repo.assert_called_once_with(
            from_id=DUMMY_MODEL_ID,
            to_id="new-id",
            repo_type="dataset",
        )


class TestRepoSettingsCommand:
    def test_repo_settings_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["repos", "settings", DUMMY_MODEL_ID])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.update_repo_settings.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            gated=None,
            visibility=None,
            repo_type="model",
        )

    def test_repo_settings_with_all_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                [
                    "repos",
                    "settings",
                    DUMMY_MODEL_ID,
                    "--gated",
                    "manual",
                    "--private",
                    "--repo-type",
                    "dataset",
                    "--token",
                    "my-token",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        kwargs = api.update_repo_settings.call_args.kwargs
        assert kwargs["repo_id"] == DUMMY_MODEL_ID
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["visibility"] == "private"
        assert kwargs["gated"] == "manual"


class TestResourceGroupsCommand:
    def test_assign_unassign(self, runner: CliRunner, repo_factory: RepoFactory) -> None:
        api = HfApi(token=ENTERPRISE_TOKEN)
        repo_id = repo_factory("dataset", repo_id=f"{ENTERPRISE_ORG}/{repo_name()}", token=ENTERPRISE_TOKEN).repo_id

        def current_group() -> str | None:
            info = api.dataset_info(repo_id, expand=["resourceGroup"])
            return info.resource_group["id"] if info.resource_group else None

        with patch("huggingface_hub.cli.resource_groups.get_hf_api", return_value=api):
            result = runner.invoke(
                app,
                ["resource-groups", "assign", ENTERPRISE_RESOURCE_GROUP_ID, repo_id, "--type", "dataset", "--json"],
            )
            assert result.exit_code == 0, result.output
            assert json.loads(result.stdout) == {
                "item": repo_id,
                "type": "dataset",
                "resource_group_id": ENTERPRISE_RESOURCE_GROUP_ID,
            }
            assert current_group() == ENTERPRISE_RESOURCE_GROUP_ID

            result = runner.invoke(app, ["resource-groups", "unassign", repo_id, "--type", "dataset", "--json"])
            assert result.exit_code == 0, result.output
            assert json.loads(result.stdout) == {"item": repo_id, "type": "dataset", "resource_group_id": None}
            assert current_group() is None

    def test_parse_users(self) -> None:
        assert _parse_users(["alice:admin", "bob:write"]) == {"alice": "admin", "bob": "write"}
        for value in ["alice", "alice:owner"]:
            with pytest.raises(click.BadParameter, match="Expected `username:role`"):
                _parse_users([value])

    def test_parse_spend_limits(self) -> None:
        assert _parse_spend_limits(["total=50000", "jobs=0"], ["endpoints"]) == {
            "total": 50000,
            "jobs": 0,
            "endpoints": None,  # removed limits are sent as null
        }
        for values, removed, match in [
            (["gpu=10"], None, "Expected `key=cents`"),
            (["jobs=-1"], None, "Expected `key=cents`"),
            (None, ["gpu"], "Invalid spend limit 'gpu'"),
        ]:
            with pytest.raises(click.BadParameter, match=match):
                _parse_spend_limits(values, removed)


class TestRepoListCommand:
    def test_repo_list(self, runner: CliRunner, repo_factory: RepoFactory) -> None:
        """Integration test: create repos, check `hf repos ls` with search + type filter."""
        api = HfApi(token=TOKEN)
        suffix = repo_name("repos-ls")
        model_id = repo_factory("model", repo_id=suffix).repo_id
        repo_factory("dataset", repo_id=suffix)
        repo_factory("space", repo_id=suffix, space_sdk="static")

        api.upload_file(repo_id=model_id, path_in_repo="data.bin", path_or_fileobj=b"x" * 1024)

        with patch("huggingface_hub.cli.repos.get_hf_api", return_value=api):
            result = runner.invoke(
                app, ["repos", "ls", "--type", "model", "--search", suffix, "--limit", "0", "--format", "json"]
            )

        output = json.loads(result.stdout)
        assert len(output) == 1
        assert output[0]["id"] == model_id
        assert output[0]["type"] == "model"


class TestRepoDeleteCommand:
    def test_repo_delete_basic(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["repos", "delete", DUMMY_MODEL_ID, "--yes"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.delete_repo.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            repo_type="model",
            missing_ok=False,
        )

    def test_repo_delete_with_all_options(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(
                app,
                [
                    "repos",
                    "delete",
                    DUMMY_MODEL_ID,
                    "--repo-type",
                    "dataset",
                    "--token",
                    "my-token",
                    "--missing-ok",
                    "--yes",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token="my-token")
        api.delete_repo.assert_called_once_with(
            repo_id=DUMMY_MODEL_ID,
            repo_type="dataset",
            missing_ok=True,
        )


class TestAuthLoginCommand:
    DEVICE_INFO = {
        "device_code": "device-xxx",
        "user_code": "ABCD-EFGH",
        "verification_uri": "https://huggingface.co/oauth/device",
        "verification_uri_complete": "https://huggingface.co/oauth/device?user_code=ABCD-EFGH",
        "interval": 5,
        "expires_in": 900,
    }
    TOKEN_RESPONSE = {"access_token": "hf_oauth_123", "refresh_token": "rt_123", "expires_in": 2592000}

    @contextmanager
    def _patched_device_flow(self):
        with (
            patch("huggingface_hub.cli.auth.get_token", return_value=None),
            patch("huggingface_hub.cli.auth.request_device_code", return_value=self.DEVICE_INFO),
            patch("huggingface_hub.cli.auth.poll_device_token", return_value=self.TOKEN_RESPONSE) as mock_poll,
            patch("huggingface_hub.cli.auth._save_oauth_token", return_value=("oauth-testuser", "testuser")),
        ):
            yield mock_poll

    def test_login_agent_flow(self, runner: CliRunner) -> None:
        """In agent mode the command never prompts: it prints relayable instructions, then the result."""
        with self._patched_device_flow():
            result = runner.invoke(app, ["auth", "login", "--format", "agent"])
        assert result.exit_code == 0
        assert "enter the code ABCD-EFGH" in result.stdout
        assert "Login successful: logged in as testuser" in result.stdout

    def test_login_agent_already_logged_in(self, runner: CliRunner, tmp_path: Path) -> None:
        """Like `gh auth login`, logging in again starts a new login instead of returning early."""
        (tmp_path / "token").write_text("hf_existing")
        (tmp_path / "stored_tokens").write_text("[my-token]\nhf_token = hf_existing\n")
        with (
            self._patched_device_flow(),
            patch.multiple(
                constants,
                HF_TOKEN_PATH=str(tmp_path / "token"),
                HF_STORED_TOKENS_PATH=str(tmp_path / "stored_tokens"),
            ),
        ):
            result = runner.invoke(app, ["auth", "login", "--format", "agent"])
        assert result.exit_code == 0
        assert "You are already logged in with token `my-token`" in result.stderr
        assert "hf auth logout --token-name my-token" in result.stderr
        assert "Login successful: logged in as testuser" in result.stdout

    @pytest.mark.parametrize("fmt", ["json", "quiet"])
    def test_login_rejects_non_interactive_formats(self, runner: CliRunner, fmt: str) -> None:
        with patch("huggingface_hub.cli.auth.get_token", return_value=None):
            result = runner.invoke(app, ["auth", "login", "--format", fmt])
        assert result.exit_code != 0
        assert isinstance(result.exception, CLIError)
        assert "--token" in str(result.exception)

    def test_login_agent_denied(self, runner: CliRunner) -> None:
        error = DeviceCodeError("Authorization was denied. Please try again.", error_code="access_denied")
        with (
            patch("huggingface_hub.cli.auth.get_token", return_value=None),
            patch("huggingface_hub.cli.auth.request_device_code", return_value=self.DEVICE_INFO),
            patch("huggingface_hub.cli.auth.poll_device_token", side_effect=error),
        ):
            result = runner.invoke(app, ["auth", "login", "--format", "agent"])
        assert result.exit_code != 0
        assert isinstance(result.exception, DeviceCodeError)


class TestAuthSwitchCommand:
    def test_switch_requires_token_name_in_non_interactive_mode(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.auth.get_stored_tokens", return_value={"a": "hf_a", "b": "hf_b"}):
            result = runner.invoke(app, ["auth", "switch", "--format", "json"])
        assert result.exit_code != 0
        assert isinstance(result.exception, CLIError)
        assert "--token-name" in str(result.exception)


class TestAuthWhoamiCommand:
    MOCK_WHOAMI = {"name": "testuser", "orgs": [{"name": "org1"}, {"name": "org2"}], "type": "user"}

    def test_whoami_default_table(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.auth.get_token", return_value="fake-token"),
            patch("huggingface_hub.cli.auth.whoami", return_value=self.MOCK_WHOAMI),
        ):
            result = runner.invoke(app, ["auth", "whoami"])
        assert result.exit_code == 0
        assert "testuser" in result.stdout
        assert "org1" in result.stdout
        assert "org2" in result.stdout

    def test_whoami_format_json(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.auth.get_token", return_value="fake-token"),
            patch("huggingface_hub.cli.auth.whoami", return_value=self.MOCK_WHOAMI),
        ):
            result = runner.invoke(app, ["auth", "whoami", "--format", "json"])
        assert result.exit_code == 0
        parsed = json.loads(result.stdout)
        assert parsed["user"] == "testuser"
        assert parsed["orgs"] == "org1,org2"

    def test_whoami_json_shorthand(self, runner: CliRunner) -> None:
        with (
            patch("huggingface_hub.cli.auth.get_token", return_value="fake-token"),
            patch("huggingface_hub.cli.auth.whoami", return_value=self.MOCK_WHOAMI),
        ):
            result = runner.invoke(app, ["auth", "whoami", "--json"])
        assert result.exit_code == 0
        parsed = json.loads(result.stdout)
        assert parsed["user"] == "testuser"
        assert parsed["orgs"] == "org1,org2"

    def test_whoami_not_logged_in(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.auth.get_token", return_value=None):
            result = runner.invoke(app, ["auth", "whoami"])
        assert result.exit_code == 1
        assert "Not logged in" in result.output
        assert "hf auth login" in result.output

    def test_whoami_not_logged_in_json(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.auth.get_token", return_value=None):
            result = runner.invoke(app, ["auth", "whoami", "--format", "json"])
        assert result.exit_code == 1
        assert "Not logged in" in result.output


class TestAuthTokenCommand:
    def test_token_prints_to_stdout(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.auth.get_token", return_value=TOKEN):
            result = runner.invoke(app, ["auth", "token"])
        assert result.exit_code == 0
        assert result.stdout.strip() == TOKEN
        assert "hf auth whoami" in result.output

    def test_token_not_logged_in(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.auth.get_token", return_value=None):
            result = runner.invoke(app, ["auth", "token"])
        assert result.exit_code == 1
        assert "Not logged in" in result.output
        assert "hf auth login" in result.output


class TestModelsLsCommand:
    def test_models_ls_basic(self, runner: CliRunner) -> None:
        repo = ModelInfo(
            id="user/model-id",
            downloads=100,
            likes=50,
            trending_score=10,
            created_at="2025-01-01T12:00:00Z",
            private=False,
            pipeline_tag="text-classification",
            library_name="transformers",
            tags=[],
            siblings=[],
            spaces=[],
            card_data=None,
            last_modified=None,
            config=None,
            transformers_info=None,
        )

        with patch("huggingface_hub.cli.models.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_models.return_value = iter([repo])
            result = runner.invoke(app, ["models", "ls", "--format", "json"])

        assert result.exit_code == 0
        output = json.loads(result.stdout)
        assert output[0]["id"] == "user/model-id"
        assert output[0]["created_at"] == "2025-01-01T12:00:00+00:00"

    def test_models_ls_none_fields_excluded(self, runner: CliRunner) -> None:
        repo = ModelInfo(
            id="user/model-id",
            downloads=None,
            likes=None,
            private=False,
            tags=[],
            siblings=[],
            spaces=[],
        )

        with patch("huggingface_hub.cli.models.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_models.return_value = iter([repo])
            result = runner.invoke(app, ["models", "ls", "--format", "json"])

        assert result.exit_code == 0
        output = json.loads(result.stdout)
        assert "downloads" not in output[0]
        assert "likes" not in output[0]

    def test_models_ls_with_sort(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.models.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_models.return_value = iter([])
            result = runner.invoke(app, ["models", "ls", "--sort", "likes"])

        assert result.exit_code == 0
        _, kwargs = api.list_models.call_args
        assert kwargs["sort"] == "likes"

    def test_models_ls_with_filters(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.models.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_models.return_value = iter([])
            result = runner.invoke(
                app,
                [
                    "models",
                    "ls",
                    "--author",
                    "google",
                    "--search",
                    "bert",
                    "--filter",
                    "text-classification",
                    "--limit",
                    "5",
                ],
            )

        assert result.exit_code == 0
        _, kwargs = api.list_models.call_args
        assert kwargs["author"] == "google"
        assert kwargs["search"] == "bert"
        assert kwargs["filter"] == ["text-classification"]
        assert kwargs["limit"] == 5

    def test_models_ls_with_num_parameters(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.models.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_models.return_value = iter([])
            result = runner.invoke(app, ["models", "ls", "--num-parameters", "min:6B,max:128B"])

        assert result.exit_code == 0
        _, kwargs = api.list_models.call_args
        assert kwargs["num_parameters"] == "min:6B,max:128B"

    def test_models_ls_invalid_sort_key(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "--sort", "invalid_key"])
        assert result.exit_code == 2
        assert "Invalid value" in result.output

    @pytest.mark.production
    def test_models_ls_files_json(self, runner: CliRunner) -> None:
        """List files from a real model repo on the Hub (JSON output)."""
        result = runner.invoke(app, ["models", "ls", "t5-small", "--format", "json"])
        assert result.exit_code == 0
        output = json.loads(result.stdout)
        paths = {item["path"] for item in output}
        assert "config.json" in paths
        assert "tokenizer.json" in paths

    @pytest.mark.production
    def test_models_ls_files_quiet(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "t5-small", "--format", "quiet"])
        assert result.exit_code == 0
        lines = result.stdout.strip().splitlines()
        assert "config.json" in lines
        assert "onnx/" in lines

    @pytest.mark.production
    def test_models_ls_files_tree(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "t5-small", "--tree"])
        assert result.exit_code == 0
        assert "├──" in result.stdout or "└──" in result.stdout
        assert "config.json" in result.stdout

    @pytest.mark.production
    def test_models_ls_files_recursive(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "t5-small", "-R", "--format", "quiet"])
        assert result.exit_code == 0
        lines = result.stdout.strip().splitlines()
        assert "config.json" in lines
        assert any(line.startswith("onnx/") for line in lines)

    def test_models_ls_tree_without_repo_id_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "--tree"])
        assert result.exit_code != 0


class TestDatasetsLsCommand:
    def test_datasets_ls_with_sort(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.datasets.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_datasets.return_value = iter([])
            result = runner.invoke(app, ["datasets", "ls", "--sort", "downloads"])

        assert result.exit_code == 0
        _, kwargs = api.list_datasets.call_args
        assert kwargs["sort"] == "downloads"

    @pytest.mark.production
    def test_datasets_ls_files(self, runner: CliRunner) -> None:
        """List files from a real dataset repo on the Hub."""
        result = runner.invoke(app, ["datasets", "ls", "rajpurkar/squad", "--format", "json"])
        assert result.exit_code == 0
        output = json.loads(result.stdout)
        paths = {item["path"] for item in output}
        assert "README.md" in paths


class TestModelsCardCommand:
    @pytest.mark.production
    def test_card_full(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "card", "Qwen/Qwen3-0.6B"])
        assert "library_name: transformers" in result.stdout
        assert "# Qwen3-0.6B" in result.stdout


class TestDatasetsCardCommand:
    @pytest.mark.production
    def test_card_full(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["datasets", "card", "HuggingFaceFW/fineweb"])
        assert "license: odc-by" in result.stdout
        assert "# 🍷 FineWeb" in result.stdout


class TestSpacesCardCommand:
    @pytest.mark.production
    def test_card_full(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["spaces", "card", "mteb/leaderboard"])
        assert "license: mit" in result.stdout
        assert "# MTEB Leaderboard" in result.stdout


class TestPapersCommand:
    @pytest.mark.production
    def test_read_paginated(self, runner: CliRunner) -> None:
        cmd = ["papers", "read", "2502.16161", "--format", "agent"]
        full = runner.invoke(app, cmd + ["--max-chars", "0"]).stdout
        first = runner.invoke(app, cmd)  # 20000 characters by default
        next_offset = len(first.stdout) - 1  # minus the newline added by print
        assert f"--offset {next_offset} --max-chars 20000" in first.stderr
        second = runner.invoke(app, cmd + ["--offset", str(next_offset)])
        assert full.startswith(first.stdout[:-1] + second.stdout[:-1])

    def _make_paper(self, **kwargs):
        from huggingface_hub.hf_api import PaperInfo

        defaults = dict(
            id="2502.08025",
            title="Attention Is All You Need",
            upvotes=42,
            numComments=3,
            publishedAt="2025-02-12T00:00:00.000Z",
        )
        defaults.update(kwargs)
        return PaperInfo(**defaults)

    def test_ls_basic(self, runner: CliRunner) -> None:
        paper = self._make_paper()
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([paper])
            result = runner.invoke(app, ["papers", "ls", "--format", "json"])

        assert result.exit_code == 0, result.output
        output = json.loads(result.stdout)
        assert output[0]["id"] == "2502.08025"
        assert output[0]["title"] == "Attention Is All You Need"

    def test_ls_with_sort(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "ls", "--sort", "trending"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_daily_papers.call_args
        assert kwargs["sort"] == "trending"

    def test_ls_with_date(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "ls", "--date", "2025-01-23"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_daily_papers.call_args
        assert kwargs["date"] == "2025-01-23"

    @pytest.mark.parametrize(
        "utc_now, local_tz",
        [
            # Tokyo, 07:30 on the 24th: still the 23rd in UTC, and the Hub rejects later dates
            (datetime(2025, 1, 23, 22, 30, tzinfo=timezone.utc), timezone(timedelta(hours=9))),
            # Los Angeles, 17:00 on the 23rd: already the 24th in UTC, the local date is kept
            (datetime(2025, 1, 24, 1, 0, tzinfo=timezone.utc), timezone(timedelta(hours=-8))),
        ],
        ids=["ahead_of_utc", "behind_utc"],
    )
    def test_ls_with_date_today(self, runner: CliRunner, utc_now: datetime, local_tz: timezone) -> None:
        with (
            patch("huggingface_hub.cli.papers.get_hf_api") as api_cls,
            patch("huggingface_hub.cli.papers.datetime") as mock_datetime,
        ):
            mock_datetime.timezone = timezone
            mock_datetime.date.today.return_value = utc_now.astimezone(local_tz).date()
            mock_datetime.datetime.now.side_effect = lambda tz=None: utc_now.astimezone(tz or local_tz)
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "ls", "--date", "today"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_daily_papers.call_args
        assert kwargs["date"] == "2025-01-23"

    def test_ls_with_week(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "ls", "--week", "2025-W09"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_daily_papers.call_args
        assert kwargs["week"] == "2025-W09"

    def test_ls_with_month(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "ls", "--month", "2025-02"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_daily_papers.call_args
        assert kwargs["month"] == "2025-02"

    def test_ls_with_submitter(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "ls", "--submitter", "someuser"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_daily_papers.call_args
        assert kwargs["submitter"] == "someuser"

    def test_ls_invalid_sort(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["papers", "ls", "--sort", "invalid"])
        assert result.exit_code == 2
        assert "Invalid value" in result.output

    def test_ls_quiet(self, runner: CliRunner) -> None:
        paper = self._make_paper()
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_daily_papers.return_value = iter([paper])
            result = runner.invoke(app, ["papers", "ls", "--quiet"])

        assert result.exit_code == 0, result.output
        assert result.stdout.strip() == "2502.08025"

    def test_search_basic(self, runner: CliRunner) -> None:
        paper = self._make_paper()
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_papers.return_value = iter([paper])
            result = runner.invoke(app, ["papers", "search", "attention", "--format", "json"])

        assert result.exit_code == 0, result.output
        output = json.loads(result.stdout)
        assert output[0]["id"] == "2502.08025"
        _, kwargs = api.list_papers.call_args
        assert kwargs["query"] == "attention"

    def test_search_table_shows_ai_summary(self, runner: CliRunner) -> None:
        paper = self._make_paper(summary="Full lengthy abstract.", ai_summary="Short AI summary.")
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_papers.return_value = iter([paper])
            result = runner.invoke(app, ["papers", "search", "attention", "--format", "agent"])

        assert result.exit_code == 0, result.output
        assert "ai_summary" in result.stdout
        assert "Short AI summary." in result.stdout
        assert "Full lengthy abstract." not in result.stdout

    def test_search_with_limit(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_papers.return_value = iter([])
            result = runner.invoke(app, ["papers", "search", "diffusion", "--limit", "5"])

        assert result.exit_code == 0, result.output
        _, kwargs = api.list_papers.call_args
        assert kwargs["limit"] == 5

    def test_info_basic(self, runner: CliRunner) -> None:
        paper = self._make_paper()
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.paper_info.return_value = paper
            result = runner.invoke(app, ["papers", "info", "2502.08025"])

        assert result.exit_code == 0, result.output
        output = json.loads(result.stdout)
        assert output["id"] == "2502.08025"
        api.paper_info.assert_called_once_with(id="2502.08025")

    def test_info_not_found(self, runner: CliRunner) -> None:
        from huggingface_hub.errors import CLIError, HfHubHTTPError

        mock_response = Mock()
        mock_response.status_code = 404
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.paper_info.side_effect = HfHubHTTPError("Not found", response=mock_response)
            result = runner.invoke(app, ["papers", "info", "0000.00000"])

        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "not found" in str(result.exception).lower()

    def test_read_basic(self, runner: CliRunner) -> None:
        markdown = "# Attention Is All You Need\n\nThis paper introduces..."
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.read_paper.return_value = markdown
            result = runner.invoke(app, ["papers", "read", "2502.08025"])

        assert result.exit_code == 0, result.output
        assert "Attention Is All You Need" in result.stdout
        api.read_paper.assert_called_once_with(id="2502.08025")

    def test_read_not_found(self, runner: CliRunner) -> None:
        from huggingface_hub.errors import CLIError, HfHubHTTPError

        mock_response = Mock()
        mock_response.status_code = 404
        with patch("huggingface_hub.cli.papers.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.read_paper.side_effect = HfHubHTTPError("Not found", response=mock_response)
            result = runner.invoke(app, ["papers", "read", "0000.00000"])

        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "not found" in str(result.exception).lower()


class TestDatasetsParquetCommand:
    def test_datasets_parquet_table_output(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.datasets.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_dataset_parquet_files.return_value = [
                DatasetParquetEntry(
                    config="datasets",
                    split="train",
                    url="https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/refs%2Fconvert%2Fparquet/datasets/train/0.parquet",
                    size=1234,
                )
            ]
            result = runner.invoke(app, ["datasets", "parquet", "cfahlgren1/hub-stats"])

        assert result.exit_code == 0
        assert "datasets" in result.stdout
        assert "train" in result.stdout
        assert "1234" in result.stdout

    def test_datasets_parquet_json_output(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.datasets.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_dataset_parquet_files.return_value = [
                DatasetParquetEntry(
                    config="models",
                    split="train",
                    url="https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/refs%2Fconvert%2Fparquet/models/train/0.parquet",
                    size=5678,
                )
            ]
            result = runner.invoke(app, ["datasets", "parquet", "cfahlgren1/hub-stats", "--format", "json"])

        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload == [
            {
                "url": "https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/refs%2Fconvert%2Fparquet/models/train/0.parquet",
                "subset": "models",
                "split": "train",
                "size": 5678,
            }
        ]

    def test_datasets_parquet_empty_result(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.datasets.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_dataset_parquet_files.return_value = []
            result = runner.invoke(app, ["datasets", "parquet", "cfahlgren1/hub-stats"])

        assert result.exit_code == 0
        assert "No results found." in result.stdout


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="duckdb has no Python 3.15 wheels yet.")
class TestDatasetsSqlCommand:
    # count number of rows by sector in the GDPVAL dataset train split
    # https://huggingface.co/datasets/openai/gdpval
    SQL_QUERY = "SELECT sector, COUNT(*) AS count FROM read_parquet('https://huggingface.co/api/datasets/openai/gdpval/parquet/default/train/0.parquet') GROUP BY sector ORDER BY count DESC"

    @pytest.mark.production
    def test_datasets_sql_table(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["datasets", "sql", self.SQL_QUERY])

        assert result.exit_code == 0
        assert "Health Care" in result.stdout
        assert "25" in result.stdout

    @pytest.mark.production
    def test_datasets_sql_json(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["datasets", "sql", self.SQL_QUERY, "--format", "json"])

        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert len(payload) > 0
        for item in payload:
            assert isinstance(item["sector"], str)
            assert isinstance(item["count"], int)


class TestSpacesLsCommand:
    def test_spaces_ls(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.spaces.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_spaces.return_value = iter([])
            result = runner.invoke(app, ["spaces", "ls"])

        assert result.exit_code == 0
        api.list_spaces.assert_called_once()

    def test_spaces_ls_downloads_sort_invalid(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["spaces", "ls", "--sort", "downloads"])
        assert result.exit_code == 2
        assert "Invalid value" in result.output

    @pytest.mark.production
    def test_spaces_ls_files(self, runner: CliRunner) -> None:
        """List files from a real space repo on the Hub."""
        result = runner.invoke(app, ["spaces", "ls", "gradio/theme_builder", "--format", "json"])
        assert result.exit_code == 0
        output = json.loads(result.stdout)
        paths = {item["path"] for item in output}
        assert "README.md" in paths
        assert "run.py" in paths


class TestSpacesLogsCommand:
    def test_build_logs_follow(self, runner: CliRunner) -> None:
        """`hf spaces logs <id>` defaults to run logs, follow=False."""
        with patch("huggingface_hub.cli.spaces.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_space_logs.return_value = iter(["line 1\n", "line 2\n"])
            result = runner.invoke(app, ["spaces", "logs", "user/my-space", "-f", "--build"])
        assert result.exit_code == 0
        api.fetch_space_logs.assert_called_once_with("user/my-space", build=True, follow=True)
        assert "line 1" in result.output
        assert "line 2" in result.output

    def test_logs_tail(self, runner: CliRunner) -> None:
        """`hf spaces logs --tail 2 <id>` shows only the last 2 lines."""
        with patch("huggingface_hub.cli.spaces.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_space_logs.return_value = iter(["line 1\n", "line 2\n", "line 3\n", "line 4\n"])
            result = runner.invoke(app, ["spaces", "logs", "--tail", "2", "user/my-space"])
        assert result.exit_code == 0
        assert "line 1" not in result.output
        assert "line 2" not in result.output
        assert "line 3" in result.output
        assert "line 4" in result.output

    def test_logs_follow_and_tail_error(self, runner: CliRunner) -> None:
        """`hf spaces logs -f --tail 5 <id>` raises an error."""
        result = runner.invoke(app, ["spaces", "logs", "-f", "--tail", "5", "user/my-space"])
        assert result.exit_code != 0
        assert "Cannot use --follow and --tail together" in str(result.exception)


@pytest.mark.production
class TestSpacesHardwareCommand:
    def test_list_hardware(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["spaces", "hardware", "--format", "json"])
        cpu_basic = next(hw for hw in json.loads(result.stdout) if hw["name"] == "cpu-basic")
        assert cpu_basic["name"] == "cpu-basic"
        assert cpu_basic["pretty name"] == "CPU Basic"
        assert cpu_basic["cpu"] == "2 vCPU"
        assert cpu_basic["ram"] == "16 GB"
        assert cpu_basic["accelerator"] is None
        assert cpu_basic["cost/min"] == "free"
        assert cpu_basic["cost/hour"] == "free"


class TestInferenceEndpointsCommands:
    def test_list(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "demo"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_inference_endpoints.return_value = [endpoint]
            result = runner.invoke(app, ["endpoints", "ls", "--format", "json"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.list_inference_endpoints.assert_called_once_with(namespace=None, token=None)
        output = json.loads(result.stdout)
        assert output[0]["name"] == "demo"

    def test_list_with_format_and_quiet(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "demo", "status": {"state": "running"}, "model": {"repository": "user/model"}})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_inference_endpoints.return_value = [endpoint]
            result = runner.invoke(app, ["endpoints", "ls", "--format", "human"])
        assert result.exit_code == 0
        assert "NAME" in result.stdout
        assert "demo" in result.stdout

        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_inference_endpoints.return_value = [endpoint]
            result = runner.invoke(app, ["endpoints", "ls", "--format", "quiet"])
        assert result.exit_code == 0
        assert result.stdout.strip() == "demo"

    def test_inference_endpoints_alias(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "alias"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_inference_endpoints.return_value = [endpoint]
            result = runner.invoke(app, ["endpoints", "ls", "--format", "json"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.list_inference_endpoints.assert_called_once_with(namespace=None, token=None)
        output = json.loads(result.stdout)
        assert output[0]["name"] == "alias"

    def test_deploy_from_hub(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "hub"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.create_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "deploy",
                    "my-endpoint",
                    "--repo",
                    "my-repo",
                    "--framework",
                    "custom",
                    "--accelerator",
                    "cpu",
                    "--instance-size",
                    "x4",
                    "--instance-type",
                    "standard",
                    "--region",
                    "eu",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.create_inference_endpoint.assert_called_once_with(
            name="my-endpoint",
            repository="my-repo",
            framework="custom",
            accelerator="cpu",
            instance_size="x4",
            instance_type="standard",
            region="eu",
            vendor=None,
            namespace=None,
            token=None,
            task=None,
            min_replica=1,
            max_replica=1,
            scaling_metric=None,
            scaling_threshold=None,
            scale_to_zero_timeout=None,
            revision=None,
        )
        assert '"name": "hub"' in result.stdout

    def test_deploy_custom_image(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "custom"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.create_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "deploy",
                    "my-endpoint",
                    "--repo",
                    "nex-agi/Nex-N2-Pro",
                    "--framework",
                    "custom",
                    "--accelerator",
                    "gpu",
                    "--instance-size",
                    "x8",
                    "--instance-type",
                    "nvidia-h200",
                    "--region",
                    "us-east-1",
                    "--vendor",
                    "aws",
                    "--custom-image",
                    "nexagi/sglang:v0.5.12",
                    "--health-route",
                    "/health",
                    "--port",
                    "30000",
                    "--container-registry-username",
                    "user",
                    "--container-registry-password",
                    "secret",
                    "--container-args",
                    "--tp 8 --reasoning-parser qwen3",
                    "--env",
                    "MODEL_ID=/repository",
                    "--type",
                    "authenticated",
                ],
            )
        assert result.exit_code == 0, result.stdout
        _, kwargs = api.create_inference_endpoint.call_args
        assert kwargs["custom_image"] == {
            "url": "nexagi/sglang:v0.5.12",
            "healthRoute": "/health",
            "port": 30000,
        }
        assert kwargs["container_args"] == ["--tp", "8", "--reasoning-parser", "qwen3"]
        assert kwargs["container_registry_username"] == "user"
        assert kwargs["container_registry_password"] == "secret"
        assert "container_command" not in kwargs
        assert kwargs["env"] == {"MODEL_ID": "/repository"}
        assert kwargs["type"] == "authenticated"

    def test_deploy_container_args_without_custom_image(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "hub-args"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.create_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "deploy",
                    "my-endpoint",
                    "--repo",
                    "my-repo",
                    "--framework",
                    "pytorch",
                    "--accelerator",
                    "gpu",
                    "--instance-size",
                    "x8",
                    "--instance-type",
                    "nvidia-h200",
                    "--region",
                    "us-east-1",
                    "--vendor",
                    "aws",
                    "--container-args",
                    "--enable-auto-tool-choice --tool-call-parser lfm2",
                ],
            )
        assert result.exit_code == 0, result.stdout
        _, kwargs = api.create_inference_endpoint.call_args
        assert kwargs["container_args"] == ["--enable-auto-tool-choice", "--tool-call-parser", "lfm2"]
        assert "custom_image" not in kwargs

    def test_deploy_port_and_health_route_require_image(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "deploy",
                    "my-endpoint",
                    "--repo",
                    "my-repo",
                    "--framework",
                    "custom",
                    "--accelerator",
                    "gpu",
                    "--instance-size",
                    "x8",
                    "--instance-type",
                    "nvidia-h200",
                    "--region",
                    "us-east-1",
                    "--vendor",
                    "aws",
                    "--port",
                    "8000",
                ],
            )
        assert result.exit_code != 0
        api_cls.return_value.create_inference_endpoint.assert_not_called()
        assert "--custom-image is required" in (result.stdout + str(result.exception))

    def test_deploy_from_catalog(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "catalog"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.create_inference_endpoint_from_catalog.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "catalog",
                    "deploy",
                    "--repo",
                    "catalog/model",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.create_inference_endpoint_from_catalog.assert_called_once_with(
            repo_id="catalog/model",
            recipe_id=None,
            name=None,
            accelerator=None,
            gguf_file=None,
            namespace=None,
            token=None,
        )
        assert '"name": "catalog"' in result.stdout

    def test_deploy_from_catalog_recipe(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "catalog"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.create_inference_endpoint_from_catalog.return_value = endpoint
            result = runner.invoke(app, ["endpoints", "catalog", "deploy", "--recipe", "ebony-pecan-n6tu7fs3"])
        assert result.exit_code == 0
        api.create_inference_endpoint_from_catalog.assert_called_once_with(
            repo_id=None,
            recipe_id="ebony-pecan-n6tu7fs3",
            name=None,
            accelerator=None,
            gguf_file=None,
            namespace=None,
            token=None,
        )

    def test_describe(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "describe"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.get_inference_endpoint.return_value = endpoint
            result = runner.invoke(app, ["endpoints", "describe", "my-endpoint"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.get_inference_endpoint.assert_called_once_with(name="my-endpoint", namespace=None, token=None)
        assert '"name": "describe"' in result.stdout

    def test_update(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "updated"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "update",
                    "my-endpoint",
                    "--repo",
                    "my-repo",
                    "--accelerator",
                    "gpu",
                    "--instance-size",
                    "x4",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.update_inference_endpoint.assert_called_once_with(
            name="my-endpoint",
            namespace=None,
            repository="my-repo",
            framework=None,
            revision=None,
            task=None,
            custom_image=None,
            container_command=None,
            container_args=None,
            tensor_parallel_size=None,
            data_parallel_size=None,
            accelerator="gpu",
            instance_size="x4",
            instance_type=None,
            region=None,
            min_replica=None,
            max_replica=None,
            scale_to_zero_timeout=None,
            token=None,
            scaling_metric=None,
            scaling_threshold=None,
        )
        assert '"name": "updated"' in result.stdout

    def test_update_container_args(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "updated"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "update",
                    "my-endpoint",
                    "--container-args",
                    "--enable-auto-tool-choice --tool-call-parser lfm2",
                ],
            )
        assert result.exit_code == 0, result.stdout
        _, kwargs = api.update_inference_endpoint.call_args
        assert kwargs["container_args"] == ["--enable-auto-tool-choice", "--tool-call-parser", "lfm2"]
        assert kwargs["container_command"] is None
        assert '"name": "updated"' in result.stdout

    def test_update_parallelism_alone(self, runner: CliRunner) -> None:
        """The one-liner for retuning an already-deployed endpoint: no image needed, `HfApi` merges into the
        one currently configured."""
        endpoint = Mock(raw={"name": "updated"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_inference_endpoint.return_value = endpoint
            result = runner.invoke(app, ["endpoints", "update", "my-endpoint", "--tensor-parallel-size", "8"])
        assert result.exit_code == 0, result.stdout
        _, kwargs = api.update_inference_endpoint.call_args
        assert kwargs["tensor_parallel_size"] == 8
        assert kwargs["custom_image"] is None

    def test_update_container_args_empty_string_resets(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "updated"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "update",
                    "my-endpoint",
                    "--container-args",
                    "",
                ],
            )
        assert result.exit_code == 0, result.stdout
        _, kwargs = api.update_inference_endpoint.call_args
        assert kwargs["container_args"] == []
        assert kwargs["container_command"] is None

    def test_delete(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["endpoints", "delete", "my-endpoint", "--yes"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.delete_inference_endpoint.assert_called_once_with(name="my-endpoint", namespace=None, token=None)
        assert "Deleted 'my-endpoint'." in result.stdout

    def test_pause(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "paused"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.pause_inference_endpoint.return_value = endpoint
            result = runner.invoke(app, ["endpoints", "pause", "my-endpoint"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.pause_inference_endpoint.assert_called_once_with(name="my-endpoint", namespace=None, token=None)
        assert '"name": "paused"' in result.stdout

    def test_resume(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "resumed"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.resume_inference_endpoint.return_value = endpoint
            result = runner.invoke(app, ["endpoints", "resume", "my-endpoint"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.resume_inference_endpoint.assert_called_once_with(
            name="my-endpoint",
            namespace=None,
            token=None,
            running_ok=True,
        )
        assert '"name": "resumed"' in result.stdout

    def test_resume_fail_if_already_running(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "resumed"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.resume_inference_endpoint.return_value = endpoint
            result = runner.invoke(
                app,
                [
                    "endpoints",
                    "resume",
                    "my-endpoint",
                    "--fail-if-already-running",
                ],
            )
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.resume_inference_endpoint.assert_called_once_with(
            name="my-endpoint",
            namespace=None,
            token=None,
            running_ok=False,
        )
        assert '"name": "resumed"' in result.stdout

    def test_scale_to_zero(self, runner: CliRunner) -> None:
        endpoint = Mock(raw={"name": "zero"})
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.scale_to_zero_inference_endpoint.return_value = endpoint
            result = runner.invoke(app, ["endpoints", "scale-to-zero", "my-endpoint"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.scale_to_zero_inference_endpoint.assert_called_once_with(
            name="my-endpoint",
            namespace=None,
            token=None,
        )
        assert '"name": "zero"' in result.stdout

    def test_list_catalog(self, runner: CliRunner) -> None:
        model = InferenceCatalogModel.from_raw(
            {
                "repoId": "bartowski/QwQ-32B-Preview-GGUF",
                "modelName": "QwQ-32B-Preview-GGUF",
                "authorName": "bartowski",
                "license": "Apache 2.0",
                "task": "text-generation",
                "createdAt": "2025-05-07T12:04:27.463Z",
                "recipes": [
                    {
                        "publicId": "baked-orange-m863gx7d",
                        "accelerator": "gpu",
                        "engineType": "llamacpp",
                        "ggufFile": "QwQ-32B-Preview-Q8_0.gguf",
                        "customLabel": "Low latency",
                        "defaultInstance": "nvidia-l4-x1",
                    }
                ],
            }
        )
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_inference_catalog.return_value = [model]
            result = runner.invoke(app, ["endpoints", "catalog", "ls", "--engine", "llamacpp"])
        assert result.exit_code == 0
        api_cls.assert_called_once_with(token=None)
        api.list_inference_catalog.assert_called_once_with(
            accelerator=None, engine="llamacpp", license=None, task=None, search=None, limit=None, token=None
        )
        # One row per recipe, with the recipe id to pass to 'catalog deploy --recipe'.
        assert "bartowski/QwQ-32B-Preview-GGUF" in result.stdout
        assert "baked-orange-m863gx7d" in result.stdout
        assert "QwQ-32B-Preview-Q8_0.gguf" in result.stdout
        # Label and default instance tell recipes of the same model apart.
        assert "Low latency" in result.stdout
        assert "nvidia-l4-x1" in result.stdout


IMAGE_URL = "vllm/vllm-openai:v0.23.0"


@pytest.mark.parametrize(
    "engine, extra, expected",
    [
        # No engine: a flat container config, which `HfApi` keys as `custom`.
        (None, {"health_route": "/health", "port": 8000}, {"url": IMAGE_URL, "healthRoute": "/health", "port": 8000}),
        # An engine is keyed by the API's variant name, and the sizes go inside that config.
        (
            "vllm",
            {"tensor_parallel_size": 8, "data_parallel_size": 2},
            {"vLLM": {"url": IMAGE_URL, "tensorParallelSize": 8, "dataParallelSize": 2}},
        ),
        # An engine this version doesn't know about is forwarded as typed, so the API names the bad variant
        # instead of the config being silently reshaped into a custom container.
        ("VLLM", {}, {"VLLM": {"url": IMAGE_URL}}),
    ],
    ids=["no_engine", "engine_with_sizes", "unknown_engine"],
)
def test_build_custom_image(engine: str | None, extra: dict, expected: dict) -> None:
    assert _build_custom_image(IMAGE_URL, engine=engine, **extra) == expected


@pytest.mark.parametrize(
    "engine, sizes",
    [("tgi", {"tensor_parallel_size": 8}), ("sglang", {"data_parallel_size": 2})],
    ids=["tgi_tensor", "sglang_data"],
)
def test_build_custom_image_warns_for_engine_without_the_field(engine: str, sizes: dict) -> None:
    """Deploy must go through `_set_parallelism_in_image`: the API drops a field the engine doesn't declare
    rather than rejecting it, so writing the sizes here directly would leave the no-op silent."""
    with pytest.warns(UserWarning, match="not a known setting"):
        _build_custom_image(IMAGE_URL, engine=engine, **sizes)


@pytest.mark.parametrize(
    "custom_image, extra, match",
    [
        (None, {"engine": "vllm", "tensor_parallel_size": 8}, "--custom-image is required"),
        (None, {"container_registry_username": "user"}, "--custom-image is required"),
        (
            IMAGE_URL,
            {"container_registry_password": "secret"},
            "--container-registry-password requires --container-registry-username",
        ),
        (
            IMAGE_URL,
            {"engine": "vllm", "container_registry_username": "user"},
            "only be set for a custom container without --engine",
        ),
        # Without an engine key the API ignores the parallelism fields rather than rejecting them, which would
        # deploy an endpoint quietly running on a single accelerator.
        (IMAGE_URL, {"tensor_parallel_size": 8}, "require --engine"),
    ],
    ids=[
        "flags_without_image",
        "registry_credentials_without_image",
        "registry_password_without_username",
        "registry_credentials_with_engine",
        "sizes_without_engine",
    ],
)
def test_build_custom_image_rejects(custom_image: str | None, extra: dict, match: str) -> None:
    with pytest.raises(CLIError, match=match):
        _build_custom_image(custom_image, **extra)


def _hardware(instance_type: str, **kwargs) -> InferenceEndpointHardware:
    """Build a hardware entry, overriding only the fields a test cares about. The id is derived like the client does."""
    fields = {
        "accelerator": "gpu",
        "instance_type": instance_type,
        "instance_size": "x1",
        "architecture": instance_type.title(),
        "num_accelerators": 1,
        "num_cpus": None,
        "memory_gb": None,
        "gpu_memory_gb": 24,
        "price_per_hour": 0.8,
        "regions": {"us": "available"},
        "deprecated": False,
        "reserved": False,
        "max_accelerators": 16,
        "used_accelerators": 1,
        **kwargs,
    }
    return InferenceEndpointHardware(id=f"{fields['instance_type']}-{fields['instance_size']}", **fields)


class TestInferenceEndpointsHardwareCommand:
    """Tests for `hf endpoints hardware`."""

    HARDWARE = [
        _hardware("nvidia-h200", price_per_hour=5.0, deprecated=True),
        _hardware("nvidia-h100", price_per_hour=10.0, max_accelerators=0, used_accelerators=0),
        _hardware("intel-spr", accelerator="cpu", price_per_hour=0.033, num_cpus=1, memory_gb=2.0, gpu_memory_gb=None),
        _hardware("nvidia-l4"),
        _hardware(
            "nvidia-a100",
            price_per_hour=3.6,
            gpu_memory_gb=80,
            regions={"eu": "available", "us": "low_availability"},
        ),
    ]

    @pytest.fixture
    def api(self) -> Generator[Mock, None, None]:
        with patch("huggingface_hub.cli.inference_endpoints.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_inference_endpoints_hardware.return_value = list(self.HARDWARE)
            yield api

    def test_hides_hardware_that_cannot_be_deployed_on(self, runner: CliRunner, api: Mock) -> None:
        result = runner.invoke(app, ["endpoints", "hardware", "--format", "json"])
        assert result.exit_code == 0
        api.list_inference_endpoints_hardware.assert_called_once_with(namespace=None, token=None)
        listed = json.loads(result.stdout)
        assert [hw["id"] for hw in listed] == ["intel-spr-x1", "nvidia-a100-x1", "nvidia-l4-x1"]
        assert listed[0]["price_per_hour"] == 0.033  # a number, not "$0.033"
        assert listed[1]["regions"] == {"eu": "available", "us": "low_availability"}
        # JSON keeps the dataclass fields: host RAM on CPU rows only, accelerator memory on GPU rows.
        assert (listed[0]["memory_gb"], "gpu_memory_gb" in listed[0]) == (2.0, False)
        assert ("memory_gb" in listed[1], "num_cpus" in listed[1], listed[1]["gpu_memory_gb"]) == (False, False, 80)

    def test_all_includes_hardware_that_cannot_be_deployed_on(self, runner: CliRunner, api: Mock) -> None:
        result = runner.invoke(app, ["endpoints", "hardware", "--all", "--format", "json"])
        assert result.exit_code == 0
        listed = {hw["id"] for hw in json.loads(result.stdout)}
        assert "nvidia-h200-x1" in listed  # deprecated
        assert "nvidia-h100-x1" in listed  # out of quota

    @pytest.mark.parametrize(
        "overrides, is_listed",
        [
            ({}, True),
            ({"regions": {"us": "low_availability"}}, True),  # scarce, but still deployable
            ({"reserved": True}, True),  # listed only to namespaces with a quota for it
            ({"regions": {"us": "not_available"}}, False),
            ({"regions": {"us": "not_available", "eu": "available"}}, True),
            ({"deprecated": True}, False),
            ({"num_accelerators": 8, "used_accelerators": 0, "max_accelerators": 8}, True),  # exactly enough quota
            ({"max_accelerators": 0, "used_accelerators": 0}, False),  # no quota at all
            ({"num_accelerators": 8, "used_accelerators": 4, "max_accelerators": 8}, False),  # 4 left, x8 needs 8
        ],
    )
    def test_default_lists_only_deployable_hardware(
        self, runner: CliRunner, api: Mock, overrides: dict, is_listed: bool
    ) -> None:
        api.list_inference_endpoints_hardware.return_value = [_hardware("nvidia-l4", **overrides)]
        result = runner.invoke(app, ["endpoints", "hardware", "--format", "quiet"])
        assert result.exit_code == 0
        assert result.stdout.split() == (["nvidia-l4-x1"] if is_listed else [])

    @pytest.mark.parametrize(
        "flags, expected_ids",
        [
            (["--region", "eu"], ["nvidia-a100-x1"]),
            (["--region", "US", "--accelerator", "GPU"], ["nvidia-a100-x1", "nvidia-l4-x1"]),
            (["--instance-type", "intel-spr"], ["intel-spr-x1"]),
            (["--region", "eu", "--accelerator", "cpu"], []),
        ],
    )
    def test_filters(self, runner: CliRunner, api: Mock, flags: list[str], expected_ids: list[str]) -> None:
        result = runner.invoke(app, ["endpoints", "hardware", *flags, "--format", "quiet"])
        assert result.exit_code == 0
        assert result.stdout.split() == expected_ids

    def test_region_filter_checks_availability_there(self, runner: CliRunner, api: Mock) -> None:
        api.list_inference_endpoints_hardware.return_value = [
            _hardware("nvidia-l4", regions={"us": "not_available", "eu": "available"})
        ]
        eu = runner.invoke(app, ["endpoints", "hardware", "--region", "eu", "--format", "quiet"])
        us = runner.invoke(app, ["endpoints", "hardware", "--region", "us", "--format", "quiet"])
        assert eu.stdout.split() == ["nvidia-l4-x1"]
        assert us.stdout.split() == []

    def test_human_output_reports_quota_availability_and_a_deploy_command(self, runner: CliRunner, api: Mock) -> None:
        result = runner.invoke(app, ["endpoints", "hardware", "--region", "eu", "--format", "human"])
        assert result.exit_code == 0
        headers = result.stdout.splitlines()[0].split()
        assert {"MEMORY_GB", "AVAILABILITY"} <= set(headers)
        assert "GPU_MEMORY_GB" not in headers
        row = result.stdout.splitlines()[2].split()
        assert row[headers.index("MEMORY_GB")] == "80"  # accelerator memory on a GPU row
        assert "3.6" in result.stdout  # price, as a bare number
        assert "1/16" in result.stdout  # quota, as used/max
        assert "eu, us (low)" in result.stdout
        assert "--accelerator gpu --instance-type nvidia-a100 --instance-size x1 --region eu" in result.stderr
        assert "--vendor" not in result.stderr

    def test_all_does_not_suggest_deploying_on_undeployable_hardware(self, runner: CliRunner, api: Mock) -> None:
        result = runner.invoke(
            app, ["endpoints", "hardware", "--all", "--instance-type", "nvidia-h200", "--format", "json"]
        )
        assert result.exit_code == 0
        assert [hw["id"] for hw in json.loads(result.stdout)] == ["nvidia-h200-x1"]  # listed, as asked
        assert "hf endpoints deploy" not in result.stderr  # but not offered as an example
        assert "None of these can be deployed on right now" in result.stderr

    def test_hints_at_all_when_only_undeployable_hardware_matches(self, runner: CliRunner, api: Mock) -> None:
        result = runner.invoke(app, ["endpoints", "hardware", "--instance-type", "nvidia-h200", "--format", "human"])
        assert result.exit_code == 0
        assert "No results found." in result.stdout
        assert "Use '--all'" in result.stderr

    @pytest.mark.parametrize(
        "flags, expected_hint",
        [
            (["--region", "asia"], "No such hardware: --region 'asia' (valid: eu, us)."),
            # 'eu' and 'cpu' both exist, just never on the same hardware.
            (["--region", "eu", "--accelerator", "cpu"], "No hardware matches all of these filters at once."),
        ],
    )
    def test_hints_at_valid_values_when_no_hardware_matches_at_all(
        self, runner: CliRunner, api: Mock, flags: list[str], expected_hint: str
    ) -> None:
        result = runner.invoke(app, ["endpoints", "hardware", *flags, "--format", "human"])
        assert result.exit_code == 0
        assert "No results found." in result.stdout
        assert expected_hint in result.stderr


@contextmanager
def tmp_current_directory() -> Generator[str, None, None]:
    with SoftTemporaryDirectory() as tmp_dir:
        cwd = os.getcwd()
        os.chdir(tmp_dir)
        try:
            yield tmp_dir
        finally:
            os.chdir(cwd)


class TestRepoDeleteFilesCommand:
    """Tests for `hf repos delete-files` (the new primary command)."""

    @pytest.mark.parametrize(
        "cli_args, expected_kwargs",
        [
            (
                ["repos", "delete-files", DUMMY_MODEL_ID, "*"],
                {
                    "delete_patterns": ["*"],
                    "repo_id": DUMMY_MODEL_ID,
                    "repo_type": "model",
                    "revision": None,
                    "commit_message": None,
                    "commit_description": None,
                    "create_pr": False,
                },
            ),
            (
                ["repos", "delete-files", DUMMY_MODEL_ID, "file.txt"],
                {
                    "delete_patterns": ["file.txt"],
                    "repo_id": DUMMY_MODEL_ID,
                    "repo_type": "model",
                    "revision": None,
                    "commit_message": None,
                    "commit_description": None,
                    "create_pr": False,
                },
            ),
            (
                ["repos", "delete-files", DUMMY_MODEL_ID, "folder/"],
                {
                    "delete_patterns": ["folder/"],
                    "repo_id": DUMMY_MODEL_ID,
                    "repo_type": "model",
                    "revision": None,
                    "commit_message": None,
                    "commit_description": None,
                    "create_pr": False,
                },
            ),
            (
                ["repos", "delete-files", DUMMY_MODEL_ID, "file1.txt", "folder/", "file2.txt"],
                {
                    "delete_patterns": [
                        "file1.txt",
                        "folder/",
                        "file2.txt",
                    ],
                    "repo_id": DUMMY_MODEL_ID,
                    "repo_type": "model",
                    "revision": None,
                    "commit_message": None,
                    "commit_description": None,
                    "create_pr": False,
                },
            ),
            (
                [
                    "repos",
                    "delete-files",
                    DUMMY_MODEL_ID,
                    "file.txt *",
                    "*.json",
                    "folder/*.parquet",
                ],
                {
                    "delete_patterns": [
                        "file.txt *",
                        "*.json",
                        "folder/*.parquet",
                    ],
                    "repo_id": DUMMY_MODEL_ID,
                    "repo_type": "model",
                    "revision": None,
                    "commit_message": None,
                    "commit_description": None,
                    "create_pr": False,
                },
            ),
            (
                [
                    "repos",
                    "delete-files",
                    DUMMY_MODEL_ID,
                    "file.txt *",
                    "--revision",
                    "test_revision",
                    "--repo-type",
                    "dataset",
                    "--commit-message",
                    "My commit message",
                    "--commit-description",
                    "My commit description",
                    "--create-pr",
                ],
                {
                    "delete_patterns": ["file.txt *"],
                    "repo_id": DUMMY_MODEL_ID,
                    "repo_type": "dataset",
                    "revision": "test_revision",
                    "commit_message": "My commit message",
                    "commit_description": "My commit description",
                    "create_pr": True,
                },
            ),
        ],
    )
    def test_delete_files(self, runner: CliRunner, cli_args: list[str], expected_kwargs: dict[str, object]) -> None:
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, cli_args)
        assert result.exit_code == 0
        api.delete_files.assert_called_once_with(**expected_kwargs)


class TestJobsCommand:
    def test_run(self, runner: CliRunner) -> None:
        job = Mock(id="my-job-id", url="https://huggingface.co/api/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_job.return_value = job
            result = runner.invoke(app, ["jobs", "run", "--detach", "ubuntu", "echo", "hello"])
        assert result.exit_code == 0
        api.run_job.assert_called_once_with(
            image="ubuntu",
            command=["echo", "hello"],
            env={},
            secrets={},
            labels={"name": ANY},
            volumes=None,
            flavor=None,
            timeout=None,
            scheduling_timeout=None,
            attempts=None,
            expose=None,
            expose_public=None,
            ssh=False,
            network_group=None,
            network_aliases=None,
            resource_group_id=None,
            namespace=None,
        )
        api.fetch_job_logs.assert_not_called()

    def test_run_with_extra_args(self, runner: CliRunner) -> None:
        job = Mock(id="my-job-id", url="https://huggingface.co/api/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_job.return_value = job
            result = runner.invoke(
                app, ["jobs", "run", "--detach", "python:3.12", "python", "-c", "'print(\"Hello from the cloud!\")'"]
            )
        assert result.exit_code == 0
        api.run_job.assert_called_once_with(
            image="python:3.12",
            command=["python", "-c", "'print(\"Hello from the cloud!\")'"],
            env={},
            secrets={},
            labels={"name": ANY},
            volumes=None,
            flavor=None,
            timeout=None,
            scheduling_timeout=None,
            attempts=None,
            expose=None,
            expose_public=None,
            ssh=False,
            network_group=None,
            network_aliases=None,
            resource_group_id=None,
            namespace=None,
        )
        api.fetch_job_logs.assert_not_called()

    def test_create_scheduled_job(self, runner: CliRunner) -> None:
        scheduled_job = Mock(id="my-job-id")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.create_scheduled_job.return_value = scheduled_job
            result = runner.invoke(
                app,
                ["jobs", "scheduled", "run", "@hourly", "ubuntu", "echo", "hello"],
            )
        assert result.exit_code == 0
        api.create_scheduled_job.assert_called_once_with(
            image="ubuntu",
            command=["echo", "hello"],
            schedule="@hourly",
            suspend=None,
            concurrency=None,
            env={},
            secrets={},
            labels={"name": ANY},
            volumes=None,
            flavor=None,
            timeout=None,
            scheduling_timeout=None,
            attempts=None,
            expose=None,
            expose_public=None,
            resource_group_id=None,
            namespace=None,
        )

    def test_uv_command(self, runner: CliRunner) -> None:
        job = Mock(id="my-job-id", url="https://huggingface.co/api/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_uv_job.return_value = job
            result = runner.invoke(app, ["jobs", "uv", "run", "--detach", "echo", "hello"])
        assert result.exit_code == 0
        api.run_uv_job.assert_called_once_with(
            script="echo",
            script_args=["hello"],
            dependencies=None,
            python=None,
            image=None,
            env={},
            secrets={},
            labels={"name": ANY},
            volumes=None,
            flavor=None,
            timeout=None,
            scheduling_timeout=None,
            attempts=None,
            expose=None,
            expose_public=None,
            ssh=False,
            network_group=None,
            network_aliases=None,
            resource_group_id=None,
            namespace=None,
        )
        api.fetch_job_logs.assert_not_called()

    def test_uv_command_with_extra_args(self, runner: CliRunner) -> None:
        job = Mock(id="my-job-id", url="https://huggingface.co/api/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_uv_job.return_value = job
            result = runner.invoke(
                app, ["jobs", "uv", "run", "--detach", "python", "-c", "'print(\"Hello from the cloud!\")'"]
            )
        assert result.exit_code == 0
        api.run_uv_job.assert_called_once_with(
            script="python",
            script_args=["-c", "'print(\"Hello from the cloud!\")'"],
            dependencies=None,
            python=None,
            image=None,
            env={},
            secrets={},
            labels={"name": ANY},
            volumes=None,
            flavor=None,
            timeout=None,
            scheduling_timeout=None,
            attempts=None,
            expose=None,
            expose_public=None,
            ssh=False,
            network_group=None,
            network_aliases=None,
            resource_group_id=None,
            namespace=None,
        )
        api.fetch_job_logs.assert_not_called()

    def test_uv_remote_script(self, runner: CliRunner) -> None:
        """A remote script is downloaded once at submit time, then shipped like a local script."""
        job = Mock(id="my-job-id", url="https://huggingface.co/api/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
            patch("huggingface_hub.cli._uv_script_header.get_session") as session,
        ):
            session.return_value.get.return_value = Mock(content=b"print('hello')")
            api = api_cls.return_value
            downloaded = []

            def submit(script, **kwargs):
                path = Path(script)
                downloaded.append(path)
                assert path.read_text(encoding="utf-8") == "print('hello')"
                return job

            api.run_uv_job.side_effect = submit
            result = runner.invoke(app, ["jobs", "uv", "run", "--detach", "https://example.co/script.py"])
        assert result.exit_code == 0
        session.return_value.get.assert_called_once_with(
            "https://example.co/script.py", timeout=constants.DEFAULT_REQUEST_TIMEOUT
        )
        # The downloaded copy is on disk while the Job is submitted (and cleaned up afterwards).
        assert len(downloaded) == 1
        assert downloaded[0].name == "script.py"
        assert not downloaded[0].exists()
        # The Job is still named after the URL, not after the temporary file it was downloaded to.
        assert api.run_uv_job.call_args.kwargs["labels"]["name"].startswith("script-")

    def test_uv_local_script(self, runner: CliRunner, tmp_path: Path) -> None:
        script_path = tmp_path / "script.py"
        script_path.write_text("print('hello')")
        job = Mock(id="my-job-id", url="https://huggingface.co/api/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_uv_job.return_value = job
            result = runner.invoke(app, ["jobs", "uv", "run", "--detach", str(script_path)])
        assert result.exit_code == 0
        api.run_uv_job.assert_called_once_with(
            script=str(script_path),
            script_args=[],
            dependencies=None,
            python=None,
            image=None,
            env={},
            secrets={},
            labels={"name": ANY},
            volumes=None,
            flavor=None,
            timeout=None,
            scheduling_timeout=None,
            attempts=None,
            expose=None,
            expose_public=None,
            ssh=False,
            network_group=None,
            network_aliases=None,
            resource_group_id=None,
            namespace=None,
        )
        api.fetch_job_logs.assert_not_called()

    def test_run_fetches_logs_with_correct_namespace(self, runner: CliRunner) -> None:
        """Test that fetch_job_logs uses job.owner.name.

        Regression test for https://github.com/huggingface/huggingface_hub/pull/3736.
        """
        job_owner = JobOwner(id="user-id", name="my-username", type="user")
        job = Mock(id="my-job-id", owner=job_owner, url="https://huggingface.co/jobs/687f911eaea852de79c4a50a")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_job.return_value = job
            api.fetch_job_logs.return_value = iter(["log line 1"])
            api.wait_for_job.return_value.status.stage = "COMPLETED"
            result = runner.invoke(app, ["jobs", "run", "ubuntu", "echo", "hello"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace="my-username", follow=True)

    def test_run_fails_when_job_does_not_complete(self, runner: CliRunner) -> None:
        """A non-detached `hf jobs run` exits with a non-zero code if the Job did not complete successfully."""
        job_owner = JobOwner(id="user-id", name="my-username", type="user")
        job = Mock(id="my-job-id", owner=job_owner, url="https://huggingface.co/jobs/687f911eaea852de79c4a50a")
        final = Mock(id="my-job-id")
        final.status.stage = "ERROR"
        final.status.message = "Job failed with exit code: 1"
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_job.return_value = job
            api.fetch_job_logs.return_value = iter(["log line 1"])
            api.wait_for_job.return_value = final
            result = runner.invoke(app, ["jobs", "run", "ubuntu", "echo", "hello"])
        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "finished with stage 'ERROR'" in str(result.exception)
        assert "Job failed with exit code: 1" in str(result.exception)

    def test_logs_default_no_follow(self, runner: CliRunner) -> None:
        """Test that `hf jobs logs <id>` defaults to follow=False (non-blocking, like `docker logs`)."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_job_logs.return_value = iter(["line 1", "line 2"])
            result = runner.invoke(app, ["jobs", "logs", "my-job-id"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace=None, follow=False, tail=None)
        assert "line 1" in result.output
        assert "line 2" in result.output

    def test_logs_follow_flag(self, runner: CliRunner) -> None:
        """Test that `hf jobs logs -f <id>` passes follow=True."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_job_logs.return_value = iter(["streaming line"])
            result = runner.invoke(app, ["jobs", "logs", "-f", "my-job-id"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace=None, follow=True, tail=None)
        assert "streaming line" in result.output

    def test_logs_follow_long_flag(self, runner: CliRunner) -> None:
        """Test that `hf jobs logs --follow <id>` passes follow=True."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_job_logs.return_value = iter(["streaming line"])
            result = runner.invoke(app, ["jobs", "logs", "--follow", "my-job-id"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace=None, follow=True, tail=None)

    def test_logs_tail(self, runner: CliRunner) -> None:
        """Test that `hf jobs logs --tail 2 <id>` forwards tail to the API."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_job_logs.return_value = iter(["line 3", "line 4"])
            result = runner.invoke(app, ["jobs", "logs", "--tail", "2", "my-job-id"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace=None, follow=False, tail=2)
        assert "line 3" in result.output
        assert "line 4" in result.output

    def test_logs_tail_short_flag(self, runner: CliRunner) -> None:
        """Test that `hf jobs logs -n 1 <id>` forwards tail=1 to the API."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_job_logs.return_value = iter(["line 3"])
            result = runner.invoke(app, ["jobs", "logs", "-n", "1", "my-job-id"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace=None, follow=False, tail=1)
        assert "line 3" in result.output

    def test_logs_follow_and_tail_combined(self, runner: CliRunner) -> None:
        """Test that `hf jobs logs -f --tail 100 <id>` is allowed and forwards both."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.fetch_job_logs.return_value = iter(["streaming line"])
            result = runner.invoke(app, ["jobs", "logs", "-f", "--tail", "100", "my-job-id"])
        assert result.exit_code == 0
        api.fetch_job_logs.assert_called_once_with(job_id="my-job-id", namespace=None, follow=True, tail=100)
        assert "streaming line" in result.output

    def _make_mock_jobs(self):
        """Create mock JobInfo objects for testing ls output."""
        from huggingface_hub._jobs_api import JobInfo

        return [
            JobInfo(
                id="abc123def456",
                createdAt="2026-01-15T10:30:00.000Z",
                dockerImage="python:3.12",
                command=["python", "-c", "print('hello')"],
                arguments=[],
                environment={},
                secrets={},
                flavor="cpu-basic",
                labels={"env": "test"},
                status={"stage": "RUNNING"},
                owner={"id": "user-id", "name": "testuser", "type": "user"},
            ),
            JobInfo(
                id="xyz789ghi012",
                createdAt="2026-01-14T08:00:00.000Z",
                dockerImage="ubuntu:latest",
                command=["echo", "done"],
                arguments=[],
                environment={},
                secrets={},
                flavor="cpu-basic",
                labels={},
                status={"stage": "COMPLETED"},
                owner={"id": "user-id", "name": "testuser", "type": "user"},
            ),
        ]

    def test_job_info_parses_runtime_fields(self) -> None:
        """`JobInfo` parses startedAt, finishedAt, and durations sub-dict from a completed-job response."""
        from huggingface_hub._jobs_api import JobInfo

        job = JobInfo(
            id="abc",
            createdAt="2026-05-08T08:40:00.000Z",
            startedAt="2026-05-08T08:41:06.000Z",
            finishedAt="2026-05-08T08:43:21.000Z",
            durations={"schedulingSecs": 12, "runningSecs": 187, "totalSecs": 199},
            dockerImage="python:3.12",
            command=["python", "-c", "print('x')"],
            arguments=[],
            environment={},
            secrets={},
            flavor="cpu-basic",
            labels={},
            status={"stage": "COMPLETED"},
            owner={"id": "u", "name": "test", "type": "user"},
        )
        assert job.started_at is not None
        assert job.finished_at is not None
        assert job.durations is not None
        assert job.durations.scheduling_secs == 12
        assert job.durations.running_secs == 187
        assert job.durations.total_secs == 199

    def test_job_info_runtime_fields_default_none(self) -> None:
        """`JobInfo` parses cleanly when `startedAt`, `finishedAt`, and `durations`
        are all absent — the shape returned for some terminal jobs that hit the
        server's legacy null-durations guard (terminal stage without `finishedAt`).
        """
        from huggingface_hub._jobs_api import JobInfo

        job = JobInfo(
            id="abc",
            createdAt="2026-05-08T08:40:00.000Z",
            dockerImage="python:3.12",
            command=["python", "-c", "print('x')"],
            arguments=[],
            environment={},
            secrets={},
            flavor="cpu-basic",
            labels={},
            status={"stage": "CANCELED"},
            owner={"id": "u", "name": "test", "type": "user"},
        )
        assert job.started_at is None
        assert job.finished_at is None
        assert job.durations is None

    def test_job_info_durations_with_only_total_secs(self) -> None:
        """`JobInfo` parses a partial `durations` payload that contains only `totalSecs`.

        This is the shape the server emits for SCHEDULING jobs (totalSecs only;
        scheduling_secs and running_secs are absent until the job starts running)
        and for jobs that errored before reaching the running stage.
        """
        from huggingface_hub._jobs_api import JobInfo

        job = JobInfo(
            id="abc",
            createdAt="2026-05-08T08:40:00.000Z",
            durations={"totalSecs": 9861},
            dockerImage="python:3.12",
            command=["python", "-c", "print('x')"],
            arguments=[],
            environment={},
            secrets={},
            flavor="cpu-basic",
            labels={},
            status={"stage": "SCHEDULING"},
            owner={"id": "u", "name": "test", "type": "user"},
        )
        assert job.durations is not None
        assert job.durations.scheduling_secs is None
        assert job.durations.running_secs is None
        assert job.durations.total_secs == 9861

    def test_ls_table_shows_runtime_column(self, runner: CliRunner) -> None:
        """Test that `hf jobs ls -a` table includes a RUNTIME column with formatted values and `--` placeholders."""
        from huggingface_hub._jobs_api import JobInfo

        jobs = [
            JobInfo(
                id="completed-id",
                createdAt="2026-05-08T08:40:00.000Z",
                startedAt="2026-05-08T08:41:06.000Z",
                finishedAt="2026-05-08T08:43:21.000Z",
                durations={"schedulingSecs": 12, "runningSecs": 187, "totalSecs": 199},
                dockerImage="python:3.12",
                command=["echo", "done"],
                arguments=[],
                environment={},
                secrets={},
                flavor="cpu-basic",
                labels={},
                status={"stage": "COMPLETED"},
                owner={"id": "u", "name": "test", "type": "user"},
            ),
            JobInfo(
                id="scheduling-id",
                createdAt="2026-05-08T08:40:00.000Z",
                durations={"totalSecs": 30},
                dockerImage="python:3.12",
                command=["echo", "wait"],
                arguments=[],
                environment={},
                secrets={},
                flavor="cpu-basic",
                labels={},
                status={"stage": "SCHEDULING"},
                owner={"id": "u", "name": "test", "type": "user"},
            ),
        ]
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = jobs
            result = runner.invoke(app, ["jobs", "ls", "-a"])
        assert result.exit_code == 0
        assert "RUNTIME" in result.output
        assert "3m 7s" in result.output  # 187s running_secs formatted
        assert "--" in result.output  # SCHEDULING job has no running_secs yet

    def test_ls_forwards_status_and_label_filters_server_side(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = self._make_mock_jobs()
            result = runner.invoke(
                app, ["jobs", "ls", "--status", "completed,scheduling", "--label", "model=Qwen3-06B"]
            )
        assert result.exit_code == 0
        kwargs = api.list_jobs.call_args.kwargs
        assert kwargs["status"] == ["completed", "scheduling"]
        assert kwargs["labels"] == {"model": "Qwen3-06B"}

    def test_ls_format_json(self, runner: CliRunner) -> None:
        """Test that `hf jobs ls -a --format json` outputs valid JSON with all fields."""
        import json

        jobs = self._make_mock_jobs()
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = jobs
            result = runner.invoke(app, ["jobs", "ls", "-a", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert len(data) == 2
        assert data[0]["id"] == "abc123def456"
        assert data[1]["id"] == "xyz789ghi012"
        # JSON should include all fields, not just table columns
        assert "docker_image" in data[0]
        assert "status" in data[0]
        assert "owner" in data[0]

    def test_ps_json_hidden_alias(self, runner: CliRunner) -> None:
        """Test that `hf jobs ls -a --json` works as alias for `--format json`."""
        import json

        jobs = self._make_mock_jobs()
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = jobs
            result = runner.invoke(app, ["jobs", "ls", "-a", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert len(data) == 2

    def test_ls_quiet(self, runner: CliRunner) -> None:
        """Test that `hf jobs ls -a -q` outputs only IDs, one per line."""
        jobs = self._make_mock_jobs()
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = jobs
            result = runner.invoke(app, ["jobs", "ls", "-a", "-q"])
        assert result.exit_code == 0
        lines = result.output.strip().split("\n")
        assert lines == ["abc123def456", "xyz789ghi012"]

    def test_ps_table_shows_full_ids(self, runner: CliRunner) -> None:
        """Test that table output shows full untruncated job IDs."""
        jobs = self._make_mock_jobs()
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = jobs
            result = runner.invoke(app, ["jobs", "ls", "-a"])
        assert result.exit_code == 0
        assert "abc123def456" in result.output
        assert "xyz789ghi012" in result.output

    def test_ls_empty_json(self, runner: CliRunner) -> None:
        """Test that `hf jobs ls --format json` outputs `[]` when no jobs match."""
        import json

        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = []
            result = runner.invoke(app, ["jobs", "ls", "--format", "json"])
        assert result.exit_code == 0
        # Parse stdout only: the empty-state hint goes to stderr (like agent mode), so it
        # never pollutes the JSON on stdout. Mirrors the other `json.loads(result.stdout)` tests.
        data = json.loads(result.stdout)
        assert data == []

    def test_ls_empty_quiet(self, runner: CliRunner) -> None:
        """Test that `hf jobs ls -q` outputs nothing when no jobs match."""
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.list_jobs.return_value = []
            result = runner.invoke(app, ["jobs", "ls", "-q"])
        assert result.exit_code == 0
        assert result.output.strip() == ""

    def test_run_with_volumes(self, runner: CliRunner) -> None:
        job = Mock(id="job-id", url="https://huggingface.co/jobs/me/job-id")
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.run_job.return_value = job
            result = runner.invoke(
                app,
                [
                    "jobs",
                    "run",
                    "--detach",
                    "-v",
                    "hf://datasets/org/ds:/input:ro",
                    "-v",
                    "hf://buckets/org/b:/output",
                    "python:3.12",
                    "echo",
                ],
            )
        assert result.exit_code == 0
        call_kwargs = api.run_job.call_args.kwargs
        assert len(call_kwargs["volumes"]) == 2
        volume_1, volume_2 = call_kwargs["volumes"]

        assert volume_1.type == "dataset"
        assert volume_1.source == "org/ds"
        assert volume_1.mount_path == "/input"
        assert volume_1.read_only is True

        assert volume_2.type == "bucket"
        assert volume_2.source == "org/b"
        assert volume_2.mount_path == "/output"
        assert volume_2.read_only is None

    @pytest.mark.parametrize("num_gpus", [1, 2, 4, 8])
    def test_stats_rows_one_row_per_gpu(self, num_gpus: int) -> None:
        """`hf jobs stats` must render one row per GPU, each with its own metrics."""
        headers = [
            "JOB ID",
            "CPU %",
            "NUM CPU",
            "MEM %",
            "MEM USAGE",
            "NET I/O",
            "GPU UTIL %",
            "GPU MEM %",
            "GPU MEM USAGE",
        ]
        metrics = {
            "cpu_usage_pct": 42,
            "cpu_millicores": 8000,
            "memory_used_bytes": 4_000_000_000,
            "memory_total_bytes": 16_000_000_000,
            "rx_bps": 1_000_000,
            "tx_bps": 2_000_000,
            "gpus": {
                f"gpu-{index}": {
                    "utilization": 10 * (index + 1),
                    "memory_used_bytes": 1_000_000_000 * (index + 1),
                    "memory_total_bytes": 80_000_000_000,
                }
                for index in range(num_gpus)
            },
        }
        (rows,) = [rows for done, _, rows in _get_jobs_stats_rows("my-job-id", [metrics], headers) if not done]

        assert len(rows) == num_gpus
        assert all(len(row) == len(headers) for row in rows)
        assert [row[headers.index("GPU UTIL %")] for row in rows] == [f"{10 * (i + 1)}%" for i in range(num_gpus)]


class TestBillingCreditsPurchaseLinkWait:
    def _run(self, runner: CliRunner, balances: list[float]) -> tuple[Result, Mock]:
        with (
            patch("huggingface_hub.cli.billing.get_hf_api") as api_cls,
            patch("huggingface_hub.cli.billing.time.sleep"),
        ):
            api = api_cls.return_value
            api.get_credits.side_effect = [Mock(balance_usd=b) for b in balances]
            api.create_credits_purchase_link.return_value = Mock(url="https://huggingface.co/purchase")
            result = runner.invoke(app, ["billing", "credits", "purchase-link", "50", "--wait"])
        return result, api

    def test_wait_returns_once_balance_increases(self, runner: CliRunner) -> None:
        # Balance read before the link, then decreases (usage) before increasing (purchase).
        result, api = self._run(runner, [10.0, 9.5, 59.5])
        assert result.exit_code == 0
        assert "https://huggingface.co/purchase" in result.output
        assert "balance_usd: 59.5" in result.output
        assert api.get_credits.call_count == 3

    def test_wait_timeout(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.billing._WAIT_TIMEOUT", 0):
            result, _ = self._run(runner, [10.0])
        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)


class TestJobsWaitCommand:
    def _job(self, job_id: str, stage: str) -> Mock:
        job = Mock(id=job_id)
        job.status.stage = stage
        job.status.message = None
        return job

    def test_wait_fails_if_any_job_not_completed(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.wait_for_job.return_value = [self._job("job-a", "COMPLETED"), self._job("job-b", "CANCELED")]
            result = runner.invoke(app, ["jobs", "wait", "job-a", "job-b"])
        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "job-b (CANCELED)" in str(result.exception)

    def test_wait_timeout(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.wait_for_job.side_effect = TimeoutError
            result = runner.invoke(app, ["jobs", "wait", "job-a", "--timeout", "5s"])
        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "Timed out after 5s" in str(result.exception)
        api.wait_for_job.assert_called_once_with(["job-a"], timeout=5, namespace=None)

    @pytest.mark.parametrize(
        "args, expected_namespace",
        [
            # All-bare IDs use the default namespace.
            (["job-a", "job-b"], None),
            # An explicit --namespace makes bare IDs share it, so no conflict with 'alice/job-a'.
            (["alice/job-a", "job-b", "--namespace", "alice"], "alice"),
        ],
    )
    def test_wait_resolves_namespace(self, runner: CliRunner, args: list, expected_namespace: str | None) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.wait_for_job.return_value = [self._job("job-a", "COMPLETED"), self._job("job-b", "COMPLETED")]
            result = runner.invoke(app, ["jobs", "wait", *args])
        assert result.exit_code == 0
        api.wait_for_job.assert_called_once_with(["job-a", "job-b"], timeout=None, namespace=expected_namespace)

    @pytest.mark.parametrize(
        "args",
        [
            # A bare ID must NOT silently inherit alice's namespace: errors instead of leaking.
            ["alice/job-a", "job-b"],
            # Two IDs implying different namespaces conflict.
            ["alice/job-a", "bob/job-b"],
        ],
    )
    def test_wait_rejects_mismatched_namespaces(self, runner: CliRunner, args: list) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            result = runner.invoke(app, ["jobs", "wait", *args])
        assert result.exit_code == 1
        assert isinstance(result.exception, CLIError)
        assert "same namespace" in str(result.exception)
        api.wait_for_job.assert_not_called()


class TestUvScriptHeader:
    """Tests for the `[tool.hf-jobs]` table a UV script can carry in its PEP 723 header."""

    FULL_HEADER = """
# /// script
# requires-python = ">=3.11"
# dependencies = ["vllm"]
#
# [tool.uv]
# exclude-newer = "2026-01-01T00:00:00Z"
#
# [tool.hf-jobs]
# image           = "vllm/vllm-openai:latest"
# flavor          = "l4x1"
# python          = "/usr/bin/python3"
# timeout         = "2h"
# name            = "ocr"
# namespace       = "my-org"
# network_group   = "ocr-net"
# env             = { PYTHONPATH = "/usr/local/lib/python3.12/dist-packages" }
# secrets         = ["MY_SECRET"]
# labels          = { template = "uv-ocr:1" }
# volumes         = ["hf://datasets/org/pdfs:/input"]
# network_aliases = ["worker"]
# ///
print("hello")
"""

    @pytest.mark.parametrize("newline", ["\n", "\r\n"])
    def test_parses_full_table(self, newline: str) -> None:
        header = parse_uv_script_header(self.FULL_HEADER.replace("\n", newline))
        assert header == UvScriptHeader(
            image="vllm/vllm-openai:latest",
            flavor="l4x1",
            python="/usr/bin/python3",
            timeout="2h",
            name="ocr",
            namespace="my-org",
            network_group="ocr-net",
            env={"PYTHONPATH": "/usr/local/lib/python3.12/dist-packages"},
            secrets=["MY_SECRET"],
            labels={"template": "uv-ocr:1"},
            volumes=["hf://datasets/org/pdfs:/input"],
            network_aliases=["worker"],
        )

    @pytest.mark.parametrize(
        "text",
        [
            'print("hello")',  # no PEP 723 header at all
            '# /// script\n# dependencies = ["vllm"]\n# ///\nprint("hello")',  # header without the table
        ],
    )
    def test_no_table(self, text: str) -> None:
        assert parse_uv_script_header(text) is None

    @pytest.mark.parametrize(
        "table, expected_error",
        [
            ('flavour = "l4x1"', "Unknown key(s) 'flavour'"),  # a typo must not silently drop the intent
            ("env = { DEBUG = true }", "'env.DEBUG' in the script's [tool.hf-jobs] table must be a string"),
            ('secrets = { HF_TOKEN = "hf_xxx" }', "must be a list of names"),  # values never live in the script
        ],
    )
    def test_invalid_table(self, table: str, expected_error: str) -> None:
        with pytest.raises(CLIError, match=re.escape(expected_error)):
            parse_uv_script_header(f"# /// script\n# [tool.hf-jobs]\n# {table}\n# ///")

    def test_long_command_is_not_a_file(self) -> None:
        """An argument too long to be a path is a command, not a crash (`Path.is_file` raises on Python < 3.14)."""
        with load_uv_script("x" * 5000) as uv_script:
            assert uv_script.script == "x" * 5000
            assert uv_script.header is None

    def _write_script(self, tmp_path: Path, table: str) -> str:
        script_path = tmp_path / "script.py"
        script_path.write_text(f"# /// script\n# [tool.hf-jobs]\n{table}\n# ///\nprint('hello')")
        return str(script_path)

    @pytest.mark.parametrize("scheduled", [False, True])
    def test_cli_flag_wins_over_script(self, runner: CliRunner, tmp_path: Path, scheduled: bool) -> None:
        """Script values are defaults: an explicit flag overrides them, entry by entry for env/labels/volumes."""
        script = self._write_script(
            tmp_path,
            "# image = 'vllm/vllm-openai:latest'\n"
            "# flavor = 'l4x1'\n"
            "# name = 'from-script'\n"
            "# timeout = '2h'\n"
            "# env = { A = 'from-script', B = 'from-script' }\n"
            "# secrets = ['MY_SECRET']\n"
            "# volumes = ['hf://datasets/org/pdfs:/input', 'hf://datasets/org/models:/models']",
        )
        job = Mock(id="my-job-id", url="https://huggingface.co/jobs/user/my-job-id")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={"MY_SECRET": "s3cret"}),
            patch("huggingface_hub.cli.jobs._get_extended_environ", return_value={"MY_SECRET": "s3cret"}),
        ):
            api = api_cls.return_value
            submit = api.create_scheduled_uv_job if scheduled else api.run_uv_job
            submit.return_value = job
            result = runner.invoke(
                app,
                # fmt: off
                [
                    "jobs",
                    *(["scheduled"] if scheduled else []),
                    "uv",
                    "run",
                    *(["@daily"] if scheduled else ["--detach"]),
                    script,
                    "--flavor",
                    "a10g-small",
                    "--name",
                    "from-cli",
                    "-e",
                    "B=from-cli",
                    "-v",
                    "hf://datasets/org/other:/input",
                ],
                # fmt: on
            )
        assert result.exit_code == 0
        assert "MY_SECRET=*** (from script)" in result.output
        assert "s3cret" not in result.output
        kwargs = submit.call_args.kwargs
        assert kwargs["image"] == "vllm/vllm-openai:latest"  # only in the script
        assert kwargs["flavor"] == "a10g-small"  # CLI wins
        assert kwargs["timeout"] == "2h"
        assert kwargs["labels"] == {"name": "from-cli"}  # CLI wins
        assert kwargs["env"] == {"A": "from-script", "B": "from-cli"}  # merged, CLI wins per key
        assert kwargs["secrets"] == {"MY_SECRET": "s3cret"}  # value read from the local environment
        # '/input' is overridden by the CLI, '/models' still comes from the script
        assert [(volume.source, volume.mount_path) for volume in kwargs["volumes"]] == [
            ("org/models", "/models"),
            ("org/other", "/input"),
        ]

    def test_network_group_from_script(self, runner: CliRunner, tmp_path: Path) -> None:
        """A script can join a network group, but a scheduled Job cannot: it must not lose it silently."""
        script = self._write_script(tmp_path, "# network_group = 'ocr-net'\n# network_aliases = ['worker', 'gpu']")
        job = Mock(id="my-job-id", url="https://huggingface.co/jobs/user/my-job-id")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            api.run_uv_job.return_value = job
            result = runner.invoke(app, ["jobs", "uv", "run", "--detach", script])
        assert result.exit_code == 0
        assert "ocr-net (from script)" in result.output
        kwargs = api.run_uv_job.call_args.kwargs
        assert kwargs["network_group"] == "ocr-net"
        assert kwargs["network_aliases"] == ["worker", "gpu"]

        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            result = runner.invoke(app, ["jobs", "scheduled", "uv", "run", "@daily", script])
        assert result.exit_code == 1
        assert "do not support network groups" in str(result.exception)
        api_cls.return_value.create_scheduled_uv_job.assert_not_called()

    def test_missing_secret_is_an_error(self, runner: CliRunner, tmp_path: Path) -> None:
        """A secret requested by the script but not set locally must not be submitted as an empty value."""
        script = self._write_script(tmp_path, "# secrets = ['MY_SECRET']")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli.jobs._get_extended_environ", return_value={}),
        ):
            api = api_cls.return_value
            result = runner.invoke(app, ["jobs", "uv", "run", script])
        assert result.exit_code == 1
        assert "MY_SECRET" in str(result.exception)
        api.run_uv_job.assert_not_called()

    def test_default_name_reflects_resolved_config(self, runner: CliRunner, tmp_path: Path) -> None:
        """The default name hashes the resolved config, so a different runtime gives a different name."""

        def auto_name(table: str, *args: str) -> str:
            script = self._write_script(tmp_path, table)
            with (
                patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
                patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={}),
            ):
                api = api_cls.return_value
                assert runner.invoke(app, ["jobs", "uv", "run", "--detach", script, *args]).exit_code == 0
                return api.run_uv_job.call_args.kwargs["labels"]["name"]

        baseline = auto_name("# flavor = 'l4x1'")
        assert baseline == auto_name("# flavor = 'l4x1'")  # deterministic
        assert baseline != auto_name("# flavor = 'a10g-small'")  # from the script
        assert baseline != auto_name("# flavor = 'l4x1'", "--timeout", "2h")  # from the command line
        # Env values change what the Job does, so they are hashed; secret values are not (only their names).
        assert auto_name("", "-e", "FOO=a") != auto_name("", "-e", "FOO=b")
        assert auto_name("", "-s", "TOK=a") == auto_name("", "-s", "TOK=b")

    @pytest.mark.parametrize("command", [["run"], ["uv", "run"], ["scheduled", "run"], ["scheduled", "uv", "run"]])
    def test_dry_run(self, runner: CliRunner, tmp_path: Path, command: list[str]) -> None:
        script = self._write_script(tmp_path, "# flavor = 'l4x1'\n# secrets = ['MY_SECRET']")
        with (
            patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls,
            patch("huggingface_hub.cli.jobs._get_extended_environ", return_value={}),
        ):
            args = ["jobs", *command, "--dry-run", "-v", f"{tmp_path}:/input"]
            args += ["@daily"] if "scheduled" in command else []
            args += [script] if "uv" in command else ["python:3.12", "echo", "hello"]
            result = runner.invoke(app, args)
        assert result.exit_code == 0
        assert "(dry run) Job not submitted." in result.output
        if "uv" in command:
            assert "l4x1 (from script)" in result.output
            assert "MY_SECRET=<not set> (from script)" in result.output
        assert api_cls.return_value.mock_calls == []


class TestBucketTransport:
    """Tests for the bucket-based script transport used when `hf jobs uv run` is given local files."""

    def test_bucket_transport_uploads_and_returns_volume(self, tmp_path: Path) -> None:
        """Local scripts are uploaded to a bucket and a Volume mounting them is returned."""
        from huggingface_hub.hf_api import HfApi

        script_path = tmp_path / "train.py"
        script_path.write_text("print('hello')")

        api = HfApi()
        with (
            patch.object(api, "create_bucket") as mock_create_bucket,
            patch.object(api, "batch_bucket_files") as mock_batch,
        ):
            mock_create_bucket.return_value.url = "https://huggingface.co/buckets/test-user/jobs-artifacts"
            command, env, secrets, extra_volumes = api._create_uv_command_env_and_secrets(
                script=str(script_path),
                script_args=None,
                dependencies=["torch>=2.1"],
                python=None,
                env=None,
                secrets=None,
                namespace="test-user",
                token=None,
            )

        # Bucket was created with correct ID and private=True (so scripts/artifacts aren't public)
        mock_create_bucket.assert_called_once_with(
            bucket_id="test-user/jobs-artifacts", exist_ok=True, token=None, private=True
        )

        # Files were uploaded under a {timestamp}-{hex}/ subfolder at the bucket root
        mock_batch.assert_called_once()
        call_kwargs = mock_batch.call_args
        assert call_kwargs.kwargs["bucket_id"] == "test-user/jobs-artifacts"
        add_ops = call_kwargs.kwargs["add"]
        assert len(add_ops) == 1
        upload_path = add_ops[0][1]
        assert upload_path.endswith("/train.py")
        # subfolder is {timestamp}-{hex}, so upload path is "{subfolder}/train.py"
        assert upload_path.count("/") == 1

        # Command is plain uv run (no bash -c wrapper)
        assert command[0] == "uv"
        assert command[1] == "run"
        assert "--with" in command
        assert "torch>=2.1" in command
        # Script path is /data/train.py — the volume is scoped to the per-job
        # subfolder via Volume.path, so the job sees its files at the mount root.
        script_arg = [arg for arg in command if "train.py" in arg][0]
        assert script_arg == "/data/train.py"

        # No LOCAL_FILES_ENCODED in env (the old base64 transport is gone)
        assert "LOCAL_FILES_ENCODED" not in env

        # Extra volume returned, scoped to the per-job subfolder
        assert len(extra_volumes) == 1
        vol = extra_volumes[0]
        assert vol.type == "bucket"
        assert vol.source == "test-user/jobs-artifacts"
        assert vol.mount_path == "/data"
        assert vol.path is not None
        # The volume path and the remote upload path share the same subfolder
        assert upload_path.startswith(vol.path + "/")
        # Mounted read-write so jobs can write output artifacts back to the bucket
        assert vol.read_only is False

    def test_bucket_upload_failure_propagates(self, tmp_path: Path) -> None:
        """When bucket creation/upload fails, the exception propagates (no silent fallback)."""
        from huggingface_hub.hf_api import HfApi

        script_path = tmp_path / "train.py"
        script_path.write_text("print('hello')")

        api = HfApi()
        with (
            patch.object(api, "create_bucket", side_effect=Exception("network error")),
            pytest.raises(Exception, match="network error"),
        ):
            api._create_uv_command_env_and_secrets(
                script=str(script_path),
                script_args=None,
                dependencies=None,
                python=None,
                env=None,
                secrets=None,
                namespace="test-user",
                token=None,
            )

    def test_long_script_arg_is_not_checked_as_a_file(self) -> None:
        """A script argument too long to be a file name (e.g. a JSON string) is passed through as is."""
        from huggingface_hub.hf_api import HfApi

        long_arg = json.dumps({"key": "x" * 300})
        command, _, _, extra_volumes = HfApi()._create_uv_command_env_and_secrets(
            script="https://example.com/script.py",
            script_args=["--config-json", long_arg],
            dependencies=None,
            python=None,
            env=None,
            secrets=None,
            namespace="test-user",
            token=None,
        )
        assert command == ["uv", "run", "https://example.com/script.py", "--config-json", long_arg]
        assert extra_volumes == []

    def test_raises_when_mount_path_taken(self, tmp_path: Path) -> None:
        """If a user volume already uses the reserved artifacts mount path, raise instead of silently falling back."""
        from huggingface_hub.hf_api import HfApi

        script_path = tmp_path / "train.py"
        script_path.write_text("print('hello')")

        existing_volume = Volume(type="bucket", source="user/other-bucket", mount_path="/data")

        api = HfApi()
        with (
            patch.object(api, "create_bucket") as mock_create_bucket,
            pytest.raises(ValueError, match="/data"),
        ):
            api._create_uv_command_env_and_secrets(
                script=str(script_path),
                script_args=None,
                dependencies=None,
                python=None,
                env=None,
                secrets=None,
                namespace="test-user",
                token=None,
                volumes=[existing_volume],
            )
        # Never attempted bucket creation
        mock_create_bucket.assert_not_called()

    def test_bucket_transport_with_multiple_files(self, tmp_path: Path) -> None:
        """Multiple local files are all uploaded to the bucket under the same per-job subfolder."""
        from huggingface_hub.hf_api import HfApi

        script_path = tmp_path / "train.py"
        script_path.write_text("import config")
        config_path = tmp_path / "config.yaml"
        config_path.write_text("lr: 0.001")

        api = HfApi()
        with (
            patch.object(api, "create_bucket") as mock_create_bucket,
            patch.object(api, "batch_bucket_files") as mock_batch,
        ):
            mock_create_bucket.return_value.url = "https://huggingface.co/buckets/test-user/jobs-artifacts"
            command, env, secrets, extra_volumes = api._create_uv_command_env_and_secrets(
                script=str(script_path),
                script_args=[str(config_path)],
                dependencies=None,
                python=None,
                env=None,
                secrets=None,
                namespace="test-user",
                token=None,
            )

        # Both files uploaded under the same {timestamp}-{hex}/ subfolder at the bucket root
        add_ops = mock_batch.call_args.kwargs["add"]
        assert len(add_ops) == 2
        uploaded_names = {op[1].split("/")[-1] for op in add_ops}
        assert uploaded_names == {"train.py", "config.yaml"}
        upload_prefixes = {op[1].rsplit("/", 1)[0] for op in add_ops}
        assert len(upload_prefixes) == 1  # same subfolder for both files

        # Both command args reference the mount root directly (no subfolder in the path)
        assert command[0] == "uv"
        mounted_args = sorted(arg for arg in command if arg.startswith("/data/"))
        assert mounted_args == ["/data/config.yaml", "/data/train.py"]

        # Volume is scoped to the shared subfolder via Volume.path
        assert len(extra_volumes) == 1
        assert extra_volumes[0].path == upload_prefixes.pop()

    def test_update_job_labels(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_job_labels.return_value = JobInfo(
                id="my-job-id",
                status={"stage": "RUNNING"},
                owner={"id": "1", "name": "user", "type": "user"},
                labels={"env": "prod", "team": "ml"},
            )
            result = runner.invoke(app, ["jobs", "labels", "my-job-id", "--label", "env=prod", "--label", "team=ml"])
        assert result.exit_code == 0
        api.update_job_labels.assert_called_once_with(
            job_id="my-job-id", labels={"env": "prod", "team": "ml"}, namespace=None
        )

    def test_update_job_labels_clear(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_job_labels.return_value = JobInfo(
                id="my-job-id",
                status={"stage": "RUNNING"},
                owner={"id": "1", "name": "user", "type": "user"},
                labels={},
            )
            result = runner.invoke(app, ["jobs", "labels", "my-job-id", "--clear"])
        assert result.exit_code == 0
        api.update_job_labels.assert_called_once_with(job_id="my-job-id", labels={}, namespace=None)

    def test_update_job_labels_no_args_error(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["jobs", "labels", "my-job-id"])
        assert result.exit_code == 1  # at least one label or clear

    def test_update_job_expose(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.jobs.get_hf_api") as api_cls:
            api = api_cls.return_value
            api.update_job_expose.return_value = JobInfo(
                id="my-job-id",
                status={"stage": "RUNNING"},
                owner={"id": "1", "name": "user", "type": "user"},
                expose={"ports": [8000, 8001, 9000], "portsPublic": [9000]},
            )
            result = runner.invoke(app, ["jobs", "expose", "my-job-id", "8000", "8001", "--public", "9000"])
        assert result.exit_code == 0
        api.update_job_expose.assert_called_once_with(
            job_id="my-job-id", expose=[8000, 8001], expose_public=[9000], namespace=None
        )

    def test_update_job_expose_clear_with_ports_error(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["jobs", "expose", "my-job-id", "8000", "--clear"])
        assert result.exit_code == 1


class TestParseNamespaceFromJobId:
    """Unit tests for _parse_namespace_from_job_id."""

    @pytest.mark.parametrize(
        "input_job_id, input_namespace, expected_job_id, expected_namespace",
        [
            ("my-job-id", None, "my-job-id", None),
            ("my-job-id", "my-username", "my-job-id", "my-username"),
            ("my-username/my-job-id", None, "my-job-id", "my-username"),
            ("my-username/my-job-id", "my-username", "my-job-id", "my-username"),
        ],
    )
    def test_parse_namespace_from_job_id(
        self,
        input_job_id: str,
        input_namespace: Optional[str],
        expected_job_id: str,
        expected_namespace: Optional[str],
    ) -> None:
        job_id, ns = _parse_namespace_from_job_id(input_job_id, input_namespace)
        assert job_id == expected_job_id
        assert ns == expected_namespace

    @pytest.mark.parametrize(
        "input_job_id, input_namespace",
        [
            ("my-username/my-job-id", "other-user"),  # conflicting namespace
            ("", None),
            ("/", None),
            ("alice/", None),
            ("/job1", None),
            ("alice/job1/extra", None),
        ],
    )
    def test_parse_namespace_from_job_id_errors(self, input_job_id: str, input_namespace: Optional[str]) -> None:
        with pytest.raises(CLIError):
            _parse_namespace_from_job_id(input_job_id, input_namespace)


class TestParseVolumes:
    """Unit tests for parse_volumes."""

    def test_none_and_empty(self) -> None:
        assert parse_volumes(None) is None
        assert parse_volumes([]) is None

    @pytest.mark.parametrize(
        "spec, expected_type, expected_source, expected_mount, expected_path",
        [
            # Implicit model type (no type prefix)
            ("hf://my-org/my-model:/mnt", "model", "my-org/my-model", "/mnt", None),
            # Explicit type prefixes (plural form)
            ("hf://models/my-org/my-model:/data", "model", "my-org/my-model", "/data", None),
            ("hf://datasets/org/ds:/input", "dataset", "org/ds", "/input", None),
            ("hf://buckets/org/my-bucket:/output", "bucket", "org/my-bucket", "/output", None),
            ("hf://spaces/org/my-space:/app", "space", "org/my-space", "/app", None),
            # With path inside the repo/bucket
            ("hf://datasets/org/ds/train:/input", "dataset", "org/ds", "/input", "train"),
            ("hf://datasets/org/ds/path/to/dir:/input", "dataset", "org/ds", "/input", "path/to/dir"),
            ("hf://buckets/org/my-bucket/sub/prefix:/mnt", "bucket", "org/my-bucket", "/mnt", "sub/prefix"),
            ("hf://models/org/my-model/onnx:/weights", "model", "org/my-model", "/weights", "onnx"),
            ("hf://org/my-model/onnx:/weights", "model", "org/my-model", "/weights", "onnx"),
        ],
    )
    def test_parse_volume_spec(
        self,
        spec: str,
        expected_type: str,
        expected_source: str,
        expected_mount: str,
        expected_path: Optional[str],
    ) -> None:
        vols = parse_volumes([spec])
        assert len(vols) == 1
        assert vols[0].type == expected_type
        assert vols[0].source == expected_source
        assert vols[0].mount_path == expected_mount
        assert vols[0].path == expected_path

    @pytest.mark.parametrize("spec", ["hf://org/model", "hf://org/model:data", "hf://gpt2:/data"])
    def test_invalid_volume_spec(self, spec: str) -> None:
        with pytest.raises(HfUriError, match="Invalid HF URI"):
            parse_volumes([spec])

    @pytest.mark.parametrize("spec", ["gpt2:/data", "dataset/org/ds:/data"])
    def test_missing_hf_prefix(self, spec: str) -> None:
        with pytest.raises(HfUriError, match="(?i)must start with 'hf://'"):
            parse_volumes([spec])

    def test_read_only_suffix(self) -> None:
        vols = parse_volumes(["hf://datasets/org/ds:/data:ro"])
        assert vols[0].read_only is True

    def test_read_write_suffix(self) -> None:
        vols = parse_volumes(["hf://buckets/org/b:/mnt:rw"])
        assert vols[0].read_only is False

    def test_multiple_volumes(self) -> None:
        vols = parse_volumes(
            ["hf://org/my-model:/model", "hf://datasets/org/ds:/data:ro", "hf://buckets/org/b:/output"]
        )

        assert vols == [
            Volume(type="model", source="org/my-model", mount_path="/model", revision=None, read_only=None, path=None),
            Volume(type="dataset", source="org/ds", mount_path="/data", revision=None, read_only=True, path=None),
            Volume(type="bucket", source="org/b", mount_path="/output", revision=None, read_only=None, path=None),
        ]


class TestParseAndSyncJobVolumes:
    """Unit tests for _parse_and_sync_job_volumes (local directory sources in `-v` for jobs commands)."""

    def test_none_and_empty(self) -> None:
        api = Mock()
        assert _parse_and_sync_job_volumes(None, api=api, namespace=None) is None
        assert _parse_and_sync_job_volumes([], api=api, namespace=None) is None

    def test_hf_uri_passthrough(self) -> None:
        api = Mock()
        vols = _parse_and_sync_job_volumes(["hf://datasets/org/ds:/data:ro"], api=api, namespace=None)
        assert vols == [Volume(type="dataset", source="org/ds", mount_path="/data", read_only=True)]
        api.sync_job_volume.assert_not_called()

    def test_local_dir_is_synced(self, tmp_path: Path) -> None:
        api = Mock()
        api.sync_job_volume.return_value = Volume(
            type="bucket", source="user/jobs-artifacts", mount_path="/inputs", path="data-12345678", read_only=True
        )
        vols = _parse_and_sync_job_volumes([f"{tmp_path}:/inputs"], api=api, namespace=None)
        api.sync_job_volume.assert_called_once_with(str(tmp_path), "/inputs", read_only=True, namespace=None)
        assert vols == [api.sync_job_volume.return_value]

    def test_local_dir_read_write_suffix(self, tmp_path: Path) -> None:
        api = Mock()
        api.sync_job_volume.return_value = Volume(
            type="bucket", source="user/jobs-artifacts", mount_path="/out", path="out-12345678", read_only=False
        )
        _parse_and_sync_job_volumes([f"{tmp_path}:/out:rw"], api=api, namespace="my-org")
        api.sync_job_volume.assert_called_once_with(str(tmp_path), "/out", read_only=False, namespace="my-org")

    def test_nonexistent_local_path(self) -> None:
        with pytest.raises(CLIError, match="not an existing local directory"):
            _parse_and_sync_job_volumes(["./nonexistent:/data"], api=Mock(), namespace=None)

    def test_local_file_not_a_dir(self, tmp_path: Path) -> None:
        file_path = tmp_path / "file.txt"
        file_path.write_text("content")
        with pytest.raises(CLIError, match="not an existing local directory"):
            _parse_and_sync_job_volumes([f"{file_path}:/data"], api=Mock(), namespace=None)

    def test_missing_mount_path(self, tmp_path: Path) -> None:
        with pytest.raises(CLIError, match="Missing mount path"):
            _parse_and_sync_job_volumes([str(tmp_path)], api=Mock(), namespace=None)


class TestDeriveJobVolumeName:
    """Unit tests for _derive_job_volume_name."""

    def test_stable_across_calls(self, tmp_path: Path) -> None:
        assert _derive_job_volume_name(tmp_path) == _derive_job_volume_name(tmp_path)

    def test_relative_and_absolute_paths_match(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        assert _derive_job_volume_name("./data") == _derive_job_volume_name(tmp_path / "data")

    def test_different_paths_differ(self, tmp_path: Path) -> None:
        # Same dirname, different parents
        (tmp_path / "a" / "data").mkdir(parents=True)
        (tmp_path / "b" / "data").mkdir(parents=True)
        name_a = _derive_job_volume_name(tmp_path / "a" / "data")
        name_b = _derive_job_volume_name(tmp_path / "b" / "data")
        assert name_a != name_b
        assert name_a.startswith("data-") and name_b.startswith("data-")


class TestVolume:
    """Unit tests for Volume dataclass and serialization."""

    def test_from_api_response_camel_case(self) -> None:
        vol = Volume(type="model", source="org/gpt2", mountPath="/data", readOnly=True)
        assert vol.type == "model"
        assert vol.source == "org/gpt2"
        assert vol.mount_path == "/data"
        assert vol.read_only is True

    def test_from_python_snake_case(self) -> None:
        vol = Volume(type="bucket", source="org/b", mount_path="/mnt")
        assert vol.mount_path == "/mnt"
        assert vol.read_only is None

    def test_read_only_false_preserved(self) -> None:
        vol = Volume(type="bucket", source="org/b", mountPath="/mnt", readOnly=False)
        assert vol.read_only is False

    def test_missing_mount_path_raises(self) -> None:
        with pytest.raises(KeyError):
            Volume(type="model", source="org/gpt2")

    def test_optional_fields(self) -> None:
        vol = Volume(type="model", source="org/gpt2", mountPath="/data", revision="v1.0", path="subdir")
        assert vol.revision == "v1.0"
        assert vol.path == "subdir"

    def test_serialize_in_job_spec(self) -> None:
        vols = [Volume(type="dataset", source="org/ds", mount_path="/data", read_only=True)]
        spec = _create_job_spec(
            image="python:3.12", command=["echo"], env=None, secrets=None, flavor=None, timeout=None, volumes=vols
        )
        assert len(spec["volumes"]) == 1
        assert spec["volumes"][0] == {"type": "dataset", "source": "org/ds", "mountPath": "/data", "readOnly": True}

    def test_serialize_no_volumes(self) -> None:
        spec = _create_job_spec(
            image="python:3.12", command=["echo"], env=None, secrets=None, flavor=None, timeout=None
        )
        assert "volumes" not in spec

    def test_serialize_optional_fields(self) -> None:
        vols = [Volume(type="model", source="org/gpt2", mount_path="/m", revision="main", path="subdir")]
        spec = _create_job_spec(
            image="img", command=["x"], env=None, secrets=None, flavor=None, timeout=None, volumes=vols
        )
        assert spec["volumes"][0]["revision"] == "main"
        assert spec["volumes"][0]["path"] == "subdir"

    @pytest.mark.parametrize(
        "expose, expose_public, expected",
        [
            (None, None, None),
            ([], [], None),
            ([8000], None, {"ports": [8000], "portsPublic": []}),
            ([8000, 8001], None, {"ports": [8000, 8001], "portsPublic": []}),
            # public ports are merged into `ports` (the server requires `portsPublic` to be a subset of `ports`)
            ([8000, 9000], [9000, 7000], {"ports": [8000, 9000, 7000], "portsPublic": [9000, 7000]}),
        ],
    )
    def test_serialize_expose(
        self, expose: list[int] | None, expose_public: list[int] | None, expected: dict | None
    ) -> None:
        spec = _create_job_spec(
            image="python:3.12",
            command=["echo"],
            env=None,
            secrets=None,
            flavor=None,
            timeout=None,
            expose=expose,
            expose_public=expose_public,
        )
        assert spec.get("expose") == expected

    @pytest.mark.parametrize(
        "network_group, network_aliases, expected",
        [
            (None, None, None),
            ("train", None, {"group": "train"}),
            ("train", [], {"group": "train"}),
            ("train", ["master", "worker"], {"group": "train", "aliases": ["master", "worker"]}),
        ],
    )
    def test_serialize_network(
        self, network_group: str | None, network_aliases: list[str] | None, expected: dict | None
    ) -> None:
        spec = _create_job_spec(
            image="python:3.12",
            command=["echo"],
            env=None,
            secrets=None,
            flavor=None,
            timeout=None,
            network_group=network_group,
            network_aliases=network_aliases,
        )
        assert spec.get("network") == expected

    def test_network_aliases_require_group(self) -> None:
        with pytest.raises(ValueError, match="network_aliases"):
            _create_job_spec(
                image="python:3.12",
                command=["echo"],
                env=None,
                secrets=None,
                flavor=None,
                timeout=None,
                network_aliases=["master"],
            )


class TestJobSpecTimeout:
    @pytest.mark.parametrize("timeout, expected", [(5400, 5400), ("5400", 5400), ("90m", 5400), ("1.5h", 5400)])
    def test_valid_timeout(self, timeout: int | str, expected: int) -> None:
        spec = _create_job_spec(image="img", command=["x"], env=None, secrets=None, flavor=None, timeout=timeout)
        assert spec["timeoutSeconds"] == expected

    def test_invalid_timeout_lists_valid_formats(self) -> None:
        with pytest.raises(ValueError, match=r"Could not parse timeout '1h30m'.*'90m'"):
            _create_job_spec(image="img", command=["x"], env=None, secrets=None, flavor=None, timeout="1h30m")

    def test_invalid_scheduling_timeout(self) -> None:
        with pytest.raises(ValueError, match=r"Could not parse scheduling_timeout '10min'"):
            _create_job_spec(
                image="img",
                command=["x"],
                env=None,
                secrets=None,
                flavor=None,
                timeout=None,
                scheduling_timeout="10min",
            )


class TestWebhooksCommand:
    def _make_webhook(self, **kwargs):
        from huggingface_hub.hf_api import WebhookInfo, WebhookWatchedItem

        defaults = dict(
            id="wh-abc123",
            url="https://example.com/hook",
            job=None,
            watched=[WebhookWatchedItem(type="model", name="bert-base-uncased")],
            domains=["repo"],
            secret=None,
            disabled=False,
        )
        return WebhookInfo(**{**defaults, **kwargs})

    def test_ls(self, runner: CliRunner) -> None:
        webhook = self._make_webhook()
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.list_webhooks.return_value = [webhook]
            result = runner.invoke(app, ["webhooks", "ls"])
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output

    def test_ls_json(self, runner: CliRunner) -> None:
        webhook = self._make_webhook()
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.list_webhooks.return_value = [webhook]
            result = runner.invoke(app, ["webhooks", "ls", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert isinstance(data, list)
        assert data[0]["id"] == "wh-abc123"

    def test_ls_quiet(self, runner: CliRunner) -> None:
        webhook = self._make_webhook()
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.list_webhooks.return_value = [webhook]
            result = runner.invoke(app, ["webhooks", "ls", "--format", "quiet"])
        assert result.exit_code == 0, result.output
        assert result.output.strip() == "wh-abc123"

    def test_ls_empty(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.list_webhooks.return_value = []
            result = runner.invoke(app, ["webhooks", "ls"])
        assert result.exit_code == 0, result.output
        assert "No results found" in result.output

    def test_info(self, runner: CliRunner) -> None:
        webhook = self._make_webhook()
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.get_webhook.return_value = webhook
            result = runner.invoke(app, ["webhooks", "info", "wh-abc123"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["id"] == "wh-abc123"
        api_cls.return_value.get_webhook.assert_called_once_with("wh-abc123")

    def test_create(self, runner: CliRunner) -> None:
        webhook = self._make_webhook()
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.create_webhook.return_value = webhook
            result = runner.invoke(
                app,
                ["webhooks", "create", "--url", "https://example.com/hook", "--watch", "model:bert-base-uncased"],
            )
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "created" in result.output.lower()
        from huggingface_hub.hf_api import WebhookWatchedItem

        api_cls.return_value.create_webhook.assert_called_once_with(
            url="https://example.com/hook",
            job_id=None,
            watched=[WebhookWatchedItem(type="model", name="bert-base-uncased")],
            domains=None,
            secret=None,
            secrets=None,
        )

    def test_create_with_domain_and_secret(self, runner: CliRunner) -> None:
        webhook = self._make_webhook()
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.create_webhook.return_value = webhook
            result = runner.invoke(
                app,
                [
                    "webhooks",
                    "create",
                    "--url",
                    "https://example.com/hook",
                    "--watch",
                    "org:HuggingFace",
                    "--domain",
                    "repo",
                    "--secret",
                    "mysecret",
                ],
            )
        assert result.exit_code == 0, result.output
        from huggingface_hub.hf_api import WebhookWatchedItem

        api_cls.return_value.create_webhook.assert_called_once_with(
            url="https://example.com/hook",
            job_id=None,
            watched=[WebhookWatchedItem(type="org", name="HuggingFace")],
            domains=["repo"],
            secret="mysecret",
            secrets=None,
        )

    def test_create_with_job_id(self, runner: CliRunner) -> None:
        webhook = self._make_webhook(url=None)
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.create_webhook.return_value = webhook
            result = runner.invoke(
                app,
                ["webhooks", "create", "--job-id", "687f911eaea852de79c4a50a", "--watch", "user:julien-c"],
            )
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "created" in result.output.lower()
        from huggingface_hub.hf_api import WebhookWatchedItem

        api_cls.return_value.create_webhook.assert_called_once_with(
            url=None,
            job_id="687f911eaea852de79c4a50a",
            watched=[WebhookWatchedItem(type="user", name="julien-c")],
            domains=None,
            secret=None,
            secrets=None,
        )

    def test_create_with_job_secrets(self, runner: CliRunner) -> None:
        webhook = self._make_webhook(url=None)
        with (
            patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls,
            patch.dict(os.environ, {"MY_SECRET": "s3cr3t"}),
        ):
            api_cls.return_value.create_webhook.return_value = webhook
            result = runner.invoke(
                app,
                [
                    "webhooks",
                    "create",
                    "--job-id",
                    "687f911eaea852de79c4a50a",
                    "--watch",
                    "bucket:my-org/my-bucket",
                    "--secrets",
                    "MY_SECRET",
                ],
            )
        assert result.exit_code == 0, result.output
        assert api_cls.return_value.create_webhook.call_args.kwargs["secrets"] == {"MY_SECRET": "s3cr3t"}

    def test_create_secrets_require_job_id(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            ["webhooks", "create", "--url", "https://example.com/hook", "--watch", "user:me", "--secrets", "A=b"],
        )
        assert result.exit_code != 0

    def test_create_url_and_job_id_mutually_exclusive(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            ["webhooks", "create", "--url", "https://example.com/hook", "--job-id", "some-job", "--watch", "user:me"],
        )
        assert result.exit_code != 0

    def test_create_requires_url_or_job_id(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            ["webhooks", "create", "--watch", "user:me"],
        )
        assert result.exit_code != 0

    def test_create_bad_watch_format(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            ["webhooks", "create", "--url", "https://example.com/hook", "--watch", "bad-format"],
        )
        assert result.exit_code != 0

    def test_create_bad_watch_type(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            ["webhooks", "create", "--url", "https://example.com/hook", "--watch", "badtype:name"],
        )
        assert result.exit_code != 0

    def test_update(self, runner: CliRunner) -> None:
        from huggingface_hub.hf_api import WebhookWatchedItem

        webhook = self._make_webhook(url="https://new.example.com/hook")
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.update_webhook.return_value = webhook
            result = runner.invoke(
                app,
                [
                    "webhooks",
                    "update",
                    "wh-abc123",
                    "--url",
                    "https://new.example.com/hook",
                    "--watch",
                    "user:me",
                    "--domain",
                    "repo",
                ],
            )
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "updated" in result.output.lower()
        api_cls.return_value.update_webhook.assert_called_once_with(
            "wh-abc123",
            url="https://new.example.com/hook",
            job_id=None,
            watched=[WebhookWatchedItem(type="user", name="me")],
            domains=["repo"],
            secret=None,
            secrets=None,
        )

    @pytest.mark.parametrize(
        "options",
        [
            ["--url", "https://example.com", "--domain", "repo"],
            ["--url", "https://example.com", "--watch", "user:me"],
            ["--watch", "user:me", "--domain", "repo"],
        ],
    )
    def test_update_requires_complete_configuration(self, runner: CliRunner, options: list[str]) -> None:
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            result = runner.invoke(app, ["webhooks", "update", "wh-abc123", *options])
        assert result.exit_code != 0
        api_cls.assert_not_called()

    def test_update_with_job_secrets(self, runner: CliRunner) -> None:
        webhook = self._make_webhook(url=None)
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.update_webhook.return_value = webhook
            result = runner.invoke(
                app,
                [
                    "webhooks",
                    "update",
                    "wh-abc123",
                    "--job-id",
                    "687f911eaea852de79c4a50a",
                    "--watch",
                    "user:me",
                    "--domain",
                    "repo",
                    "--secrets",
                    "A=b",
                ],
            )
        assert result.exit_code == 0, result.output
        kwargs = api_cls.return_value.update_webhook.call_args.kwargs
        assert kwargs["job_id"] == "687f911eaea852de79c4a50a"
        assert kwargs["secrets"] == {"A": "b"}

    def test_update_secrets_require_job_id(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            [
                "webhooks",
                "update",
                "wh-abc123",
                "--url",
                "https://example.com",
                "--watch",
                "user:me",
                "--domain",
                "repo",
                "--secrets",
                "A=b",
            ],
        )
        assert result.exit_code != 0

    def test_enable(self, runner: CliRunner) -> None:
        webhook = self._make_webhook(disabled=False)
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.enable_webhook.return_value = webhook
            result = runner.invoke(app, ["webhooks", "enable", "wh-abc123"])
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "enabled" in result.output.lower()
        api_cls.return_value.enable_webhook.assert_called_once_with("wh-abc123")

    def test_disable(self, runner: CliRunner) -> None:
        webhook = self._make_webhook(disabled=True)
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.disable_webhook.return_value = webhook
            result = runner.invoke(app, ["webhooks", "disable", "wh-abc123"])
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "disabled" in result.output.lower()
        api_cls.return_value.disable_webhook.assert_called_once_with("wh-abc123")

    def test_delete_with_yes(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.delete_webhook.return_value = None
            result = runner.invoke(app, ["webhooks", "delete", "wh-abc123", "--yes"])
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "deleted" in result.output.lower()
        api_cls.return_value.delete_webhook.assert_called_once_with("wh-abc123")

    def test_delete_confirm_yes(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            api_cls.return_value.delete_webhook.return_value = None
            result = runner.invoke(app, ["webhooks", "delete", "wh-abc123"], input="y\n")
        assert result.exit_code == 0, result.output
        assert "wh-abc123" in result.output
        assert "deleted" in result.output.lower()

    def test_delete_confirm_no(self, runner: CliRunner) -> None:
        with patch("huggingface_hub.cli.webhooks.get_hf_api") as api_cls:
            result = runner.invoke(app, ["webhooks", "delete", "wh-abc123"], input="n\n")
        assert result.exit_code != 0
        api_cls.return_value.delete_webhook.assert_not_called()


class TestSandboxCreateNetwork:
    def test_network_none_is_case_insensitive_and_shown(self, runner: CliRunner) -> None:
        result, sandbox_cls = TestSecretHygiene._create_sandbox(runner, "--network", "None", "--format", "human")
        assert result.exit_code == 0, result.output
        assert sandbox_cls.create.call_args.kwargs["network"] == "none"
        assert "network: none" in result.stdout

    def test_allowlist_is_shown(self, runner: CliRunner) -> None:
        result, sandbox_cls = TestSecretHygiene._create_sandbox(
            runner, "--network", "10.0.0.0/8, huggingface.co:443", "--format", "human"
        )
        assert result.exit_code == 0, result.output
        assert sandbox_cls.create.call_args.kwargs["network"] == {"allow": ["10.0.0.0/8", "huggingface.co:443"]}
        assert "network: 10.0.0.0/8,huggingface.co:443" in result.stdout


class TestSecretHygiene:
    """Test the warnings that steer secret material out of argv (shared options in `_cli_utils.py`)."""

    ARGV_WARNING = "shell history"

    @staticmethod
    def _create_sandbox(runner: CliRunner, *args: str, **kwargs) -> tuple[Result, Mock]:
        """Run `hf sandbox create` with the network mocked out; return the result and the `Sandbox` mock."""
        with (
            patch("huggingface_hub.cli.sandbox.Sandbox") as sandbox_cls,
            patch("huggingface_hub.cli.sandbox.SandboxPool"),
            patch("huggingface_hub.cli._cli_utils._get_extended_environ", return_value={"MY_SECRET": "from-env"}),
        ):
            sandbox_cls.create.return_value = Mock(id="sbx", image="python:3.12")
            result = runner.invoke(app, ["sandbox", "create", *args], **kwargs)
        return result, sandbox_cls

    def test_warns_on_inline_secret_value(self, runner: CliRunner) -> None:
        result, _ = self._create_sandbox(runner, "-s", "MY_SECRET=psswrd")
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING in result.stderr

    def test_warns_once_for_several_inline_secret_values(self, runner: CliRunner) -> None:
        result, _ = self._create_sandbox(runner, "-s", "A=1", "-s", "B=2", "-s", "C=3")
        assert result.exit_code == 0, result.output
        assert result.stderr.count(self.ARGV_WARNING) == 1

    def test_no_warning_for_bare_secret_name(self, runner: CliRunner) -> None:
        """The recommended form resolves the value from the environment, so nothing lands in argv."""
        result, sandbox_cls = self._create_sandbox(runner, "-s", "MY_SECRET")
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING not in result.stderr
        assert sandbox_cls.create.call_args.kwargs["secrets"] == {"MY_SECRET": "from-env"}

    def test_no_warning_for_secrets_file(self, runner: CliRunner, tmp_path: Path) -> None:
        secrets_file = tmp_path / "secrets.env"
        secrets_file.write_text("MY_SECRET=psswrd\n")
        secrets_file.chmod(0o600)
        result, _ = self._create_sandbox(runner, "--secrets-file", str(secrets_file))
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING not in result.stderr

    def test_no_warning_without_secret_flags(self, runner: CliRunner) -> None:
        result, _ = self._create_sandbox(runner, "-e", "LOG_LEVEL=debug")
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING not in result.stderr

    def test_quiet_keeps_the_warning_on_stderr(self, runner: CliRunner) -> None:
        result, _ = self._create_sandbox(runner, "-q", "-s", "MY_SECRET=psswrd")
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING in result.stderr

    def test_warns_on_inline_token(self, runner: CliRunner) -> None:
        result, _ = self._create_sandbox(runner, "--token", "hf_abcdef")
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING in result.stderr

    def test_no_token_warning_for_auth_login(self, runner: CliRunner) -> None:
        """`hf auth login --token` is the flow the warning points at, so it must stay silent."""
        with patch("huggingface_hub.cli.auth.login") as login_mock:
            result = runner.invoke(app, ["auth", "login", "--token", "hf_abcdef"])
        assert result.exit_code == 0, result.output
        assert self.ARGV_WARNING not in result.stderr
        login_mock.assert_called_once()

    def test_secrets_file_from_stdin(self, runner: CliRunner) -> None:
        result, sandbox_cls = self._create_sandbox(runner, "--secrets-file", "-", input="MY_SECRET=piped\n")
        assert result.exit_code == 0, result.output
        assert sandbox_cls.create.call_args.kwargs["secrets"] == {"MY_SECRET": "piped"}

    @pytest.mark.skipif(os.name != "posix", reason="File modes are POSIX-specific.")
    def test_warns_on_group_readable_secrets_file(self, runner: CliRunner, tmp_path: Path) -> None:
        secrets_file = tmp_path / "secrets.env"
        secrets_file.write_text("MY_SECRET=psswrd\n")
        secrets_file.chmod(0o644)
        result, _ = self._create_sandbox(runner, "--secrets-file", str(secrets_file))
        assert result.exit_code == 0, result.output
        assert "readable by other users (mode 644)" in result.stderr

    @pytest.mark.skipif(os.name != "posix", reason="File modes are POSIX-specific.")
    def test_warns_on_group_readable_env_file(self, runner: CliRunner, tmp_path: Path) -> None:
        env_file = tmp_path / "vars.env"
        env_file.write_text("LOG_LEVEL=debug\n")
        env_file.chmod(0o640)
        result, _ = self._create_sandbox(runner, "--env-file", str(env_file))
        assert result.exit_code == 0, result.output
        assert "readable by other users (mode 640)" in result.stderr

    def test_pool_rejects_secrets_with_a_reason(self, runner: CliRunner) -> None:
        result, _ = self._create_sandbox(runner, "--pool", "pool-ab12cd34ef56", "-s", "MY_SECRET")
        assert isinstance(result.exception, CLIError)
        assert "no encrypted-secrets channel" in str(result.exception)
        assert "--env" in str(result.exception)


class TestGlobalFormattingFlags:
    """Test the global --format / --json / -q flags handled in `_cli_utils.py`."""

    def test_help_shows_formatting_options_section(self, runner: CliRunner) -> None:
        """Modern leaf commands document the global formatting flags in a dedicated section."""
        result = runner.invoke(app, ["models", "ls", "--help"])
        assert result.exit_code == 0, result.output
        assert "Formatting options:" in result.output
        # Each flag is listed in the section.
        assert "--format" in result.output
        assert "--json" in result.output
        assert "--quiet" in result.output
        assert "--no-truncate" in result.output

    def test_help_skips_section_for_pass_through_command(self, runner: CliRunner) -> None:
        """Pass-through commands (e.g. `hf extensions exec`) don't show the section either."""
        result = runner.invoke(app, ["extensions", "exec", "--help"])
        assert result.exit_code == 0, result.output
        assert "Formatting options:" not in result.output


class TestJsonShorthand:
    """Test the hidden --json shorthand that rewrites to --format json."""

    @pytest.mark.production
    def test_json_flag_produces_json_output(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "--json", "--limit", "3"])
        assert result.exit_code == 0, result.output
        output = json.loads(result.stdout)
        assert isinstance(output, list)
        assert len(output) <= 3

    @pytest.mark.production
    def test_json_flag_equivalent_to_format_json(self, runner: CliRunner) -> None:
        result_json_flag = runner.invoke(app, ["models", "ls", "--json", "--limit", "3"])
        result_format_json = runner.invoke(app, ["models", "ls", "--format", "json", "--limit", "3"])
        assert result_json_flag.exit_code == 0
        assert result_format_json.exit_code == 0
        assert json.loads(result_json_flag.stdout) == json.loads(result_format_json.stdout)

    def test_json_and_format_mutually_exclusive(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["models", "ls", "--json", "--format", "table"])
        assert result.exit_code != 0
        assert "mutually exclusive" in result.output

    def test_json_on_command_without_format(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["download", "--json", DUMMY_MODEL_ID])
        assert result.exit_code != 0

    def test_json_not_rewritten_for_extensions_exec(self, runner: CliRunner) -> None:
        """--json must NOT be rewritten to --format json for `extensions exec` (pass-through to external binary)."""
        fake_path = Mock()
        fake_path.is_file.return_value = True
        with (
            patch("huggingface_hub.cli.extensions._resolve_installed_executable_path", return_value=fake_path),
            patch("huggingface_hub.cli.extensions._execute_extension_binary") as mock_exec,
        ):
            mock_exec.return_value = 0
            result = runner.invoke(app, ["extensions", "exec", "test", "--json"])
            assert result.exit_code == 0, result.output
            mock_exec.assert_called_once()
            passed_args = mock_exec.call_args[1].get("args") or mock_exec.call_args[0][1]
            assert "--json" in passed_args, f"Expected --json to be passed through, got {passed_args}"
            assert "--format" not in passed_args, f"--json was rewritten to --format: {passed_args}"


class TestRepoTypePrefix:
    """Test the repo type prefix shorthand that rewrites e.g. spaces/user/repo to user/repo --type space."""

    def test_spaces_prefix_on_download(self, runner: CliRunner) -> None:
        """spaces/user/repo should be rewritten to user/repo --type space."""
        with patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock:
            result = runner.invoke(app, ["download", "spaces/user/my-space"])
        assert result.exit_code == 0, result.output
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == "user/my-space"
        assert kwargs["repo_type"] == "space"

    def test_datasets_prefix_on_download(self, runner: CliRunner) -> None:
        """datasets/user/repo should be rewritten to user/repo --type dataset."""
        with patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock:
            result = runner.invoke(app, ["download", "datasets/user/my-dataset"])
        assert result.exit_code == 0, result.output
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == "user/my-dataset"
        assert kwargs["repo_type"] == "dataset"

    def test_models_prefix_on_download(self, runner: CliRunner) -> None:
        """models/user/repo should be rewritten to user/repo --type model."""
        with patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock:
            result = runner.invoke(app, ["download", "models/user/my-model"])
        assert result.exit_code == 0, result.output
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == "user/my-model"
        assert kwargs["repo_type"] == "model"

    def test_prefix_and_explicit_type_errors(self, runner: CliRunner) -> None:
        """Using both a prefix and --type should raise an error."""
        result = runner.invoke(app, ["download", "spaces/user/my-space", "--type", "dataset"])
        assert result.exit_code != 0
        assert "Ambiguous" in result.output

    def test_prefix_and_explicit_repo_type_errors(self, runner: CliRunner) -> None:
        """Using both a prefix and --repo-type should raise an error."""
        result = runner.invoke(app, ["download", "spaces/user/my-space", "--repo-type", "dataset"])
        assert result.exit_code != 0
        assert "Ambiguous" in result.output

    def test_no_prefix_unchanged(self, runner: CliRunner) -> None:
        """Normal repo IDs (without prefix) should work as before."""
        with patch("huggingface_hub.cli.download.snapshot_download", return_value="path") as snapshot_mock:
            result = runner.invoke(app, ["download", DUMMY_MODEL_ID])
        assert result.exit_code == 0, result.output
        kwargs = snapshot_mock.call_args.kwargs
        assert kwargs["repo_id"] == DUMMY_MODEL_ID
        assert kwargs["repo_type"] == "model"

    def test_prefix_on_nested_command(self, runner: CliRunner) -> None:
        """Prefix should work on nested subcommands like `repos settings`."""
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api_cls.return_value  # noqa: B018
            result = runner.invoke(app, ["repos", "settings", "spaces/user/my-space"])
        assert result.exit_code == 0, result.output
        api_cls.return_value.update_repo_settings.assert_called_once()
        kwargs = api_cls.return_value.update_repo_settings.call_args.kwargs
        assert kwargs["repo_id"] == "user/my-space"
        assert kwargs["repo_type"] == "space"

    def test_prefix_not_applied_on_command_without_type(self, runner: CliRunner) -> None:
        """Commands that don't accept --type should not be affected by the prefix."""
        # `models ls` doesn't have --type, so spaces/... should be treated as a literal argument.
        # This should fail because `spaces/foo/bar` is not a valid option for this command.
        result = runner.invoke(app, ["models", "ls", "--author", "spaces/foo/bar"])
        # Should not error with "Ambiguous" since there's no --type option on `models ls`
        assert "Ambiguous" not in (result.output or "")

    def test_filename_with_prefix_not_rewritten_on_download(self, runner: CliRunner) -> None:
        """A filename like models/weights/model.safetensors should NOT be mistaken for a prefixed repo ID."""
        with patch("huggingface_hub.cli.download.hf_hub_download", return_value="path") as download_mock:
            result = runner.invoke(app, ["download", DUMMY_MODEL_ID, "models/weights/model.safetensors"])
        assert result.exit_code == 0, result.output
        kwargs = download_mock.call_args.kwargs
        assert kwargs["repo_id"] == DUMMY_MODEL_ID
        assert kwargs["filename"] == "models/weights/model.safetensors"
        assert kwargs["repo_type"] == "model"

    def test_prefix_on_duplicate_from_id(self, runner: CliRunner) -> None:
        """spaces/user/repo should be rewritten for `repos duplicate` (from_id param)."""
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            api_cls.return_value.duplicate_repo.return_value = type(
                "RepoUrl",
                (),
                {
                    "repo_id": "user/my-space-copy",
                    "files_copy_pending": False,
                    "__str__": lambda s: "https://hf.co/user/my-space-copy",
                },
            )()
            result = runner.invoke(app, ["repos", "duplicate", "spaces/user/my-space"])
        assert result.exit_code == 0, result.output
        kwargs = api_cls.return_value.duplicate_repo.call_args.kwargs
        assert kwargs["from_id"] == "user/my-space"
        assert kwargs["repo_type"] == "space"

    def test_prefix_on_move_both_args(self, runner: CliRunner) -> None:
        """spaces/ prefix should be rewritten for both from_id and to_id in `repos move`."""
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            result = runner.invoke(app, ["repos", "move", "spaces/user/old-space", "spaces/user/new-space"])
        assert result.exit_code == 0, result.output
        kwargs = api_cls.return_value.move_repo.call_args.kwargs
        assert kwargs["from_id"] == "user/old-space"
        assert kwargs["to_id"] == "user/new-space"
        assert kwargs["repo_type"] == "space"

    def test_prefix_on_move_only_from_id(self, runner: CliRunner) -> None:
        """Prefix on only one of the two positional args should still work."""
        with patch("huggingface_hub.cli.repos.get_hf_api") as api_cls:
            result = runner.invoke(app, ["repos", "move", "spaces/user/old-space", "user/new-space"])
        assert result.exit_code == 0, result.output
        kwargs = api_cls.return_value.move_repo.call_args.kwargs
        assert kwargs["from_id"] == "user/old-space"
        assert kwargs["to_id"] == "user/new-space"
        assert kwargs["repo_type"] == "space"

    def test_conflicting_prefixes_error(self, runner: CliRunner) -> None:
        """Conflicting prefixes on two args should raise an error."""
        result = runner.invoke(app, ["repos", "move", "spaces/user/repo", "datasets/user/repo"])
        assert result.exit_code != 0
        assert "Conflicting" in result.output


class TestSkillGeneration:
    """Tests for SKILL.md generation (build_skill_md and helpers)."""

    def test_build_skill_md_has_expected_structure(self) -> None:
        md = build_skill_md()
        assert md.startswith("---\nname: hf-cli")
        assert "## Commands" in md
        assert "## Golden paths" in md
        assert "Share an agent session trace" in md
        assert "Run `hf <command> --help` before using a command for the first time" in md

    def test_build_skill_md_lists_subcommands_per_group(self) -> None:
        """Nested groups like `hf repos tag` should be expanded to leaf commands, with aliases."""
        md = build_skill_md()
        repos_line = [line for line in md.splitlines() if line.startswith("- `hf repos`")][0]
        assert "`tag create`" in repos_line
        assert "`branch create`" in repos_line
        assert "`list (ls)`" in repos_line

    def test_build_skill_md_shows_top_level_signatures(self) -> None:
        md = build_skill_md()
        assert "- `hf upload REPO_ID [LOCAL_PATH] [PATH_IN_REPO]`" in md
        assert "--include" not in md.split("## Golden paths")[0]

    def test_collect_leaf_commands_finds_deeply_nested(self) -> None:
        from click import Context, Group

        from huggingface_hub.cli.hf import app
        from huggingface_hub.cli.skills import _collect_leaf_commands

        click_app = app
        ctx = Context(click_app, info_name="hf")
        jobs_group = click_app.get_command(ctx, "jobs")
        assert isinstance(jobs_group, Group)
        leaves = _collect_leaf_commands(jobs_group, ctx, ["jobs"])
        leaf_paths = [" ".join(path) for path, _, _ in leaves]
        assert any("jobs scheduled run" in p for p in leaf_paths)
        assert any("jobs uv run" in p for p in leaf_paths)


class TestSkillsHfCliCLI:
    def test_add_and_update_generate_skill_locally(self, runner: CliRunner, tmp_path: Path) -> None:
        """The default `hf-cli` skill is generated locally from the installed CLI (no marketplace download)."""
        dest = tmp_path / "managed-skills"
        skill_file = dest / "hf-cli" / "SKILL.md"

        runner.invoke(app, ["skills", "add", "--dest", str(dest)])
        assert skill_file.read_text(encoding="utf-8") == build_skill_md()

        skill_file.write_text("stale content")
        runner.invoke(app, ["skills", "update", "--dest", str(dest)])
        assert skill_file.read_text(encoding="utf-8") == build_skill_md()

    def test_local_add_and_update_hint_global(
        self, runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(constants, "AGENTS_SKILLS_GLOBAL_PATH", tmp_path / "global/.agents/skills")
        monkeypatch.setattr(constants, "CLAUDE_SKILLS_GLOBAL_PATH", tmp_path / "global/.claude/skills")
        monkeypatch.setattr(constants, "AGENTS_SKILLS_LOCAL_PATH", tmp_path / "local/.agents/skills")
        monkeypatch.setattr(constants, "CLAUDE_SKILLS_LOCAL_PATH", tmp_path / "local/.claude/skills")

        result = runner.invoke(app, ["skills", "add"])
        assert result.exit_code == 0, result.output
        assert "hf skills add hf-cli --global" in result.stderr

        result = runner.invoke(app, ["skills", "update"])
        assert result.exit_code == 0, result.output
        assert "hf skills update --global" in result.stderr

        result = runner.invoke(app, ["skills", "add", "--global"])
        assert result.exit_code == 0, result.output
        assert "--global" not in result.stderr

    def test_skills_flag_prints_the_skill(self, runner: CliRunner) -> None:
        """`hf --skills` is a top-level alias for `hf skills preview`."""
        result = runner.invoke(app, ["--skills"])
        assert result.exit_code == 0, result.output
        assert result.stdout == build_skill_md() + "\n"

    def test_skills_flag_available_top_level_only(self, runner: CliRunner) -> None:
        """The alias is a top-level flag: commands and subgroups must not accept it."""
        for args in (["skills", "preview", "--skills"], ["repos", "--skills"]):
            result = runner.invoke(app, args)
            assert result.exit_code != 0, args
            assert "--skills" in result.output, args


class TestSkillUpdateCheck:
    """The daily `hf-cli` skill check only prints hints, it never installs nor updates."""

    @pytest.fixture(autouse=True)
    def isolated_skills_dirs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(constants, "AGENTS_SKILLS_GLOBAL_PATH", tmp_path / "global/.agents/skills")
        monkeypatch.setattr(constants, "CLAUDE_SKILLS_GLOBAL_PATH", tmp_path / "global/.claude/skills")
        monkeypatch.setattr(constants, "AGENTS_SKILLS_LOCAL_PATH", tmp_path / "local/.agents/skills")
        monkeypatch.setattr(constants, "CLAUDE_SKILLS_LOCAL_PATH", tmp_path / "local/.claude/skills")
        monkeypatch.setattr(constants, "CHECK_FOR_SKILL_UPDATE_DONE_PATH", str(tmp_path / ".check_done"))
        monkeypatch.setattr(constants, "HF_HUB_DISABLE_UPDATE_CHECK", False)

    def _write_global_skill(self, tmp_path: Path, content: str) -> Path:
        skill_dir = tmp_path / "global/.agents/skills/hf-cli"
        skill_dir.mkdir(parents=True)
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(content, encoding="utf-8")
        return skill_file

    def test_hints_to_add_when_not_installed(self, capsys: pytest.CaptureFixture) -> None:
        with patch.object(_skills, "__version__", "1.0.0"):
            _skills.check_skill_update()
        assert "hf skills add -g" in capsys.readouterr().err

    def test_hints_to_update_when_generated_by_another_version(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        self._write_global_skill(tmp_path, "Generated with `huggingface_hub v0.0.1`.")
        _skills.check_skill_update()
        assert "hf skills update hf-cli -g" in capsys.readouterr().err

    def test_silent_when_up_to_date_and_throttled_afterwards(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        skill_file = self._write_global_skill(tmp_path, build_skill_md())
        _skills.check_skill_update()
        assert capsys.readouterr().err == ""

        # Checked less than 24 hours ago: stays silent even though the skill is now outdated.
        skill_file.write_text("Generated with `huggingface_hub v0.0.1`.", encoding="utf-8")
        _skills.check_skill_update()
        assert capsys.readouterr().err == ""

    @pytest.mark.parametrize(
        "argv, expected_call_count",
        [
            (["hf", "version"], 1),
            (["hf", "skills", "add"], 0),  # the user is already managing skills
            (["hf", "--skills"], 0),  # `hf --skills` is an alias for `hf skills preview`
            (["hf", "update"], 0),  # `hf update` handles the skill itself
        ],
    )
    def test_skipped_for_skills_and_update_commands(self, argv: list[str], expected_call_count: int) -> None:
        with (
            patch.object(sys, "argv", argv),
            patch("huggingface_hub.cli.hf.logging"),
            patch("huggingface_hub.cli.hf.check_cli_update"),
            patch("huggingface_hub.cli.hf.app"),
            patch("huggingface_hub.cli.hf.check_skill_update") as mock_check,
        ):
            hf_main()
        assert mock_check.call_count == expected_call_count


class TestUpdateSkillOptOut:
    """`hf update` must not silently reinstall the `hf-cli` skill for users who opted out."""

    @pytest.fixture(autouse=True)
    def isolated_skills_dirs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(constants, "AGENTS_SKILLS_GLOBAL_PATH", tmp_path / ".agents/skills")
        monkeypatch.setattr(constants, "CLAUDE_SKILLS_GLOBAL_PATH", tmp_path / ".claude/skills")

    @contextmanager
    def _mocked_update(self) -> Generator[Mock, None, None]:
        with (
            patch("huggingface_hub.cli.system._fetch_latest_pypi_version", return_value="99.0.0"),
            patch("huggingface_hub.cli.system.subprocess.call", return_value=0),
            # `hf update` refuses to self-update a pip install on Windows: pretend we're not on Windows.
            patch("huggingface_hub.cli.system.sys.platform", "linux"),
            patch("huggingface_hub.cli.system.run_update", return_value=0) as mock_run_update,
        ):
            yield mock_run_update

    def test_excludes_skill_when_not_installed(self) -> None:
        with self._mocked_update() as mock_run_update:
            system.update()
        mock_run_update.assert_called_once_with(exclude_skill=True)

    def test_keeps_skill_when_installed(self, tmp_path: Path) -> None:
        (tmp_path / ".agents/skills/hf-cli").mkdir(parents=True)
        with self._mocked_update() as mock_run_update:
            system.update()
        mock_run_update.assert_called_once_with(exclude_skill=False)

    def test_installer_command_passes_the_flag(self) -> None:
        flag = "-ExcludeSkill" if os.name == "nt" else "--exclude-skill"
        with patch("huggingface_hub.cli._cli_utils.installation_method", return_value="hf_installer"):
            assert flag in _get_huggingface_hub_update_command(exclude_skill=True)[-1]
            assert flag not in _get_huggingface_hub_update_command(exclude_skill=False)[-1]


@pytest.mark.xet
class TestSkillsMarketplaceCLI:
    @pytest.mark.production
    def test_add_installs_marketplace_skill_to_dest(self, runner: CliRunner, tmp_path: Path) -> None:
        dest = tmp_path / "managed-skills"

        result = runner.invoke(app, ["skills", "add", "huggingface-gradio", "--dest", str(dest)])

        assert result.exit_code == 0, result.output
        skill_dir = dest / "huggingface-gradio"
        assert "Installed 'huggingface-gradio'" in result.stdout
        assert skill_dir.joinpath("SKILL.md").is_file()
        assert skill_dir.joinpath(".hf-skill-manifest.json").is_file()

    @pytest.mark.production
    def test_update_checks_remote_revision_for_installed_skill(self, runner: CliRunner, tmp_path: Path) -> None:
        dest = tmp_path / "managed-skills"
        add_result = runner.invoke(app, ["skills", "add", "huggingface-gradio", "--dest", str(dest)])
        assert add_result.exit_code == 0, add_result.output

        result = runner.invoke(app, ["skills", "update", "--dest", str(dest)])

        assert result.exit_code == 0, result.output
        skill_dir = dest / "huggingface-gradio"
        assert skill_dir.joinpath("SKILL.md").is_file()
        assert skill_dir.joinpath(".hf-skill-manifest.json").is_file()
        # Live marketplace content can change between the add and update calls.
        assert any(
            status in result.stdout
            for status in (
                "huggingface-gradio: up_to_date",
                "huggingface-gradio: updated",
            )
        ), result.stdout


class _FakeGitHubSession:
    """Session double that records requested URLs and serves canned responses.

    Patterns are matched as substrings of the URL; anything unmatched 404s.
    """

    def __init__(self, responses: dict[str, httpx2.Response] | None = None) -> None:
        self.urls: list[str] = []
        self.responses = responses or {}

    def request(self, method: str, url: str, **kwargs) -> httpx2.Response:
        self.urls.append(url)
        response = next((r for pattern, r in self.responses.items() if pattern in url), httpx2.Response(404))
        response.request = httpx2.Request(method, url)
        return response

    def __getattr__(self, method: str):
        # `.get()`, `.head()`, ... are recorded too: a quota assertion must not pass merely because
        # the code under test reached GitHub without going through `request()`.
        return lambda url, **kwargs: self.request(method.upper(), url, **kwargs)

    @property
    def api_urls(self) -> list[str]:
        """Requests that count against the unauthenticated REST API quota."""
        return [url for url in self.urls if url.startswith("https://api.github.com/")]


def _fake_install_extension(root: Path, *short_names: str) -> None:
    """Write a manifest for each name, as if the extension had been installed."""
    for short_name in short_names:
        extensions.ExtensionManifest(
            owner="huggingface",
            repo=f"hf-{short_name}",
            repo_id=f"huggingface/hf-{short_name}",
            short_name=short_name,
            executable_path=str(root / f"hf-{short_name}" / f"hf-{short_name}"),
            type="binary",
            installed_at=datetime.now(timezone.utc),
        ).save(root / f"hf-{short_name}")


BINARY_URL = "raw.githubusercontent.com/huggingface/hf-demo/HEAD/hf-demo"
REPO_PAGE_URL = "https://github.com/huggingface/hf-demo"
REFS_URL = "https://github.com/huggingface/hf-demo.git/info/refs"


class TestExtensionsGitHubAccess:
    """GitHub is reached without a token, so requests must stay off the metered REST API."""

    @pytest.fixture
    def github(self, tmp_path: Path) -> Generator[_FakeGitHubSession, None, None]:
        session = _FakeGitHubSession()
        with (
            patch.object(extensions, "get_session", return_value=session),
            patch.object(extensions, "EXTENSIONS_ROOT", tmp_path),
        ):
            yield session

    def test_unknown_command_spends_no_api_quota(self, github: _FakeGitHubSession) -> None:
        # Every mistyped `hf <command>` probes for an official extension, so this path must be free.
        assert extensions.dispatch_unknown_top_level_extension(["jbos"], {"jobs", "repos"}) is None
        assert github.api_urls == []

    @pytest.mark.parametrize(
        "about, expected_description",
        [
            ("A demo extension - huggingface/hf-demo", "A demo extension"),
            # Empty About field: GitHub renders boilerplate, which must not be taken as a description.
            ("Contribute to huggingface/hf-demo development by creating an account on GitHub.", None),
        ],
    )
    @pytest.mark.skipif(os.name == "nt", reason="Shell-script extensions are not supported on Windows.")
    def test_install_uses_head_refs_and_no_api_call(
        self, github: _FakeGitHubSession, about: str, expected_description: str | None
    ) -> None:
        # Shell-script extensions ship neither manifest.json nor pyproject.toml, so the repo's "About"
        # field is their only description. It is served by github.com, off the REST API quota.
        github.responses = {
            BINARY_URL: httpx2.Response(200, content=b"#!/bin/sh"),
            REFS_URL: httpx2.Response(200, text=f"{'a' * 40} HEAD\x00symref=HEAD:refs/heads/main\n"),
            REPO_PAGE_URL: httpx2.Response(200, text=f'<meta name="description" content="{about}">'),
        }
        manifest = extensions._install_extension(owner="huggingface", repo_name="hf-demo", short_name="demo")

        assert manifest.type == "binary"
        assert manifest.commit_sha == "a" * 40
        assert manifest.description == expected_description
        # The default branch is addressed as `HEAD`, so no `GET /repos/{owner}/{repo}` lookup is needed.
        assert github.api_urls == []
        raw_prefix = "https://raw.githubusercontent.com/huggingface/hf-demo/"
        raw_urls = [url for url in github.urls if url.startswith(raw_prefix)]
        assert raw_urls and all(url.removeprefix(raw_prefix).startswith("HEAD/") for url in raw_urls)

    @pytest.mark.skipif(os.name == "nt", reason="Shell-script extensions are not supported on Windows.")
    def test_install_completes_when_the_commit_lookup_is_rate_limited(self, github: _FakeGitHubSession) -> None:
        # The extension itself comes from the CDN, so only the optional version marker is lost.
        github.responses = {
            BINARY_URL: httpx2.Response(200, content=b"#!/bin/sh"),
            "HEAD/manifest.json": httpx2.Response(200, json={"description": "Demo extension"}),
            REFS_URL: httpx2.Response(429, headers={"retry-after": "60"}),
        }
        manifest = extensions._install_extension(owner="huggingface", repo_name="hf-demo", short_name="demo")

        assert manifest.commit_sha is None
        assert manifest.description == "Demo extension"
        assert Path(manifest.executable_path).is_file()

    def test_unreachable_github_is_not_reported_as_a_missing_repo(
        self, github: _FakeGitHubSession, runner: CliRunner
    ) -> None:
        # Only a 404 means "missing"; anything else must not escape as a raw httpx2 traceback either.
        github.responses = {REPO_PAGE_URL: httpx2.Response(500)}
        result = runner.invoke(app, ["extensions", "install", "huggingface/hf-demo"])

        assert isinstance(result.exception, CLIError)
        assert "Could not reach GitHub" in str(result.exception)
        assert github.api_urls == []

    def test_update_stops_on_rate_limit_instead_of_warning_per_extension(
        self, github: _FakeGitHubSession, runner: CliRunner, tmp_path: Path
    ) -> None:
        _fake_install_extension(tmp_path, "one", "two")
        # A secondary limit: GitHub asks for a back-off and rides the *primary* window's reset
        # timestamp alongside it, on a quota that is not exhausted. The back-off is what applies.
        github.responses = {
            ".git/info/refs": httpx2.Response(
                429,
                headers={"x-ratelimit-remaining": "53", "x-ratelimit-reset": "1786500000", "retry-after": "60"},
            )
        }
        result = runner.invoke(app, ["extensions", "update"])

        assert isinstance(result.exception, CLIError)
        assert "rate limit exceeded" in str(result.exception)
        assert "Retry in 60s." in str(result.exception)
        assert "It resets at" not in str(result.exception)
        # Bailed out on the first extension rather than repeating the failure for every one of them.
        assert len(github.urls) == 1


class TestCollectionsCommand:
    @staticmethod
    def _make_collection(slug: str = "org/my-collection-123") -> object:
        from huggingface_hub.hf_api import Collection

        return Collection(
            slug=slug,
            title="My Collection",
            owner={"name": "org"},
            items=[
                {
                    "_id": "item-1",
                    "id": "org/model-a",
                    "type": "model",
                    "position": 0,
                }
            ],
            lastUpdated="2026-11-10T12:00:00.000Z",
            position=0,
            private=False,
            theme="green",
            upvotes=5,
            description="Sample collection",
        )

    def test_ls_human_omits_items_column_and_shows_hint(self, runner: CliRunner) -> None:
        mock_api = Mock()
        mock_api.list_collections.return_value = [self._make_collection()]

        with patch("huggingface_hub.cli.collections.get_hf_api", return_value=mock_api):
            result = runner.invoke(app, ["collections", "ls", "--format", "human"])

        assert result.exit_code == 0, result.output
        assert "ITEMS" not in result.stdout
        assert "item_object_id" not in result.stdout
        assert "My Collection" in result.stdout
        assert "hf collections info <slug>" in result.stderr

    def test_ls_agent_omits_items_column_and_shows_hint(self, runner: CliRunner) -> None:
        mock_api = Mock()
        mock_api.list_collections.return_value = [self._make_collection()]

        with patch("huggingface_hub.cli.collections.get_hf_api", return_value=mock_api):
            result = runner.invoke(app, ["collections", "ls", "--format", "agent"])

        assert result.exit_code == 0, result.output
        header_line = result.stdout.splitlines()[0]
        assert "items" not in header_line.split("\t")
        assert "item_object_id" not in result.stdout
        assert "hf collections info <slug>" in result.stderr

    def test_ls_json_preserves_items(self, runner: CliRunner) -> None:
        mock_api = Mock()
        mock_api.list_collections.return_value = [self._make_collection()]

        with patch("huggingface_hub.cli.collections.get_hf_api", return_value=mock_api):
            result = runner.invoke(app, ["collections", "ls", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert len(payload) == 1
        assert payload[0]["slug"] == "org/my-collection-123"
        assert len(payload[0]["items"]) == 1
        assert payload[0]["items"][0]["item_id"] == "org/model-a"

    def test_ls_quiet_prints_slug_only(self, runner: CliRunner) -> None:
        mock_api = Mock()
        mock_api.list_collections.return_value = [self._make_collection()]

        with patch("huggingface_hub.cli.collections.get_hf_api", return_value=mock_api):
            result = runner.invoke(app, ["collections", "ls", "--format", "quiet"])

        assert result.exit_code == 0, result.output
        assert result.stdout.strip() == "org/my-collection-123"
        assert result.stderr == ""

    def test_ls_empty_has_no_hint(self, runner: CliRunner) -> None:
        mock_api = Mock()
        mock_api.list_collections.return_value = []

        with patch("huggingface_hub.cli.collections.get_hf_api", return_value=mock_api):
            result = runner.invoke(app, ["collections", "ls", "--format", "human"])

        assert result.exit_code == 0, result.output
        assert "No results found." in result.stdout
        assert result.stderr == ""
