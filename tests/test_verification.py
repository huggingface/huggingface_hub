import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import huggingface_hub.utils._verification as verification_module
from huggingface_hub.hf_api import HfApi, RepoFile, RepoFolder
from huggingface_hub.utils._verification import (
    HashAlgo,
    _resolve_commit_hash_from_cache,
    collect_local_files,
    compute_file_hash,
    resolve_local_root,
    verify_maps,
)
from huggingface_hub.utils.sha import git_hash


def _write(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_collect_local_files_lists_all(tmp_path: Path) -> None:
    base = tmp_path
    (_ := base / "a" / "b.txt").parent.mkdir(parents=True, exist_ok=True)
    (base / "a" / "b.txt").write_text("x")
    (base / "c.bin").write_bytes(b"y")

    mapping = collect_local_files(base)
    assert mapping["a/b.txt"].read_text() == "x"
    assert mapping["c.bin"].read_bytes() == b"y"


def test_collect_local_files_skips_local_dir_metadata(tmp_path: Path) -> None:
    # `hf download --local-dir` writes its metadata under `.cache/huggingface/`; it is never part of the repo
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (tmp_path / ".cache" / "huggingface" / ".gitignore").write_text("*")
    (tmp_path / ".cache" / "huggingface" / "CACHEDIR.TAG").write_text("tag")
    (tmp_path / ".cache" / "huggingface" / "download" / "config.json.metadata").write_text("meta")
    (tmp_path / ".cache" / "other.txt").write_text("kept")

    assert sorted(collect_local_files(tmp_path)) == [".cache/other.txt", "config.json"]


@pytest.mark.parametrize(
    "algorithm,data,expected_fn",
    [
        ("sha256", b"hello", lambda d: hashlib.sha256(d).hexdigest()),
        ("git-sha1", b"hello", lambda d: git_hash(d)),
    ],
)
def test_compute_file_hash_algorithms(tmp_path: Path, algorithm: HashAlgo, data: bytes, expected_fn) -> None:
    fp = tmp_path / "x.bin"
    _write(fp, data)

    actual = compute_file_hash(fp, algorithm)
    assert actual == expected_fn(data)


def test_compute_file_hash_git_sha1_computes_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fp = tmp_path / "x.txt"
    data = b"cached!"
    _write(fp, data)

    calls = {"count": 0}

    def fake_git_hash(b: bytes) -> str:
        calls["count"] += 1
        return git_hash(b)

    monkeypatch.setattr(verification_module, "git_hash", fake_git_hash, raising=False)

    h1 = compute_file_hash(fp, "git-sha1")
    h2 = compute_file_hash(fp, "git-sha1")

    assert h1 == h2 == git_hash(data)
    # Each call computes the hash independently (no cache)
    assert calls["count"] == 2


def test_resolve_local_root_cache_single_snapshot(tmp_path: Path) -> None:
    cache_dir = tmp_path
    storage = cache_dir / "models--user--model"
    (storage / "blobs").mkdir(parents=True)
    commit = "a" * 40
    snapshot = storage / "snapshots" / commit
    snapshot.mkdir(parents=True)
    _write(snapshot / "config.json", b"{}")
    _write(snapshot / "nested" / "file.txt", b"hello")

    root, resolved_revision = resolve_local_root(
        repo_id="user/model", repo_type="model", revision=commit, cache_dir=cache_dir, local_dir=None
    )
    assert resolved_revision == commit
    mapping = collect_local_files(root)
    assert sorted(mapping.keys()) == ["config.json", "nested/file.txt"]


def test_verify_maps_success_local_dir(tmp_path: Path) -> None:
    # local
    loc = tmp_path / "loc"
    _write(loc / "a.txt", b"aa")
    _write(loc / "b.txt", b"bb")
    local_by_path = collect_local_files(loc)

    # remote entries (non-LFS for a.txt; LFS for b.txt)
    remote_by_path = {
        "a.txt": SimpleNamespace(path="a.txt", blob_id=git_hash(b"aa"), lfs=None),
        "b.txt": SimpleNamespace(
            path="b.txt",
            blob_id="unused",
            lfs={"sha256": hashlib.sha256(b"bb").hexdigest()},
        ),
    }
    res = verify_maps(
        remote_by_path=remote_by_path,
        local_by_path=local_by_path,
        revision="abc",
        verified_path=loc,
    )
    assert res.checked_count == 2
    assert res.mismatches == []
    assert res.missing_paths == []
    assert res.extra_paths == []
    assert res.verified_path == loc


def test_verify_maps_ignores_os_helper_files(tmp_path: Path) -> None:
    for path in ("a.txt", "._a.txt", "sub/._b.bin", "sub/.DS_Store", "_kept.txt", "._in_repo"):
        _write(tmp_path / path, b"aa")

    remote_by_path = {
        path: SimpleNamespace(path=path, blob_id=git_hash(b"aa"), lfs=None) for path in ("a.txt", "._in_repo")
    }
    res = verify_maps(
        remote_by_path=remote_by_path,
        local_by_path=collect_local_files(tmp_path),
        revision="abc",
        verified_path=tmp_path,
    )
    assert res.extra_paths == ["_kept.txt"]
    assert res.missing_paths == []
    assert res.checked_count == 2


def test_verify_maps_checks_tracked_os_helper_files(tmp_path: Path) -> None:
    _write(tmp_path / "._checksum", b"corrupted")

    remote_by_path = {
        path: SimpleNamespace(path=path, blob_id=git_hash(b"aa"), lfs=None) for path in ("._checksum", "sub/.DS_Store")
    }
    res = verify_maps(
        remote_by_path=remote_by_path,
        local_by_path=collect_local_files(tmp_path),
        revision="abc",
        verified_path=tmp_path,
    )
    assert res.missing_paths == ["sub/.DS_Store"]
    assert [mismatch["path"] for mismatch in res.mismatches] == ["._checksum"]


def test_verify_maps_reports_mismatch(tmp_path: Path) -> None:
    loc = tmp_path / "loc2"
    loc.mkdir()
    _write(loc / "a.txt", b"wrong")
    local_by_path = collect_local_files(loc)
    remote_by_path = {"a.txt": SimpleNamespace(path="a.txt", blob_id=git_hash(b"right"), lfs=None)}
    res = verify_maps(
        remote_by_path=remote_by_path,
        local_by_path=local_by_path,
        revision="r",
        verified_path=loc,
    )
    assert len(res.mismatches) == 1
    m = res.mismatches[0]
    assert m["path"] == "a.txt" and m["algorithm"] == "git-sha1"
    assert res.verified_path == loc


def test_verify_maps_sha256_repo(tmp_path: Path) -> None:
    _write(tmp_path / "a.txt", b"aa")
    _write(tmp_path / "b.txt", b"wrong")
    remote_by_path = {
        "a.txt": SimpleNamespace(path="a.txt", blob_id=hashlib.sha256(b"blob 2\0aa").hexdigest(), lfs=None),
        "b.txt": SimpleNamespace(path="b.txt", blob_id=hashlib.sha256(b"blob 5\0right").hexdigest(), lfs=None),
    }
    res = verify_maps(
        remote_by_path=remote_by_path,
        local_by_path=collect_local_files(tmp_path),
        revision="r",
        verified_path=tmp_path,
    )
    assert [(m["path"], m["algorithm"]) for m in res.mismatches] == [("b.txt", "git-sha256")]


def test_resolve_commit_hash_from_cache_sha256_revision(tmp_path: Path) -> None:
    revision = "a" * 64
    assert _resolve_commit_hash_from_cache(tmp_path, revision) == revision


def test_api_verify_repo_checksums_cache_mode(tmp_path: Path) -> None:
    # minimal dummy cache structure
    cache_dir = tmp_path
    commit = "b" * 40
    storage = cache_dir / "models--user--model"
    snapshot = storage / "snapshots" / commit
    snapshot.mkdir(parents=True)
    content = b"hello-world"
    _write(snapshot / "file.txt", content)

    with patch.object(
        HfApi,
        "list_repo_tree",
        return_value=[RepoFile(path="file.txt", oid=git_hash(content), size=len(content), lfs=None)],
    ):
        res = HfApi().verify_repo_checksums(
            repo_id="user/model", repo_type="model", revision=commit, cache_dir=cache_dir, token=None
        )
        assert res.revision == commit and res.checked_count == 1 and not res.mismatches


def test_api_verify_repo_checksums_ignores_folders(tmp_path: Path) -> None:
    """Test that folders returned by list_repo_tree are ignored and not reported as missing files.

    Regression test for https://github.com/huggingface/huggingface_hub/issues/3706
    """
    cache_dir = tmp_path
    commit = "c" * 40
    storage = cache_dir / "models--user--model"
    snapshot = storage / "snapshots" / commit
    snapshot.mkdir(parents=True)

    # Create files inside a nested folder structure
    content = b"file content"
    _write(snapshot / "subdir" / "file.txt", content)

    # Mock list_repo_tree to return both a folder and a file (as the real API does)
    def mock_list_repo_tree(*args, **kwargs):
        # The real API returns RepoFolder for directories and RepoFile for files
        yield RepoFolder(path="subdir", oid="tree-oid-123")
        yield RepoFile(path="subdir/file.txt", oid=git_hash(content), size=len(content), lfs=None)

    with patch.object(HfApi, "list_repo_tree", mock_list_repo_tree):
        res = HfApi().verify_repo_checksums(
            repo_id="user/model", repo_type="model", revision=commit, cache_dir=cache_dir, token=None
        )
        # The folder should NOT be in missing_paths
        assert "subdir" not in res.missing_paths
        assert res.checked_count == 1
        assert res.mismatches == []
        assert res.missing_paths == []
        assert res.extra_paths == []
