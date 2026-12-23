# Copyright 2022-present, the HuggingFace Inc. team.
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
"""Contains utilities to manage the HF cache directory."""

import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR
from typing import Literal

from huggingface_hub.errors import CacheNotFound, CorruptedCacheException

from ..constants import HF_HUB_CACHE, REPO_TYPES_MAPPING
from . import _shared_blobs, logging
from ._parsing import format_timesince
from ._terminal import tabulate


logger = logging.get_logger(__name__)

REPO_TYPE_T = Literal["model", "dataset", "space", "kernel"]

# List of OS-created helper files that need to be ignored
FILES_TO_IGNORE = [".DS_Store", "Thumbs.db", "desktop.ini"]


@dataclass(frozen=True)
class CachedFileInfo:
    """Frozen data structure holding information about a single cached file.

    Args:
        file_name (`str`):
            Name of the file. Example: `config.json`.
        file_path (`Path`):
            Path of the file in the `snapshots` directory. The file path is a symlink
            referring to a blob in the `blobs` folder.
        blob_path (`Path`):
            Path of the repo-local blob entry referenced by `file_path`. The blob entry
            can itself be a symlink to the cache-wide shared blob store.
        size_on_disk (`int`):
            Size of the blob file in bytes.
        blob_last_accessed (`float`):
            Timestamp of the last time the blob file has been accessed (from any
            revision).
        blob_last_modified (`float`):
            Timestamp of the last time the blob file has been modified/created.

    > [!WARNING]
    > `blob_last_accessed` and `blob_last_modified` reliability can depend on the OS you
    > are using. See [python documentation](https://docs.python.org/3/library/os.html#os.stat_result)
    > for more details.
    """

    file_name: str
    file_path: Path
    blob_path: Path
    size_on_disk: int

    blob_last_accessed: float
    blob_last_modified: float

    @property
    def blob_last_accessed_str(self) -> str:
        """
        (property) Timestamp of the last time the blob file has been accessed (from any
        revision), returned as a human-readable string.

        Example: "2 weeks ago".
        """
        return format_timesince(self.blob_last_accessed)

    @property
    def blob_last_modified_str(self) -> str:
        """
        (property) Timestamp of the last time the blob file has been modified, returned
        as a human-readable string.

        Example: "2 weeks ago".
        """
        return format_timesince(self.blob_last_modified)

    @property
    def size_on_disk_str(self) -> str:
        """
        (property) Size of the blob file as a human-readable string.

        Example: "42.2K".
        """
        return _format_size(self.size_on_disk)


@dataclass(frozen=True)
class CachedRevisionInfo:
    """Frozen data structure holding information about a revision.

    A revision correspond to a folder in the `snapshots` folder and is populated with
    the exact tree structure as the repo on the Hub but contains only symlinks. A
    revision can be either referenced by 1 or more `refs` or be "detached" (no refs).

    Args:
        commit_hash (`str`):
            Hash of the revision (unique).
            Example: `"9338f7b671827df886678df2bdd7cc7b4f36dffd"`.
        snapshot_path (`Path`):
            Path to the revision directory in the `snapshots` folder. It contains the
            exact tree structure as the repo on the Hub.
        files: (`frozenset[CachedFileInfo]`):
            Set of [`~CachedFileInfo`] describing all files contained in the snapshot.
        refs (`frozenset[str]`):
            Set of `refs` pointing to this revision. If the revision has no `refs`, it
            is considered detached.
            Example: `{"main", "2.4.0"}` or `{"refs/pr/1"}`.
        size_on_disk (`int`):
            Sum of the blob file sizes that are symlink-ed by the revision.
        last_modified (`float`):
            Timestamp of the last time the revision has been created/modified.

    > [!WARNING]
    > `last_accessed` cannot be determined correctly on a single revision as blob files
    > are shared across revisions.

    > [!WARNING]
    > `size_on_disk` is not necessarily the sum of all file sizes because of possible
    > duplicated files. Besides, only blobs are taken into account, not the (negligible)
    > size of folders and symlinks.
    """

    commit_hash: str
    snapshot_path: Path
    size_on_disk: int
    files: frozenset[CachedFileInfo]
    refs: frozenset[str]

    last_modified: float

    @property
    def last_modified_str(self) -> str:
        """
        (property) Timestamp of the last time the revision has been modified, returned
        as a human-readable string.

        Example: "2 weeks ago".
        """
        return format_timesince(self.last_modified)

    @property
    def size_on_disk_str(self) -> str:
        """
        (property) Sum of the blob file sizes as a human-readable string.

        Example: "42.2K".
        """
        return _format_size(self.size_on_disk)

    @property
    def nb_files(self) -> int:
        """
        (property) Total number of files in the revision.
        """
        return len(self.files)


@dataclass(frozen=True)
class CachedRepoInfo:
    """Frozen data structure holding information about a cached repository.

    Args:
        repo_id (`str`):
            Repo id of the repo on the Hub. Example: `"google/fleurs"`.
        repo_type (`Literal["dataset", "model", "space", "kernel"]`):
            Type of the cached repo.
        repo_path (`Path`):
            Local path to the cached repo.
        size_on_disk (`int`):
            Sum of the blob file sizes in the cached repo.
        nb_files (`int`):
            Total number of blob files in the cached repo.
        revisions (`frozenset[CachedRevisionInfo]`):
            Set of [`~CachedRevisionInfo`] describing all revisions cached in the repo.
        last_accessed (`float`):
            Timestamp of the last time a blob file of the repo has been accessed.
        last_modified (`float`):
            Timestamp of the last time a blob file of the repo has been modified/created.

    > [!WARNING]
    > `size_on_disk` is not necessarily the sum of all revisions sizes because of
    > duplicated files. Besides, only blobs are taken into account, not the (negligible)
    > size of folders and symlinks.

    > [!WARNING]
    > `last_accessed` and `last_modified` reliability can depend on the OS you are using.
    > See [python documentation](https://docs.python.org/3/library/os.html#os.stat_result)
    > for more details.
    """

    repo_id: str
    repo_type: REPO_TYPE_T
    repo_path: Path
    size_on_disk: int
    nb_files: int
    revisions: frozenset[CachedRevisionInfo]

    last_accessed: float
    last_modified: float

    @property
    def last_accessed_str(self) -> str:
        """
        (property) Last time a blob file of the repo has been accessed, returned as a
        human-readable string.

        Example: "2 weeks ago".
        """
        return format_timesince(self.last_accessed)

    @property
    def last_modified_str(self) -> str:
        """
        (property) Last time a blob file of the repo has been modified, returned as a
        human-readable string.

        Example: "2 weeks ago".
        """
        return format_timesince(self.last_modified)

    @property
    def size_on_disk_str(self) -> str:
        """
        (property) Sum of the blob file sizes as a human-readable string.

        Example: "42.2K".
        """
        return _format_size(self.size_on_disk)

    @property
    def cache_id(self) -> str:
        """Canonical `type/id` identifier used across cache tooling."""
        return f"{self.repo_type}/{self.repo_id}"

    @property
    def refs(self) -> dict[str, CachedRevisionInfo]:
        """
        (property) Mapping between `refs` and revision data structures.
        """
        return {ref: revision for revision in self.revisions for ref in revision.refs}


@dataclass(frozen=True)
class DeleteCacheStrategy:
    """Frozen data structure holding the strategy to delete cached revisions or files.

    This object is not meant to be instantiated programmatically but to be returned by
    [`~utils.HFCacheInfo.delete_revisions`] or [`~utils.HFCacheInfo.delete_files`]. See
    documentation for usage example.

    Args:
        expected_freed_size (`float`):
            Expected freed size once strategy is executed.
        blobs (`frozenset[Path]`):
            Set of blob file paths to be deleted.
        refs (`frozenset[Path]`):
            Set of reference file paths to be deleted.
        repos (`frozenset[Path]`):
            Set of entire repo paths to be deleted.
        snapshots (`frozenset[Path]`):
            Set of snapshots to be deleted (directory of symlinks).
        files (`frozenset[Path]`, *optional*):
            Set of individual snapshot entries to be deleted. Their blobs are deleted only if
            listed in `blobs`.
        cache_dir (`Path` or `None`):
            Cache directory the strategy was computed from. Used to collect shared
            blobs referenced by repo-local symlinks removed by the deletion.
    """

    expected_freed_size: int
    blobs: frozenset[Path]
    refs: frozenset[Path]
    repos: frozenset[Path]
    snapshots: frozenset[Path]
    files: frozenset[Path] = frozenset()
    cache_dir: Path | None = None

    @property
    def expected_freed_size_str(self) -> str:
        """
        (property) Expected size that will be freed as a human-readable string.

        Example: "42.2K".
        """
        return _format_size(self.expected_freed_size)

    def execute(self) -> None:
        """Execute the defined strategy.

        > [!WARNING]
        > If this method is interrupted, the cache might get corrupted. Deletion order is
        > implemented so that references and symlinks are deleted before the actual blob
        > files.

        > [!WARNING]
        > This method is irreversible. If executed, cached files are erased and must be
        > downloaded again.
        """
        # Record shared targets before their repo symlinks are deleted; only those manifests are swept below.
        shared_store_paths: set[Path] = set()
        if self.cache_dir is not None and _shared_blobs.is_shared_blobs_dir(
            _shared_blobs.shared_blobs_dir(self.cache_dir)
        ):
            blob_paths = set(self.blobs)
            for repo_path in self.repos:
                blobs_dir = repo_path / "blobs"
                try:
                    blob_paths.update(blobs_dir.iterdir())
                except OSError:
                    pass
            for blob_path in blob_paths:
                if store_path := _shared_blobs.shared_blob_target(blob_path, self.cache_dir):
                    shared_store_paths.add(store_path)

        # Deletion order matters. Blobs are deleted in last so that the user can't end
        # up in a state where a `ref`` refers to a missing snapshot or a snapshot
        # symlink refers to a deleted blob.

        # Unlink snapshot entries first: if it fails, their blobs must not be deleted.
        for path in self.files:
            path.unlink(missing_ok=True)

        # Delete entire repos
        for path in self.repos:
            _try_delete_path(path, path_type="repo")

        # Delete snapshot directories
        for path in self.snapshots:
            _try_delete_path(path, path_type="snapshot")

        # Delete refs files
        for path in self.refs:
            _try_delete_path(path, path_type="ref")

        # Delete blob files
        for path in self.blobs:
            _try_delete_path(path, path_type="blob")

        # Manifest entries are validated against the filesystem; failures leak data rather than delete it.
        if self.cache_dir is not None:
            for store_path in shared_store_paths:
                _shared_blobs.sweep_shared_blob(store_path, cache_dir=self.cache_dir)

        logger.debug(f"Cache deletion done. Saved {self.expected_freed_size_str}.")


@dataclass(frozen=True)
class CachedIncompleteFileInfo:
    """Frozen data structure holding information about a single incomplete download.

    Interrupted downloads leave `<cache>/<repo>/blobs/<etag>.incomplete` files behind.
    These are not part of any committed revision, so they are surfaced separately by
    [`scan_cache_dir`].

    Args:
        file_path (`Path`):
            Path of the `.incomplete` file in the `blobs` folder.
        size_on_disk (`int`):
            Size of the partially-downloaded file in bytes.
    """

    file_path: Path
    size_on_disk: int


@dataclass(frozen=True)
class HFCacheInfo:
    """Frozen data structure holding information about the entire cache-system.

    This data structure is returned by [`scan_cache_dir`] and is immutable.

    Args:
        size_on_disk (`int`):
            Physical size of the cache-system in bytes. A blob shared across repos is
            counted once, and store-only shared blobs no longer referenced by any repo are
            included. Can be smaller than the sum of the per-repo sizes.
        repos (`frozenset[CachedRepoInfo]`):
            Set of [`~CachedRepoInfo`] describing all valid cached repos found on the
            cache-system while scanning.
        incomplete_files (`frozenset[CachedIncompleteFileInfo]`):
            Set of [`~CachedIncompleteFileInfo`] describing orphaned `*.incomplete`
            files left behind by interrupted downloads.
        warnings (`list[CorruptedCacheException]`):
            List of [`~CorruptedCacheException`] that occurred while scanning the cache.
            Those exceptions are captured so that the scan can continue. Corrupted repos
            are skipped from the scan.
        cache_dir (`Path` or `None`):
            Cache directory that was scanned.

    > [!WARNING]
    > `size_on_disk` only accounts for blobs, and corrupted repos are skipped. It is a
    > physical size: unlike `CachedRepoInfo.size_on_disk`, which attributes a shared blob
    > to every repo referencing it, a shared blob is counted here only once.
    """

    size_on_disk: int
    repos: frozenset[CachedRepoInfo]
    incomplete_files: frozenset[CachedIncompleteFileInfo]
    warnings: list[CorruptedCacheException]
    cache_dir: Path | None = None

    @property
    def size_on_disk_str(self) -> str:
        """
        (property) Physical size of the cache-system as a human-readable string.

        Example: "42.2K".
        """
        return _format_size(self.size_on_disk)

    @property
    def incomplete_size_on_disk(self) -> int:
        """(property) Sum of all incomplete download sizes in bytes."""
        return sum(file.size_on_disk for file in self.incomplete_files)

    def delete_revisions(self, *revisions: str) -> DeleteCacheStrategy:
        """Prepare the strategy to delete one or more revisions cached locally.

        Input revisions can be any revision hash. If a revision hash is not found in the
        local cache, a warning is thrown but no error is raised. Revisions can be from
        different cached repos since hashes are unique across repos,

        Examples:
        ```py
        >>> from huggingface_hub import scan_cache_dir
        >>> cache_info = scan_cache_dir()
        >>> delete_strategy = cache_info.delete_revisions(
        ...     "81fd1d6e7847c99f5862c9fb81387956d99ec7aa"
        ... )
        >>> print(f"Will free {delete_strategy.expected_freed_size_str}.")
        Will free 7.9K.
        >>> delete_strategy.execute()
        ```

        ```py
        >>> from huggingface_hub import scan_cache_dir
        >>> scan_cache_dir().delete_revisions(
        ...     "81fd1d6e7847c99f5862c9fb81387956d99ec7aa",
        ...     "e2983b237dccf3ab4937c97fa717319a9ca1a96d",
        ...     "6c0e6080953db56375760c0471a8c5f2929baf11",
        ... ).execute()
        ```

        > [!WARNING]
        > `delete_revisions` returns a [`~utils.DeleteCacheStrategy`] object that needs to
        > be executed. The [`~utils.DeleteCacheStrategy`] is not meant to be modified but
        > allows having a dry run before actually executing the deletion.
        """
        hashes_to_delete: set[str] = set(revisions)

        repos_with_revisions: dict[CachedRepoInfo, set[CachedRevisionInfo]] = defaultdict(set)

        for repo in self.repos:
            for revision in repo.revisions:
                if revision.commit_hash in hashes_to_delete:
                    repos_with_revisions[repo].add(revision)
                    hashes_to_delete.remove(revision.commit_hash)

        if len(hashes_to_delete) > 0:
            logger.warning(f"Revision(s) not found - cannot delete them: {', '.join(hashes_to_delete)}")

        delete_strategy_blobs: set[Path] = set()
        delete_strategy_refs: set[Path] = set()
        delete_strategy_repos: set[Path] = set()
        delete_strategy_snapshots: set[Path] = set()

        # Blob entries the strategy will unlink (path -> scanned size).
        blobs_to_unlink: dict[Path, int] = {}

        for affected_repo, revisions_to_delete in repos_with_revisions.items():
            other_revisions = affected_repo.revisions - revisions_to_delete

            # If no other revisions, it means all revisions are deleted
            # -> delete the entire cached repo
            if len(other_revisions) == 0:
                delete_strategy_repos.add(affected_repo.repo_path)
                for revision in affected_repo.revisions:
                    for file in revision.files:
                        blobs_to_unlink[file.blob_path] = file.size_on_disk
                continue

            # Some revisions of the repo will be deleted but not all. We need to filter
            # which blob files will not be linked anymore.
            other_blob_paths = {rev_file.blob_path for revision in other_revisions for rev_file in revision.files}
            for revision_to_delete in revisions_to_delete:
                # Snapshot dir
                delete_strategy_snapshots.add(revision_to_delete.snapshot_path)

                # Refs dir
                for ref in revision_to_delete.refs:
                    delete_strategy_refs.add(affected_repo.repo_path / "refs" / ref)

                # Blobs dir
                for file in revision_to_delete.files:
                    # Some files are not symlinks to the blobs dir: files copied instead of symlinked
                    # (Windows, filesystems without symlink support) or files created by the user
                    # inside the snapshot dir (e.g. build artifacts from a `pip install`). They are
                    # already removed when deleting the snapshot dir -> count them but don't delete
                    # them a second time.
                    if revision_to_delete.snapshot_path in file.blob_path.parents:
                        blobs_to_unlink[file.blob_path] = file.size_on_disk
                        continue

                    # Blob file not referenced by remaining revisions -> delete
                    if file.blob_path not in other_blob_paths:
                        delete_strategy_blobs.add(file.blob_path)
                        blobs_to_unlink[file.blob_path] = file.size_on_disk

        # Return the strategy instead of executing it.
        return DeleteCacheStrategy(
            blobs=frozenset(delete_strategy_blobs),
            refs=frozenset(delete_strategy_refs),
            repos=frozenset(delete_strategy_repos),
            snapshots=frozenset(delete_strategy_snapshots),
            expected_freed_size=_expected_freed_size(blobs_to_unlink, self.cache_dir),
            cache_dir=self.cache_dir,
        )

    def delete_files(self, *files: CachedFileInfo) -> DeleteCacheStrategy:
        """Prepare the strategy to delete individual cached files.

        Only the snapshot entries are removed. A blob is deleted only if no other cached file
        references it, so blobs shared with other revisions are kept. Refs and snapshot
        directories are kept as well, even if a snapshot ends up empty. To delete whole
        revisions or repos, use [`~utils.HFCacheInfo.delete_revisions`].

        Example:
        ```py
        >>> from huggingface_hub import scan_cache_dir
        >>> cache_info = scan_cache_dir()
        >>> files = [
        ...     file
        ...     for repo in cache_info.repos
        ...     if repo.repo_id == "org/model"
        ...     for revision in repo.revisions
        ...     for file in revision.files
        ...     if file.file_name == "model-Q4_K_M.gguf"
        ... ]
        >>> delete_strategy = cache_info.delete_files(*files)
        >>> print(f"Will free {delete_strategy.expected_freed_size_str}.")
        Will free 4.9G.
        >>> delete_strategy.execute()
        ```
        """
        selected = set(files)
        retained_blobs = {
            file.blob_path
            for repo in self.repos
            for revision in repo.revisions
            for file in revision.files
            if file not in selected
        }
        blobs_to_unlink = {
            file.blob_path: file.size_on_disk for file in selected if file.blob_path not in retained_blobs
        }
        file_paths = frozenset(file.file_path for file in selected)
        return DeleteCacheStrategy(
            expected_freed_size=_expected_freed_size(blobs_to_unlink, self.cache_dir),
            # Files stored directly in the snapshot (no symlink) are already removed with the entry.
            blobs=frozenset(blobs_to_unlink.keys() - file_paths),
            refs=frozenset(),
            repos=frozenset(),
            snapshots=frozenset(),
            files=file_paths,
            cache_dir=self.cache_dir,
        )

    def export_as_table(self, *, verbosity: int = 0) -> str:
        """Generate a table from the [`HFCacheInfo`] object.

        Pass `verbosity=0` to get a table with a single row per repo, with columns
        "repo_id", "repo_type", "size_on_disk", "nb_files", "last_accessed", "last_modified", "refs", "local_path".

        Pass `verbosity=1` to get a table with a row per repo and revision (thus multiple rows can appear for a single repo), with columns
        "repo_id", "repo_type", "revision", "size_on_disk", "nb_files", "last_modified", "refs", "local_path".

        Example:
        ```py
        >>> from huggingface_hub.utils import scan_cache_dir

        >>> hf_cache_info = scan_cache_dir()
        HFCacheInfo(...)

        >>> print(hf_cache_info.export_as_table())
        REPO ID                                             REPO TYPE SIZE ON DISK NB FILES LAST_ACCESSED LAST_MODIFIED REFS LOCAL PATH
        --------------------------------------------------- --------- ------------ -------- ------------- ------------- ---- --------------------------------------------------------------------------------------------------
        roberta-base                                        model             2.7M        5 1 day ago     1 week ago    main ~/.cache/huggingface/hub/models--roberta-base
        suno/bark                                           model             8.8K        1 1 week ago    1 week ago    main ~/.cache/huggingface/hub/models--suno--bark
        t5-base                                             model           893.8M        4 4 days ago    7 months ago  main ~/.cache/huggingface/hub/models--t5-base
        t5-large                                            model             3.0G        4 5 weeks ago   5 months ago  main ~/.cache/huggingface/hub/models--t5-large

        >>> print(hf_cache_info.export_as_table(verbosity=1))
        REPO ID                                             REPO TYPE REVISION                                 SIZE ON DISK NB FILES LAST_MODIFIED REFS LOCAL PATH
        --------------------------------------------------- --------- ---------------------------------------- ------------ -------- ------------- ---- -----------------------------------------------------------------------------------------------------------------------------------------------------
        roberta-base                                        model     e2da8e2f811d1448a5b465c236feacd80ffbac7b         2.7M        5 1 week ago    main ~/.cache/huggingface/hub/models--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b
        suno/bark                                           model     70a8a7d34168586dc5d028fa9666aceade177992         8.8K        1 1 week ago    main ~/.cache/huggingface/hub/models--suno--bark/snapshots/70a8a7d34168586dc5d028fa9666aceade177992
        t5-base                                             model     a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1       893.8M        4 7 months ago  main ~/.cache/huggingface/hub/models--t5-base/snapshots/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1
        t5-large                                            model     150ebc2c4b72291e770f58e6057481c8d2ed331a         3.0G        4 5 months ago  main ~/.cache/huggingface/hub/models--t5-large/snapshots/150ebc2c4b72291e770f58e6057481c8d2ed331a
        ```

        Args:
            verbosity (`int`, *optional*):
                The verbosity level. Defaults to 0.

        Returns:
            `str`: The table as a string.
        """
        if verbosity == 0:
            return tabulate(
                rows=[
                    [
                        repo.repo_id,
                        repo.repo_type,
                        f"{repo.size_on_disk_str:>12}",
                        repo.nb_files,
                        repo.last_accessed_str,
                        repo.last_modified_str,
                        ", ".join(sorted(repo.refs)),
                        str(repo.repo_path),
                    ]
                    for repo in sorted(self.repos, key=lambda repo: repo.repo_path)
                ],
                headers=[
                    "REPO ID",
                    "REPO TYPE",
                    "SIZE ON DISK",
                    "NB FILES",
                    "LAST_ACCESSED",
                    "LAST_MODIFIED",
                    "REFS",
                    "LOCAL PATH",
                ],
            )
        else:
            return tabulate(
                rows=[
                    [
                        repo.repo_id,
                        repo.repo_type,
                        revision.commit_hash,
                        f"{revision.size_on_disk_str:>12}",
                        revision.nb_files,
                        revision.last_modified_str,
                        ", ".join(sorted(revision.refs)),
                        str(revision.snapshot_path),
                    ]
                    for repo in sorted(self.repos, key=lambda repo: repo.repo_path)
                    for revision in sorted(repo.revisions, key=lambda revision: revision.commit_hash)
                ],
                headers=[
                    "REPO ID",
                    "REPO TYPE",
                    "REVISION",
                    "SIZE ON DISK",
                    "NB FILES",
                    "LAST_MODIFIED",
                    "REFS",
                    "LOCAL PATH",
                ],
            )


def list_cached_files(cache_dir: str | Path | None = None) -> dict[str, dict[str, dict[str, list[str]]]]:
    """List snapshot entries without resolving file symlinks or reading blob metadata.

    This lightweight inventory is grouped by repository type, repository ID and
    commit hash. File paths are relative to their snapshot, use forward slashes,
    and are sorted. Empty revisions are included.

    Unlike [`scan_cache_dir`], this does not report sizes, timestamps, refs or
    corruption warnings. A listed symlink may have a missing target, and a listed
    repository is not necessarily a complete downloaded model. Directory symlinks
    below the cache root are not traversed; inside a snapshot they are listed as
    symlink entries. Filesystem errors are propagated rather than returning an
    incomplete inventory silently. The cache may change while it is being listed.

    Args:
        cache_dir (`str` or `Path`, *optional*):
            Cache directory to list. Defaults to the Hugging Face Hub cache.

    Returns:
        `dict[str, dict[str, dict[str, list[str]]]]`:
            Snapshot entries indexed by repository type, repository ID and commit hash.

    Raises:
        [`CacheNotFound`]: If the cache directory does not exist.
        `ValueError`: If the cache path is not a directory.

    Example:
        ```python
        >>> from huggingface_hub import list_cached_files
        >>> inventory = list_cached_files()
        >>> for repo_id, revisions in inventory.get("model", {}).items():
        ...     for commit_hash, files in revisions.items():
        ...         print(repo_id, commit_hash, files)
        ```
    """
    cache_dir = Path(HF_HUB_CACHE if cache_dir is None else cache_dir).expanduser()
    if not cache_dir.exists():
        raise CacheNotFound(f"Cache directory not found: {cache_dir}.", cache_dir=cache_dir)
    if not cache_dir.is_dir():
        raise ValueError(f"Listing cache expects a directory but found a file: {cache_dir}.")

    inventory: dict[str, dict[str, dict[str, list[str]]]] = {}
    with os.scandir(cache_dir) as repos:
        for repo in repos:
            prefix, separator, repo_id = repo.name.partition("--")
            if not separator or not repo_id or prefix not in REPO_TYPES_MAPPING:
                continue
            if not repo.is_dir(follow_symlinks=False):
                continue

            snapshots_path = Path(repo.path) / "snapshots"
            try:
                if not S_ISDIR(snapshots_path.lstat().st_mode):
                    continue
            except FileNotFoundError:
                continue

            revisions: dict[str, list[str]] = {}
            with os.scandir(snapshots_path) as snapshots:
                for snapshot in snapshots:
                    if not snapshot.is_dir(follow_symlinks=False):
                        continue
                    files: list[str] = []
                    pending = [(snapshot.path, "")]
                    while pending:
                        directory, relative = pending.pop()
                        with os.scandir(directory) as entries:
                            for entry in entries:
                                name = f"{relative}/{entry.name}" if relative else entry.name
                                if entry.is_dir(follow_symlinks=False):
                                    pending.append((entry.path, name))
                                elif entry.is_file(follow_symlinks=False) or entry.is_symlink():
                                    files.append(name)
                    revisions[snapshot.name] = sorted(files)
            inventory.setdefault(REPO_TYPES_MAPPING[prefix], {})[repo_id.replace("--", "/")] = revisions
    return inventory


def scan_cache_dir(cache_dir: str | Path | None = None) -> HFCacheInfo:
    """Scan the entire HF cache-system and return a [`~HFCacheInfo`] structure.

    Use `scan_cache_dir` in order to programmatically scan your cache-system. The cache
    will be scanned repo by repo. If a repo is corrupted, a [`~CorruptedCacheException`]
    will be thrown internally but captured and returned in the [`~HFCacheInfo`]
    structure. Only valid repos get a proper report.

    ```py
    >>> from huggingface_hub import scan_cache_dir

    >>> hf_cache_info = scan_cache_dir()
    HFCacheInfo(
        size_on_disk=3398085269,
        repos=frozenset({
            CachedRepoInfo(
                repo_id='t5-small',
                repo_type='model',
                repo_path=PosixPath(...),
                size_on_disk=970726914,
                nb_files=11,
                revisions=frozenset({
                    CachedRevisionInfo(
                        commit_hash='d78aea13fa7ecd06c29e3e46195d6341255065d5',
                        size_on_disk=970726339,
                        snapshot_path=PosixPath(...),
                        files=frozenset({
                            CachedFileInfo(
                                file_name='config.json',
                                size_on_disk=1197
                                file_path=PosixPath(...),
                                blob_path=PosixPath(...),
                            ),
                            CachedFileInfo(...),
                            ...
                        }),
                    ),
                    CachedRevisionInfo(...),
                    ...
                }),
            ),
            CachedRepoInfo(...),
            ...
        }),
        warnings=[
            CorruptedCacheException("Snapshots dir doesn't exist in cached repo: ..."),
            CorruptedCacheException(...),
            ...
        ],
    )
    ```

    You can also print a detailed report directly from the `hf` command line using:
    ```text
    > hf cache ls
    ID                          SIZE     LAST_ACCESSED LAST_MODIFIED REFS
    --------------------------- -------- ------------- ------------- -----------
    dataset/nyu-mll/glue          157.4M 2 days ago    2 days ago    main script
    model/LiquidAI/LFM2-VL-1.6B     3.2G 4 days ago    4 days ago    main
    model/microsoft/UserLM-8b      32.1G 4 days ago    4 days ago    main

    Done in 0.0s. Scanned 6 repo(s) for a total of 3.4G.
    Got 1 warning(s) while scanning. Use -vvv to print details.
    ```

    Args:
        cache_dir (`str` or `Path`, `optional`):
            Cache directory to cache. Defaults to the default HF cache directory.

    > [!WARNING]
    > Raises:
    >
    >     `CacheNotFound`
    >       If the cache directory does not exist.
    >
    >     [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
    >       If the cache directory is a file, instead of a directory.

    Returns: a [`~HFCacheInfo`] object.
    """
    if cache_dir is None:
        cache_dir = HF_HUB_CACHE

    cache_dir = Path(cache_dir).expanduser().resolve()
    if not cache_dir.exists():
        raise CacheNotFound(
            f"Cache directory not found: {cache_dir}. Please use `cache_dir` argument or set `HF_HUB_CACHE` environment variable.",
            cache_dir=cache_dir,
        )

    if cache_dir.is_file():
        raise ValueError(
            f"Scan cache expects a directory but found a file: {cache_dir}. Please use `cache_dir` argument or set `HF_HUB_CACHE` environment variable."
        )

    repos: set[CachedRepoInfo] = set()
    warnings: list[CorruptedCacheException] = []
    for repo_path in cache_dir.iterdir():
        if repo_path.name in FILES_TO_IGNORE:
            continue
        if repo_path.name == ".locks":  # skip './.locks/' folder
            continue
        if repo_path.name == "CACHEDIR.TAG":  # skip CACHEDIR.TAG file
            continue
        # Skip the legacy cache-version marker written by Transformers' cache migration.
        # Only a file is skipped: a directory with this name is still reported as invalid.
        if repo_path.name == "version.txt" and repo_path.is_file():
            continue
        if repo_path.name == _shared_blobs.SHARED_BLOBS_DIR_NAME and _shared_blobs.is_shared_blobs_dir(repo_path):
            continue
        try:
            repos.add(_scan_cached_repo(repo_path))
        except CorruptedCacheException as e:
            # Nothing cached yet (e.g. after downloading a missing file): not corrupted, nothing to report.
            if not _is_marker_only_repo(repo_path):
                warnings.append(e)

    # Per-repo sizes stay logical. The cache-wide total counts each shared payload once, including
    # store-only payloads no repo references anymore.
    store_marked = _shared_blobs.is_shared_blobs_dir(_shared_blobs.shared_blobs_dir(cache_dir))
    repo_blob_sizes = {
        file.blob_path: file.size_on_disk
        for repo in repos
        for revision in repo.revisions
        for file in revision.files
        if not store_marked or _shared_blobs.shared_blob_target(file.blob_path, cache_dir) is None
    }
    physical_size = sum(repo_blob_sizes.values())
    for blob_path in _shared_blobs.shared_store_blob_paths(cache_dir) - repo_blob_sizes.keys():
        try:
            physical_size += blob_path.stat().st_size
        except OSError:
            pass

    return HFCacheInfo(
        repos=frozenset(repos),
        size_on_disk=physical_size,
        incomplete_files=_scan_incomplete_files(cache_dir),
        warnings=warnings,
        cache_dir=cache_dir,
    )


def _scan_incomplete_files(cache_dir: Path) -> frozenset[CachedIncompleteFileInfo]:
    """Find orphaned `*.incomplete` partial-download files in the cache.

    Interrupted downloads leave `<cache>/<repo>/blobs/<etag>.incomplete` files behind.
    These are not part of any committed revision, so they are reported separately in the
    [`~HFCacheInfo`] returned by [`scan_cache_dir`].
    """
    files: set[CachedIncompleteFileInfo] = set()
    for path in cache_dir.glob("*/blobs/*.incomplete"):
        try:
            size_on_disk = path.stat().st_size
        except OSError:
            continue
        files.add(CachedIncompleteFileInfo(file_path=path, size_on_disk=size_on_disk))
    return frozenset(files)


def _is_marker_only_repo(repo_path: Path) -> bool:
    """Whether a repo folder holds nothing but `refs/`, `.no_exist/` and an empty `snapshots/` (all optional)."""
    prefix, sep, _ = repo_path.name.partition("--")
    if not repo_path.is_dir() or not sep or prefix not in REPO_TYPES_MAPPING:
        return False
    if any(p.name not in ("refs", "snapshots", ".no_exist", *FILES_TO_IGNORE) for p in repo_path.iterdir()):
        return False
    return not any((repo_path / "snapshots").glob("*"))


def _scan_cached_repo(repo_path: Path) -> CachedRepoInfo:
    """Scan a single cache repo and return information about it.

    Any unexpected behavior will raise a [`~CorruptedCacheException`].
    """
    if not repo_path.is_dir():
        raise CorruptedCacheException(f"Repo path is not a directory: {repo_path}")

    if "--" not in repo_path.name:
        raise CorruptedCacheException(f"Repo path is not a valid HuggingFace cache directory: {repo_path}")

    repo_type_prefix, repo_id = repo_path.name.split("--", maxsplit=1)
    repo_id = repo_id.replace("--", "/")  # google/fleurs -> "google/fleurs"

    if repo_type_prefix not in REPO_TYPES_MAPPING:
        raise CorruptedCacheException(
            f"Repo type must be one of {sorted(REPO_TYPES_MAPPING)}, found `{repo_type_prefix}` ({repo_path})."
        )
    repo_type = REPO_TYPES_MAPPING[repo_type_prefix]  # "models" -> "model"

    blob_stats: dict[Path, os.stat_result] = {}  # Key is blob_path, value is blob stats

    snapshots_path = repo_path / "snapshots"
    refs_path = repo_path / "refs"

    if not snapshots_path.exists() or not snapshots_path.is_dir():
        raise CorruptedCacheException(f"Snapshots dir doesn't exist in cached repo: {snapshots_path}")

    # Scan over `refs` directory

    # key is revision hash, value is set of refs
    refs_by_hash: dict[str, set[str]] = defaultdict(set)
    if refs_path.exists():
        # Example of `refs` directory
        # ── refs
        #     ├── main
        #     └── refs
        #         └── pr
        #             └── 1
        if refs_path.is_file():
            raise CorruptedCacheException(f"Refs directory cannot be a file: {refs_path}")

        for ref_path in refs_path.glob("**/*"):
            # glob("**/*") iterates over all files and directories -> skip directories
            if ref_path.is_dir() or ref_path.name in FILES_TO_IGNORE:
                continue

            ref_name = ref_path.relative_to(refs_path).as_posix()
            with ref_path.open() as f:
                commit_hash = f.read()

            refs_by_hash[commit_hash].add(ref_name)

    # Scan snapshots directory
    cached_revisions: set[CachedRevisionInfo] = set()
    for revision_path in snapshots_path.iterdir():
        # Ignore OS-created helper files
        if revision_path.name in FILES_TO_IGNORE:
            continue
        if revision_path.is_file():
            raise CorruptedCacheException(f"Snapshots folder corrupted. Found a file: {revision_path}")

        cached_files = set()
        for file_path in revision_path.glob("**/*"):
            # glob("**/*") iterates over all files and directories -> skip directories
            if file_path.is_dir():
                continue

            # Keep the first symlink hop: a repo blob may itself point into the shared store, and
            # deletion must unlink the repo reference, not the shared payload.
            if file_path.is_symlink():
                blob_path = Path(os.path.abspath(file_path.parent / os.readlink(file_path)))
            else:
                blob_path = file_path
            if blob_path not in blob_stats:
                if not blob_path.exists():
                    raise CorruptedCacheException(f"Blob missing (broken symlink): {blob_path}")
                blob_stats[blob_path] = blob_path.stat()

            cached_files.add(
                CachedFileInfo(
                    file_name=file_path.name,
                    file_path=file_path,
                    size_on_disk=blob_stats[blob_path].st_size,
                    blob_path=blob_path,
                    blob_last_accessed=blob_stats[blob_path].st_atime,
                    blob_last_modified=blob_stats[blob_path].st_mtime,
                )
            )

        # Last modified is either the last modified blob file or the revision folder
        # itself if it is empty
        if len(cached_files) > 0:
            revision_last_modified = max(blob_stats[file.blob_path].st_mtime for file in cached_files)
        else:
            revision_last_modified = revision_path.stat().st_mtime

        cached_revisions.add(
            CachedRevisionInfo(
                commit_hash=revision_path.name,
                files=frozenset(cached_files),
                refs=frozenset(refs_by_hash.pop(revision_path.name, set())),
                size_on_disk=sum(
                    blob_stats[blob_path].st_size for blob_path in {file.blob_path for file in cached_files}
                ),
                snapshot_path=revision_path,
                last_modified=revision_last_modified,
            )
        )

    # Check that all refs referred to an existing revision
    if len(refs_by_hash) > 0:
        raise CorruptedCacheException(
            f"Reference(s) refer to missing commit hashes: {dict(refs_by_hash)} ({repo_path})."
        )

    # Last modified is either the last modified blob file or the repo folder itself if
    # no blob files has been found. Same for last accessed.
    if len(blob_stats) > 0:
        repo_last_accessed = max(stat.st_atime for stat in blob_stats.values())
        repo_last_modified = max(stat.st_mtime for stat in blob_stats.values())
    else:
        repo_stats = repo_path.stat()
        repo_last_accessed = repo_stats.st_atime
        repo_last_modified = repo_stats.st_mtime

    # Build and return frozen structure
    return CachedRepoInfo(
        nb_files=len(blob_stats),
        repo_id=repo_id,
        repo_path=repo_path,
        repo_type=repo_type,  # type: ignore
        revisions=frozenset(cached_revisions),
        size_on_disk=sum(stat.st_size for stat in blob_stats.values()),
        last_accessed=repo_last_accessed,
        last_modified=repo_last_modified,
    )


def _format_size(num: int) -> str:
    """Format size in bytes into a human-readable string.

    Taken from https://stackoverflow.com/a/1094933
    """
    num_f = float(num)
    for unit in ["", "K", "M", "G", "T", "P", "E", "Z"]:
        if abs(num_f) < 1000.0:
            return f"{num_f:3.1f}{unit}"
        num_f /= 1000.0
    return f"{num_f:.1f}Y"


def _expected_freed_size(blobs_to_unlink: dict[Path, int], cache_dir: Path | None) -> int:
    """Expected number of bytes freed by unlinking a set of blob files.

    Regular repo blobs retain the historical logical accounting. Shared symlinks count
    their canonical payload once only when every currently valid manifest reference is
    included in the deletion plan.
    """
    if cache_dir is None or not _shared_blobs.is_shared_blobs_dir(_shared_blobs.shared_blobs_dir(cache_dir)):
        return sum(blobs_to_unlink.values())
    expected_freed_size = 0
    shared_store_paths: set[Path] = set()
    for blob_path, size_on_disk in blobs_to_unlink.items():
        if store_path := _shared_blobs.shared_blob_target(blob_path, cache_dir):
            shared_store_paths.add(store_path)
        else:
            expected_freed_size += size_on_disk
    blob_paths_to_delete = set(blobs_to_unlink)
    for store_path in shared_store_paths:
        expected_freed_size += _shared_blobs.expected_shared_blob_freed_size(
            store_path, blob_paths_to_delete=blob_paths_to_delete, cache_dir=cache_dir
        )
    return expected_freed_size


def _try_delete_path(path: Path, path_type: str) -> None:
    """Try to delete a local file or folder.

    If the path does not exist, error is logged as a warning and then ignored.

    Args:
        path (`Path`):
            Path to delete. Can be a file or a folder.
        path_type (`str`):
            What path are we deleting ? Only for logging purposes. Example: "snapshot".
    """
    logger.debug(f"Delete {path_type}: {path}")
    try:
        if path.is_file() or path.is_symlink():  # `is_file()` is False for a broken symlink
            os.remove(path)
        else:
            shutil.rmtree(path)
    except FileNotFoundError:
        # Nothing to delete: the path is already gone. Log without traceback to avoid flooding the
        # terminal when deleting many paths at once.
        logger.warning(f"Couldn't delete {path_type}: file not found ({path})")
    except PermissionError:
        logger.warning(f"Couldn't delete {path_type}: permission denied ({path})", exc_info=True)
