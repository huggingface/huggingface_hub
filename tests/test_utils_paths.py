from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import pytest

from huggingface_hub.utils import DEFAULT_IGNORE_PATTERNS, filter_repo_objects
from huggingface_hub.utils._paths import _list_files_in_folder


@dataclass
class DummyObject:
    path: Path


DUMMY_FILES = ["not_hidden.pdf", "profile.jpg", ".hidden.pdf", ".hidden_picture.png"]
DUMMY_PATHS = [Path(path) for path in DUMMY_FILES]
DUMMY_OBJECTS = [DummyObject(path=path) for path in DUMMY_FILES]


class TestPathsUtils:
    def test_get_all_pdfs(self) -> None:
        """Get all PDFs even hidden ones."""
        self._check(
            items=DUMMY_FILES,
            expected_items=["not_hidden.pdf", ".hidden.pdf"],
            allow_patterns=["*.pdf"],
        )

    def test_get_all_pdfs_except_hidden(self) -> None:
        """Get all PDFs except hidden ones."""
        self._check(
            items=DUMMY_FILES,
            expected_items=["not_hidden.pdf"],
            allow_patterns=["*.pdf"],
            ignore_patterns=[".*"],
        )

    def test_get_all_pdfs_except_hidden_using_single_pattern(self) -> None:
        """Get all PDFs except hidden ones, using single pattern."""
        self._check(
            items=DUMMY_FILES,
            expected_items=["not_hidden.pdf"],
            allow_patterns="*.pdf",  # not a list
            ignore_patterns=".*",  # not a list
        )

    def test_get_all_images(self) -> None:
        """Get all images."""
        self._check(
            items=DUMMY_FILES,
            expected_items=["profile.jpg", ".hidden_picture.png"],
            allow_patterns=["*.png", "*.jpg"],
        )

    def test_get_all_images_except_hidden_from_paths(self) -> None:
        """Get all images except hidden ones, from Path list."""
        self._check(
            items=DUMMY_PATHS,
            expected_items=[Path("profile.jpg")],
            allow_patterns=["*.png", "*.jpg"],
            ignore_patterns=".*",
        )

    def test_get_all_images_except_hidden_from_objects(self) -> None:
        """Get all images except hidden ones, from object list."""
        self._check(
            items=DUMMY_OBJECTS,
            expected_items=[DummyObject(path="profile.jpg")],
            allow_patterns=["*.png", "*.jpg"],
            ignore_patterns=".*",
            key=lambda x: x.path,
        )

    def test_filter_objects_key_not_provided(self) -> None:
        """Test ValueError is raised if filtering non-string objects."""
        with pytest.raises(ValueError, match="Please provide `key` argument"):
            list(
                filter_repo_objects(
                    items=DUMMY_OBJECTS,
                    allow_patterns=["*.png", "*.jpg"],
                    ignore_patterns=".*",
                )
            )

    def test_filter_object_with_folder(self) -> None:
        self._check(
            items=[
                "file.txt",
                "lfs.bin",
                "path/to/file.txt",
                "path/to/lfs.bin",
                "nested/path/to/file.txt",
                "nested/path/to/lfs.bin",
            ],
            expected_items=["path/to/file.txt", "path/to/lfs.bin"],
            allow_patterns=["path/to/"],
        )

    def test_filter_object_with_empty_pattern(self) -> None:
        # An empty pattern must not raise: `_add_wildcard_to_directories("")` indexed `pattern[-1]`.
        self._check(
            items=["file.txt", "lfs.bin"],
            expected_items=[],
            allow_patterns=[""],
        )
        self._check(
            items=["file.txt", "lfs.bin"],
            expected_items=["file.txt", "lfs.bin"],
            ignore_patterns=[""],
        )

    def test_filter_is_case_sensitive(self) -> None:
        """Pattern matching is case-sensitive.
        Regression test for https://github.com/huggingface/huggingface_hub/issues/4434.
        """
        # Uppercase pattern matches only the uppercase path, not the lowercase one.
        self._check(
            items=["README.md", "notes.MD"],
            expected_items=["notes.MD"],
            allow_patterns=["*.MD"],
        )
        # Lowercase pattern matches only the lowercase path, not the uppercase one.
        self._check(
            items=["README.md", "notes.MD"],
            expected_items=["README.md"],
            allow_patterns=["*.md"],
        )
        # Case-sensitivity also applies to the ignore list.
        self._check(
            items=["keep.txt", "drop.LOG", "keep.log"],
            expected_items=["keep.txt", "keep.log"],
            ignore_patterns=["*.LOG"],
        )

    def test_backslashes_are_treated_as_path_separators(self) -> None:
        """Windows-style patterns (e.g. built with `os.path.join`) match `/`-separated repo paths.

        Regression test for https://github.com/huggingface/huggingface_hub/pull/4506.
        """
        # Backslash-separated pattern matches forward-slash paths.
        self._check(
            items=["unet/config.json", "vae/config.json", "unet/model.bin"],
            expected_items=["unet/config.json"],
            allow_patterns=["unet\\config.json"],
        )
        # Backslash-separated paths (e.g. local Windows paths) match forward-slash patterns.
        self._check(
            items=["unet\\config.json", "unet\\model.bin"],
            expected_items=["unet\\config.json"],
            allow_patterns=["unet/*.json"],
        )
        # Also applies to the ignore list.
        self._check(
            items=["unet/config.json", "unet/model.bin"],
            expected_items=["unet/model.bin"],
            ignore_patterns=["unet\\*.json"],
        )

    def test_key_returning_path_object(self) -> None:
        """A custom `key` returning a `Path` (not `str`) must work."""
        self._check(
            items=[DummyObject(path=Path("unet/config.json")), DummyObject(path=Path("unet/model.bin"))],
            expected_items=[DummyObject(path=Path("unet/config.json"))],
            allow_patterns=["unet/*.json"],
            key=lambda x: x.path,
        )

    def _check(
        self,
        items: list[Any],
        expected_items: list[Any],
        allow_patterns: Optional[Union[list[str], str]] = None,
        ignore_patterns: Optional[Union[list[str], str]] = None,
        key: Optional[Callable[[Any], str]] = None,
    ) -> None:
        """Run `filter_repo_objects` and check output against expected result."""
        assert (
            list(
                filter_repo_objects(
                    items=items,
                    allow_patterns=allow_patterns,
                    ignore_patterns=ignore_patterns,
                    key=key,
                )
            )
            == expected_items
        )


class TestDefaultIgnorePatterns:
    PATHS_TO_IGNORE = [
        ".git",
        ".git/file.txt",
        ".git/folder/file.txt",
        "path/to/folder/.git",
        "path/to/folder/.git/file.txt",
        "path/to/.git/folder/file.txt",
        ".cache/huggingface",
        ".cache/huggingface/file.txt",
        ".cache/huggingface/folder/file.txt",
        "path/to/.cache/huggingface",
        "path/to/.cache/huggingface/file.txt",
    ]

    VALID_PATHS = [
        ".gitignore",
        "path/foo.git/file.txt",
        "path/.git_bar/file.txt",
        "path/to/file.git",
        "file.huggingface",
        "path/file.huggingface",
        ".cache/huggingface_folder",
        ".cache/huggingface_folder/file.txt",
    ]

    def test_exclude_git_folder(self):
        filtered_paths = filter_repo_objects(
            items=self.PATHS_TO_IGNORE + self.VALID_PATHS, ignore_patterns=DEFAULT_IGNORE_PATTERNS
        )
        assert list(filtered_paths) == self.VALID_PATHS


class TestListFilesInFolder:
    """Regression tests for #5708: symlinked folders were silently skipped on upload."""

    def _relative(self, folder: Path) -> set[str]:
        return {path.relative_to(folder).as_posix() for path in _list_files_in_folder(folder)}

    def test_follows_symlinked_directory(self, tmp_path: Path) -> None:
        shared = tmp_path / "shared"
        shared.mkdir()
        (shared / "model.safetensors").write_bytes(b"weights")
        folder = tmp_path / "my_model"
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        (folder / "weights").symlink_to(shared, target_is_directory=True)
        (folder / "model_link.safetensors").symlink_to(shared / "model.safetensors")

        assert self._relative(folder) == {"config.json", "model_link.safetensors", "weights/model.safetensors"}

    def test_symlink_cycle_is_skipped(self, tmp_path: Path) -> None:
        folder = tmp_path / "folder"
        (folder / "sub").mkdir(parents=True)
        (folder / "file.txt").write_text("content")
        (folder / "sub" / "loop").symlink_to(folder, target_is_directory=True)

        assert self._relative(folder) == {"file.txt"}

    def test_two_links_to_same_directory_are_both_listed(self, tmp_path: Path) -> None:
        shared = tmp_path / "shared"
        shared.mkdir()
        (shared / "file.txt").write_text("content")
        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "a").symlink_to(shared, target_is_directory=True)
        (folder / "b").symlink_to(shared, target_is_directory=True)

        assert self._relative(folder) == {"a/file.txt", "b/file.txt"}

    def test_broken_symlink_is_skipped(self, tmp_path: Path) -> None:
        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "file.txt").write_text("content")
        (folder / "broken").symlink_to(tmp_path / "missing")

        assert self._relative(folder) == {"file.txt"}

    def test_looping_symlink_is_skipped(self, tmp_path: Path) -> None:
        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "file.txt").write_text("content")
        (folder / "loop").symlink_to(folder / "loop")

        assert self._relative(folder) == {"file.txt"}
