import errno
import logging
from pathlib import Path
from unittest.mock import patch

import filelock
import pytest

from huggingface_hub.utils import SoftTemporaryDirectory, WeakFileLock, yaml_dump


class TestYamlDump:
    def test_yaml_dump_emoji(self) -> None:
        assert yaml_dump({"emoji": "👀"}) == "emoji: 👀\n"

    def test_yaml_dump_japanese_characters(self) -> None:
        assert yaml_dump({"some unicode": "日本か"}) == "some unicode: 日本か\n"

    def test_yaml_dump_explicit_no_unicode(self) -> None:
        assert yaml_dump({"emoji": "👀"}, allow_unicode=False) == 'emoji: "\\U0001F440"\n'


class TestTemporaryDirectory:
    def test_temporary_directory(self) -> None:
        with SoftTemporaryDirectory(prefix="prefix", suffix="suffix") as path:
            assert isinstance(path, Path)
            assert path.name.startswith("prefix")
            assert path.name.endswith("suffix")
            assert path.is_dir()
        # Tmpdir is deleted
        assert not path.is_dir()


class TestWeakFileLock:
    def test_lock_falls_back_when_flock_returns_enosys(self, tmp_path: Path) -> None:
        lock_file = tmp_path / ".lock"

        def raise_enosys(**_: object) -> None:
            lock_file.touch()
            raise OSError(errno.ENOSYS, "Function not implemented")

        with patch("huggingface_hub.utils._fixes.FileLock.acquire", side_effect=raise_enosys):
            with WeakFileLock(lock_file):
                pass

        assert lock_file.exists()
        assert not Path(f"{lock_file}.soft").exists()

    def test_lock_log_every(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr("huggingface_hub.constants.FILELOCK_LOG_EVERY_SECONDS", 0.1)
        lock_file = tmp_path / ".lock"

        # Wait 10x the log interval but only assert on the first 3 messages: on a loaded CI runner
        # a poll can take much longer than the interval, so we can't expect all 10 of them.
        with caplog.at_level(logging.INFO, logger="huggingface_hub.utils._fixes"):
            with WeakFileLock(lock_file):
                with pytest.raises(filelock.Timeout) as exc_info:
                    with WeakFileLock(lock_file, timeout=1.0):
                        pass
                assert exc_info.value.lock_file == str(lock_file)

        assert len(caplog.records) >= 3
        assert caplog.records[0].message.startswith(f"Still waiting to acquire lock on {lock_file}")

    def test_lock_no_log_when_timeout_is_reached(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        # e.g. the `.gitignore` lock of a local dir: parallel downloads give up on it after 0.1s, which is expected
        lock_file = tmp_path / ".lock"

        with caplog.at_level(logging.INFO, logger="huggingface_hub.utils._fixes"):
            with WeakFileLock(lock_file):
                with pytest.raises(filelock.Timeout):
                    with WeakFileLock(lock_file, timeout=0.1):
                        pass

        assert [record for record in caplog.records if record.name == "huggingface_hub.utils._fixes"] == []
