# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Migration checks distinguish missing data from present uncommitted files."""

from pathlib import Path
import subprocess
from helpers import load_script


def _checker(tmp_path, monkeypatch):
    module = load_script('setup/check_migration.py', 'migration_checker')
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    monkeypatch.setattr(module, 'BASE_REQUIRED', {'docs/migration.md', 'generated/sample.hdf5'})
    return module


def test_new_and_ignored_restored_files_are_inspected(tmp_path, monkeypatch):
    """A present ignored sample is retained and flagged for backup, never called missing."""
    checker = _checker(tmp_path, monkeypatch)
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'generated').mkdir()
    (tmp_path / '.gitignore').write_text('generated/\n')
    (tmp_path / 'docs/migration.md').write_text('Recovery instructions')
    (tmp_path / 'generated/sample.hdf5').write_bytes(b'actual local recording')
    report = checker.inspect_migration(tmp_path)
    assert report['errors'] == []
    assert any('docs/migration.md' in warning for warning in report['warnings'])
    assert any('generated/sample.hdf5' in warning for warning in report['warnings'])


def test_pointer_or_missing_required_sample_is_an_error(tmp_path, monkeypatch):
    """Required recordings must exist as downloaded entities even if git ignores them."""
    checker = _checker(tmp_path, monkeypatch)
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'generated').mkdir()
    (tmp_path / 'docs/migration.md').write_text('Recovery instructions')
    report = checker.inspect_migration(tmp_path)
    assert any('文件缺失：generated/sample.hdf5' in error for error in report['errors'])
    (tmp_path / 'generated/sample.hdf5').write_bytes(
        b'version https://git-lfs.github.com/spec/v1\noid sha256:placeholder\nsize 100\n')
    report = checker.inspect_migration(tmp_path)
    assert any('LFS 实体未下载' in error for error in report['errors'])
