"""The self-update check: src.utils.should_check_for_update (the gate) and its
wiring into the CLI (src.cli.main) and the Qt window (tests/test_qt_app.py).

src.net_query.check_for_update itself (the actual GitHub API call and version
comparison) is covered by tests/test_net_query.py::TestCheckForUpdate. These tests
are about *whether* it gets called at all, and what each caller does with the
result -- both must stay silent/harmless on any failure, since neither a CLI run
nor the app window opening may depend on network access.
"""
from __future__ import annotations

import os
import threading
from unittest import mock

import pytest

from src import utils


@pytest.fixture(autouse=True)
def _clean_env_and_offline_flag():
    had = os.environ.pop('ORIGINSTACK_NO_UPDATE_CHECK', None)
    from src import net_query
    net_query.set_offline(False)
    yield
    net_query.set_offline(False)
    if had is not None:
        os.environ['ORIGINSTACK_NO_UPDATE_CHECK'] = had


class TestShouldCheckForUpdate:
    def test_true_by_default(self):
        assert utils.should_check_for_update() is True

    def test_false_when_env_var_set(self):
        os.environ['ORIGINSTACK_NO_UPDATE_CHECK'] = '1'
        assert utils.should_check_for_update() is False

    def test_env_var_value_does_not_matter(self):
        """Any truthy string disables it -- '0' included, matching how most tools
        treat a presence-only opt-out env var (unset is the only way to mean 'on')."""
        os.environ['ORIGINSTACK_NO_UPDATE_CHECK'] = '0'
        assert utils.should_check_for_update() is False

    def test_false_when_offline_mode_is_active(self):
        from src import net_query
        net_query.set_offline(True)
        assert utils.should_check_for_update() is False

    def test_true_again_once_offline_mode_clears(self):
        from src import net_query
        net_query.set_offline(True)
        net_query.set_offline(False)
        assert utils.should_check_for_update() is True


class TestStorePackage:
    """A Microsoft Store (MSIX) install is updated by the Store, so it must not be offered the
    GitHub installer: the gate stays off there."""

    @staticmethod
    def _fake_kernel32(monkeypatch, result):
        import ctypes
        kernel32 = mock.MagicMock()
        if isinstance(result, Exception):
            kernel32.GetCurrentPackageFullName.side_effect = result
        else:
            kernel32.GetCurrentPackageFullName.return_value = result
        monkeypatch.setattr(ctypes, 'windll', mock.MagicMock(kernel32=kernel32), raising=False)
        monkeypatch.setattr(utils.sys, 'platform', 'win32')

    def test_false_off_windows(self, monkeypatch):
        monkeypatch.setattr(utils.sys, 'platform', 'linux')
        assert utils.running_from_store_package() is False

    def test_true_inside_a_package(self, monkeypatch):
        # A packaged process gets ERROR_INSUFFICIENT_BUFFER (122) for a zero-length buffer.
        self._fake_kernel32(monkeypatch, 122)
        assert utils.running_from_store_package() is True

    def test_false_for_an_unpackaged_install(self, monkeypatch):
        self._fake_kernel32(monkeypatch, 15700)  # APPMODEL_ERROR_NO_PACKAGE
        assert utils.running_from_store_package() is False

    def test_falls_back_to_the_install_path(self, monkeypatch):
        self._fake_kernel32(monkeypatch, OSError('no such API'))
        monkeypatch.setattr(utils.sys, 'executable',
                            'C:\\Program Files\\WindowsApps\\OriginStack_2.32.0.0_x64\\OriginStack.exe')
        assert utils.running_from_store_package() is True
        monkeypatch.setattr(utils.sys, 'executable', 'C:\\Program Files\\OriginStack\\OriginStack.exe')
        assert utils.running_from_store_package() is False

    def test_gate_off_in_a_store_install(self, monkeypatch):
        monkeypatch.setattr(utils, 'running_from_store_package', lambda: True)
        assert utils.should_check_for_update() is False

    def test_gate_on_outside_the_store(self, monkeypatch):
        monkeypatch.setattr(utils, 'running_from_store_package', lambda: False)
        assert utils.should_check_for_update() is True


class TestCliWiring:
    def test_no_thread_started_when_disabled(self, monkeypatch):
        import sys

        from src import cli
        monkeypatch.setattr(cli, 'should_check_for_update', lambda: False)
        started = []
        monkeypatch.setattr(threading, 'Thread',
                            lambda *a, **k: started.append(1) or mock.MagicMock())
        monkeypatch.setattr(sys, 'argv', ['originstack', '-d', 'nonexistent_dir_xyz'])
        with pytest.raises(SystemExit):
            cli.main()
        assert not started, 'no update-check thread should start when disabled'

    def test_notice_printed_after_a_successful_run(self, monkeypatch, capsys, tmp_path):
        import sys

        from src import cli
        monkeypatch.setattr(cli, 'should_check_for_update', lambda: True)
        monkeypatch.setattr(cli, 'process_directory', lambda *a, **k: None)

        # Run the background check inline (same thread) so the result is
        # deterministically ready by the time main() looks for it, rather than
        # racing a real thread in a test.
        class ImmediateThread:
            def __init__(self, target=None, daemon=None):
                self._target = target

            def start(self):
                self._target()
        monkeypatch.setattr(threading, 'Thread', ImmediateThread)
        monkeypatch.setattr('src.net_query.check_for_update',
                           lambda *a, **k: {'version': '9.9.9', 'url': 'https://example.invalid/new'})
        monkeypatch.setattr(sys, 'argv', ['originstack', '-d', str(tmp_path), '-o', str(tmp_path / 'out.fits')])

        cli.main()
        out = capsys.readouterr().out
        assert 'v9.9.9' in out and 'https://example.invalid/new' in out

    def test_no_notice_when_check_finds_nothing(self, monkeypatch, capsys, tmp_path):
        import sys

        from src import cli
        monkeypatch.setattr(cli, 'should_check_for_update', lambda: True)
        monkeypatch.setattr(cli, 'process_directory', lambda *a, **k: None)

        class ImmediateThread:
            def __init__(self, target=None, daemon=None):
                self._target = target

            def start(self):
                self._target()
        monkeypatch.setattr(threading, 'Thread', ImmediateThread)
        monkeypatch.setattr('src.net_query.check_for_update', lambda *a, **k: None)
        monkeypatch.setattr(sys, 'argv', ['originstack', '-d', str(tmp_path), '-o', str(tmp_path / 'out.fits')])

        cli.main()
        assert 'Update available' not in capsys.readouterr().out and 'newer OriginStack' not in capsys.readouterr().out

    @pytest.mark.parametrize('extra', [['--offline'], ['--config', 'CONFIG']])
    def test_offline_starts_no_check(self, monkeypatch, tmp_path, extra):
        """``offline = true`` in a config file counts as much as the flag: the check used to start
        before the file was read."""
        import sys

        from src import cli, net_query
        cfg = tmp_path / 'my.toml'
        cfg.write_text('offline = true\n', encoding='utf-8')
        monkeypatch.setattr(net_query, '_OFFLINE', False)
        monkeypatch.setattr(utils, 'running_from_store_package', lambda: False)
        monkeypatch.delenv('ORIGINSTACK_NO_UPDATE_CHECK', raising=False)
        monkeypatch.setattr(cli, 'process_directory', lambda *a, **k: None)
        checked = []
        monkeypatch.setattr('src.net_query.check_for_update', lambda *a, **k: checked.append(1))

        class ImmediateThread:
            def __init__(self, target=None, daemon=None):
                self._target = target

            def start(self):
                self._target()
        monkeypatch.setattr(threading, 'Thread', ImmediateThread)
        argv = ['originstack', '-d', str(tmp_path), '-o', str(tmp_path / 'out.fits')]
        monkeypatch.setattr(sys, 'argv', argv)
        cli.main()
        assert checked == [1]                       # online: it does run
        monkeypatch.setattr(sys, 'argv', argv + [str(cfg) if e == 'CONFIG' else e for e in extra])
        cli.main()
        assert checked == [1]
        assert net_query.is_offline()
