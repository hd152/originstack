"""The console progress line, and that it stays out of the way of the console-less desktop process."""

import io

import pytest

import src.utils as utils
from src.utils import _progress_line, progress_bar, progress_disabled


class _Clock:
    """time.monotonic() that moves half a second per call, so every step is drawn."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.5
        return self.now


def _console(monkeypatch):
    """A stand-in stderr. Called in the test body: pytest puts its own back after the fixtures ran."""
    stream = io.StringIO()
    monkeypatch.setattr(utils.sys, 'stderr', stream)
    monkeypatch.setattr(utils.time, 'monotonic', _Clock())
    return stream


def _screen(text):
    """What one terminal line shows after ``text`` (carriage returns overwrite)."""
    line = []
    for part in text.split('\r'):
        line[:len(part)] = part
    return ''.join(line).rstrip()


def test_progress_bar_is_disabled_when_stderr_is_missing(monkeypatch):
    monkeypatch.setattr(utils.sys, 'stderr', None)
    assert progress_disabled() is True
    assert list(progress_bar([1, 2], disable=progress_disabled())) == [1, 2]


def test_progress_bar_remains_enabled_for_a_writable_stderr(monkeypatch):
    monkeypatch.setattr(utils.sys, 'stderr', io.StringIO())
    assert progress_disabled() is False
    assert progress_disabled(verbose=True) is True


def test_progress_bar_is_disabled_for_a_closed_stderr(monkeypatch):
    stderr = io.StringIO()
    stderr.close()
    monkeypatch.setattr(utils.sys, 'stderr', stderr)

    assert progress_disabled() is True


def test_disabled_bar_writes_nothing(monkeypatch):
    console = _console(monkeypatch)
    assert list(progress_bar(iter('abc'), total=3, disable=True)) == ['a', 'b', 'c']
    assert console.getvalue() == ''


def test_items_pass_through_and_the_line_is_cleared(monkeypatch):
    console = _console(monkeypatch)
    seen = []
    for item in progress_bar(iter('abcd'), total=4, desc='  Processing', unit='frame'):
        seen.append((item, _screen(console.getvalue())))

    assert [item for item, _ in seen] == ['a', 'b', 'c', 'd']
    assert seen[0][1].startswith('  Processing:   0%|') and '| 0/4 [' in seen[0][1]
    assert seen[3][1].startswith('  Processing:  75%|') and '| 3/4 [' in seen[3][1]
    assert _screen(console.getvalue()) == ''
    assert '\n' not in console.getvalue()


def test_the_line_is_cleared_when_the_loop_is_cancelled(monkeypatch):
    console = _console(monkeypatch)
    with pytest.raises(RuntimeError):
        for item in progress_bar(range(5), desc='Aligning'):
            if item == 2:
                raise RuntimeError('cancelled')
    assert 'Aligning' in console.getvalue()
    assert _screen(console.getvalue()) == ''


def test_an_error_from_the_iterable_reaches_the_caller(monkeypatch):
    console = _console(monkeypatch)
    def broken():
        yield 1
        raise ValueError('bad frame')

    with pytest.raises(ValueError, match='bad frame'):
        list(progress_bar(broken(), total=2))
    assert _screen(console.getvalue()) == ''


def test_redraws_are_rate_limited(monkeypatch):
    console = _console(monkeypatch)
    monkeypatch.setattr(utils.time, 'monotonic', lambda: 1.0)
    assert len(list(progress_bar(range(1000)))) == 1000
    assert console.getvalue().count('%|') == 1


def test_a_console_that_goes_away_does_not_stop_the_run(monkeypatch):
    class Gone(io.StringIO):
        def write(self, text):
            raise BrokenPipeError

    monkeypatch.setattr(utils.sys, 'stderr', Gone())
    monkeypatch.setattr(utils.time, 'monotonic', _Clock())
    assert list(progress_bar(range(5))) == [0, 1, 2, 3, 4]


def test_length_is_taken_from_the_iterable_or_left_out(monkeypatch):
    console = _console(monkeypatch)
    list(progress_bar([1, 2, 3], unit='frame'))
    assert '/3 [' in console.getvalue()
    list(progress_bar(iter(lambda: 0, 0), unit='frame'))
    assert ': 0 frame [' in console.getvalue()


def test_line_text():
    line = _progress_line('  Stacking', 'frame', 30, 120, 60.0, 100)
    assert line.rstrip() == ('  Stacking:  25%|' + '█' * 10 + ' ' * 30
                             + '| 30/120 [1m 0.0s<3m 0.0s, 2.0 s/frame]')
    assert '2.0 frame/s]' in _progress_line('x', 'frame', 120, 120, 60.0, 100)
    assert '<?]' in _progress_line('x', 'frame', 0, 120, 0.0, 100)


@pytest.mark.parametrize('width', [10, 40, 79, 200])
@pytest.mark.parametrize('n, total', [(0, 0), (0, 7), (3, 7), (7, 7), (9, 7), (5, 0)])
def test_line_fills_the_width_exactly(width, n, total):
    assert len(_progress_line('  Registering', 'frame', n, total, 12.0, width)) == width
    wide = _progress_line('  M31 星雲', 'frame', n, total, 12.0, width)
    assert len(wide) + 2 == width                       # two characters of two cells each


def test_plain_characters_where_the_console_is_not_unicode(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(utils.sys, 'stderr', io.TextIOWrapper(raw, encoding='cp1252', write_through=True))
    monkeypatch.setattr(utils.time, 'monotonic', _Clock())
    assert list(progress_bar(range(4))) == [0, 1, 2, 3]
    assert b'#' in raw.getvalue()
