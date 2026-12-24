"""tools/build_android_native.py: the download it links against."""
import hashlib
import io
import urllib.error

import pytest

from tools import build_android_native as ban


def _server(monkeypatch, answers):
    """``answers``: per call, the bytes to serve or an HTTP error code."""
    asked = []

    def urlopen(url, timeout=None):
        asked.append(url)
        a = answers[len(asked) - 1]
        if isinstance(a, int):
            raise urllib.error.HTTPError(url, a, 'no', {}, None)
        return io.BytesIO(a)
    monkeypatch.setattr(ban.urllib.request, 'urlopen', urlopen)
    monkeypatch.setitem(ban.PYTHON_SHA256, 'x86_64', hashlib.sha256(b'good').hexdigest())
    return asked


def test_a_refusing_host_is_left_for_the_mirror(monkeypatch):
    asked = _server(monkeypatch, [429, b'good'])
    assert ban.fetch_python('x86_64', waits=(0,)) == b'good'
    assert [u.split('/maven2')[0] + '/maven2' for u in asked] == list(ban.PYTHON_HOSTS)


def test_a_wrong_file_is_refused_and_all_hosts_are_tried_again(monkeypatch):
    asked = _server(monkeypatch, [b'bad', 503, 429, b'good'])
    assert ban.fetch_python('x86_64', waits=(0, 0)) == b'good'
    assert len(asked) == 4


def test_it_says_so_when_nothing_answers(monkeypatch):
    _server(monkeypatch, [429, 429])
    with pytest.raises(SystemExit, match='Could not download'):
        ban.fetch_python('x86_64', waits=(0,))
