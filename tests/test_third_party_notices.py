"""The list of open-source software we use: linked from every web page, naming what the apps ship,
and packed into the desktop apps."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTICES = 'https://github.com/hd152/originstack/blob/main/THIRD_PARTY_NOTICES.md'
# Pulled in by PyInstaller or maturin on the build machine only.
BUILD_ONLY = {'altgraph', 'macholib', 'maturin', 'packaging', 'pefile', 'pyinstaller-hooks-contrib',
              'pywin32-ctypes', 'setuptools'}


def _read(name):
    return (ROOT / name).read_text(encoding='utf-8')


@pytest.mark.parametrize('page', sorted(p.relative_to(ROOT / 'docs').as_posix()
                                        for p in (ROOT / 'docs').rglob('*.html')))
def test_every_page_footer_links_to_the_list(page):
    text = _read(f'docs/{page}')
    if '<footer>' not in text:
        pytest.skip('no footer')
    footer = text[text.index('<footer>'):text.index('</footer>')]
    assert footer.count(f'href="{NOTICES}"') == 1


def test_the_list_names_every_package_the_releases_pin():
    pinned = set(re.findall(r'^([\w.-]+)==', _read('packaging/constraints.txt'), re.M))
    assert BUILD_ONLY < pinned
    notices = _read('THIRD_PARTY_NOTICES.md').lower()
    missing = [n for n in sorted(pinned - BUILD_ONLY)
               if not re.search(rf'(?<![\w-]){re.escape(n.lower())}(?![\w-])', notices)]
    assert not missing


@pytest.mark.parametrize('name', ['LICENSE', 'THIRD_PARTY_NOTICES.md'])
def test_the_desktop_apps_carry_it(name):
    assert (ROOT / name).is_file()
    assert f"(str(ROOT / '{name}'), '.')" in _read('packaging/originstack.spec')
