"""The check for files missing from the latest release (tools/check_release_assets.py)."""
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))

import check_release_assets as cra  # noqa: E402

NOW = datetime(2026, 12, 27, 6, tzinfo=timezone.utc)
ANDROID = ['OriginStack-2.40.0-android.apk', 'OriginStack-2.40.0-android.apk.sha256', 'OriginStack-android.apk']


def _release(names, hours=48):
    return {'tag_name': 'v2.40.0', 'published_at': (NOW - timedelta(hours=hours)).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'assets': [{'name': n, 'state': 'uploaded'} for n in names]}


def test_the_website_links_are_found():
    linked = cra.linked_files()
    assert {'OriginStack-setup.exe', 'OriginStack-linux-x64.tar.gz', 'OriginStack-android.apk'} <= linked


def test_a_complete_release_passes():
    assert cra.verdict(_release(ANDROID + ['OriginStack-setup.exe']), {'OriginStack-setup.exe'}, NOW)[0] == 0


def test_a_release_without_the_android_app_fails_after_the_grace_period():
    names = ['OriginStack-setup.exe']
    code, text = cra.verdict(_release(names), set(names), NOW, grace_hours=24)
    assert code == 1
    assert all(n in text for n in ANDROID) and 'dev-notes/android.md' in text
    code, text = cra.verdict(_release(names, hours=3), set(names), NOW, grace_hours=24)
    assert code == 0 and 'OriginStack-android.apk' in text


def test_an_unfinished_upload_counts_as_missing():
    release = _release(ANDROID)
    release['assets'][2]['state'] = 'starter'
    assert cra.missing_files(release, set()) == ['OriginStack-android.apk']


def test_a_missing_desktop_file_is_named():
    code, text = cra.verdict(_release(ANDROID), {'OriginStack-setup.exe'}, NOW)
    assert code == 1 and 'OriginStack-setup.exe' in text and 'android.md' not in text


def test_the_page_offers_the_android_app_only_once_it_is_there():
    """Without the script, or when GitHub does not answer, no link may lead to a missing file."""
    pages = [ROOT / 'docs' / 'index.html', *ROOT.glob('docs/*/index.html')]
    assert len(pages) > 1
    for page in pages:
        text = page.read_text(encoding='utf-8')
        shown = re.sub(r'<(span|p)\b[^>]*\bdata-when-released\b[^>]*\bhidden\b[^>]*>.*?</\1>', '', text, flags=re.S)
        assert text.count('OriginStack-android.apk" data-asset=') == 2, page
        assert 'download/OriginStack-android.apk' not in shown, page
