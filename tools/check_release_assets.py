"""Check that the latest GitHub release has every file it should have.

The Android app is signed and attached by hand after the release exists (dev-notes/android.md),
so nothing in the release's own workflow can notice that the step was forgotten. This does:

    python tools/check_release_assets.py                    # exit 1 when a file is missing
    python tools/check_release_assets.py --grace-hours 24   # not yet for a release younger than that

It looks for the Android files and for every file the website links to under
``releases/latest/download/``. ``.github/workflows/release-assets.yml`` runs it every day.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

DOCS = Path(__file__).resolve().parent.parent / 'docs'
API = 'https://api.github.com/repos/hd152/originstack/releases/latest'
_LINK = re.compile(r'https://github\.com/hd152/originstack/releases/latest/download/([^"\'<>\s?#]+)')


def linked_files(docs: Path = DOCS) -> Set[str]:
    """The files the English pages link to in the latest release."""
    return {name for page in docs.glob('*.html') for name in _LINK.findall(page.read_text(encoding='utf-8'))}


def android_files(tag: str) -> List[str]:
    apk = f'OriginStack-{tag[1:] if tag.startswith("v") else tag}-android.apk'
    return [apk, apk + '.sha256', 'OriginStack-android.apk']


def missing_files(release: Dict, linked: Set[str]) -> List[str]:
    # An upload that broke off stays in the list with another state.
    have = {a['name'] for a in release['assets'] if a.get('state', 'uploaded') == 'uploaded'}
    return sorted((linked | set(android_files(release['tag_name']))) - have)


def age_hours(release: Dict, now: datetime) -> float:
    published = datetime.fromisoformat(release['published_at'].replace('Z', '+00:00'))
    return (now - published).total_seconds() / 3600


def verdict(release: Dict, linked: Set[str], now: datetime, grace_hours: float = 0.0):
    """(exit code, message)"""
    tag, missing = release['tag_name'], missing_files(release, linked)
    if not missing:
        return 0, f'{tag} has every file.'
    text = f'{tag} lacks {", ".join(missing)}.'
    if set(missing) & set(android_files(tag)):
        text += ' Sign the APK and attach its three files: dev-notes/android.md, "By hand".'
    if set(missing) - set(android_files(tag)):
        text += ' The website links to the others: look at the release workflow\'s run for this tag.'
    if age_hours(release, now) < grace_hours:
        return 0, f'{text} The release is less than {grace_hours:g} hours old, so this is not a failure yet.'
    return 1, text


def latest_release() -> Dict:
    headers = {'Accept': 'application/vnd.github+json', 'User-Agent': 'release-check'}
    if os.environ.get('GH_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['GH_TOKEN']
    with urllib.request.urlopen(urllib.request.Request(API, headers=headers), timeout=30) as r:
        return json.load(r)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--grace-hours', type=float, default=0.0,
                    help='do not fail for a release younger than this (default 0)')
    args = ap.parse_args(argv)
    code, text = verdict(latest_release(), linked_files(), datetime.now(timezone.utc), args.grace_hours)
    if os.environ.get('GITHUB_ACTIONS'):
        text = f'::{"error" if code else "notice"} title=Release files::{text}'
    print(text)
    return code


if __name__ == '__main__':
    sys.exit(main())
