"""Docs must not link to files that exist only on one person's computer (#663)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'node_modules', 'build', 'dist', 'target', '__pycache__'}
LOCAL = re.compile(r'file:///|[A-Za-z]:[\\/]Users[\\/](?!me[\\/])[^\\/\s`]+[\\/]', re.IGNORECASE)


def _texts():
    for path in ROOT.rglob('*'):
        rel = path.relative_to(ROOT)
        if any(part.startswith('.') or part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if path.suffix.lower() in ('.md', '.html') and path.is_file():
            yield rel, path.read_text(encoding='utf-8', errors='replace')


def test_no_links_to_local_files_or_user_folders():
    found = [f'{rel}:{text.count(chr(10), 0, m.start()) + 1}: {m.group(0)}'
             for rel, text in _texts() for m in LOCAL.finditer(text)]
    assert not found, 'point at the file in this repository instead:\n' + '\n'.join(found[:20])
