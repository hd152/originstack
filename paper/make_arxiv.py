"""Build an arXiv source bundle for one of the papers.

    python paper/make_arxiv.py instrument|deconvolution [--tectonic PATH] [--out DIR]

Compiles the manuscript once with Tectonic to get its .bbl (arXiv does not run BibTeX), then
writes <out>/<paper>_arxiv.zip holding the manuscript with comments removed (arXiv publishes the
source), the .bbl, the figure PDFs and any class file in the paper's folder, plus
<out>/<paper>_abstract.txt: the abstract as plain text for arXiv's form (at most 1920 characters).
"""

import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABSTRACT_LIMIT = 1920

_PLAIN = [
    (r'\\,', ' '), (r'\{,\}', ','), (r'---', '-'), (r'--', '-'), (r'\\eadu', 'e-/ADU'), (r'\\%', '%'),
    (r'\$f/2\.2\$', 'f/2.2'), (r'\[O \{\\sc iii\}\]', '[OIII]'), (r'\\texttt\{([^}]*)\}', r'\1'),
    (r'\\emph\{([^}]*)\}', r'\1'), (r'`', "'"),
]


def strip_comments(tex: str) -> str:
    """Drop comment-only lines; keep a trailing % where a comment ended a line of text."""
    out = []
    for line in tex.split('\n'):
        m = re.search(r'(?<!\\)%', line)
        if m is None:
            out.append(line)
        elif line[:m.start()].strip():
            out.append(line[:m.start()] + '%')
    return '\n'.join(out)


def plain_abstract(tex: str) -> str:
    a = tex[tex.index('\\begin{abstract}') + len('\\begin{abstract}'):tex.index('\\end{abstract}')]
    for pattern, repl in _PLAIN:
        a = re.sub(pattern, repl, a)
    a = re.sub(r'\s+', ' ', a).strip()
    if '\\' in a or '$' in a:
        raise SystemExit(f'abstract still holds LaTeX, extend _PLAIN: {a}')
    if len(a) > ABSTRACT_LIMIT:
        raise SystemExit(f'abstract is {len(a)} characters, arXiv allows {ABSTRACT_LIMIT}')
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('paper', choices=['instrument', 'deconvolution'])
    ap.add_argument('--tectonic', default='tectonic')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()

    src = HERE / args.paper
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tex = (src / 'manuscript.tex').read_text(encoding='utf-8')
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp) / 'build'
        shutil.copytree(src, build)
        subprocess.run([args.tectonic, '-X', 'compile', '--keep-intermediates', 'manuscript.tex'],
                       cwd=build, check=True)
        files = {'manuscript.tex': strip_comments(tex).encode('utf-8'),
                 'manuscript.bbl': (build / 'manuscript.bbl').read_bytes()}
        for p in sorted((src / 'figures').glob('*.pdf')) + sorted(src.glob('*.cls')):
            files[p.relative_to(src).as_posix()] = p.read_bytes()
    zpath = out / f'{args.paper}_arxiv.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    (out / f'{args.paper}_abstract.txt').write_text(plain_abstract(tex) + '\n', encoding='utf-8')
    print(f'{zpath}: {", ".join(files)}')


if __name__ == '__main__':
    main()
