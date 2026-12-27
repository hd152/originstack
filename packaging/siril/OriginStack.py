"""
SPDX-License-Identifier: GPL-3.0-or-later
Author: Tom Davenport (c) 2026
Contact: https://github.com/hd152/originstack/issues

OriginStack for Siril
=====================

Stacks a folder of light frames with OriginStack (https://github.com/hd152/originstack) and opens
the result in Siril. OriginStack was written for the Celestron Origin and also reads Seestar,
DWARF, DSLR and dedicated-camera sessions: calibration, registration, stacking, gradient removal,
colour calibration and denoising run on the folder with no settings to choose.

What it installs: the first run downloads the OriginStack stacker (the command-line part of the
desktop app, without its window, a few MB) from the project's GitHub releases into Siril's user
data folder, and asks Siril's Python for the packages it needs (numpy, scipy, Pillow, plus
psutil, tifffile and rawpy where they install). Later runs use what is there; "Update" fetches a
newer release. The only network use of this script is GitHub (release list and download);
OriginStack itself looks up the target's name on SIMBAD and Gaia stars for colour calibration,
as the desktop app does.

How it runs: OriginStack runs as a separate process with Siril's own Python, so a long stack
does not hold Siril up, and Cancel stops it. Its log goes to Siril's log and its progress to
Siril's progress bar. When it is done the linear stack (or, if chosen, OriginStack's finished
picture) is loaded into Siril.

Needs Siril 1.4 or later and Python 3.11 or later in Siril's environment.

Command line (Siril's command line or a .ssf script), no window:
    pyscript OriginStack.py -d "/path/to/session" [-o "/path/to/out.fits"] [--processed]
                            [--no-auto] [--update] [-- more OriginStack options]
Options after "--" go to OriginStack unchanged (see `originstack.py --help`).
"""

# Version history
# 1.0.2 Linux: when system libraries that Qt needs are missing, the window opens through Wayland, or
#       a message names the packages to install (Python used to end with "signal 6").
#       Linux and macOS: Cancel lets OriginStack delete its temporary files, which can be many GB.
# 1.0.1 The finished picture opens stretched, as in OriginStack's own preview (a 16-bit PNG).
#       When a run fails under siril-cli the open image is closed, so the next image command
#       stops the .ssf file instead of working on the wrong picture.
# 1.0.0 First release: stack a folder, load the linear stack or the finished picture,
#       install and update the OriginStack engine from GitHub releases.

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

import sirilpy as s

SCRIPT_VERSION = "1.0.2"
REPO = "hd152/originstack"
API = "https://api.github.com/repos/" + REPO
USER_AGENT = "OriginStack-Siril-script/" + SCRIPT_VERSION
MIN_PYTHON = (3, 11)
RESULT_FOLDER = "OriginStack"

# Files of a source archive that make up the engine (the rest of the repository is not needed).
SOURCE_TOP_FILES = ("originstack.py", "VERSION", "LICENSE", "THIRD_PARTY_NOTICES.md", "requirements.txt")
SOURCE_SKIP_DIRS = ("src/qt_app/",)
OPTIONAL_PACKAGES = ["psutil>=5.9", "tifffile>=2023.1", "rawpy>=0.19", "certifi"]

# More options that need OriginStack's post-processing: with one of these it runs even when the
# linear stack is what opens in Siril.
POST_OPTIONS = ("--export", "--remove-stars", "--starless-process", "--detail-check",
                "--uncertainty-propagate", "--hdr-combine", "--share-card", "--annotate",
                "--from-stack")

# The window's icon: OriginStack's own, 64 px PNG in base64 (Siril wants scripts in one file).
# Written by tools/make_icon.py.
ICON_PNG = (
    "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"
)

# A progress line from OriginStack: "  Registering:  83%|█████     | 5/6 [3.0s<0.6s, 1.6 frame/s]"
_PROGRESS_RE = re.compile(r"^\s*([A-Za-z][\w .+\-/]*?):\s+(\d{1,3})%\|")


class EngineError(Exception):
    """Something about installing or running OriginStack; the message is for the user."""


# ---------------------------------------------------------------------------------------------
# Engine: finding, installing and updating the OriginStack stacker
# ---------------------------------------------------------------------------------------------

def platform_name() -> Optional[str]:
    """The engine platform name for this computer, or None where no native build exists."""
    machine = platform.machine().lower()
    system = sys.platform
    if system.startswith("win") and machine in ("amd64", "x86_64"):
        return "windows-x64"
    if system.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    if system == "darwin":
        return "macos-arm64" if machine in ("arm64", "aarch64") else "macos-x86_64"
    return None


def parse_requirement(req: str) -> Tuple[str, Optional[str]]:
    """'numpy>=2.4.6' -> ('numpy', '>=2.4.6'); 'certifi' -> ('certifi', None)."""
    m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*(.*?)\s*$", req)
    if not m:
        raise ValueError("not a requirement: " + req)
    return m.group(1), (m.group(2) or None)


def requirements_from_text(text: str) -> List[str]:
    """The uncommented lines of a requirements.txt, without PySide6 (the window toolkit)."""
    out = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-") or line.lower().startswith("pyside6"):
            continue
        out.append(line)
    return out


class Engine:
    """An installed engine: a folder holding originstack.py, src/ and engine.json."""

    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "engine.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)

    @property
    def version(self) -> str:
        return str(self.manifest.get("version", "?"))

    @property
    def entry(self) -> str:
        return os.path.join(self.path, self.manifest.get("entry", "originstack.py"))

    @property
    def native(self) -> bool:
        return bool(self.manifest.get("native"))

    def has_option(self, flag: str) -> bool:
        """True when this engine's command line knows ``flag`` (an older release stops on one
        it does not know)."""
        try:
            with open(os.path.join(self.path, "src", "cli.py"), encoding="utf-8") as f:
                return "'{}'".format(flag) in f.read()
        except OSError:
            return False

    def describe(self) -> str:
        if self.native:
            return "OriginStack {} with its native kernels".format(self.version)
        return "OriginStack {} (numpy only, slower than the desktop app)".format(self.version)


class EngineStore:
    """Where engines live: <Siril user data>/originstack/, current.json naming the one in use."""

    def __init__(self, root: str):
        self.root = root

    @property
    def _current_file(self) -> str:
        return os.path.join(self.root, "current.json")

    def current(self) -> Optional[Engine]:
        try:
            with open(self._current_file, encoding="utf-8") as f:
                folder = json.load(f)["folder"]
            # only a plain folder name inside the store is accepted
            if os.path.basename(folder) != folder or not folder.startswith("engine-"):
                return None
            eng = Engine(os.path.join(self.root, folder))
            return eng if os.path.isfile(eng.entry) else None
        except (OSError, ValueError, KeyError):
            return None

    def install_zip(self, zip_path: str, source: str, kind: str) -> Engine:
        """Unpack a downloaded archive into a new engine folder and make it the current one.
        kind 'engine' is a release's engine archive (has engine.json); 'source' is GitHub's
        source archive of a release, from which only the stacker's files are taken."""
        os.makedirs(self.root, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="unpack-", dir=self.root)
        try:
            if kind == "engine":
                _extract_engine_archive(zip_path, tmp)
            else:
                _extract_source_archive(zip_path, tmp)
            with open(os.path.join(tmp, "engine.json"), encoding="utf-8") as f:
                manifest = json.load(f)
            version = re.sub(r"[^0-9A-Za-z.\-]", "_", str(manifest.get("version", "unknown")))
            folder = "engine-" + version + ("-" + manifest["platform"]
                                            if manifest.get("platform") not in (None, "any") else "")
            final = os.path.join(self.root, folder)
            if os.path.isdir(final):
                shutil.rmtree(final)
            os.replace(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        with open(self._current_file, "w", encoding="utf-8") as f:
            json.dump({"folder": folder, "source": source,
                       "installed": datetime.now(timezone.utc).isoformat(timespec="seconds")}, f, indent=2)
        self._remove_others(folder)
        return Engine(final)

    def _remove_others(self, keep: str):
        for name in os.listdir(self.root):
            p = os.path.join(self.root, name)
            if name != keep and os.path.isdir(p) and name.startswith(("engine-", "unpack-")):
                shutil.rmtree(p, ignore_errors=True)


def _safe_target(dest: str, rel: str) -> str:
    """dest/rel, refusing names that would land outside dest."""
    rel = rel.replace("\\", "/")
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or ".." in rel.split("/"):
        raise EngineError("The download holds an unsafe file name ({}); nothing was installed.".format(rel))
    target = os.path.realpath(os.path.join(dest, rel))
    if not target.startswith(os.path.realpath(dest) + os.sep):
        raise EngineError("The download holds an unsafe file name ({}); nothing was installed.".format(rel))
    return target


def _write_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: str):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with zf.open(info) as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)


def _extract_engine_archive(zip_path: str, dest: str):
    """A release's originstack-engine-*.zip: every entry sits under one top folder."""
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/", 1)
            if len(parts) != 2 or not parts[1]:
                continue
            _write_member(zf, info, _safe_target(dest, parts[1]))
    if not os.path.isfile(os.path.join(dest, "engine.json")):
        raise EngineError("The downloaded engine archive has no engine.json; nothing was installed.")


def _extract_source_archive(zip_path: str, dest: str):
    """GitHub's source archive of a release: take originstack.py, src/ (not the Qt window) and
    the licence and version files, and write engine.json from requirements.txt."""
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/", 1)
            if len(parts) != 2:
                continue
            rel = parts[1]
            if rel in SOURCE_TOP_FILES or (rel.startswith("src/") and not rel.startswith(SOURCE_SKIP_DIRS)
                                           and "/__pycache__/" not in rel):
                _write_member(zf, info, _safe_target(dest, rel))
    try:
        with open(os.path.join(dest, "VERSION"), encoding="utf-8") as f:
            version = f.read().strip()
        with open(os.path.join(dest, "requirements.txt"), encoding="utf-8") as f:
            requires = requirements_from_text(f.read())
    except OSError:
        raise EngineError("The downloaded archive is not an OriginStack release; nothing was installed.")
    if not os.path.isfile(os.path.join(dest, "originstack.py")):
        raise EngineError("The downloaded archive is not an OriginStack release; nothing was installed.")
    manifest = {"name": "originstack-engine", "version": version, "platform": "any",
                "python_requires": ">=3.11", "requires": requires, "optional": OPTIONAL_PACKAGES,
                "entry": "originstack.py", "native": None}
    with open(os.path.join(dest, "engine.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def http_get_json(url: str) -> dict:
    import requests  # sirilpy depends on requests, so Siril's Python has it
    r = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
                     timeout=(10, 30))
    if r.status_code == 404:
        raise EngineError("GitHub has no such OriginStack release ({}).".format(url.rsplit("/", 1)[-1]))
    if r.status_code != 200:
        raise EngineError("GitHub answered HTTP {} for the OriginStack release list. "
                          "Try again later.".format(r.status_code))
    return r.json()


def http_get_text(url: str) -> str:
    import requests
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(10, 30))
    r.raise_for_status()
    return r.text


def release_info(version: Optional[str] = None) -> dict:
    """GitHub's description of the latest release, or of release v<version>."""
    if version:
        return http_get_json("{}/releases/tags/v{}".format(API, version.lstrip("v")))
    return http_get_json(API + "/releases/latest")


def pick_download(release: dict, plat: Optional[str]) -> Dict[str, Optional[str]]:
    """What to download from a release: this platform's engine archive, else the any-platform
    one, else GitHub's source archive (releases from before the engine archives existed)."""
    version = str(release.get("tag_name", "")).lstrip("v")
    assets = {a.get("name"): a for a in release.get("assets", [])}
    names = []
    if plat:
        names.append("originstack-engine-{}-{}.zip".format(version, plat))
    names.append("originstack-engine-{}.zip".format(version))
    for name in names:
        a = assets.get(name)
        if a:
            digest = a.get("digest") or ""
            sha = digest.split(":", 1)[1] if digest.startswith("sha256:") else None
            sums = assets.get(name + ".sha256")
            return {"kind": "engine", "name": name, "url": a["browser_download_url"], "sha256": sha,
                    "sha256_url": sums["browser_download_url"] if sums else None,
                    "size": a.get("size"), "version": version}
    url = release.get("zipball_url")
    if not url:
        raise EngineError("That OriginStack release has nothing to download.")
    return {"kind": "source", "name": "originstack-{}-source.zip".format(version), "url": url,
            "sha256": None, "sha256_url": None, "size": None, "version": version}


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_install(store: EngineStore, release: dict, download: Callable[[str, str], bool],
                         log: Callable[[str], None]) -> Engine:
    """Download the release's engine with `download(url, path)`, check it, install it."""
    choice = pick_download(release, platform_name())
    expected = choice["sha256"]
    if expected is None and choice["sha256_url"]:
        expected = http_get_text(choice["sha256_url"]).split()[0].strip().lower()
    size = " ({:.1f} MB)".format(choice["size"] / 1e6) if choice["size"] else ""
    log("Downloading {}{} from GitHub...".format(choice["name"], size))
    os.makedirs(store.root, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="download-", dir=store.root)
    try:
        path = os.path.join(tmp_dir, choice["name"])
        if not download(choice["url"], path) or not os.path.isfile(path):
            raise EngineError("The OriginStack download did not finish. Check the internet "
                              "connection and try again.")
        if expected:
            got = sha256_of(path)
            if got != expected:
                raise EngineError("The downloaded file does not match the release's checksum "
                                  "(expected {}, got {}); nothing was installed.".format(expected[:12], got[:12]))
        elif choice["kind"] == "engine":
            raise EngineError("The release gives no checksum for {}; nothing was installed.".format(choice["name"]))
        return store.install_zip(path, choice["url"], choice["kind"])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _versions_ok_in_fresh_python(reqs: List[str]) -> bool:
    """True when a new Python process sees every requirement met (after an upgrade of a
    package this process already imported, which sirilpy would otherwise ask to restart for)."""
    code = ("import sys\nfrom importlib import metadata\nfrom packaging.requirements import Requirement\n"
            "ok = True\n"
            "for r in sys.argv[1:]:\n"
            "    req = Requirement(r)\n"
            "    try:\n"
            "        ok = ok and (metadata.version(req.name) in req.specifier)\n"
            "    except metadata.PackageNotFoundError:\n"
            "        ok = False\n"
            "sys.exit(0 if ok else 1)\n")
    try:
        return subprocess.run([sys.executable, "-c", code] + list(reqs), timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install_requirements(engine: Engine, log: Callable[[str], None],
                         ensure: Callable = None) -> List[str]:
    """Ask Siril's Python for the engine's packages. Returns the optional ones that failed."""
    ensure = ensure or s.ensure_installed
    required = list(engine.manifest.get("requires", []))
    for req in required:
        name, spec = parse_requirement(req)
        try:
            ensure(name, version_constraints=spec)
        except SystemExit:
            # sirilpy upgraded a package this process already imported (numpy) and asks for a
            # restart; the engine runs in a new process, so check there instead.
            if not _versions_ok_in_fresh_python([req]):
                raise EngineError("Siril's Python could not get {}. Restart Siril and run the "
                                  "script again.".format(req))
        except Exception as e:
            raise EngineError("Siril's Python could not install {}: {}".format(req, e))
    missing = []
    for req in engine.manifest.get("optional", []):
        name, spec = parse_requirement(req)
        try:
            ensure(name, version_constraints=spec)
        except (Exception, SystemExit):
            missing.append(name)
    if missing:
        log("Optional packages not installed: {} (OriginStack runs without them: no RAW "
            "or TIFF files without rawpy/tifffile).".format(", ".join(missing)))
    return missing


# ---------------------------------------------------------------------------------------------
# Running OriginStack
# ---------------------------------------------------------------------------------------------

def default_output(session: str, wd: Optional[str] = None) -> str:
    """Where the stack goes: an OriginStack folder beside the session folder (not inside it, so
    a later run on the session never sees its own results), named after the session."""
    session = os.path.abspath(session.rstrip("/\\") or session)
    name = os.path.basename(session) or "stack"
    parent = os.path.dirname(session)
    if wd:
        wd = os.path.abspath(wd)
        # Siril's working folder, unless it is the session or inside it
        try:
            inside = os.path.commonpath([wd, session]) == session
        except ValueError:   # Windows: on different drives
            inside = False
        if not inside:
            parent = wd
    return os.path.join(parent, RESULT_FOLDER, name + ".fits")


def build_command(engine: Engine, session: str, output: str, auto: bool = True,
                  processed: bool = False, extra: Optional[List[str]] = None) -> List[str]:
    cmd = [sys.executable, "-u", engine.entry, "-d", session, "-o", output]
    if not auto:
        cmd.append("--no-auto")
    extra = list(extra or [])
    if processed:
        # the finished picture, stretched, in 16 bits; joined with the user's own --export, as
        # OriginStack takes only the last one
        formats, extra = _take_export(extra)
        cmd += ["--export", ",".join(["png16"] + [f for f in formats if f != "png16"])]
    elif (engine.has_option("--linear-only")
          and not any(x.split("=", 1)[0] in POST_OPTIONS + ("--linear-only",) for x in extra)):
        # the linear stack is saved before post-processing, which would only cost time
        cmd.append("--linear-only")
    cmd += extra
    return cmd


def _take_export(extra: List[str]) -> Tuple[List[str], List[str]]:
    """The formats of the --export in `extra` (the last one counts), and `extra` without it."""
    formats, rest, i = [], [], 0
    while i < len(extra):
        if extra[i] == "--export" and i + 1 < len(extra):
            value, i = extra[i + 1], i + 2
        elif extra[i].startswith("--export="):
            value, i = extra[i].split("=", 1)[1], i + 1
        else:
            rest.append(extra[i])
            i += 1
            continue
        formats = [f.strip() for f in value.split(",") if f.strip()]
    return formats, rest


def result_file(output: str, processed: bool) -> str:
    """The file to open in Siril: the linear stack, or OriginStack's finished picture."""
    return os.path.splitext(output)[0] + "_16bit.png" if processed else output


def split_output(chunk_text: str, carry: str) -> Tuple[List[str], str]:
    """Split streamed output into whole lines (progress lines end with \\r, others with \\n)."""
    text = carry + chunk_text
    parts = re.split(r"\r\n|\r|\n", text)
    return parts[:-1], parts[-1]


class Runner:
    """Runs OriginStack in its own process and passes its log and progress to callbacks."""

    CANCEL_GRACE = 10.0     # seconds OriginStack gets to delete its temporary files

    def __init__(self, cmd: List[str], cwd: str, on_line: Callable[[str], None],
                 on_progress: Callable[[str, float], None]):
        self.cmd = cmd
        self.cwd = cwd
        self.on_line = on_line
        self.on_progress = on_progress
        self.proc = None
        self.cancelled = False
        self._last_progress = 0.0

    def cancel(self):
        self.cancelled = True
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                if sys.platform.startswith("win"):
                    p.terminate()       # the next run deletes what this leaves behind
                else:
                    # as Ctrl+C: terminate() would leave its temporary files on the disk
                    p.send_signal(signal.SIGINT)
                    t = threading.Timer(self.CANCEL_GRACE, self._force_stop, (p,))
                    t.daemon = True
                    t.start()
            except OSError:
                pass

    @staticmethod
    def _force_stop(p):
        if p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass

    def _handle(self, line: str):
        m = _PROGRESS_RE.match(line)
        if m:
            now = time.monotonic()
            pct = min(100, int(m.group(2)))
            if now - self._last_progress > 0.25 or pct == 100:
                self._last_progress = now
                self.on_progress(m.group(1).strip(), pct / 100.0)
            return
        line = line.rstrip()
        if line.strip():
            self.on_line(line)

    def run(self) -> int:
        env = dict(os.environ)
        env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        kwargs = {}
        if sys.platform.startswith("win"):
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        os.makedirs(self.cwd, exist_ok=True)
        # Siril's own Python runs the engine (also inside a Flatpak sandbox), so no flatpak-spawn
        self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kwargs)
        carry = ""
        while True:
            chunk = self.proc.stdout.read1(65536) if hasattr(self.proc.stdout, "read1") \
                else self.proc.stdout.read(4096)
            if not chunk:
                break
            lines, carry = split_output(chunk.decode("utf-8", errors="replace"), carry)
            for line in lines:
                self._handle(line)
        if carry:
            self._handle(carry)
        return self.proc.wait()


class Job:
    """One stacking run, from the engine check to the result opening in Siril. Used by both the
    window and the command line; talks to Siril through `siril`."""

    def __init__(self, siril, store: EngineStore, session: str, output: str, auto: bool = True,
                 processed: bool = False, extra: Optional[List[str]] = None, update: bool = False,
                 engine_version: Optional[str] = None, load: bool = True, update_only: bool = False):
        self.siril = siril
        self.store = store
        self.session = os.path.abspath(session)
        self.output = os.path.abspath(output)
        self.auto = auto
        self.processed = processed
        self.extra = extra or []
        self.update = update
        self.engine_version = engine_version
        self.load = load
        self.update_only = update_only
        self.runner = None
        self.cancelled = False

    # Siril calls never raise into the run: a log line that could not be sent is not a failure
    def log(self, text: str, color=None):
        try:
            if color is None:
                self.siril.log(text)
            else:
                self.siril.log(text, color)
        except Exception:
            print(text)

    def progress(self, text: str, fraction: float):
        try:
            self.siril.update_progress(text, fraction)
        except Exception:
            pass

    def cancel(self):
        self.cancelled = True
        if self.runner is not None:
            self.runner.cancel()

    def ensure_engine(self) -> Engine:
        eng = self.store.current()
        want = self.engine_version.lstrip("v") if self.engine_version else None
        if eng is not None and not self.update and (want is None or eng.version == want):
            return eng
        release = release_info(want)
        latest = str(release.get("tag_name", "")).lstrip("v")
        if eng is not None and eng.version == latest:
            self.log("OriginStack {} is the newest release.".format(latest))
            return eng

        def _download(url, path):
            if hasattr(s, "download_with_progress"):
                return s.download_with_progress(self.siril, url, path)
            import requests
            with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for block in r.iter_content(1 << 16):
                        f.write(block)
            return True

        eng = download_and_install(self.store, release, _download, self.log)
        self.log("Installed " + eng.describe() + ".", s.LogColor.GREEN)
        return eng

    def run(self) -> Optional[str]:
        """Stack; returns the path opened in Siril, or None when cancelled. Raises EngineError."""
        if sys.version_info < MIN_PYTHON:
            raise EngineError("OriginStack needs Python {}.{} or later; Siril's Python is {}.{}.".format(
                MIN_PYTHON[0], MIN_PYTHON[1], sys.version_info[0], sys.version_info[1]))
        if self.update_only:
            self.ensure_engine()
            return None
        if not os.path.isdir(self.session):
            raise EngineError("The folder {} does not exist.".format(self.session))
        eng = self.ensure_engine()
        if self.cancelled:
            return None
        self.progress("OriginStack: checking Python packages", -1.0)
        install_requirements(eng, self.log)
        if self.cancelled:
            return None
        cmd = build_command(eng, self.session, self.output, self.auto, self.processed, self.extra)
        if not self.processed and not eng.has_option("--linear-only"):
            self.log("This OriginStack release also makes its finished picture, which the linear "
                     "stack does not need. A newer one, when there is one, leaves that out: "
                     "click Update (or use --update).")
        self.log("Stacking {} with {}".format(self.session, eng.describe()), s.LogColor.BLUE)
        self.log("Result: " + self.output)
        out_dir = os.path.dirname(self.output)
        os.makedirs(out_dir, exist_ok=True)

        def _line(text):
            if text.startswith("PHASE ") or text.startswith("OVERALL SUMMARY"):
                self.log(text, s.LogColor.BLUE)
                self.progress("OriginStack: " + text.title(), -1.0)
            elif "ERROR" in text or text.startswith("Traceback"):
                self.log(text, s.LogColor.RED)
            elif "WARNING" in text:
                self.log(text, s.LogColor.SALMON)
            elif text.startswith("====") or text.startswith("----"):
                return
            else:
                self.log(text)

        self.runner = Runner(cmd, out_dir, _line, lambda d, f: self.progress("OriginStack: " + d, f))
        if self.cancelled:
            return None
        code = self.runner.run()
        try:
            self.siril.reset_progress()
        except Exception:
            pass
        if self.cancelled or self.runner.cancelled:
            self.log("OriginStack was cancelled.", s.LogColor.SALMON)
            return None
        if code != 0:
            raise EngineError("OriginStack stopped with an error (exit code {}). The lines above in "
                              "the log say why.".format(code))
        target = result_file(self.output, self.processed)
        if not os.path.isfile(target):
            raise EngineError("OriginStack finished but {} is missing.".format(target))
        if self.load:
            self.siril.cmd("load", '"{}"'.format(target))
            self.log("Opened " + target, s.LogColor.GREEN)
        return target


# ---------------------------------------------------------------------------------------------
# Command line (pyscript OriginStack.py -d ...)
# ---------------------------------------------------------------------------------------------

def parse_args(argv: List[str]) -> argparse.Namespace:
    if "--" in argv:
        i = argv.index("--")
        own, extra = argv[:i], argv[i + 1:]
    else:
        own, extra = argv, []
    ap = argparse.ArgumentParser(prog="OriginStack.py", description="Stack a folder with OriginStack.")
    ap.add_argument("-d", "--directory", help="session folder (default: Siril's working folder)")
    ap.add_argument("-o", "--output", help="output FITS (default: OriginStack/<folder>.fits beside it)")
    ap.add_argument("--processed", action="store_true",
                    help="open OriginStack's finished picture instead of the linear stack")
    ap.add_argument("--no-auto", dest="auto", action="store_false",
                    help="don't let OriginStack choose settings for the target")
    ap.add_argument("--update", action="store_true", help="install the newest OriginStack release first")
    ap.add_argument("--engine-version", help="install and use this OriginStack release (e.g. 2.33.0)")
    ap.add_argument("--gui", action="store_true", help="open the window even with options")
    a = ap.parse_args(own)
    a.extra = extra
    return a


def store_for(siril) -> EngineStore:
    return EngineStore(os.path.join(siril.get_siril_userdatadir(), "originstack"))


def run_headless(siril, a: argparse.Namespace) -> int:
    session = a.directory or siril.get_siril_wd()
    output = a.output or default_output(session, siril.get_siril_wd())
    job = Job(siril, store_for(siril), session, output, auto=a.auto, processed=a.processed,
              extra=a.extra, update=a.update, engine_version=a.engine_version)
    done = False
    try:
        job.run()
        done = True
        return 0
    except EngineError as e:
        siril.log(str(e), s.LogColor.RED)
        return 1
    finally:
        # Siril runs the rest of a .ssf file whatever a Python script returns. Under siril-cli,
        # with no image open the next image command stops the file; an image left open from
        # before would be processed as if it were the stack. Never in Siril's window, where the
        # open image is the user's.
        if not done and siril.is_headless():
            try:
                siril.cmd("close")
            except Exception:
                pass


# ---------------------------------------------------------------------------------------------
# Window (PyQt6, as Siril asks of new scripts)
# ---------------------------------------------------------------------------------------------

def missing_qt_libraries(plugin: str) -> List[str]:
    """The system libraries Qt's X11 plugin needs and this Linux does not have (PyQt6 does not
    bring them, and Siril's packages do not ask for them)."""
    try:
        out = subprocess.run(["ldd", plugin], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(set(re.findall(r"^\s*(\S+) => not found", out, re.M)))


def debian_package(library: str) -> str:
    """libxcb-cursor.so.0 -> libxcb-cursor0, libxkbcommon-x11.so.0 -> libxkbcommon-x11-0"""
    name, _, version = library.partition(".so.")
    return name + ("-" if name[-1:].isdigit() else "") + version


def qt_display_problem(plugin: str, env) -> Optional[str]:
    """Without a library its plugin needs, Qt ends the whole process, so this looks before Qt
    starts. Returns what to tell the user, or None when the window can open; on a Wayland
    desktop it chooses Qt's Wayland plugin in ``env``, which needs none of these libraries."""
    if env.get("QT_QPA_PLATFORM"):
        return None
    missing = missing_qt_libraries(plugin)
    if not missing:
        return None
    if env.get("WAYLAND_DISPLAY"):
        env["QT_QPA_PLATFORM"] = "wayland"
        return None
    return ("The OriginStack window cannot open: this system lacks {}. On Ubuntu, Debian and Mint, "
            "type this in a terminal and start the script again:\nsudo apt install {}\nOn other "
            "systems, install the packages that hold these files.".format(
                ", ".join(missing), " ".join(debian_package(m) for m in missing)))


def run_gui(siril, a: argparse.Namespace) -> int:
    s.ensure_installed("PyQt6")
    if sys.platform.startswith("linux"):
        import PyQt6
        problem = qt_display_problem(os.path.join(os.path.dirname(PyQt6.__file__), "Qt6", "plugins",
                                                  "platforms", "libqxcb.so"), os.environ)
        if problem:
            siril.log(problem, s.LogColor.RED)
            siril.error_messagebox(problem)
            return 1
    from PyQt6.QtCore import QByteArray, QObject, Qt, QThread, pyqtSignal
    from PyQt6.QtGui import QIcon, QPixmap
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QFileDialog,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QPushButton,
        QVBoxLayout,
    )

    class Worker(QObject):
        finished = pyqtSignal(str, str)   # (opened file or "", error message or "")

        def __init__(self, job):
            super().__init__()
            self.job = job

        def run(self):
            try:
                path = self.job.run()
                self.finished.emit(path or "", "")
            except EngineError as e:
                self.finished.emit("", str(e))
            except Exception as e:   # a bug: show it rather than lose it
                self.finished.emit("", "Unexpected error: {}".format(e))

    class Dialog(QDialog):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("OriginStack for Siril " + SCRIPT_VERSION)
            self.setMinimumWidth(560)
            self.store = store_for(siril)
            self.thread = None
            self.worker = None
            self.job = None
            self._output_edited = False

            wd = siril.get_siril_wd()
            lay = QVBoxLayout(self)
            intro = QLabel("Stacks a folder of light frames with OriginStack and opens the result "
                           "in Siril. Calibration frames in the folder (or darks/, flats/, bias/ "
                           "beside the lights) are used automatically.")
            intro.setWordWrap(True)
            logo = QLabel()
            logo.setPixmap(icon_pixmap)
            head = QHBoxLayout()
            head.setSpacing(12)
            head.addWidget(logo, 0, Qt.AlignmentFlag.AlignTop)
            head.addWidget(intro, 1)
            lay.addLayout(head)

            form = QFormLayout()
            self.folder = QLineEdit(a.directory or wd)
            browse = QPushButton("Browse...")
            browse.clicked.connect(self.pick_folder)
            row = QHBoxLayout()
            row.addWidget(self.folder)
            row.addWidget(browse)
            form.addRow("Session folder:", row)

            self.output = QLineEdit()
            self.output.textEdited.connect(self._mark_output_edited)
            out_browse = QPushButton("Browse...")
            out_browse.clicked.connect(self.pick_output)
            row2 = QHBoxLayout()
            row2.addWidget(self.output)
            row2.addWidget(out_browse)
            form.addRow("Save stack as:", row2)
            self.folder.textChanged.connect(self._folder_changed)
            self._folder_changed(self.folder.text())

            self.load_what = QComboBox()
            self.load_what.addItems(["Linear stack (to process in Siril)",
                                     "OriginStack's finished picture (stretched)"])
            self.load_what.setToolTip("The linear stack leaves out OriginStack's own "
                                      "post-processing, so it is ready sooner.")
            self.load_what.setCurrentIndex(1 if a.processed else 0)
            form.addRow("Open in Siril:", self.load_what)

            self.auto = QCheckBox("Let OriginStack choose settings for the target")
            self.auto.setChecked(a.auto)
            form.addRow("", self.auto)

            self.extra = QLineEdit(" ".join(shlex.quote(x) for x in a.extra))
            self.extra.setPlaceholderText("e.g. --stack-method median   (optional)")
            form.addRow("More OriginStack options:", self.extra)
            lay.addLayout(form)

            eng_row = QHBoxLayout()
            self.engine_label = QLabel()
            self.engine_label.setWordWrap(True)
            self.update_btn = QPushButton("Update")
            self.update_btn.setToolTip("Install the newest OriginStack release from GitHub")
            self.update_btn.clicked.connect(self.check_update)
            eng_row.addWidget(self.engine_label, 1)
            eng_row.addWidget(self.update_btn)
            lay.addLayout(eng_row)
            self._show_engine()

            self.status = QLabel("")
            self.status.setWordWrap(True)
            lay.addWidget(self.status)

            buttons = QHBoxLayout()
            buttons.addStretch(1)
            self.run_btn = QPushButton("Stack")
            self.run_btn.setDefault(True)
            self.run_btn.clicked.connect(self.start)
            self.close_btn = QPushButton("Close")
            self.close_btn.clicked.connect(self.close_or_cancel)
            buttons.addWidget(self.run_btn)
            buttons.addWidget(self.close_btn)
            lay.addLayout(buttons)

        def _show_engine(self):
            eng = self.store.current()
            if eng is None:
                self.engine_label.setText("OriginStack is not installed yet. Stack downloads it from "
                                          "GitHub first (a few MB) and installs the Python "
                                          "packages it needs into Siril's Python.")
            else:
                self.engine_label.setText("Using " + eng.describe() + ".")

        def _mark_output_edited(self, _text):
            self._output_edited = True

        def _folder_changed(self, text):
            if not self._output_edited and text.strip():
                self.output.setText(default_output(text.strip(), siril.get_siril_wd()))

        def pick_folder(self):
            d = QFileDialog.getExistingDirectory(self, "Session folder", self.folder.text())
            if d:
                self.folder.setText(d)

        def pick_output(self):
            f, _ = QFileDialog.getSaveFileName(self, "Save stack as", self.output.text(), "FITS (*.fits)")
            if f:
                if not f.lower().endswith((".fits", ".fit", ".fts")):
                    f += ".fits"
                self.output.setText(f)
                self._output_edited = True

        def _busy(self, busy: bool):
            for w in (self.run_btn, self.update_btn, self.folder, self.output, self.load_what,
                      self.auto, self.extra):
                w.setEnabled(not busy)
            self.close_btn.setText("Cancel" if busy else "Close")

        def _launch(self, job, status):
            self.job = job
            self._busy(True)
            self.status.setText(status)
            self.thread = QThread()
            self.worker = Worker(job)
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.finished.connect(self.done)
            self.worker.finished.connect(self.thread.quit)
            self.thread.start()

        def start(self):
            folder = self.folder.text().strip()
            output = self.output.text().strip()
            if not folder or not os.path.isdir(folder):
                QMessageBox.warning(self, "OriginStack", "Choose a folder that exists.")
                return
            if not output:
                QMessageBox.warning(self, "OriginStack", "Choose where to save the stack.")
                return
            try:
                extra = shlex.split(self.extra.text(), posix=not sys.platform.startswith("win"))
            except ValueError as e:
                QMessageBox.warning(self, "OriginStack", "The extra options don't parse: {}".format(e))
                return
            job = Job(siril, self.store, folder, output, auto=self.auto.isChecked(),
                      processed=self.load_what.currentIndex() == 1, extra=extra,
                      update=a.update, engine_version=a.engine_version)
            a.update = False
            self._launch(job, "Stacking... the log and the progress bar in Siril show how far it is.")

        def check_update(self):
            job = Job(siril, self.store, self.folder.text() or ".", self.output.text() or "x.fits",
                      update=True, update_only=True)
            self._launch(job, "Looking for a newer OriginStack release...")

        def done(self, path, error):
            self._busy(False)
            self._show_engine()
            self.job = None
            if error:
                self.status.setText(error)
                siril.log(error, s.LogColor.RED)
            elif path:
                self.status.setText("Done: {} is open in Siril.".format(os.path.basename(path)))
            else:
                self.status.setText("")

        def close_or_cancel(self):
            if self.job is not None:
                self.job.cancel()
                self.status.setText("Cancelling...")
            else:
                self.close()

        def closeEvent(self, event):
            if self.job is not None:
                self.job.cancel()
                if self.thread is not None:
                    self.thread.quit()
                    self.thread.wait(15000)
            event.accept()

    if sys.platform.startswith("win"):
        # without an identity of its own the window has Python's icon on the taskbar
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("OriginStack.Siril")
        except (AttributeError, OSError):
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    icon_pixmap = QPixmap()
    icon_pixmap.loadFromData(QByteArray.fromBase64(ICON_PNG.encode("ascii")), "PNG")
    app.setWindowIcon(QIcon(icon_pixmap))
    dlg = Dialog()
    dlg.show()
    app.exec()
    return 0


def allow_interrupt():
    """A program started with "&" in a shell script ignores Ctrl+C, and so does all that it
    starts. OriginStack must not, or Cancel could not end it cleanly (``Runner.cancel``)."""
    if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    allow_interrupt()
    if not s.check_module_version(">=1.0.0"):
        print("OriginStack for Siril needs Siril 1.4 or later.")
        return 1
    siril = s.SirilInterface()
    try:
        siril.connect()
    except Exception as e:
        print("Could not connect to Siril: {}".format(e))
        return 1
    try:
        siril.cmd("requires", "1.4.0")
    except Exception:
        siril.log("OriginStack for Siril needs Siril 1.4.0 or later.", s.LogColor.RED)
        return 1
    try:
        a = parse_args(argv)
    except SystemExit:
        return 1
    try:
        if siril.is_headless() or (argv and not a.gui):
            return run_headless(siril, a)
        return run_gui(siril, a)
    finally:
        try:
            siril.reset_progress()
            siril.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
