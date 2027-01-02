"""The ``archive`` subcommand: fill the sky archive and ask it what changed.

    originstack.py archive add E:/astro            measure every stack under a folder
    originstack.py archive changes                 stars whose brightness changed between nights
    originstack.py archive new                     sources that were not there on other nights
    originstack.py archive asteroids               known asteroids the stacks caught by chance
    originstack.py archive star 338.6962,33.5438   one star, night by night
    originstack.py archive list                    what is in it, and what was left out and why
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import numpy as np

from src import archive_search as search
from src import sky_archive as sa
from src.camera_profile import without_serial
from src.utils import atomic_path, safe_print


def build_archive_parser() -> argparse.ArgumentParser:
    """The ``archive`` subcommand's parser (also read by tools/build_cli_reference.py)."""
    p = argparse.ArgumentParser(
        prog="originstack.py archive",
        description="Keeps every star of your finished stacks in one local database and finds what changed "
                    "between nights. Takes linear stacks from any program. Experimental.")
    p.add_argument("action", choices=("add", "changes", "new", "asteroids", "star", "list"),
                   help="add: measure stacks. changes: stars that changed brightness. new: sources missing on "
                        "other nights. asteroids: known asteroids your stacks caught. star: one star night by night. list: what the archive holds")
    p.add_argument("what", nargs="*", metavar="FILE|FOLDER|RA,DEC",
                   help="For add: stacks (FITS, TIFF, XISF) or folders to search. For star: its position in degrees")
    p.add_argument("--archive", metavar="FILE", help="The database (default: one per user on this computer)")
    p.add_argument("--position", metavar="RA,DEC",
                   help="For add: where the stacks point, in degrees, when the files do not say")
    p.add_argument("--csv", metavar="FILE.csv", help="For changes, new, asteroids and star: also write the result as a table")
    p.add_argument("--all", action="store_true",
                   help="For changes: also show single-night changes and stars that only follow the star width")
    p.add_argument("--offline", action="store_true", help="Ask no online catalogue")
    p.add_argument("-j", "--jobs", type=int, default=0, metavar="N",
                   help="Stacks measured at once (default: 0, automatic)")
    return p


def _pair(text: str) -> Tuple[float, float]:
    try:
        ra, dec = (float(v) for v in text.split(','))
    except ValueError:
        raise sa.CannotUse(f"a position is RA,DEC in degrees, not {text!r}") from None
    if not (0.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0):
        raise sa.CannotUse(f"not a place on the sky: {text}")
    return ra, dec


def night(jd: float) -> str:
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=jd - 2440587.5)).strftime('%Y-%m-%d %H:%M')


def changes_table(shown) -> Tuple[List[str], List[list]]:
    return (['field', 'ra', 'dec', 'gaia_g', 'amplitude_mag', 'nights', 'nights_off', 'strength', 'kind', 'known_as'],
            [[c.field_name, round(c.ra, 6), round(c.dec, 6), c.g, round(c.amplitude, 3), c.nights, c.deviating,
              round(c.strength, 1), c.kind, c.label] for c in shown])


def new_table(found) -> Tuple[List[str], List[list]]:
    return (['object', 'start_utc', 'ra', 'dec', 'mag', 'snr', 'missing_on', 'seen_on', 'label', 'file'],
            [[s.image['object'], night(s.image['start_jd']), round(s.ra, 6), round(s.dec, 6), round(s.mag, 2),
              round(s.snr, 1), len(s.absent), s.present, s.label, s.image['path']] for s in found])


def asteroid_table(found) -> Tuple[List[str], List[list]]:
    return (['asteroid', 'object', 'start_utc', 'mid_jd', 'ra', 'dec', 'mag', 'predicted_v', 'snr', 'off_arcsec', 'file'],
            [[a.name, a.image['object'], night(a.image['start_jd']),
              round(0.5 * (a.image['start_jd'] + a.image['end_jd']), 5), round(a.ra, 6), round(a.dec, 6), round(a.mag, 2),
              a.predicted_v, round(a.snr, 1), round(a.off_arcsec, 1), a.image['path']] for a in found])


def write_csv(path: Optional[str], head: List[str], rows: List[list]) -> None:
    if not path:
        return
    with atomic_path(path) as tmp, open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    safe_print(f"\n  Table: {path}")


def _add(db: sqlite3.Connection, args) -> int:
    if not args.what:
        raise sa.CannotUse("say which stacks or folders to add")
    paths = sa.find_stacks(args.what)
    if not paths:
        safe_print("  No linear stacks found there. Raw frames have to be stacked first.")
        return 1
    safe_print(f"  {len(paths)} stack(s) found")

    def tell(done, total, path, found, why):
        name = os.path.join(os.path.basename(os.path.dirname(path)), os.path.basename(path))
        result = f"{found['image']['n_stars']} stars" if found else f"left out: {why}"
        safe_print(f"  [{done}/{total}] {name}: {result}")
    n = sa.add_all(db, paths, args.jobs, _pair(args.position) if args.position else None, args.offline, tell)
    safe_print(f"\n  Added {n['added']}, left out {n['left_out']}, already in the archive {n['known']}")
    return 0


def _changes(db: sqlite3.Connection, args) -> int:
    found, looked, nights, stars = search.find_changes(db)
    if not looked:
        safe_print(f"  No field has {search.MIN_NIGHTS} usable stacks from the same telescope yet.")
        return 0
    shown = [c for c in found if args.all or c.kind == 'changes']
    asked = args.offline or not shown or search.label_changes(shown)
    safe_print(f"  {looked} field(s), {nights} stacks, {stars} stars compared")
    safe_print(f"  {sum(c.kind == 'changes' for c in found)} changed on two or more nights; "
               f"{sum(c.kind == 'one night' for c in found)} on one night only; "
               f"{sum(c.kind == 'follows star width' for c in found)} only follow the star width (blends, galaxies)")
    for c in shown:
        safe_print(f"\n  {c.field_name}: RA {c.ra:.5f} Dec {c.dec:+.5f}, G {c.g:.1f}, {c.amplitude:.2f} mag, "
                   f"{c.deviating} of {c.nights} nights off" + ("" if c.kind == 'changes' else f" [{c.kind}]"))
        if c.label:
            safe_print(f"    {c.label}")
        safe_print("    " + "  ".join(f"{night(j)[:10]} {m:+.2f}" for j, m, _s in c.curve))
    if not asked:
        safe_print("\n  The AAVSO index could not be reached, so known variables may not be named.")
    write_csv(args.csv, *changes_table(shown))
    return 0


def _new(db: sqlite3.Connection, args) -> int:
    found = search.new_sources(db)
    asked, unchecked = True, 0
    if found:
        def tell(done, total):
            if done % 10 == 0 or done == total:
                safe_print(f"  {done} of {total} pictures checked")
        safe_print(f"  {len(found)} candidate(s); checking their pictures...")
        found, unchecked = search.check_pictures(db, found, tell)
    if found and not args.offline:
        safe_print(f"  {len(found)} left; looking them up...")
        found, asked = search.label_new(found)
    safe_print(f"  {len(found)} source(s) that other nights of the same place do not show")
    for s in found:
        safe_print(f"\n  {s.image['object'] or 'field'} {night(s.image['start_jd'])} UT: RA {s.ra:.5f} Dec {s.dec:+.5f}, "
                   f"about mag {s.mag:.1f}, SNR {s.snr:.0f}; missing on {len(s.absent)}, seen on {s.present} other night(s)")
        if s.label:
            safe_print(f"    {s.label}")
    if unchecked:
        safe_print(f"\n  {unchecked} candidate(s) not shown: their pictures are not there to check (drive not connected?) "
                   "or have too few good stars to compare.")
    if not asked:
        safe_print("\n  Not every online catalogue answered; run it again before believing a source is new.")
    write_csv(args.csv, *new_table(found))
    return 0


def _asteroids(db: sqlite3.Connection, args) -> int:
    def tell(done, total):
        if done % 10 == 0 or done == total:
            safe_print(f"  Predictions for {done} of {total} stacks")
    found, missing = search.asteroids(db, ask=not args.offline, tell=tell)
    safe_print(f"  {len(found)} time(s) a known asteroid was in the picture and detected")
    for a in found:
        safe_print(f"  {night(a.image['start_jd'])}  {a.name}: RA {a.ra:.5f} Dec {a.dec:+.5f}, mag {a.mag:.1f} "
                   f"(predicted V {a.predicted_v:.1f}), {a.off_arcsec:.0f}\" from the prediction, SNR {a.snr:.0f}, "
                   f"{a.image['object'] or 'field'}")
    if missing:
        safe_print(f"\n  No prediction for {missing} stack(s); run it again to ask for them.")
    write_csv(args.csv, *asteroid_table(found))
    return 0


def _star(db: sqlite3.Connection, args) -> int:
    if len(args.what) != 1:
        raise sa.CannotUse("give the star's position: archive star RA,DEC")
    ra, dec = _pair(args.what[0])
    rows, hit = [], False
    for group in search.fields(db):
        if search._sep_deg(group[0]['ra'], group[0]['dec'], ra, dec) > 3.0:
            continue
        fd = search.level(db, group)
        if fd is None:
            continue
        d = search._sep_deg(fd.ra, fd.dec, ra, dec) * 3600.0
        i = int(np.nanargmin(d))
        if d[i] > 10.0:
            continue
        hit = True
        safe_print(f"\n  {fd.name}, {without_serial(fd.images[0]['setup'])}: G {fd.g[i]:.2f}, {d[i]:.1f}\" from there")
        for k, im in enumerate(fd.images):
            r = fd.resid[:, k, i]
            if np.isfinite(r).all():
                m = float(r.mean())
                safe_print(f"    {night(im['start_jd'])}  {m:+.3f} +/- {fd.sigma[k, i]:.3f} mag")
                rows.append([without_serial(im['setup']), night(im['start_jd']), round(0.5 * (im['start_jd'] + im['end_jd']), 5),
                             round(m, 4), *(round(float(v), 4) for v in r), round(float(fd.sigma[k, i]), 4), im['path']])
    if not hit:
        safe_print(f"  No star measured on {search.MIN_NIGHTS} or more nights there.")
        return 1
    safe_print("\n  Magnitudes from the star's own median; + is fainter. Times are UT.")
    write_csv(args.csv, ['telescope', 'start_utc', 'mid_jd', 'mag', 'red', 'green', 'blue', 'scatter', 'file'], rows)
    return 0


def _list(db: sqlite3.Connection, args) -> int:
    for g in sorted(search.fields(db), key=len, reverse=True):
        names = [i['object'] for i in g if i['object']]
        name = max(set(names), key=names.count) if names else 'unnamed'
        days = sorted(night(i['start_jd'])[:10] for i in g)
        safe_print(f"  {name}: {len(g)} stack(s), {days[0]} to {days[-1]}, {without_serial(g[0]['setup'])}")
    left = db.execute('SELECT path, problem FROM images WHERE problem IS NOT NULL ORDER BY path').fetchall()
    if left:
        safe_print(f"\n  Left out ({len(left)}):")
        for r in left:
            safe_print(f"    {r['path']}: {r['problem']}")
    return 0


def run_archive_cli(argv=None) -> int:
    args = build_archive_parser().parse_args(argv)
    if args.offline:
        from src.net_query import set_offline
        set_offline(True)
    act = {'add': _add, 'changes': _changes, 'new': _new, 'asteroids': _asteroids, 'star': _star, 'list': _list}[args.action]
    try:
        with closing(sa.open_archive(args.archive or sa.default_path())) as db:
            return act(db, args)
    except (sa.CannotUse, sqlite3.DatabaseError) as e:
        safe_print(f"  ERROR: {e}")
        return 1
