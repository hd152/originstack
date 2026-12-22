"""Plate solving: built-in local solver, ASTAP, or astrometry.net.

Backend selection:
  --plate-solver auto         Built-in local solver first, then astrometry.net (default)
  --plate-solver local        Built-in solver against a local Gaia index (src/local_solve.py)
  --plate-solver astap        ASTAP (its binary + star database), then the built-in local
                              solver; the image is never uploaded
  --plate-solver astrometry   Online nova.astrometry.net (requires API key)

Download ASTAP from: https://www.hnsky.org/astap.htm
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from src import fits_file as fits
from src import net_query
from src.debayer import luminance
from src.utils import safe_print

_log = logging.getLogger("originstack")

# ---------------------------------------------------------------------------
# ASTAP helpers
# ---------------------------------------------------------------------------

def _find_astap_binary() -> Optional[str]:
    """Search PATH and common install locations for the ASTAP binary. The command-line
    build comes first: the other one opens a window."""
    candidates = [
        "astap_cli",
        # Windows default install locations
        r"C:\Program Files\astap\astap_cli.exe",
        r"C:\Program Files (x86)\astap\astap_cli.exe",
        "astap",
        r"C:\Program Files\astap\astap.exe",
        r"C:\Program Files (x86)\astap\astap.exe",
        # macOS
        "/Applications/ASTAP.app/Contents/MacOS/astap",
        "/usr/local/bin/astap",
        # Linux
        "/opt/astap/astap",
        "/usr/bin/astap",
    ]
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
        if os.path.isfile(candidate):
            return candidate
    return None


ASTAP_TIMEOUT_S = 120
ASTAP_SEARCH_DEG = 10.0         # around a known position; without one the whole sky


def _astap_command(binary: str, in_fits: str, header, shape: Tuple[int, int]) -> List[str]:
    """ASTAP's arguments (``astap -h``): ``-ra`` in hours, ``-spd`` the distance from the south
    pole in degrees, ``-fov`` the image height in degrees (0: find it out). ``-s`` and ``-t`` are
    its star count and matching tolerance, not a pixel scale."""
    from src.local_solve import hint_from_header
    hint = hint_from_header(header, shape)
    scale = hint.scale if hint is not None else None
    if scale is None:
        try:
            scale = (float(header.get("XPIXSZ") or 0) / 1000.0
                     / float(header.get("FOCALLEN") or 0) * 206264.806)
        except (TypeError, ValueError, ZeroDivisionError):
            scale = None
    cmd = [binary, "-f", in_fits, "-wcs", "-fov", f"{shape[0] * scale / 3600.0:.4f}" if scale else "0"]
    if hint is None:
        return cmd + ["-r", "180"]
    return cmd + ["-ra", f"{hint.ra / 15.0:.6f}", "-spd", f"{hint.dec + 90.0:.6f}",
                  "-r", f"{max(ASTAP_SEARCH_DEG, hint.search_radius):g}"]


def _astap_failure(ini_path: str, result) -> str:
    """Why ASTAP did not solve: its ``.ini`` names the error, else the last line it printed
    (a bad argument ends it with exit code 0 and no file at all)."""
    try:
        with open(ini_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                key, _, value = line.partition("=")
                if key.strip() in ("ERROR", "WARNING") and value.strip():
                    return value.strip()
    except OSError:
        _log.debug("ASTAP wrote no result file", exc_info=True)
    lines = [ln.strip() for ln in f"{result.stdout or ''}\n{result.stderr or ''}".splitlines()
             if ln.strip()]
    return lines[-1] if lines else f"no solution (exit code {result.returncode})"


def _solve_astap(lum: np.ndarray, header: fits.Header,
                 verbose: bool = False,
                 astap_path: Optional[str] = None) -> bool:
    """Plate-solve using the local ASTAP binary.

    Writes a temporary FITS file, calls ASTAP, reads the WCS sidecar
    (.wcs), and injects WCS keywords into *header*.

    Returns True on success; says why otherwise.
    """
    binary = astap_path or _find_astap_binary()
    if binary is None:
        safe_print("  [Plate solving] ASTAP not found (https://www.hnsky.org/astap.htm; "
                   "--astap-path names it)")
        return False

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        in_fits = os.path.join(td, "astap_in.fits")
        wcs_path = os.path.join(td, "astap_in.wcs")
        fits.PrimaryHDU(lum.astype(np.float32)).writeto(in_fits, overwrite=True)

        cmd = _astap_command(binary, in_fits, header, lum.shape)
        if verbose:
            safe_print(f"  [Plate solving] Running ASTAP: {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, errors="replace", timeout=ASTAP_TIMEOUT_S,
                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            safe_print(f"  [Plate solving] ASTAP timed out after {ASTAP_TIMEOUT_S} s")
            return False
        except OSError as e:
            safe_print(f"  [Plate solving] ASTAP could not be started: {binary} ({e})")
            return False

        if verbose and result.stdout:
            for line in result.stdout.strip().splitlines()[-5:]:
                safe_print(f"    ASTAP: {line}")

        # ASTAP writes a .wcs sidecar alongside the input file when it solves
        if not os.path.exists(wcs_path):
            safe_print("  [Plate solving] ASTAP did not solve the image: "
                       + _astap_failure(os.path.join(td, "astap_in.ini"), result))
            return False
        try:
            with fits.open(wcs_path) as wcs_hdul:
                wcs_header = wcs_hdul[0].header.copy()
        except Exception as e:
            safe_print(f"  [Plate solving] ASTAP: could not read its .wcs file: {e}")
            return False

    needed = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
              "CD1_1", "CD1_2", "CD2_1", "CD2_2")
    if any(key not in wcs_header for key in needed):
        safe_print("  [Plate solving] ASTAP: its .wcs file holds no complete solution")
        return False
    # An earlier solution's cards must not mix with this one (as the built-in solver does)
    from src.local_solve import _WCS_KEYS_TO_CLEAR
    for key in (*_WCS_KEYS_TO_CLEAR, "WCSORIG", "PLTNSTAR", "PLTRMS", "RADECSYS"):
        if key in header:
            del header[key]
    for key in needed:
        header[key] = wcs_header[key]
    header["CUNIT1"] = header["CUNIT2"] = "deg"
    header["EQUINOX"] = (2000.0, "Equinox of coordinates")
    header["RADESYS"] = ("ICRS", "Gaia reference frame")
    header["PLTSOLVD"] = (True, "Plate solving successful (ASTAP)")
    header["PLTSOLVR"] = ("ASTAP", "Plate solver used")
    if verbose:
        safe_print(f"  [Plate solving] ASTAP solved: RA={header['CRVAL1']:.4f} "
                   f"Dec={header['CRVAL2']:.4f}")
    return True


def _try_simbad_identification(header: fits.Header, verbose: bool = False) -> None:
    """Query SIMBAD for the object at the plate-solved coordinates."""
    if "CRVAL1" not in header or "CRVAL2" not in header:
        return
    try:
        ra  = float(header["CRVAL1"])
        dec = float(header["CRVAL2"])
        result = net_query.simbad_cone_search(ra, dec, radius_deg=0.5)
        if result is not None and len(result) > 0:
            obj_name = result["main_id"][0]
            obj_type = result["otype"][0]
            if verbose:
                print(f"  [Plate solving] Identified object: {obj_name} ({obj_type})")
            header["OBJECT"]  = (str(obj_name), "Object identified via SIMBAD")
            header["OBJTYPE"] = (str(obj_type), "Object type from SIMBAD")
    except Exception as e:
        if verbose:
            print(f"  [Plate solving] Object identification failed: {e}")


def solve_plate(image_data: np.ndarray, header: fits.Header, output_path: str,
                verbose: bool = False,
                solver: str = "auto",
                astap_path: Optional[str] = None) -> bool:
    """
    Attempt to plate-solve the stacked image and add WCS + object info to header.

    Args:
        image_data: Stacked image data (H, W, 3) or (3, H, W)
        header: FITS header to update with WCS info
        output_path: Path where FITS file is saved
        verbose: Print detailed progress
        solver: 'auto' (built-in local solver, then astrometry.net), 'local',
                'astap' for the ASTAP binary, then the built-in solver,
                'astrometry' for nova.astrometry.net
        astap_path: Optional explicit path to the ASTAP binary

    Returns:
        True if plate solving succeeded, False otherwise
    """
    # Convert image to luminance
    if image_data.ndim == 3:
        if image_data.shape[0] == 3:
            lum = 0.299 * image_data[0] + 0.587 * image_data[1] + 0.114 * image_data[2]
        else:
            lum = luminance(image_data)
    else:
        lum = image_data

    if solver == "astap":
        try:
            if _solve_astap(np.asarray(lum, dtype=np.float32), header, verbose=verbose,
                            astap_path=astap_path):
                _try_simbad_identification(header, verbose=verbose)
                return True
        except Exception as e:
            _log.debug("ASTAP failed", exc_info=True)
            safe_print(f"  [Plate solving] ASTAP error: {e}")
        # Someone who picked a solver on their own computer did not ask for an upload
        safe_print("  [Plate solving] trying the built-in local solver instead")
        solver = "local"

    # Built-in solver against the local Gaia index: needs a position hint (an
    # existing WCS, e.g. the session info.json solve, or RA/DEC keywords).
    if solver in ("auto", "local"):
        try:
            from src.local_solve import solve_header
            if solve_header(np.asarray(lum, dtype=np.float32), header, verbose=verbose):
                safe_print(f"  [Plate solving] local Gaia index: {header.get('PLTNSTAR')} stars, "
                           f"rms {header.get('PLTRMS')} px")
                _try_simbad_identification(header, verbose=verbose)
                return True
        except Exception as e:
            if verbose:
                print(f"  [Plate solving] local solver error: {e}")
        if solver == "local":
            header['PLTSOLVD'] = (False, 'Local plate solve failed')
            return False
        from src import net_query as _nq
        if _nq.is_offline():
            header['PLTSOLVD'] = (False, 'Local plate solve failed (offline)')
            return False
        if verbose:
            print("  [Plate solving] local solver failed — trying astrometry.net")

    try:
        # Create temporary FITS file with luminance for submission
        with tempfile.NamedTemporaryFile(suffix='.fits', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Save luminance to temporary file
            tmp_hdu = fits.PrimaryHDU(lum.astype(np.float32))
            # Copy relevant keywords that might help plate solving
            for key in ['TELESCOP', 'INSTRUME', 'FOCALLEN', 'XPIXSZ', 'YPIXSZ', 'APTDIA']:
                if key in header:
                    tmp_hdu.header[key] = header[key]
            tmp_hdu.writeto(tmp_path, overwrite=True)

            if verbose:
                print("  [Plate solving] Submitting to astrometry.net...")

            # Check for API key in environment or config
            api_key = os.environ.get('ASTROMETRY_API_KEY')
            if not api_key:
                if verbose:
                    print("  [Plate solving] No API key found. Set ASTROMETRY_API_KEY environment variable.")
                    print("  [Plate solving] Get a key from: https://nova.astrometry.net/api_help")
                return False

            # Estimate scale from header if available
            scale_units = 'arcsecperpix'
            scale_lower = None
            scale_upper = None

            if 'FOCALLEN' in header and 'XPIXSZ' in header:
                try:
                    focal_length_mm = float(header['FOCALLEN'])
                    pixel_size_um = float(header['XPIXSZ'])
                    # Calculate plate scale: pixel_size / focal_length * 206265 arcsec/radian
                    plate_scale = (pixel_size_um / 1000.0) / focal_length_mm * 206265.0
                    scale_lower = plate_scale * 0.9  # 10% tolerance
                    scale_upper = plate_scale * 1.1
                    if verbose:
                        print(f"  [Plate solving] Estimated scale: {plate_scale:.2f} arcsec/pixel")
                except (ValueError, ZeroDivisionError):
                    pass

            # Submit for solving with timeout protection
            solve_result = [None]
            solve_error = [None]

            def _solve():
                try:
                    session = net_query.astrometry_net_login(api_key)
                    if session is None:
                        solve_error[0] = RuntimeError("astrometry.net login failed")
                        return
                    subid = net_query.astrometry_net_upload(
                        session, tmp_path,
                        scale_units=scale_units,
                        scale_lower=scale_lower,
                        scale_upper=scale_upper)
                    if subid is None:
                        solve_error[0] = RuntimeError("astrometry.net upload failed")
                        return
                    deadline = time.time() + 300  # solve budget
                    job_id = net_query.astrometry_net_poll_submission(subid, deadline)
                    if job_id is None:
                        return  # no job yet -> treated as unsolved below
                    ok = net_query.astrometry_net_poll_job(job_id, deadline)
                    if ok:
                        solve_result[0] = net_query.astrometry_net_fetch_wcs(job_id)
                except Exception as e:
                    solve_error[0] = e

            solver_thread = threading.Thread(target=_solve, daemon=True)
            solver_thread.start()
            solver_thread.join(timeout=360)  # 6 minute hard timeout

            if solver_thread.is_alive():
                if verbose:
                    print("  [Plate solving] Timed out after 360 seconds")
                header['PLTSOLVD'] = (False, 'Plate solving timed out')
                return False

            if solve_error[0] is not None:
                raise solve_error[0]

            wcs_header = solve_result[0]

            if wcs_header:
                if verbose:
                    safe_print("  [Plate solving] ✓ Success! Adding WCS to header...")

                # Copy WCS keywords to main header
                wcs_keywords = ['CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2',
                               'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'CROTA1', 'CROTA2',
                               'EQUINOX', 'RADECSYS', 'CUNIT1', 'CUNIT2']
                for key in wcs_keywords:
                    if key in wcs_header:
                        header[key] = wcs_header[key]

                # Add plate solving success flag
                header['PLTSOLVD'] = (True, 'Plate solving successful')
                header['PLTSOLVR'] = ('astrometry.net', 'Plate solver used')

                _try_simbad_identification(header, verbose=verbose)
                return True
            else:
                if verbose:
                    print("  [Plate solving] Failed to solve plate")
                header['PLTSOLVD'] = (False, 'Plate solving attempted but failed')
                return False

        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    except Exception as e:
        if verbose:
            print(f"  [Plate solving] Error: {e}")
        header['PLTSOLVD'] = (False, f'Plate solving error: {str(e)[:50]}')
        return False
