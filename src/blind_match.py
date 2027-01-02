"""Blind (unknown-rotation) rigid star-pattern matching -- replaces astroalign
for the cases where two star catalogs need registering with no prior
knowledge of the rotation between them (cross-night --merge on an alt-az
mount, or the in-session fallback when the near-zero-rotation RANSAC match
in match_stars_affine fails to find enough inliers).

Unlike match_stars_affine (registration.py), which assumes rotation ~ 0
after an initial translation estimate and finds correspondences by simple
nearest-neighbour matching, this has no such assumption -- it has to solve
correspondence and rotation simultaneously.

Algorithm (a from-scratch design, not astroalign's triangle-invariant
geometric hashing, though similar in spirit -- see module docstring in
src/affine_fit.py for the sibling design philosophy: same-instrument
observations mean the scale between the two catalogs is always exactly 1,
which removes a whole degree of freedom astroalign has to handle):

1. Take up to `max_stars` brightest points from each catalog.
2. Compute all pairwise point-to-point distances within each catalog
   (C(n,2) values). Euclidean distance between two points is invariant
   under rotation and translation, so a distance shared between a src pair
   and a dst pair (within tolerance) is a *candidate correspondence* for
   those two points, without needing to know the rotation angle at all.
3. Each matched pair-of-pairs gives a closed-form 2-point rigid transform
   (the vector between the two points fixes the rotation angle; either
   point then fixes the translation) -- two candidates per match, one per
   pairing order (which src point maps to which dst point).
4. Each candidate transform is applied to every src point; the count of
   src points landing within `pixel_tol` of a real dst point (a KDTree
   nearest-neighbour query) is its consensus score. This is exactly a
   RANSAC consensus count, just with an *informed* hypothesis proposal
   (distance-matched pairs) instead of uniform random sampling -- uniform
   random 2-point sampling would need to random-guess the correct pairing
   out of up to n*m candidates with no shortcut, which is why
   match_stars_affine's random-sample RANSAC doesn't work here but does
   work once an initial correspondence guess (near-zero rotation) narrows
   the search.
5. The highest-consensus hypothesis's inlier correspondences are refit with
   src/affine_fit.py's `_umeyama_2d` (the same closed-form least-squares
   solver RANSAC itself uses) for the final transform, rather than trusting
   the minimal 2-point seed.

Dense star fields (a globular cluster core, the validation target for this
module) can have many spuriously-matching pairwise distances -- the reason
this is still robust is that a *wrong* candidate transform only explains
the 2 points that generated it, while the *correct* transform is the only
one with consensus across many independently-matched pairs simultaneously.
Downstream callers (src/merge.py) additionally verify the aligned result
correlates with the reference before accepting it, so a failure mode here
is caught, not silently corrupted.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from src.affine_fit import RigidTransform, _umeyama_2d

try:
    import astro_native as _native
    _HAS_NATIVE = hasattr(_native, 'blind_match_hypotheses')
except Exception:
    _native = None
    _HAS_NATIVE = False

_MAX_HYPOTHESES = 20000
_BATCH = 1024               # hypotheses the numpy search scores at once


def _extract_xy(stars, max_stars: int) -> np.ndarray:
    """Brightest-first (x, y) array from a _SOURCES_DTYPE-compatible catalog."""
    if stars is None or len(stars) == 0:
        return np.empty((0, 2))
    try:
        order = np.argsort(stars['flux'])[::-1]
    except (KeyError, TypeError, ValueError, IndexError):
        order = np.arange(len(stars))
    order = order[:max_stars]
    return np.array([(float(stars[i]['xcentroid']), float(stars[i]['ycentroid']))
                     for i in order])


def _match_hypotheses_numpy(src: np.ndarray, dst: np.ndarray, pixel_tol: float,
                            dist_rel_tol: float, min_sep: float, target_inliers: int,
                            max_hypotheses: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
    """Pure-numpy hypothesis search -- see match_rigid_unknown_rotation's
    module docstring for the algorithm. Returns (R, t, best_inliers); R/t are
    None if no hypothesis was tested."""
    n, m = len(src), len(dst)
    src_i, src_j = np.triu_indices(n, k=1)
    src_d = np.hypot(src[src_i, 0] - src[src_j, 0], src[src_i, 1] - src[src_j, 1])
    dst_i, dst_j = np.triu_indices(m, k=1)
    dst_d = np.hypot(dst[dst_i, 0] - dst[dst_j, 0], dst[dst_i, 1] - dst[dst_j, 1])

    keep = src_d >= max(min_sep, 1e-6)
    src_i, src_j, src_d = src_i[keep], src_j[keep], src_d[keep]
    if len(src_d) == 0 or len(dst_d) == 0:
        return None, None, 0

    order = np.argsort(dst_d)
    dst_d = dst_d[order]
    tol = np.maximum(pixel_tol * 2.0, src_d * dist_rel_tol)
    lo = np.searchsorted(dst_d, src_d - tol, side='left')
    found = np.searchsorted(dst_d, src_d + tol, side='right') - lo

    # Every hypothesis in the order it is tried: each src pair with each dst pair of the same
    # length, that pair both ways round.
    pair = np.repeat(np.arange(len(src_d)), found)[:max_hypotheses]
    if len(pair) == 0:
        return None, None, 0
    first = np.repeat(np.cumsum(found) - found, found)[:max_hypotheses]
    cand = order[lo[pair] + np.arange(len(pair)) - first]
    pair = np.repeat(pair, 2)[:max_hypotheses]
    ends = np.stack([dst_i[cand], dst_j[cand]], axis=1)
    a = ends.ravel()[:max_hypotheses]
    b = ends[:, ::-1].ravel()[:max_hypotheses]

    dst_tree = cKDTree(dst)
    best_inliers = 0
    best_R: Optional[np.ndarray] = None
    best_t: Optional[np.ndarray] = None
    for start in range(0, len(pair), _BATCH):
        now = slice(start, start + _BATCH)
        p, q = src[src_i[pair[now]]], dst[a[now]]
        v_src, v_dst = src[src_j[pair[now]]] - p, dst[b[now]] - q
        theta = np.arctan2(v_dst[:, 1], v_dst[:, 0]) - np.arctan2(v_src[:, 1], v_src[:, 0])
        c, s = np.cos(theta), np.sin(theta)
        R = np.stack([c, -s, s, c], axis=1).reshape(-1, 2, 2)
        t = q - np.einsum('kij,kj->ki', R, p)
        dists, _ = dst_tree.query(np.einsum('kij,nj->kni', R, src) + t[:, None], k=1,
                                  distance_upper_bound=pixel_tol)
        inliers = np.count_nonzero(dists < pixel_tol, axis=1)
        enough = np.flatnonzero(inliers >= target_inliers)
        k = int(enough[0]) if len(enough) else int(np.argmax(inliers))
        if inliers[k] > best_inliers:
            best_inliers, best_R, best_t = int(inliers[k]), R[k], t[k]
        if len(enough):
            break

    return best_R, best_t, best_inliers


def match_rigid_unknown_rotation(src_stars, dst_stars,
                                 max_stars: int = 40,
                                 pixel_tol: float = 3.0,
                                 dist_rel_tol: float = 0.01,
                                 min_inliers: int = 6) -> Optional[RigidTransform]:
    """Find the rigid (rotation+translation) transform mapping src_stars onto
    dst_stars with no assumption about the rotation angle. Returns None if
    fewer than `min_inliers` points achieve consensus.

    src_stars/dst_stars: _SOURCES_DTYPE-compatible structured arrays (or
    anything indexable with 'flux'/'xcentroid'/'ycentroid' fields).
    """
    src = _extract_xy(src_stars, max_stars)
    dst = _extract_xy(dst_stars, max_stars)
    n, m = len(src), len(dst)
    if n < 4 or m < 4:
        return None

    # Drop pairs too short to give a well-conditioned rotation estimate --
    # a tiny separation amplifies centroid noise into a large angle error.
    min_sep = max(pixel_tol * 4.0, 10.0)
    target_inliers = int(np.ceil(0.9 * min(n, m)))

    best_R = best_t = None
    best_inliers = 0
    if _HAS_NATIVE:
        try:
            best_R, best_t, best_inliers = _native.blind_match_hypotheses(
                np.ascontiguousarray(src, dtype=np.float64),
                np.ascontiguousarray(dst, dtype=np.float64),
                float(pixel_tol), float(dist_rel_tol), float(min_sep),
                int(target_inliers), int(_MAX_HYPOTHESES))
        except Exception:
            best_R = best_t = None
            best_inliers = 0
    if best_R is None:
        best_R, best_t, best_inliers = _match_hypotheses_numpy(
            src, dst, pixel_tol, dist_rel_tol, min_sep, target_inliers, _MAX_HYPOTHESES)

    if best_R is None or best_inliers < min_inliers:
        return None

    params = np.eye(3)
    params[:2, :2] = best_R
    params[:2, 2] = best_t
    best_transform = RigidTransform(params)
    dst_tree = cKDTree(dst)

    # Final least-squares refit over all inliers of the winning hypothesis,
    # not just its minimal 2-point seed.
    R = best_transform.params[:2, :2]
    t = best_transform.params[:2, 2]
    pred = src @ R.T + t
    dists, idx = dst_tree.query(pred, k=1)
    inlier_mask = dists < pixel_tol
    params = _umeyama_2d(src[inlier_mask], dst[idx[inlier_mask]])
    if params is None:
        return best_transform
    return RigidTransform(params)
