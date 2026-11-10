"""Robust circle fitting for cobra arm trajectories in PFI mm."""
import numpy as np
from scipy.optimize import least_squares

CLIP_SCHEDULE_MM = (1.0, 0.3, 0.1, 0.05)
"""Radial residual beyond which a point is left out of the circle fit, tightened step by step
so one gross outlier cannot drag the first fit off all the good points."""

SIGMA_CLIP = 5.0
"""Once at the last clip of the schedule, points are also dropped beyond this many robust sigmas
(1.4826 MAD) of the radial residuals: MCS centroid errors have heavy tails (p99.9 0.1-0.25 mm),
and a 0.05-0.1 mm outlier at the end of a short arc stays within a fixed clip of the circle it
pulls."""

MIN_CLIP_MM = 0.015
"""Least radial residual the robust-sigma clip drops a point at."""

MIN_POINTS = 20
"""Fewest points a circle fit is accepted on."""

N_TRIPLETS = 300
"""Random point triplets whose circles compete for the start of a circle fit."""

CONSENSUS_MM = 0.1
"""Radial residual within which a point supports a candidate start circle."""


def _nanFit(used):
    return complex(np.nan, np.nan), np.nan, np.nan, used


def _geometricFit(z, centre, radius):
    """Circle minimising the radial residuals of `z`, started from (centre, radius)."""
    def resid(p):
        return np.abs(z - (p[0] + 1j * p[1])) - p[2]
    p = least_squares(resid, [centre.real, centre.imag, radius], method='lm').x
    return p[0] + 1j * p[1], abs(p[2])


def _algebraicFit(z):
    """Kasa circle through `z`, or None if the points are (nearly) collinear."""
    A = np.c_[2 * z.real, 2 * z.imag, np.ones(len(z))]
    (cx, cy, k), _, rank, sv = np.linalg.lstsq(A, np.abs(z) ** 2, rcond=None)
    if rank < 3 or sv[-1] < 1e-9 * sv[0]:
        return None
    centre = cx + 1j * cy
    radius = np.sqrt(k + cx ** 2 + cy ** 2)
    span = np.ptp(z.real) + np.ptp(z.imag)
    if not np.isfinite(radius) or radius > 1e3 * max(span, 1e-12):
        return None
    return centre, radius


def _tripletCircles(a, b, c):
    """Circumscribed circles of the triangles (a, b, c), complex arrays: (centre, radius), NaN
    for collinear triplets."""
    ab, ac = b - a, c - a
    d = 2 * (ab.real * ac.imag - ab.imag * ac.real)
    with np.errstate(divide='ignore', invalid='ignore'):
        ux = (ac.imag * np.abs(ab) ** 2 - ab.imag * np.abs(ac) ** 2) / d
        uy = (ab.real * np.abs(ac) ** 2 - ac.real * np.abs(ab) ** 2) / d
        return a + ux + 1j * uy, np.abs(ux + 1j * uy)


def _robustStart(z, seed=0):
    """Start circle for `z`: of the algebraic circle through every point and the circles
    through N_TRIPLETS random triplets (seeded, so reproducible), the one with the most points
    within CONSENSUS_MM, refitted algebraically on those points; None if all are collinear."""
    candidates = []
    whole = _algebraicFit(z)
    if whole is not None:
        candidates.append(whole)
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(z), size=(N_TRIPLETS, 3))
    k = k[(k[:, 0] != k[:, 1]) & (k[:, 0] != k[:, 2]) & (k[:, 1] != k[:, 2])]
    centres, radii = _tripletCircles(z[k[:, 0]], z[k[:, 1]], z[k[:, 2]])
    finite = np.isfinite(radii)
    candidates += list(zip(centres[finite], radii[finite]))
    if not candidates:
        return None
    c = np.array([x[0] for x in candidates])
    r = np.array([x[1] for x in candidates])
    support = (np.abs(np.abs(z[None, :] - c[:, None]) - r[:, None]) < CONSENSUS_MM).sum(axis=1)
    best = int(np.argmax(support))
    inliers = np.abs(np.abs(z - c[best]) - r[best]) < CONSENSUS_MM
    return _algebraicFit(z[inliers]) if inliers.sum() >= 3 else None


def fitCircle(z, schedule=CLIP_SCHEDULE_MM, minPoints=MIN_POINTS, maxIterations=10):
    """Geometric least-squares circle through complex points, robust to outliers.

    Starts from the circle most points agree with (`_robustStart`), then refits geometrically
    while dropping points whose radial residual exceeds each clip of `schedule` in turn,
    iterating at the last clip, tightened to SIGMA_CLIP robust sigmas of the kept points'
    residuals (not under MIN_CLIP_MM), until the kept set no longer changes.

    Returns
    -------
    centre : `complex`
    radius, rms : `float`
        mm; rms of the radial residuals of the points kept.
    used : `numpy.ndarray` of `bool`
        The points the returned circle was fitted on.

    centre, radius and rms are NaN when the points are collinear or fewer than 3 remain on
    the way, or fewer than `minPoints` are kept in the end.
    """
    z = np.asarray(z, dtype=complex)
    used = np.isfinite(z)
    if used.sum() < max(3, minPoints):
        return _nanFit(used)
    start = _robustStart(z[used])
    if start is None:
        return _nanFit(used)
    near = used & (np.abs(np.abs(z - start[0]) - start[1]) < schedule[0])
    if near.sum() < 3:
        return _nanFit(near)
    centre, radius = _geometricFit(z[near], *start)
    clips = list(schedule) + [schedule[-1]] * maxIterations
    for k, clip in enumerate(clips):
        resid = np.abs(z - centre) - radius
        if k >= len(schedule) - 1:
            sigma = 1.4826 * np.median(np.abs(resid[used] - np.median(resid[used])))
            clip = min(clip, max(SIGMA_CLIP * sigma, MIN_CLIP_MM))
        keep = np.isfinite(z) & (np.abs(resid) < clip)
        if keep.sum() < 3:
            return _nanFit(keep)
        if k >= len(schedule) - 1 and (keep == used).all():
            break
        used = keep
        centre, radius = _geometricFit(z[used], centre, radius)
    if used.sum() < minPoints:
        return _nanFit(used)
    rms = float(np.sqrt(np.mean((np.abs(z[used] - centre) - radius) ** 2)))
    return centre, radius, rms, used


def arcCovered(z, centre):
    """Degrees of the circle around `centre` covered by the points `z`: 360 less the
    largest gap between consecutive angles."""
    a = np.sort(np.degrees(np.angle(np.asarray(z) - centre)) % 360)
    if len(a) < 2:
        return 0.0
    gaps = np.diff(np.r_[a, a[0] + 360])
    return float(360 - gaps.max())
