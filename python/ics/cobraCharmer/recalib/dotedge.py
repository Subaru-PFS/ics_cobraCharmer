"""A black dot's edge from brightness, and the dot file it gives.

Each spot of the dot's own fibre: its peak normalised by the frame's median cobra peak and by the fibre's
median level away from the dot, against its distance from the dot centre; the crossings' hidden points
count as brightness 0.  The model is 0 inside rIn, rising linearly to 1 at rOut.  rIn and rOut are fitted
on a sample of dots together, then each dot's centre alone.
"""

import multiprocessing

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

F_SCALE = 0.1
"""Brightness residual beyond which the loss grows linearly (soft_l1)."""
MIN_SPOTS = 20
"""Fewest own-fibre spots of a dot to fit it."""
MIN_FAR = 10
"""Fewest spots further than farMm to set the fibre's level."""


def model(distance, rIn, rOut):
    """Normalised brightness at a distance (mm) from the dot centre."""
    return np.clip((distance - rIn) / max(rOut - rIn, 1e-3), 0, 1)


def fitCentre(z, b, start, rIn, rOut):
    """Dot centre fitting brightness `b` at positions `z` (complex mm), robust least squares from `start`.

    Returns
    -------
    `dict`
        centre (complex mm), sigmaX, sigmaY (mm, from the Jacobian and the robust residual scale), rmsB
        (rms brightness residual of the points within F_SCALE), nUsed (those points).
    """

    def residuals(p):
        return model(np.abs(z - (p[0] + 1j * p[1])), rIn, rOut) - b

    sol = least_squares(residuals, [start.real, start.imag], loss='soft_l1', f_scale=F_SCALE)
    r = residuals(sol.x)
    inlier = np.abs(r) < F_SCALE
    s2 = np.sum(r[inlier] ** 2) / max(inlier.sum() - 2, 1)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        sx, sy = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sx = sy = np.inf
    return dict(
        centre=complex(sol.x[0] + 1j * sol.x[1]),
        sigmaX=float(sx),
        sigmaY=float(sy),
        rmsB=float(np.sqrt(np.mean(r[inlier] ** 2))) if inlier.any() else np.nan,
        nUsed=int(inlier.sum()),
    )


def fitRadii(points, rIn=0.69, rOut=0.76):
    """rIn, rOut shared by several dots, with a centre each: points is a list of (z, b, start)."""

    def residuals(p):
        out = []
        for i, (z, b, start) in enumerate(points):
            c = start + p[2 + 2 * i] + 1j * p[3 + 2 * i]
            out.append(model(np.abs(z - c), p[0], p[1]) - b)
        return np.concatenate(out)

    sol = least_squares(
        residuals, np.r_[rIn, rOut, np.zeros(2 * len(points))], loss='soft_l1', f_scale=F_SCALE
    )
    return float(sol.x[0]), float(sol.x[1])


_STATE = {}


def _points(cid):
    """(z, b, start) of one dot, or None."""
    s = _STATE
    cob, z, b, dots = s['cob'], s['z'], s['b'], s['dots']
    lo, hi = np.searchsorted(cob, cid), np.searchsorted(cob, cid, side='right')
    if hi - lo < MIN_SPOTS:
        return None
    zc, bc = z[lo:hi], b[lo:hi]
    z0 = dots.x[cid] + 1j * dots.y[cid]
    far = np.abs(zc - z0) > s['farMm']
    level = np.nanmedian(bc[far]) if far.sum() >= MIN_FAR else np.nan
    if not np.isfinite(level) or level <= 0:
        return None
    near = (np.abs(zc - z0) < s['nearMm']) & np.isfinite(bc)
    zd = s['dark'].get(cid, np.zeros(0, complex))
    zd = zd[np.abs(zd - z0) < s['darkMm']]
    return np.r_[zc[near], zd], np.r_[bc[near] / level, np.zeros(len(zd))], z0


def _fit(cid):
    p = _points(cid)
    if p is None:
        return cid, dict(nSpots=0)
    z, b, z0 = p
    r = fitCentre(z, b, z0, _STATE['rIn'], _STATE['rOut'])
    nDark = int((b == 0).sum())
    return cid, dict(
        X=1e3 * (r['centre'] - z0).real,
        Y=1e3 * (r['centre'] - z0).imag,
        sigmaX=1e3 * r['sigmaX'],
        sigmaY=1e3 * r['sigmaY'],
        rmsB=r['rmsB'],
        nSpots=len(b) - nDark,
        nDark=nDark,
        nDim=int(((b > 0.1) & (b < 0.85)).sum()),
    )


def fleet(spots, framePeak, dots, dark, nearMm, farMm, darkMm, radiiDots, seed, workers, log=print):
    """Edge fit of every dot.

    Parameters
    ----------
    spots : `pandas.DataFrame`
        mcs_frame_id, cobra_id, xXml, yXml (mm), peakvalue: the spots of the dots' own fibres.
    framePeak : `pandas.Series`
        mcs_frame_id -> median cobra peak.
    dots : `pandas.DataFrame`
        Dot file indexed by spotId (= cobraId): x, y (mm, XML frame), the starting centres.
    dark : `pandas.DataFrame`
        cobraId, x, y (mm, XML frame): the crossings' hidden points.
    nearMm, farMm, darkMm : `float`
        Spots within nearMm of the dot are fitted; those beyond farMm set the fibre's level; hidden points
        within darkMm are added as 0.
    radiiDots, seed : `int`
        Dots drawn (numpy default_rng(seed), without replacement) to fit rIn and rOut.
    workers : `int`

    Returns
    -------
    `pandas.DataFrame`
        Indexed by cobraId (sorted): X, Y (um, edge centre - dot file), sigmaX, sigmaY (um), rmsB, nSpots,
        nDark, nDim (spots of brightness 0.1-0.85), rIn, rOut (mm).
    """
    t = spots[(spots.cobra_id >= 0) & np.isfinite(spots.xXml)].copy()
    t['b'] = t.peakvalue / framePeak.reindex(t.mcs_frame_id).to_numpy()
    t = t.sort_values('cobra_id', kind='stable')
    _STATE.clear()
    _STATE.update(
        cob=t.cobra_id.to_numpy(),
        z=(t.xXml + 1j * t.yXml).to_numpy(),
        b=t.b.to_numpy(),
        dots=dots,
        nearMm=nearMm,
        farMm=farMm,
        darkMm=darkMm,
        dark={c: (g.x + 1j * g.y).to_numpy() for c, g in dark.groupby('cobraId')},
    )
    log(f'{len(t) / 1e6:.1f} M own-fibre spots, {len(dark)} dark points')
    rng = np.random.default_rng(seed)
    sample = [_points(c) for c in rng.choice(dots.index, radiiDots, replace=False)]
    sample = [s for s in sample if s is not None]
    _STATE['rIn'], _STATE['rOut'] = fitRadii(sample)
    log(f'rIn {_STATE["rIn"]:.4f} rOut {_STATE["rOut"]:.4f} mm from {len(sample)} dots')
    rows = {}
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        for i, (cid, r) in enumerate(pool.imap_unordered(_fit, dots.index, chunksize=8), 1):
            rows[cid] = r
            if i % 400 == 0:
                log(f'  {i}/{len(dots)}')
    out = pd.DataFrame.from_dict(rows, orient='index').sort_index()
    out.index.name = 'cobraId'
    out['rIn'], out['rOut'] = _STATE['rIn'], _STATE['rOut']
    return out


def edgeFile(frame, edge, minEdgePoints, maxMoveUm):
    """The dot file moved to each dot's edge-fit centre where the fit is usable, else unchanged.

    Parameters
    ----------
    frame : `pandas.DataFrame`
        Dot file indexed by spotId (x, y mm, radii...): the positions the edge fit started from.
    edge : `pandas.DataFrame`
        `fleet`, indexed by cobraId.
    minEdgePoints : `int`
        Fewest dim or dark points for a fit to be used.
    maxMoveUm : `float`
        Largest move kept.

    Returns
    -------
    out : `pandas.DataFrame`
        The dot file (spotId a column), x, y moved.
    provenance : `pandas.DataFrame`
        Per spotId: source (edge or frame), offsetXUm, offsetYUm, nDim, nDark, sigmaXUm, sigmaYUm.
    """
    e = edge.reindex(frame.index)
    move = np.abs(e.X + 1j * e.Y)
    good = (
        ((e.nDim + e.nDark) >= minEdgePoints)
        & np.isfinite(e.sigmaX)
        & np.isfinite(e.sigmaY)
        & (move <= maxMoveUm)
    )
    dx, dy = e.X.where(good, 0.0), e.Y.where(good, 0.0)
    out = frame.copy()
    out['x'] = frame.x + 1e-3 * dx
    out['y'] = frame.y + 1e-3 * dy
    prov = pd.DataFrame(
        dict(
            source=np.where(good, 'edge', 'frame'),
            offsetXUm=dx,
            offsetYUm=dy,
            nDim=e.nDim,
            nDark=e.nDark,
            sigmaXUm=e.sigmaX,
            sigmaYUm=e.sigmaY,
        )
    )
    return out.reset_index(), prov
