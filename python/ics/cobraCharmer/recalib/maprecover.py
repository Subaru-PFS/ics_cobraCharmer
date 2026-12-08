"""Frame tables of the (cobra, scan) the rebuild refused, from the scan's spots and what is known of
the cobra from its other scans, in the rebuild's table format (`motormaps.frames.COLUMNS`).

A refused theta scan is fitted with the theta axis fixed at the cobra's centre (median of its
accepted theta circles, moved by the run's frame offset), the radius only being free.  A refused
phi scan is fitted with the elbow on the circle of radius L1 around that centre and the phi radius
fixed at the cobra's own, the elbow's angle only being free.  Both hold on any arc, however short,
and pick the cobra's fibre out of the other spots by counting the spots on the circle.

A table's angles start at its first frame found; `mapdata.anchor` moves them to the CCW hard stop.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ics.cobraCharmer.motormaps import frames, identify, phi, pipeline, theta

ON_CIRCLE_MM = identify.ON_CIRCLE_MM
MIN_ON_CIRCLE = 10
"""Fewest frames with a spot on the recovered circle for the scan to be used."""
CENTRE_AGREE_MM = 0.1
"""Largest distance from the cobra's centre of a refused theta fit kept as it is."""
MAX_RMS_UM = 30.0
"""Largest rms of a scan's own refused fit kept as it is."""
MIN_OWN_ARC_DEG = 30.0
"""Least arc of a scan's own refused theta fit kept as it is."""
ELBOW_RADIUS_MM = 0.1
"""Largest departure of a scan's own phi radius from the cobra's for the fit to be kept as it is."""
ELBOW_L1_MM = 0.3
"""Largest departure from L1 of the distance from the cobra's centre to a kept phi fit's elbow."""
ELBOW_GRID_DEG = 0.5
SUMMARY_COLUMNS = ['cobraId', 'outcome', 'method', 'xc', 'yc', 'radius', 'nOn', 'used']


def medianCentres(thetaFits):
    """Complex theta centre by cobraId: median of the accepted theta circles; for a cobra without any,
    of its refused circles with a plausible radius, rms under MAX_RMS_UM and an arc of 90 deg or more."""
    ok = thetaFits[thetaFits.ok]
    credible = thetaFits[~thetaFits.cobraId.isin(ok.cobraId) & thetaFits.radius.between(*theta.RADIUS_MM)
                         & (thetaFits.rmsUm < MAX_RMS_UM) & (thetaFits.arcDeg >= 90)]
    m = pd.concat([ok, credible]).groupby('cobraId')[['xc', 'yc']].median()
    return (m.xc + 1j * m.yc).astype(complex)


def runOffset(fits, centres):
    """Complex median offset of a theta scan's accepted circle centres from the cobras' centres."""
    ok = fits[fits.ok & fits.cobraId.isin(centres.index)]
    if not len(ok):
        return 0j
    d = (ok.xc + 1j * ok.yc).to_numpy() - centres[ok.cobraId].to_numpy()
    return complex(np.median(d.real), np.median(d.imag))


def thetaRadius(z, centre, rMax):
    """Radius of the circle around `centre` through most of `z`: the densest ON_CIRCLE_MM-wide shell
    out to `rMax`, refined by the median distance of its spots.  Returns radius, spots on it."""
    r = np.abs(z - centre)
    r = r[r < rMax]
    if len(r) < MIN_ON_CIRCLE:
        return np.nan, 0
    grid = np.arange(0.3, rMax, 0.01)
    counts = (np.abs(r[None, :] - grid[:, None]) < ON_CIRCLE_MM).sum(axis=1)
    radius = grid[np.argmax(counts)]
    for _ in range(3):
        on = np.abs(r - radius) < ON_CIRCLE_MM
        radius = float(np.median(r[on]))
    return radius, int(on.sum())


def elbowCircle(z, centre, l1, l2):
    """Elbow on the circle of radius l1 around `centre` whose circle of radius l2 holds most of `z`,
    refined by least squares of the elbow angle.  Returns complex elbow, spots on its circle."""
    if len(z) < MIN_ON_CIRCLE:
        return np.nan + 0j, 0
    alpha = np.deg2rad(np.arange(0, 360, ELBOW_GRID_DEG))
    elbows = centre + l1 * np.exp(1j * alpha)
    resid = np.abs(np.abs(z[None, :] - elbows[:, None]) - l2)
    counts = (resid < ON_CIRCLE_MM).sum(axis=1)
    # the count is flat over a few degrees: start from the middle of the best run of angles
    best = np.flatnonzero(counts == counts.max())
    run = best[np.abs(np.angle(np.exp(1j * (alpha[best] - alpha[np.argmax(counts)])))) < np.deg2rad(10)]
    a = np.angle(np.mean(np.exp(1j * alpha[run])))
    for _ in range(2):
        on = np.abs(np.abs(z - (centre + l1 * np.exp(1j * a))) - l2) < ON_CIRCLE_MM
        cost = lambda b: np.sum((np.abs(z[on] - (centre + l1 * np.exp(1j * b))) - l2) ** 2)  # noqa: E731
        a = minimize_scalar(cost, bounds=(a - np.deg2rad(5), a + np.deg2rad(5)), method='bounded').x
    e = centre + l1 * np.exp(1j * a)
    return e, int((np.abs(np.abs(z - e) - l2) < ON_CIRCLE_MM).sum())


def _table(scan, byFrameSpots, okFits, recovered):
    """Frame table of the recovered cobras, spots shared out among all circles of the scan."""
    columns = ['cobraId', 'xc', 'yc', 'radius']
    allFits = pd.concat([okFits[columns], recovered[columns]], ignore_index=True)
    taken = identify.onCircles(byFrameSpots, allFits)
    taken = taken[taken.cobra.isin(recovered.cobraId)]
    return frames.scanFrames(scan.roles, taken, recovered[['cobraId', 'xc', 'yc']], scan.stepSize)


def _ownThetaFit(f, c):
    """The scan's own refused theta fit when it is credible about the cobra's centre `c`."""
    return (np.isfinite(f.radius) and abs(complex(f.xc, f.yc) - c) < CENTRE_AGREE_MM and f.rmsUm < MAX_RMS_UM
            and f.arcDeg >= MIN_OWN_ARC_DEG)


def recoverTheta(scan, spots, fiducials, model, targets, centres):
    """Refused theta fits of `targets` in one theta scan: the scan's own fit where its centre agrees with
    the cobra's (`centres`, moved by the run's frame offset), else a circle about the cobra's centre.
    A circle whose radius is outside theta.RADIUS_MM or the arm reach is not used.

    Returns
    -------
    summary : `pandas.DataFrame`
        cobraId, outcome (the rebuild's), method ('own fit' or 'fixed centre'), xc, yc, radius, nOn, used.
    table : `pandas.DataFrame`
        Frame table of the used cobras.
    """
    spots = pipeline.cleanSpots(spots, fiducials)
    moving = spots[~identify.stillMask(spots, len(scan.roles))]
    group = pipeline.movedGroup(moving, model.centres, model.groups)
    inGroup = model.centres.index.map(model.groups) == group
    moved = model.centres[model.centres.index.isin(model.goodIds) & inGroup]
    assigned = identify.assignTheta(moving, moved)
    fits = theta.thetaCentres(assigned, scan.roles, moved.index, reach=model.l1 + model.l2)
    offset = runOffset(fits, centres)
    rows = []
    for f in fits[fits.cobraId.isin(targets) & ~fits.ok & fits.cobraId.isin(centres.index)].itertuples():
        c = centres[f.cobraId] + offset
        reach = model.l1[f.cobraId] + model.l2[f.cobraId] + theta.REACH_MARGIN_MM
        z = assigned[assigned.cobra == f.cobraId]
        z = (z.x + 1j * z.y).to_numpy()
        if _ownThetaFit(f, c):
            method, c, radius = 'own fit', complex(f.xc, f.yc), f.radius
            nOn = int((np.abs(np.abs(z - c) - radius) < ON_CIRCLE_MM).sum())
        else:
            method = 'fixed centre'
            radius, nOn = thetaRadius(z, c, reach)
        plausible = np.isfinite(radius) and theta.RADIUS_MM[0] <= radius <= min(theta.RADIUS_MM[1], reach)
        rows.append(dict(cobraId=f.cobraId, outcome=f.outcome, method=method, xc=c.real, yc=c.imag,
                         radius=radius, nOn=nOn, used=bool(plausible and nOn >= MIN_ON_CIRCLE)))
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    used = summary[summary.used]
    if len(used):
        table = _table(scan, pipeline.byFrame(moving), fits[fits.ok], used)
    else:
        table = pd.DataFrame(columns=frames.COLUMNS)
    return summary, table


def recoverPhi(scan, spots, fiducials, model, targets, centres, phiRadius):
    """Refused phi fits of `targets` in one phi scan: the scan's own fit where its radius is the cobra's
    phi radius (`phiRadius` by cobraId, else the model's L2) and its elbow lies at L1 from the cobra's
    centre, else the circle of that radius about an elbow at L1 from the centre (`elbowCircle`).
    Returns summary and table as `recoverTheta`."""
    byF = pipeline.byFrame(pipeline.cleanSpots(spots, fiducials))
    allCentres = model.centres.copy()
    allCentres[centres.index] = centres
    fits = phi.phiCircles(byF, scan.roles, allCentres[allCentres.index.isin(model.goodIds)], model.l2)
    ok = fits[fits.ok]
    # spots on an accepted circle are another cobra's
    others = identify.onCircles(byF, ok)
    taken = set(zip(others.frame, np.round(others.x, 6), np.round(others.y, 6)))
    moving = phi.moving(lambda fr: byF.get(fr, np.array([], dtype=complex)), scan.roles.frame.tolist())
    rows = []
    for f in fits[fits.cobraId.isin(targets) & ~fits.ok & fits.cobraId.isin(centres.index)].itertuples():
        c, l1, l2 = centres[f.cobraId], model.l1[f.cobraId], phiRadius.get(f.cobraId, model.l2[f.cobraId])
        own = complex(f.xc, f.yc)
        if (np.isfinite(f.radius) and abs(f.radius - l2) < ELBOW_RADIUS_MM
                and abs(abs(own - c) - l1) < ELBOW_L1_MM and f.rmsUm < MAX_RMS_UM):
            method, e, radius = 'own fit', own, f.radius
            nOn = int(f.nUsed)
        else:
            z = np.concatenate(
                [s[(np.abs(s - c) < l1 + l2 + 0.2)
                   & ~np.array([(fr, round(v.real, 6), round(v.imag, 6)) in taken for v in s], dtype=bool)]
                 for fr, s in moving.items() if len(s)] or [np.array([], dtype=complex)])
            method, radius = 'elbow at L1', l2
            e, nOn = elbowCircle(z, c, l1, l2)
        rows.append(dict(cobraId=f.cobraId, outcome=f.outcome, method=method, xc=e.real, yc=e.imag,
                         radius=radius, nOn=nOn, used=bool(nOn >= MIN_ON_CIRCLE)))
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    used = summary[summary.used]
    table = _table(scan, byF, ok, used) if len(used) else pd.DataFrame(columns=frames.COLUMNS)
    return summary, table
