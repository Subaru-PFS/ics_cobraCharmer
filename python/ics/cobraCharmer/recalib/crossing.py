"""Black-dot positions measured by phi and theta crossings, and the anchor cobras in the same frames.

A crossing sweeps every cobra's fibre along an arc through its black dot; MCS loses the fibre while it is
behind the dot.  Per cobra and crossing: the arc is fitted on the frames where cobra_match placed the fibre
on it, every frame's position is predicted along the arc, and the fibre counts as seen in a frame only if
a raw MCS spot lies on the prediction (cobra_match can give a hidden fibre a neighbour's spot).  The
longest run of unseen frames is the dot; its two edges (midway between the last seen and first unseen
predictions) are points on the dot's rim.  The phi and theta crossings of one night give four rim points
per cobra, hence the dot centre.

Crossing data of a visit (`visitData`): spots (frame, iteration, spot, x, y) and match (frame, iteration,
cobraId, spot, x, y), positions in PFI mm from a run's stage 2, cobra identities from the online match.
"""

import pathlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ics.cobraCharmer.motormaps.circles import fitCircle

ON_ARC_MM = 0.05
"""Largest distance from the fitted arc of a cobra_match position used to build the track."""
SEEN_MM = 0.06
"""Largest distance between the predicted position and a raw spot for the fibre to count as seen."""
MIN_ON_ARC = 10
MIN_HIDDEN, MAX_HIDDEN = 2, 40
"""Frames a dot crossing hides the fibre for."""


def crossingVisits(query, sequenceTypes):
    """Visits of the given iic sequence types, with their pointing.

    Parameters
    ----------
    query : callable
        ``query(sql, **params)`` -> `pandas.DataFrame`, ``:name`` placeholders (read only).
    sequenceTypes : `list` of `str`

    Returns
    -------
    `pandas.DataFrame`
        sequence_type, visit, issued_at, altitude, insrot (degrees, median of the visit's tel_status rows),
        sorted by visit.
    """
    seq = query(
        'SELECT s.sequence_type, v.pfs_visit_id AS visit, p.issued_at FROM iic_sequence s '
        'JOIN visit_set v ON v.iic_sequence_id = s.iic_sequence_id '
        'JOIN pfs_visit p ON p.pfs_visit_id = v.pfs_visit_id '
        'WHERE s.sequence_type = ANY(:types) ORDER BY 2',
        types=list(sequenceTypes),
    )
    tel = query(
        'SELECT pfs_visit_id AS visit, insrot, altitude FROM tel_status WHERE pfs_visit_id = ANY(:v)',
        v=[int(v) for v in seq.visit],
    )
    tel = tel.groupby('visit', as_index=False).median()
    return seq.merge(tel[['visit', 'altitude', 'insrot']], on='visit')


def visitData(positionsDir, pixelsDir, visit):
    """Spots and cobra matches of one visit, in PFI mm from stage 2.

    Parameters
    ----------
    positionsDir, pixelsDir : `pathlib.Path`
        A run's stage 2 directory and the stage 1 snapshot it read.
    visit : `int`

    Returns
    -------
    spots : `pandas.DataFrame` or None
        frame, iteration, spot, x, y: every spot (spot_id > 0) of the frames stage 2 refitted; None when there
        is none.
    match : `pandas.DataFrame` or None
        frame, iteration, cobraId, spot, x, y: the spots matched online to a cobra, at their stage 2
        positions (NaN in a frame not refitted).
    """
    pos = pathlib.Path(positionsDir) / 'visits' / f'{visit}_spots.parquet'
    pix = pathlib.Path(pixelsDir) / 'visits' / f'{visit}_spots.parquet'
    if not pos.exists() or not pix.exists():
        return None, None
    frames = pd.read_parquet(
        pathlib.Path(positionsDir) / 'visits' / f'{visit}_frames.parquet', columns=['mcs_frame_id', 'status']
    )
    refitted = frames.mcs_frame_id[frames.status == 'ok']
    p = pd.read_parquet(pos, columns=['mcs_frame_id', 'spot_id', 'xPfi', 'yPfi'])
    p = p[p.mcs_frame_id.isin(refitted) & (p.spot_id > 0)]
    if p.empty:
        return None, None
    p = p.rename(columns=dict(mcs_frame_id='frame', spot_id='spot', xPfi='x', yPfi='y'))
    p['iteration'] = p.frame % 100
    m = pd.read_parquet(pix, columns=['mcs_frame_id', 'spot_id', 'cobra_id'])
    m = m[m.cobra_id > 0].rename(columns=dict(mcs_frame_id='frame', spot_id='spot', cobra_id='cobraId'))
    m = m.merge(p[['frame', 'spot', 'x', 'y']], on=['frame', 'spot'], how='left')
    m['iteration'] = m.frame % 100
    m['cobraId'] = m.cobraId.astype(int)
    return (
        p[['frame', 'iteration', 'spot', 'x', 'y']].reset_index(drop=True),
        m[['frame', 'iteration', 'cobraId', 'spot', 'x', 'y']].reset_index(drop=True),
    )


def load(dataDir, visit):
    """Spots and match of one crossing visit, positions complex mm (column z).

    Reads ``visits/<visit>_{spots,match}.parquet`` (stage 22), or ``spots_<visit>.csv.gz`` and
    ``match_<visit>.csv.gz`` in a directory of that layout.
    """
    dataDir = pathlib.Path(dataDir)
    if (dataDir / 'visits').is_dir():
        spots = pd.read_parquet(dataDir / 'visits' / f'{visit}_spots.parquet')
        match = pd.read_parquet(dataDir / 'visits' / f'{visit}_match.parquet')
    else:
        spots = pd.read_csv(dataDir / f'spots_{visit}.csv.gz')
        match = pd.read_csv(dataDir / f'match_{visit}.csv.gz')
    spots['z'] = spots.x + 1j * spots.y
    match['z'] = match.x + 1j * match.y
    return spots, match


def has(dataDir, visit):
    """Whether `load` finds the visit's match."""
    dataDir = pathlib.Path(dataDir)
    if (dataDir / 'visits').is_dir():
        return (dataDir / 'visits' / f'{visit}_match.parquet').exists()
    return (dataDir / f'match_{visit}.csv.gz').exists()


def crossingPairs(visits, since, maxGap):
    """Phi crossings followed by a theta crossing within `maxGap`, issued from `since`.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        `crossingVisits` rows of the visits with data (issued_at a datetime).
    since : `str`
    maxGap : `pandas.Timedelta`

    Returns
    -------
    `list` of (night, `pandas.DataFrame`)
        night is ``YYYY-MM-DD/<phi visit>``; the frame holds the two visits' rows.
    """
    visits = visits[visits.issued_at >= since].sort_values('issued_at').reset_index(drop=True)
    pairs = []
    for i, r in visits[visits.sequence_type == 'phiCrossing'].iterrows():
        nxt = visits.iloc[i + 1] if i + 1 < len(visits) else None
        if nxt is not None and nxt.sequence_type == 'thetaCrossing' and nxt.issued_at - r.issued_at < maxGap:
            pairs.append((f'{r.issued_at:%Y-%m-%d}/{r.visit}', visits.iloc[[i, i + 1]]))
    return pairs


def rimPoints(spots, match):
    """Entry and exit rim points of the dot of every cobra in one crossing.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, zIn, zOut (complex mm), nHidden (frames unseen in the run), radius and rmsUm of the
        fitted arc, nOnArc.
    """
    rows = []
    for cid, iterations, angles, centre, radius, rms, nOnArc, (a, b) in _dotRuns(spots, match):
        zIn = centre + radius * np.exp(1j * 0.5 * (angles[a - 1] + angles[a]))
        zOut = centre + radius * np.exp(1j * 0.5 * (angles[b] + angles[b + 1]))
        rows.append(
            dict(
                cobraId=cid,
                zIn=zIn,
                zOut=zOut,
                nHidden=b - a + 1,
                radius=radius,
                rmsUm=1e3 * rms,
                nOnArc=nOnArc,
            )
        )
    return pd.DataFrame(rows)


def darkPoints(spots, match):
    """Where each cobra's fibre was, along its fitted arc, in the frames it was hidden behind its dot.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, iteration, z (complex mm, predicted on the arc).
    """
    rows = []
    for cid, iterations, angles, centre, radius, rms, nOnArc, (a, b) in _dotRuns(spots, match):
        for i in range(a, b + 1):
            rows.append(
                dict(cobraId=cid, iteration=iterations[i], z=centre + radius * np.exp(1j * angles[i]))
            )
    return pd.DataFrame(rows)


def _dotRuns(spots, match):
    """Per cobra of one crossing: the arc fitted on the frames cobra_match put on it, the angle of every frame
    along it, and the run of frames the fibre was unseen behind its dot.

    Yields cobraId, iterations, angles (rad, per iteration), centre, radius, rms (mm), nOnArc, (a, b) the
    first and last unseen frame indices; cobras without such a run are skipped.
    """
    iterations = np.sort(match.iteration.unique())
    trees = {it: (cKDTree(np.c_[g.x, g.y]) if len(g) else None) for it, g in spots.groupby('iteration')}
    for cid, g in match.groupby('cobraId'):
        g = g.set_index('iteration').reindex(iterations)
        z = g.z.to_numpy(complex)
        z[(g.spot.to_numpy() == -1) | ~np.isfinite(z)] = np.nan
        centre, radius, rms, used = fitCircle(z)
        if not np.isfinite(radius):
            continue
        onArc = np.isfinite(z) & (np.abs(np.abs(z - centre) - radius) < ON_ARC_MM)
        if onArc.sum() < MIN_ON_ARC:
            continue
        k = np.flatnonzero(onArc)
        angle = np.unwrap(np.angle(z[onArc] - centre))
        angles = np.interp(np.arange(len(iterations)), k, angle)  # linear between frames on the arc
        predicted = centre + radius * np.exp(1j * angles)
        seen = np.zeros(len(iterations), bool)
        for i, it in enumerate(iterations):
            tree = trees.get(it)
            if tree is not None:
                seen[i] = (
                    tree.query([predicted[i].real, predicted[i].imag], distance_upper_bound=SEEN_MM)[0]
                    < SEEN_MM
                )
        run = _longestRun(~seen)
        if run is None:
            continue
        a, b = run  # unseen frames a..b inclusive
        if not (MIN_HIDDEN <= b - a + 1 <= MAX_HIDDEN) or a == 0 or b == len(iterations) - 1:
            continue
        yield cid, iterations, angles, centre, radius, rms, int(onArc.sum()), (a, b)


def _longestRun(mask):
    """(first, last) indices of the longest run of True, None without one."""
    best, start = None, None
    for i, m in enumerate(np.r_[mask, False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if best is None or i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return best


def dotCentres(rims):
    """Dot centre and radius per cobra from its rim points (all crossings of a night): the circle through
    them, by algebraic least squares.

    Parameters
    ----------
    rims : `pandas.DataFrame`
        cobraId, zIn, zOut, one row per crossing.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, centre (complex mm), radius (mm), nPoints, residUm (rms distance of the points to the
        circle).
    """
    rows = []
    for cid, g in rims.groupby('cobraId'):
        z = np.r_[g.zIn.to_numpy(complex), g.zOut.to_numpy(complex)]
        if len(z) < 3:
            continue
        x, y = z.real - z.real.mean(), z.imag - z.imag.mean()
        A = np.c_[x, y, np.ones(len(z))]
        (cx, cy, c), *_ = np.linalg.lstsq(A, x**2 + y**2, rcond=None)
        xc, yc = cx / 2, cy / 2
        r = np.sqrt(c + xc**2 + yc**2)
        centre = (xc + z.real.mean()) + 1j * (yc + z.imag.mean())
        resid = np.abs(np.abs(z - centre) - r)
        rows.append(
            dict(
                cobraId=cid, centre=centre, radius=r, nPoints=len(z), residUm=1e3 * np.sqrt(np.mean(resid**2))
            )
        )
    return pd.DataFrame(rows)


def similarity(reference, measured, clipMm, minPoints=10):
    """Robust similarity measured ~ a + b * reference: refitted without points further than clipMm,
    until the kept set is stable.  Returns a, b, kept mask, rms (mm) of the kept; None when too few."""
    ok = np.isfinite(reference) & np.isfinite(measured)
    off = measured - reference
    use = ok & (np.abs(off - (np.nanmedian(off.real) + 1j * np.nanmedian(off.imag))) < 5 * clipMm)
    for _ in range(10):
        if use.sum() < minPoints:
            return None
        (a, b), *_ = np.linalg.lstsq(np.c_[np.ones(use.sum()), reference[use]], measured[use], rcond=None)
        resid = np.where(ok, np.abs(a + b * reference - measured), np.inf)
        kept = ok & (resid < clipMm)
        if np.array_equal(kept, use):
            break
        use = kept
    (a, b), *_ = np.linalg.lstsq(np.c_[np.ones(use.sum()), reference[use]], measured[use], rcond=None)
    resid = np.abs(a + b * reference - measured)
    return complex(a), complex(b), use, float(np.sqrt(np.mean(resid[use] ** 2)))


def anchorPositions(match, anchorIds):
    """Median measured position of each anchor cobra over the frames of a visit (complex mm, NaN if never
    seen)."""
    m = match[match.cobraId.isin(anchorIds) & (match.spot != -1)]
    med = m.groupby('cobraId').agg(x=('x', 'median'), y=('y', 'median'))
    med = med.reindex(anchorIds)
    return (med.x + 1j * med.y).to_numpy()


def describe(a, b):
    """shift (um), rotation (arcsec), scale (ppm) of a similarity a + b z."""
    return dict(
        shiftX=1e3 * a.real,
        shiftY=1e3 * a.imag,
        rotArcsec=np.rad2deg(np.angle(b)) * 3600,
        scalePpm=1e6 * (abs(b) - 1),
    )


def arcCentres(match, minPoints=20):
    """Centre of the arc each cobra's fibre traces in one crossing (in a theta crossing: the theta axis).

    Returns
    -------
    `pandas.DataFrame`
        cobraId, centre (complex mm), radius (mm), rmsUm, spanDeg (angle the used points cover), nUsed.
    """
    rows = []
    for cid, g in match[match.spot != -1].groupby('cobraId'):
        z = g.z.to_numpy(complex)
        if len(z) < minPoints:
            continue
        centre, radius, rms, used = fitCircle(z)
        if not np.isfinite(radius):
            continue
        angle = np.unwrap(np.sort(np.angle(z[used] - centre)))
        gaps = np.diff(np.r_[angle, angle[0] + 2 * np.pi])
        rows.append(
            dict(
                cobraId=cid,
                centre=centre,
                radius=radius,
                rmsUm=1e3 * rms,
                spanDeg=np.rad2deg(2 * np.pi - gaps.max()),
                nUsed=int(used.sum()),
            )
        )
    return pd.DataFrame(rows)


def nightTies(dataDir, pairs, nominal, anchorRef, minRims, minDotPoints, dotClipMm, anchorClipMm, log=print):
    """Per crossing pair: the dots' and the anchors' similarities (dotStudy).

    Parameters
    ----------
    dataDir : `pathlib.Path`
        Crossing data (`load`).
    pairs : `list`
        `crossingPairs`.
    nominal, anchorRef : `pandas.Series`
        Dot file positions (spotId = cobraId) and anchor reference (cobraId), complex mm.
    minRims : `int`
        Fewest cobras with a dot run for a crossing to be used.
    minDotPoints : `int`
        Fewest rim points (over the pair) for a dot centre to be used.
    dotClipMm, anchorClipMm : `float`
        `similarity` clips.

    Returns
    -------
    rims, centres, nights : `pandas.DataFrame`
        Rim points and dot centres of the used pairs (with night), and one row per pair: pointing, the
        dot similarity D (nominal -> measured centres: dotA, dotB, dot_* description) and the anchor
        similarity A (anchorRef -> median anchor positions: ancA, ancB, anc_*).
    """
    rims, centres, nights = [], [], []
    for night, vs in pairs:
        nightRims, anchorPos = [], []
        for v in vs.visit:
            spots, match = load(dataDir, v)
            r = rimPoints(spots, match)
            if len(r) < minRims:
                log(f'{night} {v} skipped: {len(r)} cobras with a dot run')
                continue
            nightRims.append(r.assign(visit=v, crossing=vs.set_index('visit').sequence_type[v]))
            anchorPos.append(anchorPositions(match, anchorRef.index.to_numpy()))
        if len(nightRims) < 2:
            continue
        r = pd.concat(nightRims, ignore_index=True)
        c = dotCentres(r)
        c = c[c.nPoints >= minDotPoints]
        ref = nominal.reindex(c.cobraId).to_numpy()
        d = similarity(ref, c.centre.to_numpy(), dotClipMm)
        ap = np.nanmedian(np.array(anchorPos).real, axis=0) + 1j * np.nanmedian(
            np.array(anchorPos).imag, axis=0
        )
        a = similarity(anchorRef.to_numpy(), ap, anchorClipMm)
        row = dict(
            night=night,
            visits=','.join(map(str, vs.visit)),
            altitude=vs.altitude.median(),
            insrot=vs.insrot.median(),
            nDots=len(c),
            dotRadius=c.radius.median(),
            dotResidUm=c.residUm.median(),
        )
        if d is not None:
            row.update(
                {f'dot_{k}': val for k, val in describe(d[0], d[1]).items()},
                dotUsed=int(d[2].sum()),
                dotRmsUm=1e3 * d[3],
                dotA=d[0],
                dotB=d[1],
            )
        if a is not None:
            row.update(
                {f'anc_{k}': val for k, val in describe(a[0], a[1]).items()},
                ancUsed=int(a[2].sum()),
                ancRmsUm=1e3 * a[3],
                ancA=a[0],
                ancB=a[1],
            )
        nights.append(row)
        rims.append(r.assign(night=night))
        centres.append(c.assign(night=night))
        log(
            f'{night} '
            + str(
                {
                    k: (round(v, 1) if isinstance(v, float) else v)
                    for k, v in row.items()
                    if not k.endswith(('A', 'B'))
                }
            )
        )
    return pd.concat(rims), pd.concat(centres), pd.DataFrame(nights)


def darkPointsOfPairs(dataDir, nights, log=print):
    """Hidden-fibre points of every pair with an anchor tie, in the XML frame through that tie.

    Parameters
    ----------
    nights : `pandas.DataFrame`
        `nightTies` nights (visits, ancA, ancB; complex or their str).

    Returns
    -------
    `pandas.DataFrame`
        cobraId, iteration, visit, x, y (mm, XML frame).
    """
    nights = nights.dropna(subset=['ancA'])
    out = []
    for r in nights.itertuples():
        a, b = complex(r.ancA), complex(r.ancB)
        for v in map(int, r.visits.split(',')):
            spots, match = load(dataDir, v)
            d = darkPoints(spots, match)
            z = (d.z.to_numpy(complex) - a) / b
            out.append(d.drop(columns='z').assign(visit=v, x=z.real, y=z.imag))
            log(f'{r.night} {v} {len(d)} dark points of {d.cobraId.nunique()} cobras')
    return pd.concat(out)
