"""Motor-map scan frames tied to the anchors' reference frame.

The anchors are cobras that never move; each frame's spots are mapped onto the reference by the
similarity (shift, rotation, scale) fitted on the anchors' spots against their reference positions.
"""
import numpy as np
import pandas as pd

MATCH_MM = 0.15
"""A spot this close to an anchor's reference position, once the median offset is removed, is that anchor."""
CLIP_UM = 30.0
"""Anchors further than this from the fitted similarity are refitted without."""
MIN_ANCHORS = 10


def similarity(z, ref):
    """Similarity mapping a frame's spots onto the reference, ``a + b * z``.

    Parameters
    ----------
    z : `numpy.ndarray` of `complex`
        The frame's spots, mm.
    ref : `numpy.ndarray` of `complex`
        The anchors' reference positions, mm.

    Returns
    -------
    a, b : `complex`
        NaN when fewer than MIN_ANCHORS anchors are matched.
    nUsed : `int`
    rmsUm : `float`
        Anchors' residual rms, microns.
    """
    d = z[None, :] - ref[:, None]
    k = np.argmin(np.abs(d), axis=1)
    found = z[k]
    off = found - ref
    med = np.median(off.real) + 1j * np.median(off.imag)
    use = np.abs(off - med) < MATCH_MM
    for _ in range(3):
        if use.sum() < MIN_ANCHORS:
            return np.nan, np.nan, int(use.sum()), np.nan
        M = np.c_[np.ones(use.sum()), found[use]]
        (a, b), *_ = np.linalg.lstsq(M, ref[use], rcond=None)
        res = np.abs(a + b * found - ref)
        use = use & (res < CLIP_UM * 1e-3)
    if use.sum() < MIN_ANCHORS:
        return np.nan, np.nan, int(use.sum()), np.nan
    return a, b, int(use.sum()), 1000 * np.sqrt(np.mean(res[use] ** 2))


def tiedSpots(scan, spots, ref):
    """A scan's spots mapped onto the reference frame by each frame's anchor similarity.

    Parameters
    ----------
    scan : `ics.cobraCharmer.motormaps.scans.Scan`
    spots : `pandas.DataFrame`
        frame, spot, x, y (mm), the source's spots of the scan.
    ref : `numpy.ndarray` of `complex`

    Returns
    -------
    spots : `pandas.DataFrame`
        Same columns, x, y tied; frames without a similarity are left out.
    transforms : `pandas.DataFrame`
        Per frame: run, frame, role, nAnchors, rmsUm, dxUm, dyUm, rotUrad, scalePpm.
    """
    rows = {}
    for frame, g in spots.groupby('frame'):
        z = (g.x + 1j * g.y).to_numpy()
        rows[frame] = similarity(z[np.isfinite(z)], ref)
    t = pd.DataFrame(rows, index=['a', 'b', 'nAnchors', 'rmsUm']).T
    roles = scan.roles.set_index('frame').role
    transforms = pd.DataFrame(dict(run=scan.run, frame=t.index, role=t.index.map(roles), nAnchors=t.nAnchors,
                                   rmsUm=t.rmsUm,
                                   dxUm=[1000 * np.real(a) for a in t.a], dyUm=[1000 * np.imag(a) for a in t.a],
                                   rotUrad=[1e6 * np.angle(b) for b in t.b],
                                   scalePpm=[1e6 * (np.abs(b) - 1) for b in t.b]))
    ok = t.a.map(lambda a: np.isfinite(a))
    spots = spots[spots.frame.map(ok).fillna(False).astype(bool)].copy()
    a = spots.frame.map(t.a).to_numpy(dtype=complex)
    b = spots.frame.map(t.b).to_numpy(dtype=complex)
    z = a + b * (spots.x.to_numpy() + 1j * spots.y.to_numpy())
    spots['x'], spots['y'] = z.real, z.imag
    return spots, transforms


def anchorTrack(scan, spots, anchors):
    """Every anchor's nearest spot in every frame of a scan, untied.

    Parameters
    ----------
    scan : `ics.cobraCharmer.motormaps.scans.Scan`
    spots : `pandas.DataFrame`
        frame, spot, x, y (mm).
    anchors : `pandas.DataFrame`
        cobraId, x, y: reference positions (mm).

    Returns
    -------
    `pandas.DataFrame`
        run, frame, k (frame rank), role, cobraId, dxUm, dyUm (nearest spot - reference), secondUm
        (distance to the next-nearest spot).
    """
    ref = (anchors.x + 1j * anchors.y).to_numpy()
    roles = scan.roles.set_index('frame').role
    rows = []
    for k, (frame, g) in enumerate(spots.groupby('frame', sort=True)):
        z = (g.x + 1j * g.y).to_numpy()
        z = z[np.isfinite(z)]
        dist = np.abs(z[None, :] - ref[:, None])
        order = np.argsort(dist, axis=1)
        near, second = order[:, 0], order[:, 1]
        off = z[near] - ref
        rows.append(pd.DataFrame(dict(run=scan.run, frame=frame, k=k, role=roles.get(frame, ''),
                                      cobraId=anchors.cobraId.to_numpy(), dxUm=1000 * off.real,
                                      dyUm=1000 * off.imag, secondUm=1000 * dist[np.arange(len(ref)), second])))
    return pd.concat(rows) if rows else pd.DataFrame()


def stops(result):
    """Begin and end frames of a scan result's table, with its run."""
    t = result.table
    return t[t.role.isin(['begin', 'end'])].assign(run=result.scan.run)
