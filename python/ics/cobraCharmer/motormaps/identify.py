"""Spot identification for slow motor-map scans, done for all cobras of a scan at once.

A theta scan of group g moves only group g's theta arms, phi held: every spot that moves
belongs to the group-g cobra whose centre is nearest, since same-group centres are further
apart than twice REACH_MM."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LINK_MM = 0.05
"""Distance within which spots of other frames count as the same still fibre: about 7 times
the per-axis MCS scatter of a still spot (2.5-7 um)."""

STILL_SHARE = 0.5
"""A spot with spots of at least this share of a scan's frames within LINK_MM stays put.
Under half, so a still fibre detected intermittently is still caught; a moved cobra resting at
a stop for longer only loses its frames at the stop."""

REACH_MM = 6.0
"""Farthest a cobra's fibre is taken to be from its catalogue centre: beyond an arm's reach
(4.8 mm) plus a centre error, under half the 13.9 mm between same-group centres."""

ON_CIRCLE_MM = 0.15
"""A spot further than this from a cobra's fitted circle is not taken for its fibre: wider than
the circle fit's last clip, as an arm resting at a hard stop sits up to ~0.1 mm off its circle."""
FIDUCIAL_MM = 0.3
"""Spots this close to a fiducial fibre's calibrated position are taken for that fiducial,
matched by opdb or not: its calibrated position is within ~0.12 mm of where MCS sees it."""


def nearFiducial(spots, fiducials, radius=FIDUCIAL_MM):
    """True for spots within `radius` of any fiducial position.

    Parameters
    ----------
    spots : `pandas.DataFrame`
        x, y (PFI mm); NaN coordinates are never near.
    fiducials : `numpy.ndarray` of `complex`
        Fiducial fibre positions, PFI mm.
    """
    xy = spots[['x', 'y']].to_numpy(dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    near = np.zeros(len(spots), dtype=bool)
    if finite.any() and len(fiducials):
        dist, _ = cKDTree(np.c_[fiducials.real, fiducials.imag]).query(xy[finite], distance_upper_bound=radius)
        near[finite] = np.isfinite(dist)
    return near


def _sameFrameTwins(xy, frame, within):
    """Index of the spot each spot is a duplicate detection of: spots of one frame within
    `within` of one another are one fibre (two fibres cannot come that close without
    colliding), represented by the lowest index."""
    pairs = cKDTree(xy).query_pairs(within, output_type='ndarray')
    pairs = pairs[frame[pairs[:, 0]] == frame[pairs[:, 1]]]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
    _, label = connected_components(graph, directed=False)
    first = pd.Series(np.arange(len(xy))).groupby(label).transform('min').to_numpy()
    return first


def stillMask(spots, nFrames, link=LINK_MM, share=STILL_SHARE):
    """True for spots that stay put through the scan (cobras not moved, fiducials).

    A spot is still if spots of at least `share` of the `nFrames` frames lie within `link` of
    it, its own frame included.  Spots of one frame within 2 `link` of one another, directly or
    through a chain, are taken for one fibre: only the first of them is counted, so no two
    spots counted around a spot are of the same frame and the count is of distinct frames; and
    all of them are still if one is.  The test is not transitive across frames, so a cobra creeping by less than `link` per frame is not
    chained into one still cluster.  Spots with a NaN coordinate are never still.

    Parameters
    ----------
    spots : `pandas.DataFrame`
        frame, x, y (PFI mm).
    nFrames : `int`
        Frames of the scan.

    Returns
    -------
    `numpy.ndarray` of `bool`, one per row of `spots`.
    """
    xy = spots[['x', 'y']].to_numpy(dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    still = np.zeros(len(spots), dtype=bool)
    if not finite.any():
        return still
    idx = np.flatnonzero(finite)
    first = _sameFrameTwins(xy[idx], spots.frame.to_numpy()[idx], 2 * link)
    counted = xy[idx][np.unique(first)]
    frames = cKDTree(counted).query_ball_point(xy[idx], link, return_length=True)
    still[idx] = pd.Series(frames >= share * nFrames).groupby(first).transform('any').to_numpy()
    return still


def assignTheta(spots, centres, reach=REACH_MM):
    """The moving spots of a theta scan, each given the nearest of the moved cobras' centres.

    Parameters
    ----------
    spots : `pandas.DataFrame`
        frame, x, y (PFI mm) of the scan's moving spots; rows with a NaN coordinate are dropped.
    centres : `pandas.Series`
        Complex catalogue centre by cobraId, of the cobras the scan moved.

    Returns
    -------
    `pandas.DataFrame`
        The spots within `reach` of a centre, with cobra (cobraId) and nInFrame (spots that
        cobra got in that frame).
    """
    spots = spots[np.isfinite(spots.x) & np.isfinite(spots.y)]
    if spots.empty or centres.empty:
        return spots.iloc[:0].assign(cobra=pd.Series(dtype=int), nInFrame=pd.Series(dtype=int))
    c = centres.to_numpy()
    dist, k = cKDTree(np.c_[c.real, c.imag]).query(spots[['x', 'y']].to_numpy(), distance_upper_bound=reach)
    near = np.isfinite(dist)
    out = spots[near].assign(cobra=centres.index[k[near]])
    return out.assign(nInFrame=out.groupby(['frame', 'cobra']).frame.transform('size'))


def onCircles(byFrame, fits, onCircleMm=ON_CIRCLE_MM):
    """Spots of every frame given to the cobra whose fitted circle they lie on: the circles of
    the cobras a scan moved do not cross (theta scans: same-group centres are 13.9 mm apart;
    phi scans: elbows a pitch apart, radius L2), so a spot lies on at most one.

    Parameters
    ----------
    byFrame : `dict`
        frame id -> `numpy.ndarray` of complex spots; spots with a NaN coordinate are skipped.
    fits : `pandas.DataFrame`
        cobraId, xc, yc, radius.
    onCircleMm : `float`
        Largest radial residual of a spot taken for a cobra's fibre.

    Returns
    -------
    `pandas.DataFrame`
        frame, cobra, x, y (the spot nearest the cobra's circle), and ambiguous: True where the
        cobra had another spot within `onCircleMm` of its circle in that frame, or the spot lay
        on another cobra's circle too; such a spot is not known to be the cobra's.
    """
    columns = ['frame', 'cobra', 'x', 'y', 'ambiguous']
    if fits.empty:
        return pd.DataFrame(columns=columns)
    c = (fits.xc + 1j * fits.yc).to_numpy()
    reach = fits.radius.to_numpy() + onCircleMm
    tree = cKDTree(np.c_[c.real, c.imag])
    rows = []
    for f, z in byFrame.items():
        z = np.asarray(z)
        z = z[np.isfinite(z)]
        near = tree.query_ball_point(np.c_[z.real, z.imag], reach.max())
        for s, cs in enumerate(near):
            on = [k for k in cs if abs(abs(z[s] - c[k]) - fits.radius.iat[k]) < onCircleMm]
            for k in on:
                rows.append((f, int(fits.cobraId.iat[k]), z[s].real, z[s].imag,
                             abs(abs(z[s] - c[k]) - fits.radius.iat[k]), len(on) > 1))
    if not rows:
        return pd.DataFrame(columns=columns)
    a = pd.DataFrame(rows, columns=['frame', 'cobra', 'x', 'y', 'resid', 'shared'])
    n = a.groupby(['frame', 'cobra']).frame.transform('size')
    a = a.assign(ambiguous=(n > 1) | a.shared)
    best = a.sort_values('resid').drop_duplicates(['frame', 'cobra'])
    return best[columns].reset_index(drop=True)
