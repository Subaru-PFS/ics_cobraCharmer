"""Where every visible fibre sits at cobraHome, at zenith: one position per cobra over a run's nights."""
import numpy as np
import pandas as pd

NORM_MM = 200.0
"""Positions are divided by this before the polynomial terms are formed."""


def basis(z, order):
    """Polynomial terms x^a y^b, a + b <= order, of complex positions `z` (mm), constant first."""
    x, y = z.real / NORM_MM, z.imag / NORM_MM
    return np.column_stack([x ** a * y ** (n - a) for n in range(order + 1) for a in range(n + 1)])


def fitPoly(src, dst, order=2, clip=4.0, iters=3):
    """Polynomial map of complex positions src -> dst, refitted after clipping beyond `clip` robust sigmas.

    Returns
    -------
    mapping : callable
        complex array -> complex array.
    used : `numpy.ndarray` of `bool`
        The points of the last fit.
    """
    used = np.isfinite(src) & np.isfinite(dst)
    for _ in range(iters + 1):
        B = basis(src[used], order)
        cx = np.linalg.lstsq(B, dst[used].real, rcond=None)[0]
        cy = np.linalg.lstsq(B, dst[used].imag, rcond=None)[0]

        def mapping(z, cx=cx, cy=cy):
            z = np.asarray(z, dtype=complex)
            fin = np.isfinite(z)
            out = np.full(z.shape, np.nan, dtype=complex)
            B = basis(z[fin], order)
            out[fin] = B @ cx + 1j * (B @ cy)
            return out

        r = np.abs(mapping(src) - dst)
        sigma = 1.4826 * np.nanmedian(r[used])
        used = np.isfinite(src) & np.isfinite(dst) & (r < clip * max(sigma, 1e-4))
    return mapping, used


def nightVisits(homeTable, since, until, minAltitude=85.0, maxInsrot=5.0):
    """The first usable zenith cobraHome visit of each night (HST noon to noon) and its frames.

    Parameters
    ----------
    homeTable : `pandas.DataFrame`
        One row per home frame: mcs_frame_id, visit, homeType, usable, taken_at, altitude, insrot.
    since, until : `str`
        taken_at range.

    Returns
    -------
    `dict`
        night (`datetime.date`) -> list of mcs_frame_id.
    """
    t = homeTable[(homeTable.homeType == 'cobraHome') & homeTable.usable].copy()
    t['taken'] = pd.to_datetime(t.taken_at)
    t = t[(t.taken >= since) & (t.taken < until) & (t.altitude > minAltitude) & (t.insrot.abs() < maxInsrot)]
    t['night'] = (t.taken - pd.Timedelta(hours=12)).dt.date
    first = t.sort_values('taken').groupby('night').visit.first()
    return {n: sorted(t[t.visit == v].mcs_frame_id.astype(int)) for n, v in first.items()}


def framePositions(positionsDir, pixelsDir, visit):
    """Stage-2 positions (complex mm) of every matched spot of a visit, by frame and cobraId.

    The cobra each spot was matched to is the one in the pixel snapshot (opdb cobra_match; -1 or NaN when
    unmatched, dropped).
    """
    pos = pd.read_parquet(positionsDir / 'visits' / f'{visit}_spots.parquet',
                          columns=['mcs_frame_id', 'spot_id', 'xPfi', 'yPfi'])
    ids = pd.read_parquet(pixelsDir / 'visits' / f'{visit}_spots.parquet',
                          columns=['mcs_frame_id', 'spot_id', 'cobra_id'])
    m = pos.merge(ids[(ids.cobra_id > 0) & (ids.spot_id >= 0)], on=['mcs_frame_id', 'spot_id'])
    m['cobraId'] = m.cobra_id.astype(int)
    m['p'] = m.xPfi + 1j * m.yPfi
    return m.set_index(['mcs_frame_id', 'cobraId']).p


def coadd(positions, frames, ids):
    """Mean position of each of `ids` over `frames` (NaN where never seen)."""
    positions = positions[~positions.index.duplicated()]
    present = set(positions.index.get_level_values('mcs_frame_id'))
    P = np.column_stack([positions.xs(f, level='mcs_frame_id').reindex(ids).to_numpy(complex) if f in present
                         else np.full(len(ids), np.nan, dtype=complex) for f in frames])
    with np.errstate(all='ignore'):
        return np.where(np.isfinite(P).any(axis=1), np.nanmean(P, axis=1), np.nan)


def build(N, fitSel, order=2, iters=3):
    """Reference positions from per-night positions.

    Each night is mapped onto the reference by a polynomial of `order` fitted on the `fitSel` points;
    the reference starts as the last night and becomes the per-point median of the mapped nights.

    Parameters
    ----------
    N : `numpy.ndarray`, (nPoints, nNights) complex
    fitSel : `numpy.ndarray`, (nPoints,) bool

    Returns
    -------
    reference : `numpy.ndarray`, (nPoints,) complex
    mapped : `numpy.ndarray`, (nPoints, nNights) complex
    """
    L = N[:, -1].copy()
    for _ in range(iters):
        Q = np.full_like(N, np.nan)
        for j in range(N.shape[1]):
            fin = np.isfinite(N[:, j])
            m, _ = fitPoly(N[fitSel & fin, j], L[fitSel & fin], order)
            Q[:, j] = m(N[:, j])
        L = np.nanmedian(Q, axis=1)
    return L, Q
