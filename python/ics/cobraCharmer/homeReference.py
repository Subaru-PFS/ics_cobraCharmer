"""The cobras' home reference: a cobraHome frame identified by the calibration model's FIBER_REFERENCE.

`identify` maps every visible fibre's reference position (mm, frame of the model's centres) onto the spots of
a cobraHome frame with a polynomial fitted on the working cobras, and matches the spots in two stages;
`Identification.failures` judges the result.  `HomeReference` gives the model's positions in the frame of the
latest validated reference recorded in opdb (``mcs_home_reference``).
"""
import dataclasses
import logging
import pathlib

import numpy as np
from scipy.spatial import cKDTree

NORM_MM = 200.0

logger = logging.getLogger('homeReference')


def basis(z, order):
    """Polynomial terms (x/200)^a (y/200)^(n-a), n = 0..order, a = 0..n, of complex positions (mm).

    Returns
    -------
    `numpy.ndarray`, (len(z), (order + 1) (order + 2) / 2)
    """
    x, y = np.real(z) / NORM_MM, np.imag(z) / NORM_MM
    return np.column_stack([x ** a * y ** (n - a) for n in range(order + 1) for a in range(n + 1)])


class PolyTransform:
    """Polynomial map of complex positions (mm): x and y each a sum of `basis` terms.

    Parameters
    ----------
    coeffX, coeffY : `numpy.ndarray`
        Coefficients of x and y (mm), in the order of `basis`.
    order : `int`
    """

    def __init__(self, coeffX, coeffY, order):
        self.coeffX = np.asarray(coeffX, dtype=float)
        self.coeffY = np.asarray(coeffY, dtype=float)
        self.order = int(order)

    @classmethod
    def identity(cls, order=2):
        nTerms = (order + 1) * (order + 2) // 2
        coeffX, coeffY = np.zeros(nTerms), np.zeros(nTerms)
        coeffX[2], coeffY[1] = NORM_MM, NORM_MM        # terms 1, y, x, ...
        return cls(coeffX, coeffY, order)

    @classmethod
    def fit(cls, src, dst, *, order=2, maxResidual=0.06, maxIter=5):
        """Fit src -> dst, refitted without the pairs farther than `maxResidual` (mm) until the set is stable.

        Returns
        -------
        transform : `PolyTransform`
        used : `numpy.ndarray` of `bool`, the pairs of the final fit
        rmsUm : `float`, rms distance of the final fit on `used` (um)
        """
        src, dst = np.asarray(src, dtype=complex), np.asarray(dst, dtype=complex)
        used = np.isfinite(src) & np.isfinite(dst)

        def fitOn(sel):
            B = basis(src[sel], order)
            transform = cls(np.linalg.lstsq(B, dst[sel].real, rcond=None)[0],
                            np.linalg.lstsq(B, dst[sel].imag, rcond=None)[0], order)
            return transform, np.abs(transform(src) - dst)

        for _ in range(maxIter):
            transform, r = fitOn(used)
            new = np.isfinite(r) & (r < maxResidual)
            if np.array_equal(new, used):
                break
            used = new
        else:
            transform, r = fitOn(used)
        rmsUm = 1000 * float(np.sqrt(np.mean(r[used] ** 2))) if used.any() else np.nan
        return transform, used, rmsUm

    def __call__(self, z):
        """Map complex positions (mm); NaN stays NaN."""
        z = np.asarray(z, dtype=complex)
        out = np.full(z.shape, np.nan + 1j * np.nan)
        ok = np.isfinite(z)
        B = basis(z[ok], self.order)
        out[ok] = B @ self.coeffX + 1j * (B @ self.coeffY)
        return out


def matchNearest(predicted, spots, radius):
    """Match predicted positions to spots one to one within `radius` (mm), the closest pairs first.

    Returns
    -------
    `numpy.ndarray` of `int`, index into `spots` per prediction, -1 for none; NaN predictions and NaN spots
    take part in no pair.
    """
    predicted, spots = np.asarray(predicted, dtype=complex), np.asarray(spots, dtype=complex)
    out = np.full(len(predicted), -1)
    ok = np.flatnonzero(np.isfinite(predicted))
    finite = np.flatnonzero(np.isfinite(spots))
    if not len(ok) or not len(finite):
        return out
    tree = cKDTree(np.column_stack([spots[finite].real, spots[finite].imag]))
    near = tree.query_ball_point(np.column_stack([predicted[ok].real, predicted[ok].imag]), r=radius)
    pairs = [(abs(predicted[i] - spots[finite[k]]), i, finite[k]) for i, ks in zip(ok, near) for k in ks]
    return _takeClosest(pairs, out)


def _takeClosest(pairs, out):
    """Fill `out` (index per row) from (distance, row, spot) pairs, closest first, one to one."""
    takenSpot = set()
    for _, i, j in sorted(pairs):
        if out[i] < 0 and j not in takenSpot:
            out[i] = j
            takenSpot.add(j)
    return out


def matchLeftovers(centers, reach, predicted, spots, rows, freeSpots, maxOffset=None):
    """Give free spots to cobras within their reach, one to one, the closest to `predicted` first.

    Parameters
    ----------
    centers : `numpy.ndarray` of `complex`, (nCobras,), mm
    reach : `numpy.ndarray`, (nCobras,), mm; a spot farther than this from the centre is out of reach
    predicted : `numpy.ndarray` of `complex`, (nCobras,), mm; where each cobra is expected
    spots : `numpy.ndarray` of `complex`, mm
    rows : `numpy.ndarray` of `bool`, (nCobras,); the cobras that may take a spot
    freeSpots : `numpy.ndarray` of `bool`, (len(spots),); the spots that may be taken
    maxOffset : `numpy.ndarray`, (nCobras,), mm, optional; a spot farther than this from `predicted` is not
        taken (inf: no limit)

    Returns
    -------
    `numpy.ndarray` of `int`, index into `spots` per cobra, -1 for none.
    """
    out = np.full(len(centers), -1)
    rowIdx, spotIdx = np.flatnonzero(rows), np.flatnonzero(freeSpots)
    if not len(rowIdx) or not len(spotIdx):
        return out
    ok = np.abs(centers[rowIdx][:, None] - spots[spotIdx][None, :]) <= reach[rowIdx][:, None]
    if maxOffset is not None:
        ok &= np.abs(predicted[rowIdx][:, None] - spots[spotIdx][None, :]) <= maxOffset[rowIdx][:, None]
    a, b = np.nonzero(ok)
    pairs = [(abs(predicted[rowIdx[i]] - spots[spotIdx[j]]), rowIdx[i], spotIdx[j]) for i, j in zip(a, b)]
    return _takeClosest(pairs, out)


@dataclasses.dataclass
class Identification:
    """The identification of a cobraHome frame by `identify`.

    spotIndex : index into the spots per cobra (cobraId - 1), -1 for none
    stage : per cobra, 0 none, 1 matched to its reference, 2 matched within its reach
    transform : model frame -> frame of the spots
    """
    spotIndex: np.ndarray
    stage: np.ndarray
    transform: PolyTransform
    matchRadius: float
    maxResidual: float
    nWorking: int
    nMatched: int
    nFit: int
    nClipped: int
    rmsUm: float
    nLeftover: int
    nSpotsLeft: int

    def failures(self, *, minMatchedShare=0.95, maxClipped=50, maxRmsUm=30.0):
        """Reasons the frame cannot serve as the home reference; empty if it can."""
        out = []
        share = self.nMatched / self.nWorking if self.nWorking else 0.0
        if share < minMatchedShare:
            out.append(f'{self.nMatched}/{self.nWorking} working cobras matched (< {minMatchedShare:.0%})')
        if self.nClipped > maxClipped:
            out.append(f'{self.nClipped} working cobras clipped (> {maxClipped})')
        if not self.rmsUm <= maxRmsUm:
            out.append(f'fit rms {self.rmsUm:.1f} um (> {maxRmsUm} um)')
        return out

    def row(self, mcsFrameId, calibModel, *, validated):
        """The ``mcs_home_reference`` row of this identification, as plain Python values."""
        return dict(mcs_frame_id=int(mcsFrameId), calib_model=str(calibModel),
                    poly_order=int(self.transform.order),
                    coeff_x=[float(c) for c in self.transform.coeffX],
                    coeff_y=[float(c) for c in self.transform.coeffY],
                    match_radius_mm=float(self.matchRadius), max_residual_mm=float(self.maxResidual),
                    n_working=int(self.nWorking), n_matched=int(self.nMatched), n_fit=int(self.nFit),
                    n_clipped=int(self.nClipped), rms_um=float(self.rmsUm), n_leftover=int(self.nLeftover),
                    n_spots_left=int(self.nSpotsLeft), validated=bool(validated))


def identify(model, spots, *, initial=None, coarseRadius=0.5, matchRadius=0.15, maxResidual=0.06, nIter=2,
             reachMargin=0.2, maxParkedOffset=0.5):
    """Identify the spots of a cobraHome frame from the model's FIBER_REFERENCE.

    The references, mapped by `initial` (as they are without one), are matched within `coarseRadius`, then
    mapped by a 2nd-order polynomial fitted on the matched working cobras (pairs beyond `maxResidual` left
    out) and matched within `matchRadius`, `nIter` times.  The spots left then go to the cobras left, within
    L1 + L2 + `reachMargin` of their mapped centre, the closest to where the cobra is expected first: its
    mapped reference, else for a non-working cobra its mapped Geometry_center, else its mapped centre.  A
    non-working cobra takes a spot only within `maxParkedOffset` of where it is expected, and none without
    a reference or Geometry_center.  Invisible cobras take no spot.

    Parameters
    ----------
    model : `ics.cobraCharmer.pfiDesign.PFIDesign`
    spots : `numpy.ndarray` of `complex`
        Spot positions (mm), fiducial fibres excluded.
    initial : `PolyTransform`, optional
        Model frame -> frame of the spots for the first match, e.g. that of the latest home reference.

    Returns
    -------
    `Identification`
    """
    spots = np.asarray(spots, dtype=complex)
    invisible = (model.status & model.COBRA_INVISIBLE_MASK) != 0
    working = (model.status & model.COBRA_OK_MASK) != 0
    reference = np.where(model.hasFiberReference & ~invisible, model.fiberReference, np.nan + 1j * np.nan)
    hasRef = np.isfinite(reference)

    match = matchNearest(reference if initial is None else initial(reference), spots, coarseRadius)
    for _ in range(nIter):
        sel = working & hasRef & (match >= 0)
        transform, used, rmsUm = PolyTransform.fit(reference[sel], spots[match[sel]], maxResidual=maxResidual)
        match = matchNearest(transform(reference), spots, matchRadius)

    centers = transform(model.centers)
    free = np.ones(len(spots), dtype=bool)
    free[match[match >= 0]] = False
    parked = np.where(model.hasGeomCenter, transform(model.geoCenters), np.nan + 1j * np.nan)
    predicted = np.where(hasRef, transform(reference), np.where(working, centers, parked))
    maxOffset = np.where(working, np.inf, maxParkedOffset)
    leftover = matchLeftovers(centers, model.L1 + model.L2 + reachMargin, predicted, spots,
                              (match < 0) & ~invisible & np.isfinite(predicted), free, maxOffset=maxOffset)

    stage = np.where(match >= 0, 1, np.where(leftover >= 0, 2, 0))
    spotIndex = np.where(match >= 0, match, leftover)
    return Identification(spotIndex=spotIndex, stage=stage, transform=transform, matchRadius=matchRadius,
                          maxResidual=maxResidual, nWorking=int((working & hasRef).sum()),
                          nMatched=int((working & hasRef & (match >= 0)).sum()), nFit=int(used.sum()),
                          nClipped=int((~used).sum()), rmsUm=rmsUm, nLeftover=int((leftover >= 0).sum()),
                          nSpotsLeft=int(len(spots) - (spotIndex >= 0).sum()))


def calibModelName(model):
    """Name of the model's calibration file, symbolic links resolved, e.g. ALL_20261208_03."""
    files = list(model.modelInfo)
    if len(files) != 1:
        raise ValueError(f'a home reference needs a model from one file, not {len(files)}')
    return pathlib.Path(files[0]).resolve().stem


class HomeReference:
    """The model's positions in the frame of the latest validated home reference of the model.

    Without one, every accessor gives the model's own values.  The model is never modified.

    Parameters
    ----------
    model : `ics.cobraCharmer.pfiDesign.PFIDesign`
    name : `str`, optional
        Calibration model the references were recorded with; by default `calibModelName` of `model`.
    """

    def __init__(self, model, name=None):
        self.model = model
        self.name = calibModelName(model) if name is None else name
        self.frameId = None
        self.takenAt = None
        self.transform = None
        self._matched = np.full(model.nCobras, np.nan + 1j * np.nan)

    def refresh(self, db):
        """Read the latest validated reference of the model from opdb.

        Parameters
        ----------
        db : object with ``query_dataframe(sql, params=dict)``, ``:name`` placeholders (`pfs.utils.database`)

        Returns
        -------
        `int` or `None`, the reference mcs_frame_id.
        """
        row = db.query_dataframe(
            'SELECT r.mcs_frame_id, r.poly_order, r.coeff_x, r.coeff_y, e.taken_at '
            'FROM mcs_home_reference r JOIN mcs_exposure e ON e.mcs_frame_id = r.mcs_frame_id '
            'WHERE r.calib_model = :name AND r.validated ORDER BY r.mcs_frame_id DESC LIMIT 1',
            params=dict(name=self.name))
        if not len(row):
            logger.warning('no validated home reference for %s: using the model', self.name)
            self.frameId, self.takenAt, self.transform = None, None, None
            self._matched = np.full(self.model.nCobras, np.nan + 1j * np.nan)
            return None
        r = row.iloc[0]
        match = db.query_dataframe(
            'SELECT cobra_id, pfi_center_x_mm AS x, pfi_center_y_mm AS y FROM cobra_match '
            'WHERE mcs_frame_id = :frameId AND spot_id >= 0',
            params=dict(frameId=int(r.mcs_frame_id)))
        matched = np.full(self.model.nCobras, np.nan + 1j * np.nan)
        ids = match.cobra_id.to_numpy().astype(int)
        good = (ids >= 1) & (ids <= self.model.nCobras)
        matched[ids[good] - 1] = (match.x.to_numpy() + 1j * match.y.to_numpy())[good]
        self.frameId, self.takenAt = int(r.mcs_frame_id), r.taken_at
        self.transform = PolyTransform(r.coeff_x, r.coeff_y, r.poly_order)
        self._matched = matched
        return self.frameId

    def age(self, now):
        """Time since the reference was taken, `None` without one; `now` in the convention of
        ``mcs_exposure.taken_at``."""
        return None if self.takenAt is None else now - self.takenAt

    def toReference(self, z):
        """Positions in the frame of the model's centres (mm) mapped into the reference frame."""
        return np.array(z, dtype=complex) if self.transform is None else self.transform(z)

    def matchedPositions(self):
        """Every cobra's fibre position measured in the reference frame (mm), per cobra; NaN where it was not
        matched or without a reference."""
        return self._matched.copy()

    def centers(self):
        """Cobra centres (mm), per cobra."""
        return self.toReference(self.model.centers)

    def fiberReference(self):
        """Home position of every fibre (mm), per cobra; NaN without a FIBER_REFERENCE."""
        return self.toReference(np.where(self.model.hasFiberReference, self.model.fiberReference, np.nan))

    def parkedPositions(self):
        """Where each non-working cobra's fibre is parked (mm), per cobra; NaN for working cobras.

        Its position at the reference frame when matched there, else its mapped Geometry_center, else NaN.
        """
        out = np.where(self.model.hasGeomCenter, self.toReference(self.model.geoCenters), np.nan + 1j * np.nan)
        out = np.where(np.isfinite(self._matched), self._matched, out)
        out[(self.model.status & self.model.COBRA_OK_MASK) != 0] = np.nan
        return out
