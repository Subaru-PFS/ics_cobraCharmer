"""The plate transform of a convergence (transform2): how the cobra plate moved from the home reference frame.

The anchor cobras (cobras that never move) are found in the reference frame and in the convergence's frames; their
displacement is fitted as two 2nd-order polynomials (x and y, 'poly2') and gives the displacement of every cobra.
`fitTransform2` fits it robustly and refuses it when it cannot be trusted; `ConvergencePlate` fits it over a
convergence and gives each cobra's correction.
"""
import dataclasses
import inspect
import json

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError

from ics.cobraCharmer.homeReference import basis

NAN = complex(np.nan, np.nan)
NOT_BETTER = 'does not beat no transform'
"""Failure of a fit whose deleted residuals do not beat no transform."""


def polyDesign(order):
    """Real design of a displacement made of two polynomials of `order` (x then y rows, x terms then y terms).

    Returns
    -------
    callable(points, cobraIdx) -> `numpy.ndarray`, (2 len(points), 2 nTerms)
    """
    def design(points, cobraIdx):
        B = basis(points, order)
        Z = np.zeros_like(B)
        return np.vstack([np.hstack([B, Z]), np.hstack([Z, B])])
    return design


@dataclasses.dataclass
class _Fit:
    """A least-squares fit of a displacement on the kept points.

    params : real parameters; cov : (A^T A)^-1 of the kept design; residual : complex mm per point;
    deleted : residual of a fit made without the point (kept points: (I - H_ii)^-1 r_i over its x and y rows;
    others: their residual); standardized : sqrt(r_i^T (I - H_ii)^-1 r_i) for kept points, |r_i| for others (mm)
    """
    params: np.ndarray
    cov: np.ndarray
    residual: np.ndarray
    deleted: np.ndarray
    standardized: np.ndarray


def _solve(design, points, cobraIdx, disp, keep):
    n = len(points)
    A = design(points, cobraIdx)
    rows = np.concatenate([keep, keep])
    b = np.concatenate([disp.real, disp.imag])
    Ak = A[rows]
    cov = np.linalg.pinv(Ak.T @ Ak)
    params = cov @ Ak.T @ b[rows]
    r = b - A @ params
    rc = r[:n] + 1j * r[n:]
    deleted, standardized = rc.copy(), np.abs(rc)
    for i in np.flatnonzero(keep):
        Ai = A[[i, n + i]]
        M = np.eye(2) - Ai @ cov @ Ai.T
        ri = np.array([r[i], r[n + i]])
        try:
            e = np.linalg.solve(M, ri)
        except np.linalg.LinAlgError:
            e = ri / 1e-3
        deleted[i] = e[0] + 1j * e[1]
        standardized[i] = np.sqrt(max(ri @ e, 0.0))
    return _Fit(params, cov, rc, deleted, standardized)


def leverage(design, cov, points, cobraIdx):
    """Prediction leverage of `points` for a fit of covariance `cov`: the larger eigenvalue of the 2x2
    B (A^T A)^-1 B^T over each point's x and y rows (above 1, the fit extrapolates)."""
    n = len(points)
    B = design(points, cobraIdx)
    out = np.empty(n)
    for i in range(n):
        Bi = B[[i, n + i]]
        out[i] = np.max(np.linalg.eigvalsh(Bi @ cov @ Bi.T))
    return out


@dataclasses.dataclass
class Transform2:
    """A plate transform.

    method : 'poly2' when used; 'none' when not (no plate motion, or refused: then `failure` says why); 'offset' for a
        translation
    params : real parameters of the fit (kept for diagnosis when refused); poly2: x terms then y terms in the order
        of `homeReference.basis`, mm; offset: x, y, mm
    kept : `bool` per anchor, the anchors of the last fit
    deleted : complex mm per anchor, residual of a fit made without it (NaN where unseen)
    hull : complex mm, reference positions of the kept anchors; a 'poly2' transform is clamped at their hull
    stats : numbers of the fit (anchors seen and kept, median offset, medians against no transform, leverage at lost
        critical anchors, cap)
    """
    method: str
    params: np.ndarray
    kept: np.ndarray
    deleted: np.ndarray
    hull: np.ndarray
    failure: str = None
    stats: dict = dataclasses.field(default_factory=dict)

    @classmethod
    def fromRow(cls, row):
        """The transform of a ``plate_transform`` row (a mapping with method, params, hull_x_mm, hull_y_mm)."""
        hull = np.asarray(row['hull_x_mm'], dtype=float) + 1j * np.asarray(row['hull_y_mm'], dtype=float)
        return cls(row['method'], np.asarray(row['params'], dtype=float), np.zeros(0, bool), np.zeros(0, complex),
                   hull)

    def displacement(self, points, cobraIdx):
        """Displacement (complex mm) of `points` (reference frame, mm) of cobras `cobraIdx` (zero-based)."""
        points = np.asarray(points, dtype=complex)
        if self.method == 'none':
            return np.zeros(len(points), complex)
        if self.method == 'offset':
            return np.full(len(points), self.params[0] + 1j * self.params[1])
        n = len(points)
        d = polyDesign(2)(clampToHull(points, self.hull), cobraIdx) @ self.params
        return d[:n] + 1j * d[n:]


def clampToHull(points, hullPoints):
    """Each point outside the convex hull of `hullPoints` moved to the nearest point of its boundary (complex mm).

    Raises `ValueError` when `hullPoints` span no area.
    """
    points = np.asarray(points, dtype=complex)
    xy = np.column_stack([hullPoints.real, hullPoints.imag])
    try:
        tri, hull = Delaunay(xy), ConvexHull(xy)
    except (QhullError, ValueError) as e:
        raise ValueError(f'{len(hullPoints)} hull points span no area') from e
    inside = tri.find_simplex(np.column_stack([points.real, points.imag])) >= 0
    out = points.copy()
    verts = hullPoints[hull.vertices]
    a, b = verts, np.roll(verts, -1)
    for i in np.flatnonzero(~inside):
        t = np.clip(((points[i] - a) * np.conj(b - a)).real / np.abs(b - a) ** 2, 0, 1)
        proj = a + t * (b - a)
        out[i] = proj[np.argmin(np.abs(proj - points[i]))]
    return out


def fitTransform2(ref, cur, anchorIdx, *, critical=(), criticalPoints=None, medianCut=0.1, affineCut=0.08, cut=0.08,
                  minKept=12, noMotion=0.005, maxLeverage=1.0, capMm=0.2, capPoints=None, capIdx=None):
    """Fit the plate transform from the anchors' positions, or refuse it.

    Robust start: anchors farther than `medianCut` from the median offset are left out, then those whose
    standardized residual to an affine fit exceeds `affineCut`, then to the 2nd-order fit `cut` (all mm).  The
    transform is 'none' when the anchors' median displacement is below `noMotion` and the fit does not beat no
    transform; it is refused ('none' with the reason) when fewer than `minKept` anchors are left, when its deleted
    residuals over every seen anchor do not beat no transform (medians), when the leverage of a lost `critical`
    anchor exceeds `maxLeverage`, or when a cobra of `capPoints` moves more than `capMm` from the anchors' median
    displacement.

    Parameters
    ----------
    ref, cur : `numpy.ndarray` of `complex`
        Anchors' positions (mm) in the reference frame and in this frame, NaN where unseen.
    anchorIdx : `numpy.ndarray` of `int`
        Zero-based cobra index of each anchor.
    critical : zero-based cobra indices of anchors (a subset of `anchorIdx`) whose loss is checked
    criticalPoints : positions (mm) in the reference frame of the `critical` anchors where the leverage of a lost
        one is evaluated when it is not seen in the reference frame (`ref` NaN); the fit is refused when a lost
        critical anchor has no finite position
    capPoints, capIdx : reference positions (mm, finite) and zero-based indices of the cobras the cap is checked on

    Returns
    -------
    `Transform2`
    """
    ref, cur = np.asarray(ref, dtype=complex), np.asarray(cur, dtype=complex)
    anchorIdx = np.asarray(anchorIdx)
    critical = np.asarray(critical, dtype=int)
    criticalPoints = np.full(len(critical), np.nan + 1j * np.nan) if criticalPoints is None else \
        np.asarray(criticalPoints, dtype=complex)
    if criticalPoints.shape != critical.shape:
        raise ValueError(f'{len(criticalPoints)} critical points for {len(critical)} critical anchors')
    if not np.isin(critical, anchorIdx).all():
        raise ValueError(f'critical cobras {sorted(set(critical + 1) - set(anchorIdx + 1))} are not anchors')
    if (capPoints is None) != (capIdx is None):
        raise ValueError('capPoints and capIdx go together')
    if capPoints is not None and not np.isfinite(capPoints).all():
        raise ValueError(f'{int((~np.isfinite(capPoints)).sum())} cap points are not finite')

    n = len(ref)
    seen = np.isfinite(ref) & np.isfinite(cur)
    nan = np.full(n, np.nan + 1j * np.nan)
    stats = dict(nSeen=int(seen.sum()), capMm=capMm)

    def refuse(failure, *, fit=None, keep=None):
        kept = keep if keep is not None else np.zeros(n, bool)
        deleted = np.where(seen, fit.deleted, NAN) if fit is not None else nan
        params = fit.params if fit is not None else np.zeros(0)
        return Transform2('none', params, kept, deleted, ref[kept], failure=failure, stats=stats)

    if seen.sum() < minKept:
        return refuse(f'{int(seen.sum())} anchors seen')
    disp = np.where(seen, cur - ref, 0)
    r0 = np.where(seen, ref, 0)
    med = np.median(disp[seen].real) + 1j * np.median(disp[seen].imag)
    stats['medianOffsetUm'] = (1000 * med.real, 1000 * med.imag)
    keep = seen & (np.abs(disp - med) < medianCut)
    if keep.sum() < minKept:
        return refuse(f'{int(keep.sum())} anchors near the median offset', keep=keep)
    fit = _solve(polyDesign(1), r0, anchorIdx, disp, keep)
    keep = seen & (fit.standardized < affineCut)
    design = polyDesign(2)
    for _ in range(3):
        if keep.sum() < minKept:
            return refuse(f'{int(keep.sum())} anchors kept', fit=fit, keep=keep)
        fit = _solve(design, r0, anchorIdx, disp, keep)
        new = seen & (fit.standardized < cut)
        if np.array_equal(new, keep):
            break
        keep = new
    if keep.sum() < minKept:
        return refuse(f'{int(keep.sum())} anchors kept', fit=fit, keep=keep)
    fit = _solve(design, r0, anchorIdx, disp, keep)
    stats['nKept'] = int(keep.sum())
    medDeleted, medNone = np.median(np.abs(fit.deleted[seen])), np.median(np.abs(disp[seen]))
    stats.update(medDeletedUm=1000 * medDeleted, medNoneUm=1000 * medNone)
    if not medDeleted < medNone:
        if medNone < noMotion:
            stats['note'] = 'no plate motion'
            return refuse(None, fit=fit, keep=keep)
        return refuse(NOT_BETTER, fit=fit, keep=keep)
    row = np.array([np.flatnonzero(anchorIdx == c)[0] for c in critical], dtype=int)
    isLost = ~keep[row]
    lost = critical[isLost]
    if len(lost):
        at = np.where(np.isfinite(ref[row]), ref[row], criticalPoints)[isLost]
        if not np.isfinite(at).all():
            return refuse(f'critical anchors {(lost[~np.isfinite(at)] + 1).tolist()} lost, with no position',
                          fit=fit, keep=keep)
        lev = leverage(design, fit.cov, at, lost)
        stats['criticalLeverage'] = {int(c) + 1: float(x) for c, x in zip(lost, lev)}
        if np.max(lev) > maxLeverage:
            return refuse(f'critical anchors {[int(c) + 1 for c in lost]} lost, leverage {np.max(lev):.2f}',
                          fit=fit, keep=keep)
    t2 = Transform2('poly2', fit.params, keep, np.where(seen, fit.deleted, NAN), ref[keep], stats=stats)
    if capPoints is not None:
        corr = np.abs(t2.displacement(capPoints, capIdx) - med)
        stats['capMaxUm'] = 1000 * float(np.max(corr))
        if np.max(corr) > capMm:
            worst = int(np.asarray(capIdx)[np.argmax(corr)]) + 1
            return refuse(f'cobra {worst} corrected by {1000 * np.max(corr):.0f} um beyond the common shift '
                          f'(bound {1000 * capMm:.0f})', fit=fit, keep=keep)
    return t2


def _plain(x):
    """`x` with numpy scalars and arrays, tuples and NaN made JSON-able (NaN as `None`)."""
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)),
                      parse_constant=lambda c: None)


def _floats(a):
    return [float(x) for x in np.asarray(a, dtype=float)]


FIT_KEYS = ('medianCut', 'affineCut', 'cut', 'minKept', 'noMotion', 'maxLeverage', 'capMm')


class ConvergencePlate:
    """The plate transform of a convergence, and the correction it gives each cobra.

    transform2 (reference frame -> the convergence's frames) is fitted with `fitTransform2` on each anchor's median
    position over the frames given so far.  A refused fit leaves the last accepted one of the convergence, else the
    anchors' median offset ('offset', from at least `minOffset` anchors, unless the fit was refused for not beating
    no transform), else none.  A cobra's correction is its displacement from the frame of the model's centres:
    transform1 of the home reference, then transform2, evaluated at its centre.

    Parameters
    ----------
    homeReference : `ics.cobraCharmer.homeReference.HomeReference`, refreshed, with a reference frame
    anchors : one-based ids of the anchor cobras, not working in the model
    critical : one-based ids of anchors whose loss is checked
    cobras : `numpy.ndarray` of `bool`, per cobra, optional
        Cobras whose measured positions are to be corrected when `apply`; all by default.
    apply : `bool`
        Whether `cobras` are corrected; without it the transform is only fitted and recorded.
    fit : `dict`, optional
        Cuts and bounds of `fitTransform2` (`FIT_KEYS`).
    minOffset : `int`
        Anchors needed for the median offset.

    Raises
    ------
    `ValueError` without a reference frame, or when the anchors, critical cobras or `cobras` do not fit the model.
    """

    def __init__(self, homeReference, anchors, *, critical=(), cobras=None, apply=True, fit=None, minOffset=5):
        model = homeReference.model
        nCobras = model.nCobras
        if homeReference.frameId is None:
            raise ValueError(f'no home reference for {homeReference.name}')
        anchors = np.asarray(anchors, dtype=int)
        critical = np.asarray(critical, dtype=int)
        if not len(anchors) or len(np.unique(anchors)) != len(anchors) or \
                ((anchors < 1) | (anchors > nCobras)).any():
            raise ValueError(f'anchors {anchors.tolist()}: not distinct cobra ids')
        if not np.isin(critical, anchors).all():
            raise ValueError(f'critical cobras {critical[~np.isin(critical, anchors)].tolist()} are not anchors')
        working = (model.status[anchors - 1] & model.COBRA_OK_MASK) != 0
        if working.any():
            raise ValueError(f'anchors {anchors[working].tolist()} are working cobras')
        cobras = np.ones(nCobras, bool) if cobras is None else np.asarray(cobras, dtype=bool)
        if cobras.shape != (nCobras,):
            raise ValueError(f'cobras has shape {cobras.shape}, not ({nCobras},)')
        self.apply = bool(apply)
        self.cobras = cobras if self.apply else np.zeros(nCobras, bool)
        unknown = set(fit or {}) - set(FIT_KEYS)
        if unknown:
            raise ValueError(f'unknown fit settings {sorted(unknown)}')

        self.centers = model.centers
        self.transform1 = homeReference.transform
        self.refFrameId, self.calibModel = int(homeReference.frameId), str(homeReference.name)
        self.anchorIdx = anchors - 1
        self.critical = critical - 1
        self.fit = dict(fit or {})
        self.minOffset = minOffset
        self.ref = homeReference.matchedPositions()[self.anchorIdx]
        self.criticalPoints = homeReference.parkedPositions()[self.critical]
        status = model.status
        self.working = np.flatnonzero((status & model.COBRA_OK_MASK) != 0)
        self.centersInRef = homeReference.centers()
        self.frames, self._anchors = [], []
        self.own = None
        self.none = Transform2('none', np.zeros(0), np.zeros(0, bool), np.zeros(0, complex), np.zeros(0, complex))
        self.applied, self.appliedFrames = self.none, 0
        self.accepted = False
        self.lastCorrection = None

    @property
    def source(self):
        """What the current correction comes from."""
        if self.applied.method == 'none':
            return 'transform1 only'
        return f'{self.applied.method} on {self.appliedFrames} of {len(self.frames)} frames'

    def settings(self):
        """The fit's cuts and bounds as used, the critical anchors, whether the correction is applied and to how
        many cobras."""
        defaults = inspect.signature(fitTransform2).parameters
        used = {k: self.fit.get(k, defaults[k].default) for k in FIT_KEYS}
        return dict(used, critical=[int(c) + 1 for c in self.critical], minOffset=self.minOffset, apply=self.apply,
                    nCorrected=int(self.cobras.sum()))

    def anchorPositions(self):
        """Each anchor's median position (complex mm) over the frames given, NaN where never seen."""
        out = np.full(len(self.anchorIdx), NAN)
        if not self.frames:
            return out
        a = np.array(self._anchors)
        for j in range(a.shape[1]):
            seen = a[np.isfinite(a[:, j]), j]
            if len(seen):
                out[j] = np.median(seen.real) + 1j * np.median(seen.imag)
        return out

    def update(self, frameId, positions, detected):
        """Add a frame and refit.

        Parameters
        ----------
        frameId : `int`
        positions : complex mm per cobra, as measured
        detected : `bool` per cobra, whether the position is that of a spot

        Returns
        -------
        The correction (complex mm per cobra), see `correction`; also kept as ``lastCorrection``.
        """
        positions = np.asarray(positions, dtype=complex)
        cur = np.where(np.asarray(detected, dtype=bool)[self.anchorIdx], positions[self.anchorIdx], NAN)
        self.frames.append(int(frameId))
        self._anchors.append(cur)
        cur = self.anchorPositions()
        self.own = fitTransform2(self.ref, cur, self.anchorIdx, critical=self.critical,
                                 criticalPoints=self.criticalPoints, capPoints=self.centersInRef[self.working],
                                 capIdx=self.working, **self.fit)
        if self.own.method != 'none' or self.own.failure is None:
            self.applied = self.own if self.own.method != 'none' else self.none
            self.appliedFrames = len(self.frames)
            self.accepted = True
        elif not self.accepted and self.own.failure != NOT_BETTER:
            d = cur - self.ref
            d = d[np.isfinite(d)]
            if len(d) >= self.minOffset:
                med = np.median(d.real) + 1j * np.median(d.imag)
                self.applied = Transform2('offset', np.array([med.real, med.imag]), np.zeros(0, bool),
                                          np.zeros(0, complex), np.zeros(0, complex))
                self.appliedFrames = len(self.frames)
        self.lastCorrection = self.correction()
        return self.lastCorrection

    def correction(self):
        """Each cobra's displacement (complex mm) from the frame of the model's centres to the convergence's."""
        inRef = self.centers if self.transform1 is None else self.transform1(self.centers)
        return inRef - self.centers + self.applied.displacement(inRef, np.arange(len(self.centers)))

    def row(self, visit):
        """The ``plate_transform`` row of the convergence `visit`, as plain Python values; `None` before a frame."""
        if self.own is None:
            return None
        own, applied, cur = self.own, self.applied, self.anchorPositions()
        nSeen = np.isfinite(np.array(self._anchors)).sum(axis=0)
        return dict(pfs_visit_id=int(visit), ref_mcs_frame_id=self.refFrameId, calib_model=self.calibModel,
                    method=applied.method, mcs_frame_ids=list(self.frames), n_frames_applied=int(self.appliedFrames),
                    params=_floats(applied.params), hull_x_mm=_floats(applied.hull.real),
                    hull_y_mm=_floats(applied.hull.imag), failure=own.failure,
                    anchor_cobra_id=[int(c) + 1 for c in self.anchorIdx],
                    anchor_ref_x_mm=_floats(self.ref.real), anchor_ref_y_mm=_floats(self.ref.imag),
                    anchor_x_mm=_floats(cur.real), anchor_y_mm=_floats(cur.imag),
                    anchor_n_seen=[int(n) for n in nSeen],
                    anchor_kept=[bool(k) for k in own.kept] if len(own.kept) else [False] * len(self.anchorIdx),
                    anchor_deleted_x_mm=_floats(own.deleted.real), anchor_deleted_y_mm=_floats(own.deleted.imag),
                    settings=_plain(dict(self.settings(), stats=own.stats)))
