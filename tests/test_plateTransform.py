import numpy as np
import pytest

from ics.cobraCharmer import plateTransform as pt

# the 27 anchor cobras of the PFI (cobra id: centre, mm), with their gaps and high-leverage edge anchors
ANCHORS = {47: -7.17 - 180.07j, 173: -55.33 + 24.09j, 193: -55.25 - 55.96j, 344: -96.85 + 48.22j,
           347: -90.06 + 36.21j, 361: -90.09 - 19.90j, 443: -110.97 - 111.87j, 493: -117.98 - 75.83j,
           571: -145.34 + 84.24j, 738: -180.20 - 111.83j, 754: -187.08 + 60.27j, 843: -145.24 + 92.47j,
           1150: 62.52 + 75.80j, 1208: 69.46 + 80.00j, 1210: 62.62 + 84.09j, 1303: -48.10 + 164.40j,
           1460: 41.96 + 160.13j, 1494: 138.85 + 128.03j, 1520: 48.88 + 180.06j, 1539: -20.38 + 212.20j,
           1580: 49.19 + 188.35j, 1637: 138.88 + 71.88j, 1825: 0.21 - 72.10j, 1882: 0.19 - 88.04j,
           1903: 76.25 - 52.00j, 2053: -0.04 - 136.06j, 2380: 145.61 - 132.36j}
CRITICAL = np.array([2380, 738, 47]) - 1


def layout():
    """Cobras on a 8 mm grid within 220 mm, the 27 anchors at their real positions (indices = cobra id - 1)."""
    g = np.arange(-216, 217, 8.0)
    z = (g[:, None] + 1j * g[None, :]).ravel()
    z = z[np.abs(z) < 220]
    centers = np.zeros(2394, complex)
    centers[:len(z)] = z
    centers[len(z):] = 300                                 # unused ids, outside the field
    anchorIdx = np.array(sorted(ANCHORS)) - 1
    for c, p in ANCHORS.items():
        centers[c - 1] = p
    field = np.flatnonzero(np.abs(centers) < 230)
    return centers, anchorIdx, field


def plate(z, a=(0.03, 0.02, -0.01, 0.015, 0.01, -0.008)):
    """A smooth 2nd-order plate displacement (mm)."""
    x, y = z.real / 200, z.imag / 200
    return a[0] + a[1] * x + a[2] * y + 1j * (a[3] + a[4] * x * y + a[5] * y ** 2)


def anchorsIn(centers, anchorIdx, *, seed=1, noise=0.010, field=plate):
    rng = np.random.default_rng(seed)
    ref = centers[anchorIdx]
    cur = ref + field(ref) + noise * (rng.normal(size=len(ref)) + 1j * rng.normal(size=len(ref)))
    return ref, cur


def testPoly2KeepsTheEdgeAnchors():
    centers, anchorIdx, field = layout()
    keptEdge = 0
    for seed in range(100):
        ref, cur = anchorsIn(centers, anchorIdx, seed=seed)
        t2 = pt.fitTransform2(ref, cur, anchorIdx, critical=CRITICAL)
        assert t2.method == 'poly2'
        keptEdge += t2.kept[np.isin(anchorIdx, CRITICAL)].all()
    assert keptEdge >= 90


def testDeletedResidualIsTheLeaveOneOutResidual():
    centers, anchorIdx, field = layout()
    ref, cur = anchorsIn(centers, anchorIdx)
    disp = cur - ref
    keep = np.ones(len(ref), bool)
    design = pt.polyDesign(2)
    fit = pt._solve(design, ref, anchorIdx, disp, keep)
    for i in (0, 9, 26):
        k = keep.copy()
        k[i] = False
        loo = pt._solve(design, ref, anchorIdx, disp, k)
        assert abs(fit.deleted[i] - loo.residual[i]) < 1e-9


def testRobustToMisidentifiedAnchors():
    centers, anchorIdx, field = layout()
    ref, cur = anchorsIn(centers, anchorIdx)
    bad = [1, 5, 14, 20]                # none of them critical (anchor index 0 is 47, 9 is 738, 26 is 2380)
    cur[1] += 2.0                       # another fibre's spot
    cur[[5, 14]] += 0.15                # pushed by a neighbour
    cur[20] += 0.09
    t2 = pt.fitTransform2(ref, cur, anchorIdx, critical=CRITICAL)
    assert t2.method == 'poly2'
    assert not t2.kept[bad].any() and t2.kept[np.isin(anchorIdx, CRITICAL)].all()
    inner = field[np.abs(centers[field]) < 180]
    err = np.abs(t2.displacement(centers[inner], inner) - plate(centers[inner]))
    assert np.median(err) < 0.008


def testRefusals():
    centers, anchorIdx, field = layout()
    ref, cur = anchorsIn(centers, anchorIdx)
    few = cur.copy()
    few[:20] = np.nan
    assert pt.fitTransform2(ref, few, anchorIdx).failure == '7 anchors seen'
    t2 = pt.fitTransform2(ref, ref + 0.002 * np.exp(1j * np.arange(len(ref))), anchorIdx)
    assert t2.method == 'none' and t2.failure is None and t2.stats['note'] == 'no plate motion'
    lost = cur.copy()
    lost[np.isin(anchorIdx, CRITICAL)] = np.nan
    t2 = pt.fitTransform2(ref, lost, anchorIdx, critical=CRITICAL)
    assert t2.method == 'none' and t2.failure.startswith('critical anchors') and t2.kept.sum() == 24
    assert np.isfinite(t2.deleted[~np.isin(anchorIdx, CRITICAL)]).all()


def testCaps():
    centers, anchorIdx, field = layout()
    ref, cur = anchorsIn(centers, anchorIdx)
    capPoints, capIdx = centers[field], field
    assert pt.fitTransform2(ref, cur, anchorIdx, capPoints=capPoints, capIdx=capIdx).method == 'poly2'
    tight = pt.fitTransform2(ref, cur, anchorIdx, capMm=0.001, capPoints=capPoints, capIdx=capIdx)
    assert tight.method == 'none' and 'beyond the common shift' in tight.failure
    with pytest.raises(ValueError, match='not finite'):
        pt.fitTransform2(ref, cur, anchorIdx, capPoints=np.append(capPoints, np.nan),
                         capIdx=np.append(capIdx, 0))
    with pytest.raises(ValueError, match='go together'):
        pt.fitTransform2(ref, cur, anchorIdx, capPoints=capPoints)


def testClampToHull():
    sq = np.array([0, 10, 10 + 10j, 10j, 5 + 5j])
    np.testing.assert_allclose(pt.clampToHull(np.array([5 + 5j, 15 + 5j, -3 - 4j]), sq), [5 + 5j, 10 + 5j, 0])
    with pytest.raises(ValueError, match='span no area'):
        pt.clampToHull(np.array([1 + 1j]), np.array([0, 1, 2 + 0j]))


def testArgumentChecks():
    centers, anchorIdx, field = layout()
    ref, cur = anchorsIn(centers, anchorIdx)
    with pytest.raises(ValueError, match='not anchors'):
        pt.fitTransform2(ref, cur, anchorIdx, critical=[0])


def testCriticalAnchorMissingFromTheReference():
    """A critical anchor not seen in the reference is lost on every frame; its leverage is evaluated at its given
    position, and the fit is refused without one."""
    centers, anchorIdx, field = layout()
    ref, cur = anchorsIn(centers, anchorIdx)
    j = np.flatnonzero(anchorIdx == CRITICAL[0])[0]
    ref[j] = np.nan
    t2 = pt.fitTransform2(ref, cur, anchorIdx, critical=CRITICAL)
    assert t2.method == 'none' and t2.failure == f'critical anchors [{CRITICAL[0] + 1}] lost, with no position'
    points = centers[CRITICAL]
    t2 = pt.fitTransform2(ref, cur, anchorIdx, critical=CRITICAL, criticalPoints=points)
    assert set(t2.stats['criticalLeverage']) == {CRITICAL[0] + 1}
    farAway = pt.fitTransform2(ref, cur, anchorIdx, critical=CRITICAL,
                               criticalPoints=points + np.array([400, 0, 0]))
    assert farAway.method == 'none' and 'leverage' in farAway.failure
    with pytest.raises(ValueError):
        pt.fitTransform2(ref, cur, anchorIdx, critical=CRITICAL, criticalPoints=points[:2])


def transform1():
    from ics.cobraCharmer import homeReference as hr
    return hr.PolyTransform(np.array([0.05, 0.02, 200.0, 0.01, 0.0, 0.03]),
                            np.array([-0.02, 200.0, -0.02, 0.0, 0.01, 0.0]), 2)


def homeAt(centers, anchorIdx, *, t1=None, frameId=1000000):
    """A home reference whose frame has every cobra at its centre mapped by `t1`; the anchors are not working."""
    import types
    t1 = transform1() if t1 is None else t1
    status = np.ones(len(centers), int)
    status[anchorIdx] = 0
    status[np.abs(centers) > 250] = 0
    model = types.SimpleNamespace(centers=centers, nCobras=len(centers), status=status, COBRA_OK_MASK=1)
    inRef = t1(centers)
    return types.SimpleNamespace(model=model, frameId=frameId, transform=t1, name='ALL_x',
                                 matchedPositions=lambda: inRef.copy(), centers=lambda: inRef.copy(),
                                 parkedPositions=lambda: np.where(status == 0, inRef, np.nan), toReference=t1)


ROW_COLUMNS = {'pfs_visit_id', 'ref_mcs_frame_id', 'calib_model', 'method', 'mcs_frame_ids',
               'n_frames_applied', 'params', 'hull_x_mm', 'hull_y_mm', 'failure', 'anchor_cobra_id',
               'anchor_ref_x_mm', 'anchor_ref_y_mm', 'anchor_x_mm', 'anchor_y_mm', 'anchor_n_seen', 'anchor_kept',
               'anchor_deleted_x_mm', 'anchor_deleted_y_mm', 'settings'}


def measured(home, *, seed=None, noise=0.0, field=plate):
    """Every cobra's position in a frame of the plate displaced by `field` from the reference frame."""
    inRef = home.matchedPositions()
    out = inRef + field(inRef)
    if seed is not None:
        rng = np.random.default_rng(seed)
        out = out + noise * (rng.normal(size=len(out)) + 1j * rng.normal(size=len(out)))
    return out


def testRowsRoundTrip():
    import json
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    detected = np.ones(len(centers), bool)
    detected[anchorIdx[3]] = False
    toDot = np.zeros(len(centers), bool)
    toDot[field[:40]] = True
    for apply in (True, False):
        cp = pt.ConvergencePlate(home, anchorIdx + 1, critical=CRITICAL + 1, cobras=toDot, apply=apply,
                                 fit=dict(cut=0.08))
        assert cp.row(123456) is None
        for k in range(2):
            cp.update(np.int64(12345601 + k), measured(home, seed=k, noise=0.002), detected)
        row = cp.row(np.int64(123456))
        assert set(row) == ROW_COLUMNS and row['method'] == 'poly2' and np.isnan(row['anchor_x_mm'][3])
        assert row['mcs_frame_ids'] == [12345601, 12345602] and row['n_frames_applied'] == 2
        assert row['anchor_n_seen'][3] == 0 and row['anchor_n_seen'][4] == 2
        json.dumps(row)
        assert row['settings']['medianCut'] == 0.1 and row['settings']['cut'] == 0.08
        assert row['settings']['critical'] == list(CRITICAL + 1)
        assert row['settings']['apply'] is apply and row['settings']['nCorrected'] == (40 if apply else 0)
        assert cp.cobras.sum() == (40 if apply else 0)
        again = pt.Transform2.fromRow(row)
        pts = centers[field[:300]]
        np.testing.assert_allclose(again.displacement(pts, field[:300]), cp.applied.displacement(pts, field[:300]))
    refused = pt.ConvergencePlate(home, anchorIdx + 1, fit=dict(capMm=0.0001))
    refused.update(1, measured(home), detected)
    row = refused.row(123456)
    assert row['method'] == 'offset' and row['failure'] and sum(row['anchor_kept']) > 20
    assert len(row['params']) == 2 and row['n_frames_applied'] == 1
    again = pt.Transform2.fromRow(row)
    offset = refused.applied.params[0] + 1j * refused.applied.params[1]
    np.testing.assert_allclose(again.displacement(centers[:3], np.arange(3)), offset)


def testNoOffsetWhenTheFitDoesNotBeatNoTransform():
    """Anchors scattered without a common field: the fit does not beat no transform, and no offset is applied."""
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    rng = np.random.default_rng(2)

    def scattered(z):
        return 0.03 * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))
    cp = pt.ConvergencePlate(home, anchorIdx + 1)
    d = cp.update(100, measured(home, field=scattered), np.ones(len(centers), bool))
    assert cp.own.failure == pt.NOT_BETTER and cp.applied.method == 'none'
    np.testing.assert_allclose(d, home.transform(centers) - centers)


def testConvergencePlateRecoversTheModelFrame():
    """Cobras placed by a known transform1 and plate displacement, one frame with misidentified anchors: positions
    minus the correction are the model's centres inside the anchors' hull."""
    from scipy.spatial import Delaunay
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    cp = pt.ConvergencePlate(home, anchorIdx + 1, critical=CRITICAL + 1)
    detected = np.ones(len(centers), bool)
    frames = [measured(home) for _ in range(3)]
    frames[1][anchorIdx[:8]] += 0.25
    for k, pos in enumerate(frames):
        d = cp.update(100 + k, pos, detected)
    assert cp.source == 'poly2 on 3 of 3 frames'
    ref = home.matchedPositions()[anchorIdx]
    inRef = home.centers()
    hull = Delaunay(np.column_stack([ref.real, ref.imag]))
    inside = field[hull.find_simplex(np.column_stack([inRef[field].real, inRef[field].imag])) >= 0]
    assert len(inside) > 500
    np.testing.assert_allclose(frames[0][inside] - d[inside], centers[inside], atol=1e-6)


def testConvergencePlateFallsBackOnTheMedianOffset():
    """Before an accepted fit, a refused one gives the anchors' median offset, or none with too few anchors."""
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    t1 = home.transform
    for nSeen, method in ((7, 'offset'), (3, 'none')):
        cp = pt.ConvergencePlate(home, anchorIdx + 1)
        few = np.zeros(len(centers), bool)
        few[anchorIdx[:nSeen]] = True
        d = cp.update(100, measured(home), few)
        assert cp.own.failure == f'{nSeen} anchors seen' and cp.applied.method == method
        disp = plate(home.matchedPositions()[anchorIdx[:nSeen]])
        offset = np.median(disp.real) + 1j * np.median(disp.imag) if method == 'offset' else 0
        np.testing.assert_allclose(d, t1(centers) - centers + offset)
        assert cp.source == ('offset on 1 of 1 frames' if method == 'offset' else 'transform1 only')


def testConvergencePlateMedianOfPartlySeenAnchors():
    """An anchor missed in some frames takes its median over the frames it was seen in."""
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    cp = pt.ConvergencePlate(home, anchorIdx + 1, critical=CRITICAL + 1)
    j = np.flatnonzero(anchorIdx == CRITICAL[0])[0]
    for k in range(4):
        detected = np.ones(len(centers), bool)
        if k % 2:
            detected[CRITICAL[0]] = False
        cp.update(100 + k, measured(home), detected)
        assert cp.applied.method == 'poly2' and cp.own.failure is None
    truth = measured(home)[anchorIdx]
    np.testing.assert_allclose(cp.anchorPositions(), truth, atol=1e-12)
    assert cp.row(1)['anchor_n_seen'][j] == 2


def testConvergencePlateWithoutPlateMotion():
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    cp = pt.ConvergencePlate(home, anchorIdx + 1)
    d = cp.update(100, home.matchedPositions(), np.ones(len(centers), bool))
    assert cp.applied.method == 'none' and cp.own.failure is None and cp.own.stats['note'] == 'no plate motion'
    np.testing.assert_allclose(d, home.transform(centers) - centers)


def testConvergencePlateKeepsTheLastAcceptedFit():
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    cp = pt.ConvergencePlate(home, anchorIdx + 1)
    detected = np.ones(len(centers), bool)
    cp.update(100, measured(home), detected)
    good = cp.applied

    def scattered(z):
        rng = np.random.default_rng(5)
        return 0.3 * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))
    for k in (1, 2):
        cp.update(100 + k, measured(home, field=scattered), detected)
    assert cp.own.method == 'none' and cp.own.failure
    assert cp.applied is good and cp.source == 'poly2 on 1 of 3 frames'


def testConvergencePlateChecks():
    import types
    centers, anchorIdx, field = layout()
    home = homeAt(centers, anchorIdx)
    noReference = types.SimpleNamespace(**dict(vars(home), frameId=None))
    for args, kw, match in (((noReference, anchorIdx + 1), {}, 'no home reference'),
                            ((home, [1, 1, 2]), {}, 'not distinct'),
                            ((home, [0, 2]), {}, 'not distinct'),
                            ((home, np.r_[anchorIdx + 1, 1000]), {}, 'working'),
                            ((home, anchorIdx + 1), dict(critical=[5]), 'not anchors'),
                            ((home, anchorIdx + 1), dict(cobras=np.ones(3, bool)), 'shape'),
                            ((home, anchorIdx + 1), dict(fit=dict(cuts=1)), 'unknown')):
        with pytest.raises(ValueError, match=match):
            pt.ConvergencePlate(*args, **kw)


def testCorrectForPlate(tmp_path):
    """Only the detected cobras selected by the plate are corrected; the whole correction is saved with where it
    was applied; a correction that cannot be computed is replaced by the previous one, else none."""
    import logging
    import types
    from ics.cobraCharmer.cobraCoach.cobraCoach import CobraCoach
    D = np.array([0.01 + 0.02j, 0.03, -0.01j, 0.02j])

    def update(frameId, positions, detected):
        if frameId == 0:
            raise RuntimeError('no anchors')
        plate.lastCorrection = D
        return D
    plate = types.SimpleNamespace(update=update, cobras=np.array([True, True, False, True]), source='poly2',
                                  lastCorrection=None)
    cc = CobraCoach.__new__(CobraCoach)
    cc.plateCorrection = plate
    cc.cobraInfo = dict(detected=np.array([True, True, True, False]))
    cc.runManager = types.SimpleNamespace(dataDir=tmp_path)
    cc.logger = logging.getLogger('test')
    positions = np.array([1 + 1j, 2, 3, 4j])
    applied = np.array([True, True, False, False])
    np.testing.assert_array_equal(cc.correctForPlate(0, positions), positions)
    out = cc.correctForPlate(12345603, positions)
    np.testing.assert_allclose(out, np.where(applied, positions - D, positions))
    saved = np.load(tmp_path / 'plateCorrection_12345603.npz')
    np.testing.assert_allclose(saved['correction'], D)
    np.testing.assert_array_equal(saved['applied'], applied)
    np.testing.assert_allclose(cc.correctForPlate(0, positions), out)
    assert (tmp_path / 'plateCorrection_0.npz').exists()
