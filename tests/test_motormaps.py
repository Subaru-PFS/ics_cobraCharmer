"""Tests of ics.cobraCharmer.motormaps circles, identify and theta: each function against its
contract, and the chained pipeline (stillMask -> assignTheta -> thetaCentres) against the truth
of synthetic theta scans (motormapsSynthetic).

The synthetic noise follows MCS still fibres of real scans: a Gaussian core of 2.4-7 um per axis
and a heavy tail (distance to the cluster median p99 ~28 um, p99.9 ~165 um).
"""
import functools

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import least_squares

from ics.cobraCharmer.motormaps import circles, frames, identify, theta
import motormapsSynthetic as synthetic

CHI2_3 = stats.chi2.ppf(1 - 1e-6, 3)
"""Mahalanobis^2 bound on a (xc, yc, radius) error: false alarm 1e-6 per cobra."""
OUTPUT_COLUMNS = ['cobraId', 'nSingle', 'nSeveral', 'nNone', 'nStop', 'xc', 'yc', 'radius', 'rmsUm', 'nUsed',
                  'arcDeg', 'outcome', 'ok']
CORE_ERROR_MM = 0.025
"""A still spot measured within this of its true position has nearly all its siblings within
LINK_MM (core sigma <= 7 um) and must be masked; beyond it, it is in the heavy tail."""
NOISES = [0.0024, 0.005, 0.007]
"""Per-axis core sigma of real scans: Sep phi, Sep theta, Jan theta."""


@functools.lru_cache(maxsize=None)
def scanOf(**kwargs):
    """Synthetic scan for ScanConfig(**kwargs), built once per session."""
    return synthetic.makeScan(config=synthetic.ScanConfig(**kwargs))


@functools.lru_cache(maxsize=None)
def pipelineOf(**kwargs):
    """The scan, its still mask, assigned spots and per-cobra fits, chained as the driver does."""
    scan = scanOf(**kwargs)
    spots = synthetic.measured(scan)
    still = identify.stillMask(spots, scan.nFrames)
    assigned = identify.assignTheta(spots[~still], scan.moved)
    fits = theta.thetaCentres(assigned, scan.roles, scan.moved.index)
    return scan, spots, still, assigned, fits


def measurementError(scan, spots):
    """Distance (mm) of each spot from its noise-free position."""
    truth = scan.spotTruth.loc[spots.index]
    return np.abs(spots.x + 1j * spots.y - (truth.xTrue + 1j * truth.yTrue)).to_numpy()


TOUCH_MM = 0.3
"""Distance between two fibres' true positions below which they count as touching."""


def collidesWithStill(scan, spots):
    """True for spots whose noise-free position is within TOUCH_MM of a still fibre's in the
    same frame: two fibres touching, which the generator does not prevent and real arms cannot
    do.  stillMask merges same-frame spots within 2 LINK_MM, and noise with its tail brings
    fibres up to TOUCH_MM apart that close."""
    truth = scan.spotTruth.loc[spots.index]
    out = np.zeros(len(spots), dtype=bool)
    frame = spots.frame.to_numpy()
    for f, t in truth.groupby(frame):
        z = (t.xTrue + 1j * t.yTrue).to_numpy()
        isStill = t.role.isin(['still', 'fiducial']).to_numpy()
        d = np.abs(z[:, None] - z[None, isStill])
        d[d == 0] = np.inf
        out[np.flatnonzero(frame == f)] = (d < TOUCH_MM).any(axis=1)
    return out


def spotFrame(frame, x, y):
    """Spot table from equal-length sequences."""
    return pd.DataFrame(dict(frame=np.asarray(frame, dtype=int), x=np.asarray(x, dtype=float),
                             y=np.asarray(y, dtype=float)))


def assignedFrame(frame, z, cobra=1, nInFrame=1):
    """assignTheta-shaped table of complex positions."""
    z = np.asarray(z, dtype=complex)
    return pd.DataFrame(dict(frame=np.asarray(frame, dtype=int), x=z.real, y=z.imag,
                             cobra=cobra, nInFrame=nInFrame))


def mahalanobis2(fit, truth, angles, noise):
    """Mahalanobis^2 of a fit's (xc, yc, radius) error given the truth angles of its points."""
    d = np.r_[fit.xc - truth.xAxis, fit.yc - truth.yAxis, fit.radius - truth.radius]
    return float(d @ np.linalg.pinv(synthetic.centreCovariance(angles, noise)) @ d)


def outliersInReach(rng, n, radius, reach=identify.REACH_MM, margin=0.3):
    """`n` complex points uniform in the disc of `reach` around 0, at least `margin` off the
    circle of `radius` around 0."""
    out = []
    while len(out) < n:
        p = reach * np.sqrt(rng.uniform()) * np.exp(2j * np.pi * rng.uniform())
        if abs(abs(p) - radius) > margin:
            out.append(p)
    return np.array(out, dtype=complex)


# ------------------------------------------------------------------------------------------------
# synthetic generator


class TestSynthetic:

    def testDeterministic(self):
        a = synthetic.makeScan(config=synthetic.ScanConfig(seed=7))
        b = synthetic.makeScan(config=synthetic.ScanConfig(seed=7))
        pd.testing.assert_frame_equal(a.spots, b.spots)
        pd.testing.assert_frame_equal(a.cobras, b.cobras)

    def testGroupSpacing(self):
        centres, groupOf = synthetic.hexPatch(9)
        z = centres.to_numpy()
        d = np.abs(z[:, None] - z[None, :])
        same = (groupOf.to_numpy()[:, None] == groupOf.to_numpy()[None, :]) & (d > 0)
        assert d[same].min() == pytest.approx(synthetic.PITCH_MM * np.sqrt(3))
        assert d[d > 0].min() == pytest.approx(synthetic.PITCH_MM)
        assert d[same].min() > 2 * identify.REACH_MM

    def testScanShape(self):
        scan = scanOf(seed=0)
        assert scan.nFrames == 168
        assert set(scan.spots.frame) <= set(scan.frames)
        normal = scan.cobras[scan.cobras.kind == 'normal']
        truth = scan.spotTruth[scan.spotTruth.cobra.isin(normal.index)]
        sweep = np.rad2deg(truth.groupby('cobra').angle.agg(np.ptp))
        assert sweep.between(370, 390).all()
        assert scan.spotTruth.role.eq('fiducial').any() and scan.spotTruth.role.eq('spurious').any()
        assert scan.spots.x.isna().any()
        assert set(scan.cobras.kind) == set(synthetic.KINDS)

    def testNoiseMatchesRealTails(self):
        """Distance to the true position: p99 within 22-36 um, p99.9 within 115-250 um."""
        error = synthetic.measurementNoise(np.random.default_rng(0), 400000, 0.005,
                                           tailFraction=0.012, tailRange=(0.02, 0.2))
        p99, p999 = np.percentile(np.abs(error), [99, 99.9])
        assert 0.022 < p99 < 0.036 and 0.115 < p999 < 0.250

    def testDwellCobraRestsAtStopBeyondStillShare(self):
        scan = scanOf(seed=0)
        dwell = scan.cobras[scan.cobras.kind == 'dwell']
        assert (dwell.maxDwell > identify.STILL_SHARE).all()
        others = scan.cobras[scan.cobras.kind.isin(['normal', 'partial', 'slow'])]
        assert (others.maxDwell < 0.3).all()

    def testTruthAxisNearCatalogue(self):
        scan = scanOf(seed=0)
        catalogue = scan.centres[scan.cobras.index]
        offset = np.abs(scan.cobras.xAxis + 1j * scan.cobras.yAxis - catalogue)
        assert (offset <= scan.config.offsetMax).all()
        assert (offset + scan.cobras.radius < identify.REACH_MM).all()

    def testIntermittentShare(self):
        scan = scanOf(seed=0, nIntermittent=3, intermittentShare=0.55, dropout=0.0)
        counts = scan.spotTruth[scan.spotTruth.role == 'still'].groupby('cobra').size()
        assert (counts == round(0.55 * scan.nFrames)).sum() == 3

    def testFrameIdsJumpBetweenLegs(self):
        """The reverse leg is a new visit: frame ids increase but are not contiguous."""
        frameIds = scanOf(seed=0).frames
        assert (np.diff(frameIds) > 0).all() and (np.diff(frameIds) > 1).sum() == 1

    def testNormalCobrasRestAtBothStops(self):
        """Each normal cobra rests stopFrames at the CW stop (plus the end frame) and at the CCW
        stop (plus the begin frame), a few more when its last moves overshoot, deflected
        radially by its ccw/cwDeflection."""
        scan = scanOf(seed=0, dropout=0.0, spuriousRate=0.0)
        truth = scan.spotTruth[scan.spotTruth.role == 'moving']
        for cobraId, c in scan.cobras[scan.cobras.kind == 'normal'].iterrows():
            t = truth[truth.cobra == cobraId]
            counts = t.stop.value_counts()
            assert 26 <= counts['cw'] <= 40 and 26 <= counts['ccw'] <= 40
            r = np.abs(t.xTrue + 1j * t.yTrue - (c.xAxis + 1j * c.yAxis)) - c.radius
            assert np.allclose(r[t.stop == 'ccw'], c.ccwDeflection)
            assert np.allclose(r[t.stop == 'cw'], -c.cwDeflection)
            assert np.allclose(r[t.stop == ''], 0)
            assert 0.08 <= c.ccwDeflection <= 0.10 and 0.02 <= c.cwDeflection <= 0.03


# ------------------------------------------------------------------------------------------------
# stillMask


class TestStillMask:

    def testFiducialEveryFrameIsStill(self):
        rng = np.random.default_rng(0)
        n = 100
        spots = spotFrame(np.arange(n), 10 + rng.normal(scale=0.005, size=n), 20 + rng.normal(scale=0.005, size=n))
        assert identify.stillMask(spots, n).all()

    def testShareBoundary(self):
        """Still iff spots of >= STILL_SHARE * nFrames distinct frameIds, its own included, are
        within LINK_MM."""
        n = 100
        need = int(np.ceil(identify.STILL_SHARE * n))
        at = spotFrame(np.arange(need), np.zeros(need), np.zeros(need))
        below = spotFrame(np.arange(need - 1), np.zeros(need - 1), np.zeros(need - 1))
        assert identify.stillMask(at, n).all()
        assert not identify.stillMask(below, n).any()

    def testArguments(self):
        """Two spots at 0 and four at 80 um, one per frame of 6."""
        spots = spotFrame(np.arange(6), np.r_[np.zeros(2), np.full(4, 0.08)], np.zeros(6))
        assert identify.stillMask(spots, 6).tolist() == [False] * 2 + [True] * 4
        assert identify.stillMask(spots, 6, link=0.1).all()
        assert not identify.stillMask(spots, 6, share=0.7).any()
        assert identify.stillMask(spots, 6, share=0.3).all()

    def testSingleFrame(self):
        assert identify.stillMask(spotFrame([5], [1.0], [2.0]), 1).all()

    def testDistanceBoundary(self):
        """Neighbours are counted within LINK_MM: tested just inside and just outside it."""
        n = 10
        x = np.r_[0.0, np.full(n - 1, identify.LINK_MM * 0.99)]
        assert identify.stillMask(spotFrame(np.arange(n), x, np.zeros(n)), n).all()
        x = np.r_[np.zeros(n // 2 - 1), np.full(n // 2 + 1, identify.LINK_MM * 1.01)]
        assert identify.stillMask(spotFrame(np.arange(n), x, np.zeros(n)), n).tolist() == \
            [False] * (n // 2 - 1) + [True] * (n // 2 + 1)

    def testMovingSpotNeverStill(self):
        n = 168
        z = 3 * np.exp(1j * np.linspace(0, 2 * np.pi, num=n, endpoint=False))
        assert not identify.stillMask(spotFrame(np.arange(n), z.real, z.imag), n).any()

    @pytest.mark.parametrize('stepUm', [3.0, 5.0, 10.0])
    def testSlowSweepForwardAndBackNeverStill(self, stepUm):
        """A fibre retracing its path (83 moves forward, 83 back) at a few um per move has spots
        of fewer than STILL_SHARE of the frames within LINK_MM of any of its spots."""
        n = 83
        s = np.r_[0, np.cumsum(np.full(n, stepUm * 1e-3)), np.cumsum(np.full(n, stepUm * 1e-3))[-1]]
        s = np.r_[s, s[-1] - np.cumsum(np.full(n, stepUm * 1e-3))]
        z = 3 * np.exp(1j * s / 3)
        rng = np.random.default_rng(1)
        z = z + rng.normal(scale=0.005, size=len(z)) + 1j * rng.normal(scale=0.005, size=len(z))
        assert not identify.stillMask(spotFrame(np.arange(len(z)), z.real, z.imag), len(z)).any()

    @pytest.mark.parametrize('stepUm', [2.0, 10.0, 40.0])
    def testCreepingCobraNotChained(self, stepUm):
        """A fibre creeping monotonically by less than LINK_MM per frame is never still: each
        spot only sees the ~2 * LINK_MM / step frames around it, not the chain."""
        n = 168
        z = 50 + 1j * stepUm * 1e-3 * np.arange(n)
        rng = np.random.default_rng(2)
        z = z + rng.normal(scale=0.005, size=n) + 1j * rng.normal(scale=0.005, size=n)
        assert not identify.stillMask(spotFrame(np.arange(n), z.real, z.imag), n).any()

    def testIntermittentStillFibre(self):
        """A still fibre detected in 55% of the frames is still in every frame it is seen."""
        n = 168
        rng = np.random.default_rng(3)
        frameIds = np.sort(rng.choice(n, size=round(0.55 * n), replace=False))
        z = 7 + 3j + rng.normal(scale=0.007, size=len(frameIds)) + 1j * rng.normal(scale=0.007, size=len(frameIds))
        assert identify.stillMask(spotFrame(frameIds, z.real, z.imag), n).all()

    def testDoubledDetectionCountedOnce(self):
        """Two detections of one fibre in one frame count as one frame, and share the flag."""
        n = 10
        frameIds = np.repeat(np.arange(4), 2)
        x = np.tile([0.0, 0.02], 4)
        assert not identify.stillMask(spotFrame(frameIds, x, np.zeros(8)), n).any()
        frameIds = np.repeat(np.arange(5), 2)
        x = np.tile([0.0, 0.02], 5)
        assert identify.stillMask(spotFrame(frameIds, x, np.zeros(10)), n).all()

    def testDoubledDetectionChainInFrame(self):
        """Same-frame detections linked in a chain are one fibre, even beyond LINK_MM end to end."""
        n = 10
        frameIds = np.repeat(np.arange(5), 3)
        x = np.tile([0.0, 0.04, 0.08], 5)
        assert identify.stillMask(spotFrame(frameIds, x, np.zeros(15)), n).all()

    def testDistinctFramesCounted(self):
        spots = spotFrame([0, 1, 1, 2, 2], [0, 0.03, -0.03, 0.03, -0.03], np.zeros(5))
        assert not identify.stillMask(spots, 10)[0]

    def testReturnsBoolAlignedWithRows(self):
        spots = spotFrame([1, 2, 3], [0, 0, 9], [0, 0, 9])
        mask = identify.stillMask(spots, 3)
        assert mask.dtype == bool and mask.shape == (3,)
        assert mask.tolist() == [True, True, False]
        assert identify.stillMask(spots, 5).tolist() == [False, False, False]

    def testNanSpotNeverStill(self):
        spots = spotFrame([1, 2, 3, 4], [0, 0, np.nan, 0], [0, 0, 0, 0])
        assert identify.stillMask(spots, 4).tolist() == [True, True, False, True]

    def testAllNan(self):
        spots = spotFrame([1, 2], [np.nan, np.nan], [np.nan, 0])
        assert identify.stillMask(spots, 2).tolist() == [False, False]

    def testEmpty(self):
        mask = identify.stillMask(spotFrame([], [], []), 168)
        assert mask.shape == (0,) and mask.dtype == bool

    @pytest.mark.parametrize('noise', NOISES)
    def testStillSpotsMaskedAtNoise(self, noise):
        """At the real core noise every still spot not in the heavy tail is masked, and the
        spots that leak are no more than the tail."""
        scan, spots, still, _, _ = pipelineOf(seed=0, noise=noise)
        role = scan.spotTruth.role.loc[spots.index].to_numpy()
        isStill = np.isin(role, ['still', 'fiducial'])
        core = measurementError(scan, spots) < CORE_ERROR_MM
        assert still[isStill & core].all()
        assert (~still[isStill]).mean() < scan.config.tailFraction

    def testIntermittentStillSpotsMasked(self):
        scan, spots, still, _, _ = pipelineOf(seed=0, nIntermittent=3, intermittentShare=0.55,
                                              dropout=0.0)
        role = scan.spotTruth.role.loc[spots.index].to_numpy()
        core = measurementError(scan, spots) < CORE_ERROR_MM
        assert still[(role == 'still') & core].all()


# ------------------------------------------------------------------------------------------------
# assignTheta


class TestAssignTheta:

    centres = pd.Series([0j, 14 + 0j, 7 + 12j], index=pd.Index([11, 22, 33], name='cobraId'))

    def testNearestCentre(self):
        spots = spotFrame([1, 1, 1, 2], [1.0, 12.0, 7.0, -5.9], [0.0, 1.0, 9.0, 0.0])
        out = identify.assignTheta(spots, self.centres)
        assert out.cobra.tolist() == [11, 22, 33, 11]
        assert out.nInFrame.tolist() == [1, 1, 1, 1]

    def testBeyondReachDropped(self):
        r = identify.REACH_MM
        spots = spotFrame([1, 1, 1], [r * 0.999, r * 1.001, 7.0], [0.0, 0.0, -1.0])
        out = identify.assignTheta(spots, self.centres)
        assert out.index.tolist() == [0]

    def testReachArgument(self):
        spots = spotFrame([1, 1], [4.0, 5.5], [0.0, 0.0])
        assert identify.assignTheta(spots, self.centres, reach=5.0).index.tolist() == [0]
        assert identify.assignTheta(spots, self.centres).index.tolist() == [0, 1]

    def testTwoSpotsNearOneCobra(self):
        spots = spotFrame([1, 1, 1, 2], [1.0, -2.0, 14.5, 1.0], [0.0, 0.5, 0.0, 0.0])
        out = identify.assignTheta(spots, self.centres)
        assert out.cobra.tolist() == [11, 11, 22, 11]
        assert out.nInFrame.tolist() == [2, 2, 1, 1]

    def testKeepsIndexAndColumns(self):
        spots = spotFrame([1, 1], [1.0, 14.0], [0.0, 1.0]).assign(spot=[7, 9])
        spots.index = [100, 50]
        out = identify.assignTheta(spots, self.centres)
        assert out.index.tolist() == [100, 50]
        assert out.spot.tolist() == [7, 9]
        assert list(out.columns) == ['frame', 'x', 'y', 'spot', 'cobra', 'nInFrame']

    def testEmptySpots(self):
        out = identify.assignTheta(spotFrame([], [], []), self.centres)
        assert out.empty and {'cobra', 'nInFrame'} <= set(out.columns)

    def testAllNanSpots(self):
        out = identify.assignTheta(spotFrame([1, 2], [np.nan, 1.0], [0.0, np.nan]), self.centres)
        assert out.empty and {'cobra', 'nInFrame'} <= set(out.columns)

    def testNoCentres(self):
        out = identify.assignTheta(spotFrame([1], [0.0], [0.0]), pd.Series([], dtype=complex))
        assert out.empty and {'cobra', 'nInFrame'} <= set(out.columns)

    def testNanSpotDropped(self):
        out = identify.assignTheta(spotFrame([1, 1, 1], [1.0, np.nan, 2.0], [0.0, 0.0, np.nan]),
                                   self.centres)
        assert out.index.tolist() == [0]
        assert out.nInFrame.tolist() == [1]

    @pytest.mark.parametrize('seed', range(5))
    def testMatchesBruteForce(self, seed):
        """Property: cobra is the nearest centre (brute force) when within REACH_MM, nInFrame is
        the number of rows sharing (frame, cobra), and rows are a subset of the input."""
        rng = np.random.default_rng(seed)
        centres, groupOf = synthetic.hexPatch(6)
        moved = centres[groupOf == seed % 3]
        n = 3000
        spots = spotFrame(rng.integers(0, high=20, size=n), rng.uniform(low=-5, high=50, size=n),
                          rng.uniform(low=-5, high=40, size=n))
        out = identify.assignTheta(spots, moved)
        d = np.abs(spots.x.to_numpy()[:, None] + 1j * spots.y.to_numpy()[:, None] - moved.to_numpy()[None, :])
        reach = d.min(axis=1) < identify.REACH_MM
        assert out.index.equals(spots.index[reach])
        assert (out.cobra.to_numpy() == moved.index.to_numpy()[d[reach].argmin(axis=1)]).all()
        expected = out.groupby(['frame', 'cobra']).frame.transform('size')
        assert (out.nInFrame == expected).all()


# ------------------------------------------------------------------------------------------------
# fitCircle


class TestFitCircle:

    @pytest.mark.parametrize('arcDeg', [380, 180, 90, 45])
    def testExactPoints(self, arcDeg):
        a = np.deg2rad(np.linspace(0, arcDeg, num=40))
        z = 50 - 30j + 3.3 * np.exp(1j * a)
        centre, radius, rms, used = circles.fitCircle(z)
        assert abs(centre - (50 - 30j)) < 1e-9
        assert radius == pytest.approx(3.3, abs=1e-9)
        assert rms < 1e-9 and used.all()

    @pytest.mark.parametrize('noise', NOISES + [0.020])
    def testFullSweepScatterMatchesCovariance(self, noise):
        """Over a 380 deg sweep of 166 points the centre error is unbiased with the scatter of
        the linearised geometric-fit covariance (sigma ~ noise * sqrt(2 / 166), 0.3-2 um):
        empirical sigma within 20% and mean within 4 standard errors, from 400 trials."""
        rng = np.random.default_rng(42)
        a = np.deg2rad(np.linspace(0, 380, num=166))
        err = np.array([circles.fitCircle(synthetic.circlePoints(rng, 120 + 80j, 3.0, a, noise))[0]
                        for _ in range(400)]) - (120 + 80j)
        sigma = np.sqrt(np.diag(synthetic.centreCovariance(a, noise)))[:2]
        assert np.c_[err.real, err.imag].std(axis=0) == pytest.approx(sigma, rel=0.2)
        assert np.all(np.abs([err.real.mean(), err.imag.mean()]) < 4 * sigma / np.sqrt(400))

    @pytest.mark.parametrize('arcDeg', [120, 60, 18])
    def testPartialArcUnbiased(self, arcDeg):
        """On a partial arc at 5 um noise the mean (xc, yc, radius) error over 200 trials is
        within 5 standard errors of zero, and the scatter matches the covariance within 25%."""
        rng = np.random.default_rng(3)
        a = np.deg2rad(np.linspace(0, arcDeg, num=100))
        cov = synthetic.centreCovariance(a, 0.005)
        err = []
        for _ in range(200):
            centre, radius, _, _ = circles.fitCircle(synthetic.circlePoints(rng, 0j, 2.8, a, 0.005))
            err.append([centre.real, centre.imag, radius - 2.8])
        err = np.array(err)
        sigma = np.sqrt(np.diag(cov))
        assert np.all(np.abs(err.mean(axis=0)) < 5 * sigma / np.sqrt(len(err)))
        assert err.std(axis=0) == pytest.approx(sigma, rel=0.25)

    @pytest.mark.parametrize('nGood, nBad', [(166, 16), (166, 80), (60, 20), (30, 5)])
    def testRobustStart(self, nGood, nBad):
        """Gross outliers within REACH_MM of the centre (up to a third of the points) are all
        left out and the centre recovered to 5 um."""
        rng = np.random.default_rng(nGood + nBad)
        for _ in range(50):
            radius = rng.uniform(low=2.0, high=4.8)
            a = np.sort(rng.uniform(low=0, high=2 * np.pi, size=nGood))
            z = np.r_[synthetic.circlePoints(rng, 0j, radius, a, 0.005), outliersInReach(rng, nBad, radius)]
            centre, fitted, rms, used = circles.fitCircle(z)
            assert abs(centre) < 0.005
            assert used[:nGood].sum() >= nGood - 1 and not used[nGood:].any()

    @pytest.mark.parametrize('nGood, nBad', [(20, 1), (20, 2), (20, 5), (30, 10)])
    def testNeverWrong(self, nGood, nBad):
        """Property: with few points and outliers within reach the fit may give up (NaN) but is
        never wrong: a finite centre is within 20 um (~10 sigma for 20 points at 5 um) and uses
        no outlier."""
        rng = np.random.default_rng(100 + nGood + nBad)
        for _ in range(200):
            radius = rng.uniform(low=2.0, high=4.8)
            a = np.sort(rng.uniform(low=0, high=2 * np.pi, size=nGood))
            z = np.r_[synthetic.circlePoints(rng, 0j, radius, a, 0.005), outliersInReach(rng, nBad, radius)]
            centre, fitted, rms, used = circles.fitCircle(z)
            if np.isfinite(fitted):
                assert abs(centre) < 0.020 and not used[nGood:].any()

    def testSingleOutlierAmongFewPoints(self):
        z = np.r_[3 * np.exp(1j * np.deg2rad(np.arange(0, 360, 18))), 0.3]
        centre, radius, rms, used = circles.fitCircle(z)
        assert abs(centre) < 1e-6 and radius == pytest.approx(3.0)
        assert used.tolist() == [True] * 20 + [False]

    def testNoEarlyGiveUp(self):
        angles = [11, 35, 40, 41, 65, 78, 80, 92, 93, 156, 160, 257, 268, 271, 298, 302, 303,
                  338, 351, 357]
        z = np.r_[2.1 * np.exp(1j * np.deg2rad(angles)), -5.8 + 1.5j, -3.1 - 0.9j]
        centre, radius, rms, used = circles.fitCircle(z, minPoints=3)
        assert abs(centre) < 1e-6 and used.tolist() == [True] * 20 + [False] * 2
        centre, radius, rms, used = circles.fitCircle(z)
        assert abs(centre) < 1e-6 and used.tolist() == [True] * 20 + [False] * 2

    @pytest.mark.parametrize('distance', [
        12, 20,
        30, 100])
    def testFarOutlier(self, distance):
        z = 3 * np.exp(1j * np.linspace(0, 6.6, num=166))
        z[0] = distance
        centre, radius, rms, used = circles.fitCircle(z)
        assert abs(centre) < 1e-6 and used.sum() == 165 and not used[0]

    def testClipKeepsWithin(self):
        """Converged: every point used is within the last clip of the circle, every point left
        out beyond it."""
        rng = np.random.default_rng(6)
        clip = circles.CLIP_SCHEDULE_MM[-1]
        for noise in [0.005, 0.02]:
            z = synthetic.circlePoints(rng, 1 + 1j, 2.5, np.linspace(0, 6.6, num=166), noise)
            centre, radius, rms, used = circles.fitCircle(z)
            resid = np.abs(np.abs(z - centre) - radius)
            assert (resid[used] < clip).all() and (resid[~used] >= clip).all()

    def testScheduleArgument(self):
        rng = np.random.default_rng(7)
        z = synthetic.circlePoints(rng, 0j, 3.0, np.linspace(0, 6.6, num=50), 0.02)
        assert circles.fitCircle(z, schedule=(np.inf,))[3].all()
        assert circles.fitCircle(z, schedule=(1.0, 0.03))[3].sum() < 50

    def testNanPointsLeftOut(self):
        z = 3 * np.exp(1j * np.linspace(0, 6.6, num=30))
        z[[3, 17]] = np.nan
        centre, radius, rms, used = circles.fitCircle(z)
        assert abs(centre) < 1e-9 and radius == pytest.approx(3.0)
        assert used.tolist() == [i not in (3, 17) for i in range(30)]

    @pytest.mark.parametrize('seed', range(5))
    def testEquivariance(self, seed):
        """Property: translating or rotating the points translates or rotates the fit, to 10 nm.
        least_squares stops at a step below xtol (1e-8) times the parameter norm, i.e. ~3 nm at
        200 mm from the origin, so exact equality is not expected."""
        rng = np.random.default_rng(seed)
        z = synthetic.circlePoints(rng, 0j, rng.uniform(low=2, high=4.6),
                                   np.sort(rng.uniform(low=0, high=6.6, size=100)), 0.01)
        centre, radius, rms, used = circles.fitCircle(z)
        shift = complex(*rng.uniform(low=-200, high=200, size=2))
        turn = np.exp(1j * rng.uniform(low=0, high=2 * np.pi))
        c2, r2, rms2, used2 = circles.fitCircle(z * turn + shift)
        assert abs(c2 - (centre * turn + shift)) < 1e-5
        assert r2 == pytest.approx(radius, abs=1e-5)
        assert (used2 == used).all()

    def testRmsNeverExceedsClip(self):
        """rms is of the points kept, so it saturates below the last clip whatever the true
        scatter: at 80 um noise it reads ~30 um.  As documented; the ok flag does not use it."""
        rng = np.random.default_rng(8)
        z = synthetic.circlePoints(rng, 0j, 3.0, np.linspace(0, 6.6, num=166), 0.08)
        centre, radius, rms, used = circles.fitCircle(z)
        assert rms < circles.CLIP_SCHEDULE_MM[-1]
        assert used.sum() < 0.6 * len(z)

    @pytest.mark.parametrize('noise', [0.005, 0.05, 0.08])
    def testFittedOnExactlyUsed(self, noise):
        """centre, radius and rms are those of the geometric fit of the points used, whether or
        not the kept set converged."""
        rng = np.random.default_rng(9)
        for _ in range(30):
            z = synthetic.circlePoints(rng, 0j, 3.0, np.linspace(0, 6.6, num=166), noise)
            centre, radius, rms, used = circles.fitCircle(z)
            w = z[used]
            p = least_squares(lambda p: np.abs(w - (p[0] + 1j * p[1])) - p[2],
                              [centre.real + 0.01, centre.imag - 0.01, radius + 0.01],
                              xtol=1e-14, ftol=1e-14).x
            assert abs(p[0] + 1j * p[1] - centre) < 1e-5 and abs(p[2] - radius) < 1e-5
            assert rms == pytest.approx(np.sqrt(np.mean((np.abs(w - centre) - radius) ** 2)))

    def testConvergedAtRealNoise(self):
        """At real noise (heavy tail included) the kept set is stable: exactly the points within
        the last clip of the returned circle, tightened to SIGMA_CLIP robust sigmas of the kept
        points' residuals (not under MIN_CLIP_MM)."""
        rng = np.random.default_rng(10)
        a = np.linspace(0, 6.6, num=166)
        for _ in range(100):
            z = 3 * np.exp(1j * a) + synthetic.measurementNoise(rng, len(a), 0.007, tailFraction=0.012)
            centre, radius, rms, used = circles.fitCircle(z)
            resid = np.abs(z - centre) - radius
            sigma = 1.4826 * np.median(np.abs(resid[used] - np.median(resid[used])))
            clip = min(circles.CLIP_SCHEDULE_MM[-1], max(circles.SIGMA_CLIP * sigma, circles.MIN_CLIP_MM))
            assert ((np.abs(resid) < clip) == used).all()

    def testHeavyTailOutlierDropped(self):
        """A 60 um outlier at the end of a 175 deg arc of 35 points at 2.4 um noise is dropped,
        though it stays within the last fixed clip of the circle it pulls."""
        rng = np.random.default_rng(3)
        a = np.deg2rad(np.linspace(0, 175, num=35))
        z = 2.4 * np.exp(1j * a) + 0.0024 * (rng.standard_normal(35) + 1j * rng.standard_normal(35)) / np.sqrt(2)
        z[-1] *= 1 + 0.06 / 2.4
        centre, radius, rms, used = circles.fitCircle(z)
        assert not used[-1] and used[:-1].all()
        assert abs(centre) < 0.003 and abs(radius - 2.4) < 0.003

    @pytest.mark.parametrize('z', [
        pytest.param(np.array([], dtype=complex), id='empty'),
        pytest.param(np.full(20, np.nan + 0j), id='allNan'),
        pytest.param(np.r_[np.full(18, np.nan + 0j), 1, 1j], id='twoFinite'),
        pytest.param(np.exp(1j * np.linspace(0, 6, num=circles.MIN_POINTS - 1)), id='belowMinPoints'),
    ])
    def testUnderdeterminedGivesNan(self, z):
        centre, radius, rms, used = circles.fitCircle(z)
        assert np.isnan(centre) and np.isnan(radius) and np.isnan(rms)
        assert (used == np.isfinite(z)).all()

    def testMinPointsArgument(self):
        z = 2 * np.exp(1j * np.array([0.0, 2.0, 4.0]))
        centre, radius, rms, used = circles.fitCircle(z, minPoints=3)
        assert abs(centre) < 1e-9 and radius == pytest.approx(2.0)
        assert np.isnan(circles.fitCircle(z[:2], minPoints=2)[1])

    def testClippedBelowMinPointsGivesNan(self):
        """Points too scattered for the last clip to keep MIN_POINTS of them give NaN."""
        rng = np.random.default_rng(11)
        z = synthetic.circlePoints(rng, 0j, 3.0, np.linspace(0, 6.6, num=30), 0.2)
        centre, radius, rms, used = circles.fitCircle(z)
        assert np.isnan(radius) and used.sum() < circles.MIN_POINTS

    @pytest.mark.parametrize('origin', [0j, 200 + 100j])
    def testCollinearGivesNan(self, origin):
        z = origin + np.linspace(0, 1, num=30) * np.exp(0.3j)
        centre, radius, rms, used = circles.fitCircle(z)
        assert np.isnan(centre) and np.isnan(radius)

    def testNoisyLineIsAHugeCircle(self):
        """Nearly collinear points are not flagged: they give a radius of tens of mm, which
        thetaCentres' ok flag (RADIUS_MM) rejects."""
        rng = np.random.default_rng(12)
        z = np.linspace(0, 1, num=30) + 1j * rng.normal(scale=0.005, size=30)
        radius = circles.fitCircle(z)[1]
        assert not theta.RADIUS_MM[0] <= radius <= theta.RADIUS_MM[1]


# ------------------------------------------------------------------------------------------------
# arcCovered


class TestArcCovered:

    def testQuarter(self):
        z = 5 + 5j + 2 * np.exp(1j * np.deg2rad(np.linspace(10, 100, num=30)))
        assert circles.arcCovered(z, 5 + 5j) == pytest.approx(90)

    def testAcrossZero(self):
        z = 2 * np.exp(1j * np.deg2rad([350, 355, 0, 5, 20]))
        assert circles.arcCovered(z, 0j) == pytest.approx(30)

    def testHalf(self):
        assert circles.arcCovered(np.array([1, -1 + 0j]), 0j) == pytest.approx(180)

    @pytest.mark.parametrize('sweepDeg', [370, 380, 720])
    def testSweepBeyondFullTurn(self, sweepDeg):
        """A sweep beyond 360 deg covers 360 less its largest angular step, never more."""
        a = np.deg2rad(np.linspace(0, sweepDeg, num=166))
        arc = circles.arcCovered(3 * np.exp(1j * a), 0j)
        assert 360 - np.rad2deg(np.diff(a).max()) - 1e-9 <= arc < 360

    def testGapInsideOverlap(self):
        """380 deg sweep missing 50-100 deg on its first turn only: the second turn fills it."""
        a = np.deg2rad(np.linspace(0, 380, num=381))
        a = a[(np.rad2deg(a) < 50) | (np.rad2deg(a) > 100)]
        assert circles.arcCovered(np.exp(1j * a), 0j) == pytest.approx(360 - 51, abs=1)

    @pytest.mark.parametrize('z', [np.array([], dtype=complex), np.array([1 + 1j]), np.array([2j, 2j, 2j])])
    def testDegenerate(self, z):
        assert circles.arcCovered(z, 0j) == 0

    def testRotationInvariant(self):
        rng = np.random.default_rng(13)
        z = np.exp(1j * rng.uniform(low=0, high=4, size=40))
        turn = np.exp(1j * 2.5)
        assert circles.arcCovered(z * turn + 7, 7) == pytest.approx(circles.arcCovered(z, 0j))



# ------------------------------------------------------------------------------------------------
# atStop


def circleRun(angleDeg, radius=3.0, centre=0j):
    """Complex points on a circle at `angleDeg` (deg)."""
    return centre + radius * np.exp(1j * np.deg2rad(np.asarray(angleDeg, dtype=float)))


def stopRows(n, stops=()):
    """isStopFrame of `n` frames, True at the indices `stops`."""
    out = np.zeros(n, dtype=bool)
    out[list(stops)] = True
    return out


def rolesOf(frameIds, begin=None, end=None):
    """Roles table of `frameIds` (acquisition order): 'forward' except the `begin` and `end` frame
    ids."""
    frameIds = np.asarray(frameIds)
    role = np.where(frameIds == begin, 'begin', np.where(frameIds == end, 'end', 'forward'))
    return pd.DataFrame(dict(frame=frameIds, role=role, repeat=0, k=np.arange(len(frameIds))))


class TestAtStop:

    def testStopFrameItselfAndNearby(self):
        """Location rule: the begin/end frames and frames within STOP_MM of their spots."""
        z = np.r_[circleRun(0), circleRun([10, 20]), circleRun(0) + 0.02, circleRun([40, 50])]
        assert frames.atStop(z, stopRows(6, stops=[0])).tolist() == [True, False, False, True, False, False]

    def testLocationThreshold(self):
        for d, expected in [(0.99, True), (1.01, False)]:
            z = np.array([0, 5, d * frames.STOP_MM], dtype=complex)
            assert frames.atStop(z, stopRows(3, stops=[0]))[2] == expected

    def testRunAtRest(self):
        """Run rule: REST_FRAMES consecutive spots within STOP_MM of one another, away from any
        stop frame (an arm resting at a stop the limit-move frame saw > STOP_MM away)."""
        rest = circleRun(180, radius=3.03) + np.array([0, 0.005, -0.005j])
        z = np.r_[circleRun(0, radius=3.09), circleRun([30, 60, 90, 120, 150]), rest, circleRun([200, 250])]
        flags = frames.atStop(z, stopRows(len(z), stops=[0]))
        assert flags.tolist() == [True] + [False] * 5 + [True] * 3 + [False] * 2

    def testTwoFramesAreNotARun(self):
        z = np.r_[circleRun([0, 30]), np.full(2, circleRun(60)), circleRun([90, 120])]
        assert not frames.atStop(z, stopRows(len(z))).any()

    def testMissingFrameBreaksRun(self):
        """[a, a, NaN, a, a]: no REST_FRAMES consecutive finite spots, and NaN is never at a stop."""
        a = circleRun(60)
        z = np.array([a, a, np.nan, a, a], dtype=complex)
        assert not frames.atStop(z, stopRows(5)).any()
        z = np.array([a, a, a, np.nan, a], dtype=complex)
        assert frames.atStop(z, stopRows(5)).tolist() == [True, True, True, False, False]

    def testNanStopFrameIgnored(self):
        z = np.array([np.nan, 0, 5, 10], dtype=complex)
        assert not frames.atStop(z, stopRows(4, stops=[0])).any()

    def testCreepingNeverFlagged(self):
        """An arm creeping 21 um per move spans 42 um over REST_FRAMES and is never flagged."""
        z = circleRun(np.arange(100) * np.rad2deg(0.021 / 3.0))
        assert not frames.atStop(z, stopRows(100)).any()

    def testCreepingWithNoise(self):
        """With noise the 42 um a creeping arm spans over REST_FRAMES can read under STOP_MM:
        at 21 um per move ~10% of its frames are flagged at 5 um per-axis noise (~22% at 7 um,
        none from 30 um per move); the rest still give it a fit, partialArc."""
        rng = np.random.default_rng(15)
        z = circleRun(np.arange(160) * np.rad2deg(0.021 / 3.0))
        z = z + rng.normal(scale=0.005, size=160) + 1j * rng.normal(scale=0.005, size=160)
        assert frames.atStop(z, stopRows(160)).mean() < 0.25
        out = theta.thetaCentres(assignedFrame(np.arange(160), z), rolesOf(np.arange(160)), [1])
        assert out.outcome.iloc[0] == 'partialArc'

    def testDeflectedLimitFrames(self):
        """Begin and end frames off the fast limit moves, deflected differently (60 um) from the
        frames resting at the same stops after slow moves: all of them are flagged, the sweep
        between is not."""
        ccwRest = np.full(5, circleRun(0, radius=3.03))
        cwRest = np.full(5, circleRun(380, radius=2.975))
        z = np.r_[circleRun(0, radius=3.09), circleRun(np.arange(1, 37) * 10), cwRest,
                  circleRun(380, radius=2.93), circleRun(380 - np.arange(1, 37) * 10), ccwRest]
        isStop = stopRows(len(z), stops=[0, 42])
        flags = frames.atStop(z, isStop)
        expected = np.r_[True, np.zeros(36, bool), np.ones(5, bool), True, np.zeros(36, bool), np.ones(5, bool)]
        assert (flags == expected).all()

    def testArguments(self):
        z = np.r_[circleRun(0), np.full(2, circleRun(60)), circleRun(90)]
        assert frames.atStop(z, stopRows(4), restFrames=2).tolist() == [False, True, True, False]
        z = np.array([0, 0.04, 0.08], dtype=complex)
        assert not frames.atStop(z, stopRows(3)).any()
        assert frames.atStop(z, stopRows(3), stopMm=0.1).all()

    @pytest.mark.parametrize('n', [0, 1, 2])
    def testDegenerate(self, n):
        assert frames.atStop(np.zeros(n, dtype=complex), stopRows(n)).tolist() == [False] * n

    def testAllNan(self):
        assert not frames.atStop(np.full(5, np.nan + 0j), stopRows(5, stops=[0, 4])).any()


# ------------------------------------------------------------------------------------------------
# thetaCentres


class TestThetaCentres:

    def testCountsAndFit(self):
        """nSingle / nSeveral / nNone count frames; the fit uses single-spot frames only."""
        z = 5 + 5j + circleRun(np.linspace(0, 380, num=25))
        single = assignedFrame(np.arange(25), z)
        several = assignedFrame([25, 25, 26, 26], [5 + 5j, 6 + 5j, 5 + 6j, 7 + 7j], nInFrame=2)
        out = theta.thetaCentres(pd.concat([single, several], ignore_index=True), rolesOf(np.arange(30)), [1])
        row = out.set_index('cobraId').loc[1]
        assert (row.nSingle, row.nSeveral, row.nNone, row.nStop, row.nUsed) == (25, 2, 3, 0, 25)
        assert row.xc == pytest.approx(5) and row.yc == pytest.approx(5)
        assert row.radius == pytest.approx(3) and row.rmsUm < 1e-6
        assert row.arcDeg == pytest.approx(360 - 380 / 24)
        assert row.outcome == 'ok' and row.ok

    def testStopFramesLeftOut(self):
        """30 frames resting at the CCW stop 90 um outward and 30 at the CW stop 25 um inward
        count in nStop and stay out of the fit, whose centre and radius are then exact."""
        a = np.linspace(0, 380, num=42)
        z = np.r_[np.full(30, circleRun(0, radius=3.09)), circleRun(a[1:-1]), np.full(30, circleRun(380, radius=2.975))]
        n = len(z)
        out = theta.thetaCentres(assignedFrame(np.arange(n), z), rolesOf(np.arange(n), begin=0, end=70), [1]).iloc[0]
        assert (out.nStop, out.nUsed) == (60, 40)
        assert abs(out.xc + 1j * out.yc) < 1e-7 and out.radius == pytest.approx(3.0, abs=1e-7)

    def testRestingWithoutStopFrameSpot(self):
        """The CW resting run is left out by the run rule even when the end frame gave the cobra
        no single spot."""
        a = np.linspace(0, 380, num=42)
        z = np.r_[circleRun(a[:-1]), np.full(30, circleRun(380, radius=2.975))]
        n = len(z)
        spots = assignedFrame(np.arange(n), z).drop(index=41)
        out = theta.thetaCentres(spots, rolesOf(np.arange(n), begin=0, end=41), [1]).iloc[0]
        assert out.nStop == 29 + 1 and out.nUsed == 40
        assert abs(out.xc + 1j * out.yc) < 1e-7

    def testFramesAlignedOnRoles(self):
        """Spots given in any order and frames with several spots (NaN in the sequence) do not
        make a run."""
        a = circleRun(60)
        spots = pd.concat([assignedFrame([4, 0, 3], [a, a, a]),
                           assignedFrame([1, 1], [a, a + 1], nInFrame=2)], ignore_index=True)
        out = theta.thetaCentres(spots, rolesOf(np.arange(5)), [1]).iloc[0]
        assert out.nStop == 0
        spots = assignedFrame([2, 0, 1], [a, a, a])
        assert theta.thetaCentres(spots, rolesOf(np.arange(5)), [1]).nStop.iloc[0] == 3

    def testColumns(self):
        out = theta.thetaCentres(assignedFrame(np.arange(25), circleRun(np.linspace(0, 340, num=25))),
                                 rolesOf(np.arange(30)), [1])
        assert list(out.columns) == OUTPUT_COLUMNS
        assert out.ok.dtype == bool
        assert set(out.outcome) <= set(theta.OUTCOMES)

    @pytest.mark.parametrize('assigned, moved', [
        pytest.param(assignedFrame([], []), [1, 2], id='noSpots'),
        pytest.param(assignedFrame([], []), [], id='nothingMoved'),
        pytest.param(assignedFrame(np.arange(5), np.exp(1j * np.arange(5))), [1], id='noFit'),
    ])
    def testStableColumns(self, assigned, moved):
        out = theta.thetaCentres(assigned, rolesOf(np.arange(10)), moved)
        assert list(out.columns) == OUTPUT_COLUMNS
        assert len(out) == len(moved) and not out.ok.any()

    def testEveryMovedCobraHasARow(self):
        """In `moved` order; a cobra without spots has nNone = nFrames, no fit and outcome
        noMovingSpot; spots of cobras not in `moved` are ignored."""
        z = circleRun(np.linspace(0, 340, num=25))
        a = pd.concat([assignedFrame(np.arange(25), z, cobra=7),
                       assignedFrame(np.arange(25), 20 + z, cobra=99)], ignore_index=True)
        out = theta.thetaCentres(a, rolesOf(np.arange(30)), [5, 7, 3])
        assert out.cobraId.tolist() == [5, 7, 3]
        none = out.set_index('cobraId').loc[[5, 3]]
        assert (none.nNone == 30).all() and (none.nSingle == 0).all() and (none.nSeveral == 0).all()
        assert none.xc.isna().all() and (none.outcome == 'noMovingSpot').all() and not none.ok.any()
        assert out.set_index('cobraId').loc[7, 'ok']

    def testBelowMinPointsNoFit(self):
        n = circles.MIN_POINTS - 1
        z = circleRun(np.linspace(0, 340, num=n))
        out = theta.thetaCentres(assignedFrame(np.arange(n), z), rolesOf(np.arange(30)), [1]).set_index('cobraId')
        assert (out.loc[1, 'nSingle'], out.loc[1, 'nNone']) == (n, 30 - n)
        assert np.isnan(out.loc[1, 'xc']) and out.loc[1, 'outcome'] == 'fewPoints'

    def testAtMinPointsFit(self):
        n = circles.MIN_POINTS
        z = circleRun(np.linspace(0, 340, num=n))
        out = theta.thetaCentres(assignedFrame(np.arange(n), z), rolesOf(np.arange(30)), [1])
        assert out.radius.iloc[0] == pytest.approx(3) and out.ok.iloc[0]

    @pytest.mark.parametrize('arcDeg, radius, outcome', [
        (theta.MIN_ARC_DEG + 1, 3.0, 'ok'),
        (theta.MIN_ARC_DEG - 1, 3.0, 'partialArc'),
        (200, 3.0, 'partialArc'),
        (360, theta.RADIUS_MM[0] - 0.05, 'radiusOff'),
        (360, theta.RADIUS_MM[0] + 0.05, 'ok'),
        (360, theta.RADIUS_MM[1] - 0.05, 'ok'),
        (360, theta.RADIUS_MM[1] + 0.05, 'radiusOff'),
        (200, theta.RADIUS_MM[1] + 0.5, 'radiusOff'),
    ])
    def testOutcomeOfFits(self, arcDeg, radius, outcome):
        """radiusOff takes precedence over partialArc; ok is outcome == 'ok'."""
        a = np.linspace(0, arcDeg, num=40, endpoint=arcDeg < 360)
        out = theta.thetaCentres(assignedFrame(np.arange(40), circleRun(a, radius=radius)), rolesOf(np.arange(40)), [1])
        assert np.isfinite(out.xc.iloc[0])
        assert out.outcome.iloc[0] == outcome and out.ok.iloc[0] == (outcome == 'ok')

    def testOutcomeWithoutFit(self):
        """noMovingSpot without any moving spot; fewPoints with spots but no fit, be they in
        frames with several spots, too few, or all at rest."""
        several = assignedFrame(np.repeat(np.arange(30), 2), circleRun(np.arange(60) * 6), nInFrame=2)
        few = assignedFrame(np.arange(5), circleRun(np.arange(5) * 30))
        resting = assignedFrame(np.arange(30), np.full(30, circleRun(0)))
        a = pd.concat([several.assign(cobra=2), few.assign(cobra=3), resting.assign(cobra=4)], ignore_index=True)
        out = theta.thetaCentres(a, rolesOf(np.arange(30)), [1, 2, 3, 4]).set_index('cobraId')
        assert out.outcome.tolist() == ['noMovingSpot', 'fewPoints', 'fewPoints', 'fewPoints']
        assert out.loc[4, 'nStop'] == 30

    def testNoMotionShare(self):
        """noMovingSpot below NO_MOTION_SHARE of the frames with a moving spot, fewPoints from it."""
        nFrames = 168
        threshold = int(np.ceil(theta.NO_MOTION_SHARE * nFrames))
        a = pd.concat([assignedFrame(np.arange(threshold - 1) * 7, circleRun(np.arange(threshold - 1) * 40), cobra=1),
                       assignedFrame(np.arange(threshold) * 7, circleRun(np.arange(threshold) * 40), cobra=2)],
                      ignore_index=True)
        out = theta.thetaCentres(a, rolesOf(np.arange(nFrames)), [1, 2])
        assert out.outcome.tolist() == ['noMovingSpot', 'fewPoints']

    @pytest.mark.parametrize('reach, outcome', [
        (pd.Series({1: 2.85}), 'radiusOff'),
        (pd.Series({1: 2.95}), 'ok'),
        (pd.Series({2: 1.0}), 'ok'),
        (pd.Series({1: np.nan}), 'ok'),
    ])
    def testReach(self, reach, outcome):
        """A radius over the cobra's reach + REACH_MARGIN_MM is off; no reach, no check."""
        z = circleRun(np.linspace(0, 340, num=30), radius=3.0)
        out = theta.thetaCentres(assignedFrame(np.arange(30), z), rolesOf(np.arange(30)), [1], reach=reach)
        assert out.outcome.iloc[0] == outcome

    def testStillClusterNotOk(self):
        """A noise cluster (a stuck cobra or a still spot not masked) is never an ok fit."""
        rng = np.random.default_rng(14)
        for noise in [0.003, 0.007, 0.02]:
            z = 3 + rng.normal(scale=noise, size=40) + 1j * rng.normal(scale=noise, size=40)
            out = theta.thetaCentres(assignedFrame(np.arange(40), z), rolesOf(np.arange(168)), [1])
            assert not out.ok.iloc[0]

    def testCreepingCobraIsPartialArc(self):
        """A cobra creeping 21 um (0.4 deg at 3 mm) per move over 16 deg is fitted, not taken
        for resting: partialArc."""
        z = circleRun(np.arange(40) * 0.4)
        out = theta.thetaCentres(assignedFrame(np.arange(40), z), rolesOf(np.arange(40)), [1])
        assert out.nStop.iloc[0] == 0 and out.outcome.iloc[0] == 'partialArc'


# ------------------------------------------------------------------------------------------------
# pipeline against truth

SEEDS = range(5)


def stopFlags(scan, assigned, cobraId):
    """The cobra's single-spot rows and `frames.atStop` of each, as thetaCentres computes it."""
    single = assigned[(assigned.cobra == cobraId) & (assigned.nInFrame == 1)]
    roles = scan.roles
    seq = pd.Series((single.x + 1j * single.y).to_numpy(), index=single.frame.to_numpy()).reindex(roles.frame)
    flags = frames.atStop(seq.to_numpy(dtype=complex), roles.role.isin(['begin', 'end']).to_numpy())
    return single, pd.Series(flags, index=roles.frame.to_numpy()).reindex(single.frame).to_numpy()


def singleOffStop(scan, assigned, cobraId):
    """The cobra's single-spot rows not at a stop (as thetaCentres fits them)."""
    single, stop = stopFlags(scan, assigned, cobraId)
    return single[~stop]


class TestPipeline:

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testMovingSpotsNeverMasked(self, seed, noise):
        """No spot of a moving cobra is masked, resting at its stops included, except those of
        a cobra resting at one stop for more than STILL_SHARE of the frames, and of it only the
        spots at that stop.  Spots touching a still fibre (a physical collision the generator
        allows) are left out."""
        scan, spots, still, _, _ = pipelineOf(seed=seed, noise=noise)
        truth = scan.spotTruth.loc[spots.index]
        moving = truth.role.eq('moving').to_numpy() & ~collidesWithStill(scan, spots)
        kind = truth.cobra.map(scan.cobras.kind).to_numpy()
        assert not still[moving & (kind != 'dwell')].any()
        zt = np.round((truth.xTrue + 1j * truth.yTrue).to_numpy(), decimals=9)
        for cobraId in scan.cobras.index[scan.cobras.kind == 'dwell']:
            mine = (truth.cobra == cobraId).to_numpy()
            values, counts = np.unique(zt[mine], return_counts=True)
            atStop = mine & (zt == values[counts.argmax()])
            core = measurementError(scan, spots) < CORE_ERROR_MM
            assert still[atStop & core].all() and not still[mine & ~atStop].any()

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testEverySpotGivenItsCobra(self, seed, noise):
        """Each assigned moving spot is given its own cobra; every unmasked moving spot is
        assigned; still spots assigned are only heavy-tail ones; no row is duplicated."""
        scan, spots, still, assigned, _ = pipelineOf(seed=seed, noise=noise)
        truth = scan.spotTruth.loc[assigned.index]
        assert assigned.index.is_unique
        moving = truth.role == 'moving'
        assert (assigned.cobra[moving] == truth.cobra[moving]).all()
        leaked = truth.role.isin(['still', 'fiducial']).to_numpy()
        assert (measurementError(scan, assigned)[leaked] >= CORE_ERROR_MM).all()
        unmasked = spots.index[~still]
        expected = unmasked[scan.spotTruth.role.loc[unmasked] == 'moving']
        assert set(expected) <= set(assigned.index)

    @pytest.mark.parametrize('seed', SEEDS)
    def testRowsAndCounts(self, seed):
        """A row per moved cobra, counts adding up to nFrames, nStop within nSingle."""
        scan, _, _, _, fits = pipelineOf(seed=seed, noise=0.005)
        assert sorted(fits.cobraId) == sorted(scan.moved.index)
        assert ((fits.nSingle + fits.nSeveral + fits.nNone) == scan.nFrames).all()
        assert (fits.nStop <= fits.nSingle).all()
        assert fits.nSeveral.sum() < 0.05 * len(fits) * scan.nFrames

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testStopFramesFound(self, seed, noise):
        """For normal cobras (moves of ~100-500 um): every frame atStop flags rests at a stop or
        is within 2 STOP_MM of one (the move arriving there can be short, and the first turn
        passes 20-30 um inside the CW stop position), and at least 95% of the single-spot frames
        resting at a stop are flagged."""
        scan, _, _, assigned, _ = pipelineOf(seed=seed, noise=noise)
        flaggedNearStop, found, total = [], 0, 0
        for cobraId in scan.cobras.index[scan.cobras.kind == 'normal']:
            single, flags = stopFlags(scan, assigned, cobraId)
            t = scan.spotTruth.loc[single.index]
            stop = t.stop.to_numpy() != ''
            zt = (t.xTrue + 1j * t.yTrue).to_numpy()
            nearStop = np.abs(zt[:, None] - np.unique(zt[stop])[None, :]).min(axis=1) < 2 * frames.STOP_MM
            flaggedNearStop.append(nearStop[flags].all())
            found += (flags & stop).sum()
            total += stop.sum()
        assert all(flaggedNearStop)
        assert found >= 0.95 * total

    def testCentresUnbiasedByStopDeflection(self):
        """The arm deflected at the stops (CCW 80-100 um out, CW 20-30 um in) does not bias the
        centres: over the normal cobras of 5 seeds x 3 noises the mean centre error along the
        CW and CCW stop directions and the mean radius error are within 4 standard errors of
        zero and under 0.5 um.  Control: fitting every single-spot frame, stops included, moves
        the centre ~8 um away from the CW stop."""
        rows = []
        for noise in NOISES:
            for seed in SEEDS:
                scan, _, _, assigned, fits = pipelineOf(seed=seed, noise=noise)
                fits = fits.set_index('cobraId')
                for cobraId, truth in scan.cobras[scan.cobras.kind == 'normal'].iterrows():
                    fit = fits.loc[cobraId]
                    single = assigned[(assigned.cobra == cobraId) & (assigned.nInFrame == 1)]
                    t = scan.spotTruth.loc[single.index]
                    axis = truth.xAxis + 1j * truth.yAxis
                    cw = np.exp(1j * t.angle[t.stop == 'cw'].iloc[0])
                    ccw = np.exp(1j * t.angle[t.stop == 'ccw'].iloc[0])
                    err = fit.xc + 1j * fit.yc - axis
                    every = circles.fitCircle((single.x + 1j * single.y).to_numpy())[0] - axis
                    rows.append(dict(cw=(err * np.conj(cw)).real, ccw=(err * np.conj(ccw)).real,
                                     radius=fit.radius - truth.radius, cwEvery=(every * np.conj(cw)).real))
        d = 1e3 * pd.DataFrame(rows)
        for column in ['cw', 'ccw', 'radius']:
            assert abs(d[column].mean()) < min(4 * d[column].sem(), 0.5), column
        assert d.cwEvery.mean() < -5

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testOutcomeByKind(self, seed, noise):
        """Normal cobras are ok; a partial cobra is ok or partialArc as the true arc of its
        frames off the stops is over or under MIN_ARC_DEG (by 10 deg); stuck cobras are
        noMovingSpot; slow cobras (6-24 um per move, below what the run rule tells from rest)
        are fewPoints or partialArc, never ok."""
        scan, _, _, assigned, fits = pipelineOf(seed=seed, noise=noise)
        fits = fits.set_index('cobraId')
        kind = scan.cobras.kind
        assert (fits.outcome[kind.index[kind == 'normal']] == 'ok').all()
        assert (fits.outcome[kind.index[kind == 'stuck']] == 'noMovingSpot').all()
        assert fits.outcome[kind.index[kind == 'slow']].isin(['fewPoints', 'partialArc']).all()
        assert (fits.ok == (fits.outcome == 'ok')).all()
        for cobraId in kind.index[kind == 'partial']:
            angles = scan.spotTruth.angle.loc[singleOffStop(scan, assigned, cobraId).index].dropna()
            arc = circles.arcCovered(np.exp(1j * angles.to_numpy()), 0j)
            if abs(arc - theta.MIN_ARC_DEG) > 10:
                assert fits.outcome[cobraId] == ('ok' if arc > theta.MIN_ARC_DEG else 'partialArc')

    @pytest.mark.parametrize('seed', SEEDS)
    def testStuckAndDwell(self, seed):
        """A stuck cobra has a row, nearly all frames none, and no ok fit; a dwelling cobra's
        frames at its stop count as none (masked as still).  Whether its ~20 moving frames
        make MIN_POINTS after clipping depends on spurious and heavy-tail spots; when ok, its
        accuracy is checked by testCentresRecovered."""
        scan, _, _, _, fits = pipelineOf(seed=seed, noise=0.005)
        fits = fits.set_index('cobraId')
        for cobraId, truth in scan.cobras[scan.cobras.kind.isin(['stuck', 'dwell'])].iterrows():
            row = fits.loc[cobraId]
            assert row.nNone >= (truth.maxDwell - 0.05) * scan.nFrames
            if truth.kind == 'stuck':
                assert not row.ok

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testCentresRecovered(self, seed, noise):
        """Every ok fit is within the linearised covariance of a fit to its single-spot frames
        off the stops, with the fit's own rms as per-axis noise (the clipped heavy tail inflates
        it over the core sigma): Mahalanobis^2 < chi2_3 at 1e-6.  And within 10 um of the true
        axis: ~8 sigma for ~100 points at 9 um rms."""
        scan, _, _, assigned, fits = pipelineOf(seed=seed, noise=noise)
        fits = fits[fits.ok].set_index('cobraId')
        for cobraId, fit in fits.iterrows():
            truth = scan.cobras.loc[cobraId]
            used = singleOffStop(scan, assigned, cobraId)
            angles = scan.spotTruth.angle.loc[used.index].dropna().to_numpy()
            assert mahalanobis2(fit, truth, angles, 1e-3 * fit.rmsUm) < CHI2_3, cobraId
            assert np.hypot(fit.xc - truth.xAxis, fit.yc - truth.yAxis) < 0.010, cobraId
            assert abs(fit.radius - truth.radius) < 0.010, cobraId

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testNoFitIsWildlyWrong(self, seed, noise):
        """Any finite fit, ok or not, of a cobra that moved at least 90 deg is within 30 um."""
        scan, _, _, _, fits = pipelineOf(seed=seed, noise=noise)
        j = fits.set_index('cobraId').join(scan.cobras, rsuffix='True').dropna(subset=['xc'])
        j = j[j.kind.isin(['normal', 'partial', 'dwell'])]
        assert (np.hypot(j.xc - j.xAxis, j.yc - j.yAxis) < 0.030).all()

    def testIntermittentStillFibreDoesNotDisturbFits(self):
        scan, _, _, _, fits = pipelineOf(seed=0, nIntermittent=3, intermittentShare=0.55, dropout=0.0)
        ok = fits.set_index('cobraId').ok
        assert ok[scan.cobras.index[scan.cobras.kind == 'normal']].all()
