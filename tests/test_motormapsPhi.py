"""Tests of ics.cobraCharmer.motormaps phi (anchors, track, phiCircles) and identify.onCircles,
each against its contract and, on synthetic phi scans (motormapsSynthetic.makePhiScan), against
the truth: every cobra anchored, followed, fitted and given its own spots although its arc
reaches into its neighbours' patrol regions.

Tests marked xfail(strict=True) document a defect or contract gap: they state the behaviour
production code should have, and fail on the current modules.
"""
import functools

import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer.motormaps import identify, phi
import motormapsSynthetic as synthetic

NOISES = [0.0024, 0.005, 0.007]
SEEDS = range(4)
CLEAN = dict(deflection=(0.0, 0.0), dropout=0.0, nanRate=0.0, fiducialEvery=0)
"""Phi scan options without the effects the tests below isolate (fiducials within reach
of a fibre: removing them by nearFiducial leaves gaps in its track)."""


@functools.lru_cache(maxsize=None)
def phiScanOf(**kwargs):
    return synthetic.makePhiScan(config=synthetic.PhiScanConfig(**kwargs))


@functools.lru_cache(maxsize=None)
def phiPipelineOf(removeFiducials=True, **kwargs):
    """The scan, its spots by frame (fiducials removed with identify.nearFiducial unless asked
    not to), the index in scan.spots of each frame's spots, and phiCircles' fits."""
    scan = phiScanOf(**kwargs)
    byFrame, index = scan.byFrame()
    if removeFiducials and scan.config.fiducialEvery:
        fiducials = synthetic.triangleCentroids(scan.config.nSide)[::scan.config.fiducialEvery]
        for f, z in byFrame.items():
            keep = ~identify.nearFiducial(pd.DataFrame(dict(x=z.real, y=z.imag)), fiducials)
            byFrame[f], index[f] = z[keep], index[f][keep]
    fits = phi.phiCircles(byFrame, scan.roles, scan.centres, scan.cobras.l2)
    return scan, byFrame, index, fits


def truthOf(scan, index, frame, z, spots):
    """spotTruth rows of the spots `z` (complex, all from `frame`)."""
    rows = [index[frame][np.flatnonzero(spots == s)[0]] for s in z]
    return scan.spotTruth.loc[rows]


def fitsWithTruth(scan, fits):
    j = fits.set_index('cobraId').join(scan.cobras)
    return j.assign(dUm=1e3 * np.hypot(j.xc - j.xElbow, j.yc - j.yElbow), drUm=1e3 * (j.radius - j.l2))


def ownSpotsComplete(scan, cobraId, roles):
    """True if the cobra has a finite spot in every frame of `roles` (begin and forward)."""
    s = synthetic.measured(scan)
    t = scan.spotTruth.loc[s.index]
    return set(roles) <= set(s.frame[t.cobra == cobraId])


# ------------------------------------------------------------------------------------------------
# synthetic phi scans


class TestPhiSynthetic:

    def testGeometry(self):
        """Folded begin frame within 0.15-0.6 mm of the theta axis, the fibre on a circle of
        radius L2 around the elbow at L1, sweeping ~185 deg in 41 moves per leg."""
        scan = phiScanOf(seed=0, **CLEAN)
        assert scan.nFrames == 84
        truth = scan.spotTruth[scan.spotTruth.role == 'moving']
        for cobraId, t in truth.groupby('cobra'):
            c = scan.cobras.loc[cobraId]
            z = (t.xTrue + 1j * t.yTrue).to_numpy()
            assert np.allclose(np.abs(z - (c.xElbow + 1j * c.yElbow)), c.l2)
            assert abs(c.xElbow + 1j * c.yElbow - (c.xAxis + 1j * c.yAxis)) == pytest.approx(c.l1)
            assert 0.15 <= abs(z[0] - (c.xAxis + 1j * c.yAxis)) <= 0.6
        sweep = np.rad2deg(truth[truth.cobra.map(scan.cobras.kind) == 'normal'].groupby('cobra').angle.max())
        assert sweep.between(180, 190).all()

    def testArcsReachNeighbours(self):
        """Every normal cobra's arc comes within L1 + L2 of a neighbour's centre (patrol regions
        overlap): the nearest centre is no guide to whose spot it is."""
        scan = phiScanOf(seed=0, **CLEAN)
        truth = scan.spotTruth[scan.spotTruth.role == 'moving']
        c = scan.centres.to_numpy()
        intruding = []
        for cobraId, t in truth.groupby('cobra'):
            z = (t.xTrue + 1j * t.yTrue).to_numpy()
            d = np.abs(z[:, None] - c[None, :])
            d[:, scan.centres.index.get_loc(cobraId)] = np.inf
            intruding.append((d.min(axis=1) < scan.cobras.l1.loc[cobraId] + scan.cobras.l2.loc[cobraId]).any())
        assert np.mean(intruding) > 0.9


# ------------------------------------------------------------------------------------------------
# anchors


class TestAnchors:

    centres = pd.Series([0j, 8 + 0j, 4 + 7j], index=[11, 22, 33])

    def testMutualNearest(self):
        z = np.array([8.3 + 0.2j, 9.5j, 0.4 + 0j, 4 + 6.2j])
        assert phi.anchors(z, self.centres).tolist() == [2, 0, 3]

    def testTooFar(self):
        z = np.array([phi.ANCHOR_MM * 1.01 + 0j, 8 + 0.5j])
        assert phi.anchors(z, self.centres).tolist() == [-1, 1, -1]
        assert phi.anchors(z, self.centres, maxDist=1.1).tolist() == [0, 1, -1]

    def testSpotNearerAnotherCentre(self):
        """A cobra whose nearest spot is nearer another cobra's centre has none."""
        z = np.array([3.9 + 0j, 4.5 + 0j])
        assert phi.anchors(z, self.centres, maxDist=5).tolist() == [0, 1, -1]
        z = np.array([4.5 + 0j])
        assert phi.anchors(z, self.centres, maxDist=5).tolist() == [-1, 0, -1]

    def testEmpty(self):
        assert phi.anchors(np.array([], dtype=complex), self.centres).tolist() == [-1, -1, -1]
        assert phi.anchors(np.array([1 + 0j]), pd.Series([], dtype=complex)).empty

    def testIndexedByCobra(self):
        out = phi.anchors(np.array([0.1 + 0j]), self.centres)
        assert out.index.tolist() == [11, 22, 33] and out[11] == 0


# ------------------------------------------------------------------------------------------------
# track


def line(start, step, n):
    return start + step * np.arange(n)


class TestTrack:

    def testConstantVelocity(self):
        path = line(0j, 0.2 + 0j, 10)
        out = phi.track(lambda f: np.array([path[f]]), range(1, 10), np.array([path[0]]))
        assert np.allclose(out[0], path[1:])

    @pytest.mark.parametrize('first, found', [(1.4, True), (1.6, False)])
    def testFirstGate(self, first, found):
        z = {1: np.array([first + 0j]), 2: np.array([first + 0.2 + 0j])}
        out = phi.track(lambda f: z[f], [1, 2], np.array([0j]))
        assert np.isfinite(out[0, 0]) == found

    @pytest.mark.parametrize('miss, found', [(0.55, True), (0.65, False)])
    def testGate(self, miss, found):
        """After the first move the gate is GATE_MM around last position + last move."""
        z = {1: np.array([0.3 + 0j]), 2: np.array([0.6 + 1j * miss])}
        out = phi.track(lambda f: z[f], [1, 2], np.array([0j]))
        assert np.isfinite(out[0, 1]) == found

    def testJointAssignment(self):
        """Two fibres whose gates overlap get the spots that minimise the total squared
        distance, not each its own nearest."""
        start = np.array([0j, 1 + 0j])
        z = {1: np.array([0.55 + 0j, 1.6 + 0j])}
        out = phi.track(lambda f: z[f], [1], start)
        assert out[:, 0].tolist() == [0.55 + 0j, 1.6 + 0j]

    def testParallelFibresKeepTheirOwn(self):
        """Many fibres 0.8 mm apart moving the same way, spots shuffled each frame."""
        rng = np.random.default_rng(1)
        starts = 0.8 * np.arange(20) + 0j
        paths = starts[:, None] + line(0j, 0.25 + 0.1j, 15)[None, :]
        frame = {f: rng.permutation(paths[:, f]) for f in range(1, 15)}
        out = phi.track(lambda f: frame[f], range(1, 15), starts)
        assert np.allclose(out, paths[:, 1:])

    def testSpuriousFartherThanOwn(self):
        path = line(0j, 0.2 + 0j, 6)
        z = {f: np.array([path[f] + 0.3j, path[f]]) for f in range(1, 6)}
        out = phi.track(lambda f: z[f], range(1, 6), np.array([0j]))
        assert np.allclose(out[0], path[1:])

    def testNanStartNotFollowed(self):
        out = phi.track(lambda f: np.array([0.2 * f + 0j]), [1, 2], np.array([np.nan + 0j, 0j]))
        assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()

    def testEmptyFrameKeepsLastPosition(self):
        """A frame without spots leaves NaN; the fibre is picked up next frame where its last
        move, carried over the missed frame, predicts it."""
        path = line(0j, 0.25 + 0j, 6)
        z = {f: (np.array([path[f]]) if f != 3 else np.array([], dtype=complex)) for f in range(1, 6)}
        out = phi.track(lambda f: z[f], range(1, 6), np.array([path[0]]))
        assert np.isnan(out[0, 2]) and np.allclose(out[0, [0, 1, 3, 4]], path[[1, 2, 4, 5]])

    def testShape(self):
        out = phi.track(lambda f: np.array([], dtype=complex), [5, 6, 7], np.array([0j, 1j]))
        assert out.shape == (2, 3) and np.isnan(out).all()

    def testRecoversAfterMissedFrame(self):
        path = line(0j, 0.35 + 0j, 10)
        z = {f: (np.array([path[f]]) if f != 3 else np.array([5j])) for f in range(1, 10)}
        out = phi.track(lambda f: z[f], range(1, 10), np.array([path[0]]))
        assert np.allclose(out[0, 3:], path[4:])

    def testNotCapturedByStillSpot(self):
        path = line(0j, 0.2 + 0j, 10)
        still = 1.0 + 0.3j
        z = {f: (np.array([still, path[f]]) if f != 5 else np.array([still])) for f in range(1, 10)}
        out = phi.track(lambda f: z[f], range(1, 10), np.array([path[0]]))
        assert np.allclose(out[0, 5:], path[6:])


# ------------------------------------------------------------------------------------------------
# onCircles


class TestOnCircles:

    fits = pd.DataFrame(dict(cobraId=[1, 2], xc=[0.0, 10.0], yc=[0.0, 0.0], radius=[3.0, 2.0]))

    @pytest.mark.parametrize('resid, taken', [(0.149, True), (0.151, False), (-0.149, True), (-0.151, False)])
    def testOnCircleThreshold(self, resid, taken):
        out = identify.onCircles({7: np.array([(3 + resid) * np.exp(0.5j)])}, self.fits)
        assert (len(out) == 1) == taken

    def testEachCobraItsCircle(self):
        z = np.array([3j, 12 + 0j, 0.1 + 0j, 5 + 0j])
        out = identify.onCircles({7: z}, self.fits).sort_values('cobra')
        assert out.cobra.tolist() == [1, 2] and out.frame.tolist() == [7, 7]
        assert np.allclose(out.x + 1j * out.y, [3j, 12]) and not out.ambiguous.any()

    def testTwoSpotsOnOneCircle(self):
        """The cobra gets the spot nearer its circle, flagged ambiguous."""
        out = identify.onCircles({7: np.array([3.1 + 0j, -3.02 + 0j])}, self.fits)
        assert len(out) == 1 and out.x.iloc[0] == -3.02 and out.ambiguous.iloc[0]

    def testSpotOnTwoCircles(self):
        fits = pd.DataFrame(dict(cobraId=[1, 2], xc=[0.0, 5.0], yc=[0.0, 0.0], radius=[3.0, 2.0]))
        out = identify.onCircles({7: np.array([3 + 0j])}, fits)
        assert sorted(out.cobra) == [1, 2] and out.ambiguous.all()

    def testFrames(self):
        byFrame = {f: np.array([3 * np.exp(1j * f), 10 + 2 * np.exp(-1j * f)]) for f in range(5)}
        out = identify.onCircles(byFrame, self.fits)
        assert sorted(zip(out.frame, out.cobra)) == [(f, c) for f in range(5) for c in (1, 2)]

    def testOnCircleArgument(self):
        out = identify.onCircles({7: np.array([3.2 + 0j])}, self.fits, onCircleMm=0.25)
        assert len(out) == 1

    @pytest.mark.parametrize('byFrame', [{}, {7: np.array([], dtype=complex)}, {7: np.array([50 + 0j])}])
    def testNothingTaken(self, byFrame):
        out = identify.onCircles(byFrame, self.fits)
        assert out.empty and list(out.columns) == ['frame', 'cobra', 'x', 'y', 'ambiguous']

    def testNoFits(self):
        out = identify.onCircles({7: np.array([3 + 0j])}, self.fits.iloc[:0])
        assert out.empty

    def testNanSpotSkipped(self):
        out = identify.onCircles({7: np.array([3 + 0j, np.nan + 0j])}, self.fits)
        assert len(out) == 1


# ------------------------------------------------------------------------------------------------
# phiCircles


class TestPhiCirclesUnit:

    def testOneCobra(self):
        """A folded begin spot near the centre, then 20 moves around the elbow."""
        elbow, l2 = 2.4 + 0j, 2.4
        phiAngle = np.deg2rad(170 - 9 * np.arange(21))
        z = elbow + l2 * np.exp(1j * phiAngle)
        frameIds = np.arange(44)
        roles = synthetic.scanRoles(frameIds)
        byFrame = {f: np.array([z[f]]) for f in range(21)}
        out = phi.phiCircles(byFrame, roles, pd.Series([0j], index=[5]), pd.Series({5: l2})).iloc[0]
        assert out.cobraId == 5 and out.nTracked == 20 and out.outcome == 'ok' and out.ok
        assert abs(out.xc + 1j * out.yc - elbow) < 1e-6 and out.radius == pytest.approx(l2)
        assert out.arcDeg == pytest.approx(171)  # the begin frame, at the CCW stop, is not fitted
        assert out.travelMm == pytest.approx(np.abs(z - z[0]).max())

    def testOutcomes(self):
        """noAnchor without a folded spot; lost when followed < MIN_TRACKED frames; radiusOff
        off L2 by > L2_TOLERANCE_MM; partialArc under MIN_ARC_DEG."""
        frameIds = np.arange(44)
        roles = synthetic.scanRoles(frameIds)
        centres = pd.Series([0j, 20 + 0j, 40 + 0j, 60 + 0j, 80 + 0j], index=[1, 2, 3, 4, 5])

        def arc(centre, degrees, n=21):
            return centre + 2.4 + 2.4 * np.exp(1j * np.deg2rad(170 - degrees * np.arange(n) / (n - 1)))

        paths = {1: arc(0, 180), 2: arc(20, 180)[:8], 3: arc(40, 180), 4: arc(60, 100), 5: arc(80, 180)}
        byFrame = {f: np.array([p[f] for c, p in paths.items() if f < len(p) and (c, f) != (1, 0)]) for f in range(21)}
        l2 = pd.Series({1: 2.4, 2: 2.4, 3: 2.0, 4: 2.4, 5: 2.4})
        out = phi.phiCircles(byFrame, roles, centres, l2).set_index('cobraId')
        assert out.outcome.tolist() == ['noAnchor', 'lost', 'radiusOff', 'partialArc', 'ok']
        assert (out.ok == (out.outcome == 'ok')).all()
        assert list(out.reset_index().columns) == ['cobraId', 'nTracked', 'travelMm', *phi.FIT_COLUMNS,
                                                   'outcome', 'ok']


class TestPhiPipeline:

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testCleanScan(self, seed, noise):
        """Without dropouts or stop deflection every normal cobra is anchored, followed through
        all 41 forward frames, and fitted within 15 um of its elbow and 10 um of L2: the frames
        resting at the stops are left out, leaving ~35 points over ~175 deg, along whose
        bisector the centre trades off against the radius (worst of 304 cobras at 7 um noise:
        12.7 um)."""
        scan, _, _, fits = phiPipelineOf(seed=seed, noise=noise, **CLEAN)
        j = fitsWithTruth(scan, fits)
        normal = j[j.kind == 'normal']
        assert (normal.outcome == 'ok').all() and (normal.nTracked == 41).all()
        assert (normal.dUm < 15).all() and (normal.drUm.abs() < 10).all()

    @pytest.mark.parametrize('seed', SEEDS)
    def testKinds(self, seed):
        """Dead cobras have no anchor; stuck ones are never ok; a partial cobra is ok or
        partialArc as the true arc of its forward frames is over or under MIN_ARC_DEG."""
        scan, _, _, fits = phiPipelineOf(seed=seed, **CLEAN)
        j = fitsWithTruth(scan, fits)
        assert (j.outcome[j.kind == 'dead'] == 'noAnchor').all()
        assert not j.ok[j.kind == 'stuck'].any()
        truth = scan.spotTruth[scan.spotTruth.role == 'moving']
        for cobraId in j.index[j.kind == 'partial']:
            arc = np.rad2deg(truth[truth.cobra == cobraId].angle.iloc[:42].max())
            if abs(arc - phi.MIN_ARC_DEG) > 10:
                assert j.outcome[cobraId] == ('ok' if arc > phi.MIN_ARC_DEG else 'partialArc')

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testAnchoredWhenBeginSeen(self, seed, noise):
        """With dropouts, NaN spots and spurious spots: a normal cobra is anchored exactly when
        its begin frame spot was measured, and on that spot."""
        scan, byFrame, index, fits = phiPipelineOf(seed=seed, noise=noise)
        begin = scan.frames[0]
        k = phi.anchors(byFrame[begin], scan.centres)
        t = scan.spotTruth.loc[index[begin]]
        for cobraId in scan.cobras.index[scan.cobras.kind == 'normal']:
            seen = (t.cobra == cobraId).any()
            assert (k[cobraId] >= 0) == seen
            if seen:
                assert t.cobra.iloc[k[cobraId]] == cobraId

    @pytest.mark.parametrize('noise', NOISES)
    @pytest.mark.parametrize('seed', SEEDS)
    def testOwnSpotsOnOwnCircle(self, seed, noise):
        """onCircles over every labelled frame with the ok fits: each spot taken unambiguously
        is the cobra's own, and each ok normal cobra gets at least 95% of its spots in byFrame."""
        scan, byFrame, index, fits = phiPipelineOf(seed=seed, noise=noise)
        ok = fits[fits.ok]
        taken = identify.onCircles(byFrame, ok)
        owner = []
        for r in taken.itertuples():
            owner.append(truthOf(scan, index, r.frame, [r.x + 1j * r.y], byFrame[r.frame]).cobra.iloc[0])
        taken = taken.assign(owner=owner)
        clear = taken[~taken.ambiguous]
        assert (clear.owner == clear.cobra).all()
        inFrames = np.concatenate([np.asarray(ix) for ix in index.values()])
        mine = scan.spotTruth.cobra.loc[inFrames].value_counts()
        normalOk = [c for c in ok.cobraId if scan.cobras.kind[c] == 'normal']
        got = clear[clear.owner == clear.cobra].groupby('cobra').size()
        assert (got.reindex(normalOk).fillna(0) >= 0.95 * mine.reindex(normalOk)).all()

    @pytest.mark.parametrize('seed', [0, 1, 2, 4])
    def testEveryAnchoredNormalCobraOk(self, seed):
        scan, byFrame, _, fits = phiPipelineOf(seed=seed, deflection=(0.0, 0.0))
        j = fitsWithTruth(scan, fits)
        normal = j[(j.kind == 'normal') & (j.outcome != 'noAnchor')]
        assert (normal.outcome == 'ok').all()

    @pytest.mark.parametrize('seed', [0, 1, 3])
    def testFiducialsLeftIn(self, seed):
        scan, _, _, fits = phiPipelineOf(removeFiducials=False, seed=seed, **{**CLEAN, 'fiducialEvery': 4})
        j = fitsWithTruth(scan, fits)
        assert (j.dUm[j.ok] < 10).all()

    def testUnbiasedByStopDeflection(self):
        rows = []
        for seed in SEEDS:
            scan, _, _, fits = phiPipelineOf(seed=seed, dropout=0.0, nanRate=0.0)
            j = fitsWithTruth(scan, fits)
            rows.append(j[j.ok & (j.kind == 'normal')][['dUm', 'drUm']])
        d = pd.concat(rows)
        assert abs(d.drUm.mean()) < max(4 * d.drUm.sem(), 1.0)
        assert d.dUm.median() < 4
