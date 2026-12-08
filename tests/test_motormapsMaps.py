"""Tests of ics.cobraCharmer.motormaps frames (unwrappedAngle, scanFrames) and maps (moves,
binSpeeds, observingRuns, stack, toModel, runDates), against their contracts and, from a
synthetic theta scan through identification, against the true angles and speeds.

Tests marked xfail(strict=True) document a defect or contract gap: they state the behaviour
production code should have, and fail on the current modules.
"""
import datetime
import functools
import types

import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer.motormaps import frames, identify, maps, theta
import motormapsSynthetic as synthetic

STEP_SIZE = 120


def circleRun(angleDeg, radius=3.0, centre=0j):
    return centre + radius * np.exp(1j * np.deg2rad(np.asarray(angleDeg, dtype=float)))


def takenOf(roles, z, cobra=1, ambiguous=None):
    """onCircles-shaped rows of one cobra: its spot `z` in each frame of `roles` (NaN: none)."""
    z = np.asarray(z, dtype=complex)
    ambiguous = np.zeros(len(z), dtype=bool) if ambiguous is None else np.asarray(ambiguous)
    keep = np.isfinite(z)
    return pd.DataFrame(dict(frame=roles.frame.to_numpy()[keep], cobra=cobra, x=z.real[keep], y=z.imag[keep],
                             ambiguous=ambiguous[keep]))


def fitsOf(cobra=1, centre=0j):
    return pd.DataFrame(dict(cobraId=[cobra], xc=[centre.real], yc=[centre.imag]))


def sweepAngles(nMoves, fwd, rev, rangeDeg=380.0):
    """Begin at 0, forward to `fwd` (deg) in nMoves equal moves, end at rangeDeg, reverse by
    `rev` (deg) in nMoves equal moves."""
    return np.r_[0, np.linspace(fwd / nMoves, fwd, nMoves), rangeDeg, rangeDeg - np.linspace(rev / nMoves, rev, nMoves)]


# ------------------------------------------------------------------------------------------------
# unwrappedAngle


class TestUnwrappedAngle:

    def testBeyondFullTurn(self):
        a = np.linspace(0, 380, num=77)
        assert np.allclose(frames.unwrappedAngle(circleRun(a + 40, centre=5 + 5j), 5 + 5j), a)

    def testClockwiseIsNegative(self):
        a = -np.linspace(0, 200, num=21)
        assert np.allclose(frames.unwrappedAngle(circleRun(a + 10), 0j), a)

    def testNanSkippedAndZeroAtFirstFinite(self):
        z = circleRun([0, 10, 20, 30, 40])
        z[[0, 2]] = np.nan
        out = frames.unwrappedAngle(z, 0j)
        assert np.isnan(out[[0, 2]]).all() and np.allclose(out[[1, 3, 4]], [0, 20, 30])

    def testAllNanAndEmpty(self):
        assert np.isnan(frames.unwrappedAngle(np.full(3, np.nan + 0j), 0j)).all()
        assert frames.unwrappedAngle(np.array([], dtype=complex), 0j).shape == (0,)


# ------------------------------------------------------------------------------------------------
# scanFrames


class TestScanFrames:

    nMoves = 10

    @property
    def roles(self):
        return synthetic.scanRoles(1000 + np.arange(2 * self.nMoves + 2))

    def table(self, z, **kwargs):
        return frames.scanFrames(self.roles, takenOf(self.roles, z, **kwargs), fitsOf(), STEP_SIZE)

    def testColumnsAndSteps(self):
        t = self.table(circleRun(sweepAngles(self.nMoves, 380, 380)))
        assert list(t.columns) == frames.COLUMNS and len(t) == 2 * self.nMoves + 2
        assert t.frame.tolist() == self.roles.frame.tolist() and (t.cobraId == 1).all()
        fwd, rev = t.role == 'forward', t.role == 'reverse'
        assert (t.steps[fwd] == STEP_SIZE).all() and (t.steps[rev] == -STEP_SIZE).all()
        assert t.steps[t.role.isin(['begin', 'end'])].isna().all()
        assert t.cumSteps[fwd].tolist() == [STEP_SIZE * (k + 1) for k in range(self.nMoves)]
        assert t.cumSteps[rev].tolist() == [-STEP_SIZE * (k + 1) for k in range(self.nMoves)]
        assert (t.cumSteps[t.role.isin(['begin', 'end'])] == 0).all()

    def testAnglesFromBegin(self):
        a = sweepAngles(self.nMoves, 380, 380)
        t = self.table(circleRun(a + 77))
        assert np.allclose(t.angle, a) and t.found.all() and not t.ambiguous.any()

    def testAtStopRows(self):
        a = sweepAngles(self.nMoves, 380, 380)
        t = self.table(circleRun(a))
        assert t.atStop.tolist() == frames.atStop(circleRun(a), t.role.isin(['begin', 'end']).to_numpy()).tolist()
        assert t.atStop[t.role.isin(['begin', 'end'])].all()

    def testNotFound(self):
        """A frame without a taken spot: found False, NaN position and angle; angles from the
        first frame found when the begin frame is not."""
        a = sweepAngles(self.nMoves, 380, 380)
        z = circleRun(a)
        z[[0, 5]] = np.nan
        t = self.table(z)
        assert t.found.tolist() == [i not in (0, 5) for i in range(len(a))]
        assert t.x[[0, 5]].isna().all() and t.angle[[0, 5]].isna().all()
        assert np.allclose(t.angle.drop([0, 5]), a[np.r_[1:5, 6:len(a)]] - a[1])

    def testCobraWithoutSpots(self):
        t = frames.scanFrames(self.roles, takenOf(self.roles, circleRun(np.zeros(22)), cobra=2), fitsOf(cobra=1),
                              STEP_SIZE)
        assert len(t) == 22 and not t.found.any() and t.angle.isna().all() and not t.atStop.any()

    def testSeveralCobrasAndNoFits(self):
        roles = self.roles
        taken = pd.concat([takenOf(roles, circleRun(sweepAngles(self.nMoves, 380, 380)), cobra=c) for c in (3, 4)])
        t = frames.scanFrames(roles, taken, pd.concat([fitsOf(cobra=4), fitsOf(cobra=3)]), STEP_SIZE)
        assert t.cobraId.tolist() == [4] * 22 + [3] * 22
        empty = frames.scanFrames(roles, taken, fitsOf().iloc[:0], STEP_SIZE)
        assert empty.empty and list(empty.columns) == frames.COLUMNS

    def testLimitMoveOver180(self):
        a = sweepAngles(self.nMoves, 150, 150)
        t = self.table(circleRun(a))
        assert np.allclose(t.angle, a)

    def testAmbiguousNotUsed(self):
        a = sweepAngles(self.nMoves, 380, 380)
        ambiguous = np.zeros(len(a), dtype=bool)
        ambiguous[5] = True
        t = self.table(circleRun(a), ambiguous=ambiguous)
        assert t.ambiguous[5] and not t.found[5]
        fwd = maps.moves(t).query('direction == "forward"')
        assert not ((fwd.start == a[4]) | (fwd.end == a[5])).any()


# ------------------------------------------------------------------------------------------------
# moves


def tableOf(angles, roles, found=None, atStop=None, cobraId=1):
    """A scanFrames-shaped table with given angles (deg), found and atStop flags."""
    n = len(roles)
    found = np.ones(n, dtype=bool) if found is None else np.asarray(found)
    atStop = np.zeros(n, dtype=bool) if atStop is None else np.asarray(atStop)
    steps = np.select([roles.role == 'forward', roles.role == 'reverse'], [STEP_SIZE, -STEP_SIZE], np.nan)
    return roles.assign(cobraId=cobraId, x=0.0, y=0.0, found=found, ambiguous=False, atStop=atStop,
                        angle=np.where(found, angles, np.nan), steps=steps,
                        cumSteps=np.where(roles.role.isin(['begin', 'end']), 0.0, (roles.k + 1) * steps))[frames.COLUMNS]


class TestMoves:

    nMoves = 6

    @property
    def roles(self):
        return synthetic.scanRoles(np.arange(2 * self.nMoves + 2))

    def testSweepMoves(self):
        """Begin and end frames rest at the stops, so the first move of each sweep is left out;
        each other consecutive pair of a sweep is one move."""
        a = sweepAngles(self.nMoves, 60, 60, rangeDeg=100)
        isStop = self.roles.role.isin(['begin', 'end']).to_numpy()
        m = maps.moves(tableOf(a, self.roles, atStop=isStop))
        assert list(m.columns) == ['cobraId', 'direction', 'start', 'end', 'steps', 'speed']
        assert m.direction.tolist() == ['forward'] * 5 + ['reverse'] * 5
        assert np.allclose(m.start[:5], a[1:6]) and np.allclose(m.end[:5], a[2:7])
        assert np.allclose(m.speed, 10 / STEP_SIZE) and (m.steps == STEP_SIZE).all()

    def testFirstMoveCountsWhenBeginNotAtStop(self):
        a = sweepAngles(self.nMoves, 60, 60, rangeDeg=100)
        m = maps.moves(tableOf(a, self.roles))
        assert len(m) == 2 * self.nMoves and m.start.iloc[0] == 0

    def testNotFoundAndAtStopBreak(self):
        a = sweepAngles(self.nMoves, 60, 60, rangeDeg=100)
        found = np.ones(len(a), dtype=bool)
        found[3] = False
        atStop = np.zeros(len(a), dtype=bool)
        atStop[10] = True
        m = maps.moves(tableOf(a, self.roles, found=found, atStop=atStop))
        assert len(m) == 2 * self.nMoves - 2 - 2
        assert not ((m.end == a[3]) | (m.start == a[3]) | (m.end == a[10]) | (m.start == a[10])).any()

    def testNoMoveAcrossSweeps(self):
        """No move from the last forward frame to the end frame (a limit move, not a sweep move)."""
        a = sweepAngles(self.nMoves, 60, 60, rangeDeg=100)
        m = maps.moves(tableOf(a, self.roles))
        assert not ((m.start == a[self.nMoves]) & (m.end == a[self.nMoves + 1])).any()

    def testSeveralCobras(self):
        a = sweepAngles(self.nMoves, 60, 60, rangeDeg=100)
        t = pd.concat([tableOf(a, self.roles, cobraId=7), tableOf(2 * a, self.roles, cobraId=3)])
        m = maps.moves(t)
        assert m.cobraId.unique().tolist() == [7, 3]
        assert np.allclose(m.speed[m.cobraId == 3], 2 * m.speed[m.cobraId == 7].to_numpy())

    def testEmpty(self):
        m = maps.moves(tableOf([], self.roles.iloc[:0]))
        assert m.empty and 'speed' in m.columns


# ------------------------------------------------------------------------------------------------
# binSpeeds


def movesOf(rows):
    m = pd.DataFrame(rows, columns=['direction', 'start', 'end', 'steps']).astype(dict(start=float, end=float, steps=float))
    return m.assign(cobraId=1, speed=(m.end - m.start).abs() / m.steps)


class TestBinSpeeds:

    def testOverlapWeighted(self):
        """A move spanning two bins counts in each by the angle it spends there."""
        m = movesOf([('forward', 5, 15, 100), ('forward', 12, 18, 100)])
        b = maps.binSpeeds(m, 10, 3).set_index(['direction', 'bin'])
        assert b.loc[('forward', 0), 'speed'] == pytest.approx(0.1) and b.loc[('forward', 0), 'cover'] == 5
        assert b.loc[('forward', 1), 'cover'] == pytest.approx(11)
        assert b.loc[('forward', 1), 'speed'] == pytest.approx((5 * 0.1 + 6 * 0.06) / 11)
        assert np.isnan(b.loc[('forward', 2), 'speed']) and b.loc[('forward', 2), 'cover'] == 0

    def testDirectionsSeparateAndReverseOrder(self):
        m = movesOf([('forward', 0, 10, 100), ('reverse', 20, 10, 50)])
        b = maps.binSpeeds(m, 10, 2).set_index(['direction', 'bin'])
        assert b.loc[('forward', 0), 'speed'] == pytest.approx(0.1) and np.isnan(b.loc[('forward', 1), 'speed'])
        assert b.loc[('reverse', 1), 'speed'] == pytest.approx(0.2) and np.isnan(b.loc[('reverse', 0), 'speed'])

    def testShapeAndCentres(self):
        b = maps.binSpeeds(movesOf([]), 3.6, 100)
        assert len(b) == 200 and list(b.columns) == ['bin', 'centre', 'direction', 'speed', 'cover']
        assert np.allclose(b.centre[:3], [1.8, 5.4, 9.0]) and b.speed.isna().all()

    def testOutsideBinsIgnored(self):
        m = movesOf([('forward', -10, 5, 100), ('forward', 25, 40, 100)])
        b = maps.binSpeeds(m, 10, 3)
        assert b[b.direction == 'forward'].cover.tolist() == [5, 0, 5]


# ------------------------------------------------------------------------------------------------
# observingRuns, stack, toModel, runDates


class TestObservingRuns:

    def testGap(self):
        d = [datetime.date(2026, 9, 1) + datetime.timedelta(days=n) for n in (0, 10, 21, 22)]
        assert maps.observingRuns(d) == ['2026-09-01', '2026-09-01', '2026-09-22', '2026-09-22']

    def testUnsortedAndRepeated(self):
        d = [datetime.date(2026, 9, 30), datetime.date(2026, 9, 1), datetime.date(2026, 9, 30)]
        assert maps.observingRuns(d) == ['2026-09-30', '2026-09-01', '2026-09-30']
        assert maps.observingRuns(d, gap=30) == ['2026-09-01'] * 3

    def testEmpty(self):
        assert maps.observingRuns([]) == []


class TestStack:

    def testWeightedByCover(self):
        bins = pd.DataFrame(dict(cobraId=1, bin=[0, 0, 0, 1], centre=[5, 5, 5, 15], direction='forward',
                                 speed=[0.1, 0.2, 0.9, 0.3], cover=[10, 30, 0, 5], run=['a', 'b', 'c', 'a']))
        s = maps.stack(bins).set_index('bin')
        assert s.loc[0, 'speed'] == pytest.approx((10 * 0.1 + 30 * 0.2) / 40)
        assert s.loc[0, 'scans'] == 2 and s.loc[0, 'cover'] == 40
        assert s.loc[0, 'spread'] == pytest.approx(np.std([0.1, 0.2], ddof=1))
        assert s.loc[1, 'scans'] == 1 and np.isnan(s.loc[1, 'spread'])

    def testKeysSeparate(self):
        bins = pd.DataFrame(dict(cobraId=[1, 2, 1], bin=0, centre=5, direction=['forward', 'forward', 'reverse'],
                                 speed=[0.1, 0.2, 0.3], cover=1, run='a'))
        assert len(maps.stack(bins)) == 3


class TestToModel:

    def model(self, nCobras=4, nBins=5):
        """A stand-in for PFIDesign: per-cobra bin width (rad) and per-bin steps."""
        steps = np.arange(1, nCobras * nBins + 1, dtype=float).reshape(nCobras, nBins) * 10
        return types.SimpleNamespace(angularSteps=np.full(nCobras, np.radians(3.6)),
                                     S1Pm=steps.copy(), S1Nm=2 * steps, S2Pm=3 * steps, S2Nm=4 * steps)

    @pytest.mark.parametrize('axis, forward, reverse', [('theta', 'S1Pm', 'S1Nm'), ('phi', 'S2Pm', 'S2Nm')])
    def testReplacesMeasuredBins(self, axis, forward, reverse):
        model = self.model()
        stacked = pd.DataFrame(dict(cobraId=[2, 2, 3], bin=[1, 4, 0], direction=['forward', 'reverse', 'forward'],
                                    speed=[0.05, 0.07, 0.09]))
        fwd, rev = maps.toModel(stacked, model, axis, [2, 3])
        expectF = model.angularSteps[:, None] / getattr(model, forward)
        expectR = model.angularSteps[:, None] / getattr(model, reverse)
        expectF[1, 1], expectR[1, 4], expectF[2, 0] = np.radians([0.05, 0.07, 0.09])
        assert np.allclose(fwd, expectF) and np.allclose(rev, expectR)

    def testOnlyListedCobras(self):
        model = self.model()
        stacked = pd.DataFrame(dict(cobraId=[2, 3], bin=[1, 1], direction='forward', speed=[0.05, 0.09]))
        fwd, _ = maps.toModel(stacked, model, 'theta', [3])
        assert fwd[1, 1] == pytest.approx(model.angularSteps[1] / model.S1Pm[1, 1])
        assert fwd[2, 1] == pytest.approx(np.radians(0.09))

    def testModelUntouched(self):
        model = self.model()
        before = model.S1Pm.copy()
        maps.toModel(pd.DataFrame(dict(cobraId=[1], bin=[0], direction='forward', speed=[1.0])), model, 'theta', [1])
        assert (model.S1Pm == before).all()


def testRunDates():
    assert maps.runDates(['20260912_026', '20261101_000']) == [datetime.date(2026, 9, 12), datetime.date(2026, 11, 1)]


# ------------------------------------------------------------------------------------------------
# from a synthetic theta scan to speeds


@functools.lru_cache(maxsize=None)
def thetaTableOf(seed, noise):
    """Synthetic theta scan identified as the driver does, then tabulated with onCircles on its
    moving spots: scan, measured spots, per-frame table of its ok cobras."""
    scan = synthetic.makeScan(config=synthetic.ScanConfig(seed=seed, noise=noise))
    spots = synthetic.measured(scan)
    still = identify.stillMask(spots, scan.nFrames)
    moving = spots[~still]
    fits = theta.thetaCentres(identify.assignTheta(moving, scan.moved), scan.roles, scan.moved.index)
    ok = fits[fits.ok]
    byFrame = {f: (g.x + 1j * g.y).to_numpy() for f, g in moving.groupby('frame')}
    taken = identify.onCircles(byFrame, ok)
    return scan, spots, frames.scanFrames(scan.roles, taken, ok, STEP_SIZE)


def withTruth(scan, spots, table):
    """table rows found, with the true angle (deg from the true angle of the cobra's first
    found frame) of the spot taken, and the cobra's kind."""
    found = table[table.found]
    key = spots.reset_index().merge(found[['frame', 'x', 'y', 'cobraId']], on=['frame', 'x', 'y'])
    t = found.merge(key[['frame', 'cobraId', 'index']], on=['frame', 'cobraId'])
    truth = scan.spotTruth.loc[t['index']]
    t = t.assign(owner=truth.cobra.to_numpy(), trueRad=truth.angle.to_numpy(), kind=t.cobraId.map(scan.cobras.kind))
    first = t.groupby('cobraId').trueRad.transform('first')
    return t.assign(trueAngle=np.rad2deg(t.trueRad - first))


class TestThetaScanToSpeeds:

    @pytest.mark.parametrize('noise', [0.0024, 0.005, 0.007])
    @pytest.mark.parametrize('seed', range(3))
    def testAnglesMatchTruth(self, seed, noise):
        """For normal cobras every unambiguous taken spot is the cobra's own, and its angle,
        less the cobra's median offset (the noise of its reference frame), is within 5 sigma
        (noise / radius) of the true one in 98% of frames (1.2% heavy-tail spots)."""
        scan, spots, table = thetaTableOf(seed, noise)
        t = withTruth(scan, spots, table)
        t = t[(t.kind == 'normal') & ~t.ambiguous]
        assert (t.owner == t.cobraId).all()
        d = t.angle - t.trueAngle
        d = d - d.groupby(t.cobraId).transform('median')
        tolerance = np.rad2deg(5 * noise / t.cobraId.map(scan.cobras.radius))
        assert (d.abs() < tolerance).mean() > 0.98

    @pytest.mark.parametrize('seed', range(3))
    def testBinnedSpeedsMatchTruth(self, seed):
        """Speeds binned from the measured angles agree with those binned from the true angles
        of the same frames: median relative difference under 2% over the normal cobras' bins."""
        scan, spots, table = thetaTableOf(seed, 0.005)
        t = withTruth(scan, spots, table)
        normal = t[t.kind == 'normal']
        ids = normal.cobraId.unique()
        measured = table[table.cobraId.isin(ids)]
        truthTable = measured.merge(normal[['frame', 'cobraId', 'trueAngle']], on=['frame', 'cobraId'], how='left')
        truthTable = truthTable.assign(angle=truthTable.trueAngle)[frames.COLUMNS]
        width, nBins = 3.6, 110
        diffs = []
        for cobraId in ids:
            b1 = maps.binSpeeds(maps.moves(measured[measured.cobraId == cobraId]), width, nBins)
            b2 = maps.binSpeeds(maps.moves(truthTable[truthTable.cobraId == cobraId]), width, nBins)
            both = (b1.cover > width / 2) & (b2.cover > width / 2)
            diffs.append(((b1.speed - b2.speed).abs() / b2.speed)[both])
        assert pd.concat(diffs).median() < 0.02
