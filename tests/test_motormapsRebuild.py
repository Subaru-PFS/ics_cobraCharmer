"""Tests of ics.cobraCharmer.motormaps.rebuild with a stand-in calibration model."""
import types

import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.motormaps import frames, maps, rebuild

N_COBRAS = 4
N_BINS = 10
WIDTH_DEG = 3.6


class FakeDesign:
    """The PFIDesign attributes the rebuild reads; updateMotorMaps records its arguments."""
    COBRA_OK_MASK = pfiDesign.PFIDesign.COBRA_OK_MASK
    COBRA_INVISIBLE_MASK = pfiDesign.PFIDesign.COBRA_INVISIBLE_MASK
    COBRA_BROKEN_THETA_MASK = pfiDesign.PFIDesign.COBRA_BROKEN_THETA_MASK
    COBRA_BROKEN_PHI_MASK = pfiDesign.PFIDesign.COBRA_BROKEN_PHI_MASK
    FIBER_BROKEN_MASK = pfiDesign.PFIDesign.FIBER_BROKEN_MASK

    def __init__(self):
        self.nCobras = N_COBRAS
        self.centers = np.arange(N_COBRAS) * 8.0 + 0j
        self.L1 = np.full(N_COBRAS, 2.4)
        self.L2 = np.full(N_COBRAS, 2.4)
        self.status = np.array([1, 1, 0, 1], dtype='u2')
        self.angularSteps = np.full(N_COBRAS, np.radians(WIDTH_DEG))
        for name in ('S1Pm', 'S1Nm', 'S2Pm', 'S2Nm'):
            setattr(self, name, np.full((N_COBRAS, N_BINS), 60.0))
        for name in ('motorOntimeSlowFwd1', 'motorOntimeSlowRev1', 'motorOntimeSlowFwd2', 'motorOntimeSlowRev2'):
            setattr(self, name, np.full(N_COBRAS, 0.04))
        self.updated = None

    def updateMotorMaps(self, **kwargs):
        self.updated = kwargs


def model():
    return rebuild.Model(FakeDesign())


class TestThetaGroups:

    def testFormula(self):
        """build_maps_with_dots: index n = cobraId - 1, (n + n // 57 + n // 798) % 3."""
        g = rebuild.thetaGroups(2394)
        for cobraId in (1, 57, 58, 798, 799, 2394):
            n = cobraId - 1
            assert g[cobraId] == (n + n // 57 + n // (14 * 57)) % 3

    def testThreeEqualGroups(self):
        assert rebuild.thetaGroups(2394).value_counts().tolist() == [798] * 3


class TestModel:

    def testById(self):
        m = model()
        assert m.centres.index.tolist() == [1, 2, 3, 4] and m.centres.dtype == complex
        assert m.good.tolist() == [True, True, False, True] and m.goodIds.tolist() == [1, 2, 4]

    def testInUseSpeeds(self):
        """Degrees per step: bin width over the steps the map spends in the bin."""
        u = model().inUse()
        assert len(u) == 2 * 2 * N_COBRAS * N_BINS
        assert np.allclose(u.speed, WIDTH_DEG / 60.0)
        assert set(u.axis) == {'theta', 'phi'} and set(u.direction) == set(maps.DIRECTIONS)

    def testSlowOnTimes(self):
        m = model()
        m.design.motorOntimeSlowFwd2[1] = 0.05
        assert m.slowOnTimes('phi')[0][2] == 0.05 and m.slowOnTimes('theta')[0][2] == 0.04


def table(cobraId, angles, found):
    """A scanFrames-shaped table of one cobra: begin, 3 forward, end, 3 reverse."""
    role = ['begin'] + ['forward'] * 3 + ['end'] + ['reverse'] * 3
    k = [-1, 0, 1, 2, -1, 0, 1, 2]
    steps = [np.nan, 120, 120, 120, np.nan, -120, -120, -120]
    t = pd.DataFrame(dict(frame=np.arange(8), role=role, repeat=0, k=k, cobraId=cobraId, x=0.0, y=0.0,
                          found=found, ambiguous=False, atStop=False, angle=angles, steps=steps, cumSteps=0.0))
    return t[frames.COLUMNS]


class TestScanMoves:

    def testCobraWithoutBeginLeftOut(self):
        """Without its begin frame a cobra's angles do not start at the CCW stop."""
        a = [0, 10, 20, 30, 40, 30, 20, 10]
        t = pd.concat([table(1, a, [True] * 8), table(2, a, [False] + [True] * 7)])
        result = types.SimpleNamespace(table=t)
        m = rebuild.scanMoves(result)
        assert set(m.cobraId) == {1} and len(m) == 6

    def testEmptyTable(self):
        assert rebuild.scanMoves(types.SimpleNamespace(table=pd.DataFrame(columns=frames.COLUMNS))).empty


class TestOnTimeMismatches:

    def scan(self, onTimes, axis='phi'):
        return types.SimpleNamespace(run='20260101_001', axis=axis, onTimes=onTimes)

    def testDrivenCobrasOnly(self):
        sent = np.full((2, N_COBRAS), 0.04)
        sent[0, 1] = 0.05
        sent[1, 2] = 0.06
        out = rebuild.onTimeMismatches([self.scan(sent)], model())
        assert out[['cobraId', 'direction', 'scan', 'model']].values.tolist() == [[2, 'forward', 0.05, 0.04]]

    def testNoOnTimes(self):
        assert rebuild.onTimeMismatches([self.scan(None)], model()).empty


class TestCandidate:

    def stacked(self, cover):
        rows = []
        for cobraId in (1, 3):
            for axis in ('theta', 'phi'):
                for direction in maps.DIRECTIONS:
                    rows.append(dict(cobraId=cobraId, bin=4, centre=16.2, direction=direction, cover=cover, scans=1,
                                     spread=np.nan, speed=0.09, axis=axis, observing='2026-01-01'))
        return pd.DataFrame(rows)

    def testCoveredBinsOfDrivenCobras(self):
        """Cobra 1's bin is replaced; cobra 3 is not driven and keeps the map in use."""
        m = model()
        rebuild.candidate(m, self.stacked(cover=WIDTH_DEG), '2026-01-01')
        new = m.design.updated
        inUse = np.radians(WIDTH_DEG / 60.0)
        for key in ('thtFwd', 'thtRev', 'phiFwd', 'phiRev'):
            assert new[key][0, 4] == pytest.approx(np.radians(0.09))
            assert np.allclose(np.delete(new[key][0], 4), inUse) and np.allclose(new[key][2], inUse)
        assert new['useSlowMaps']

    def testThinCoverKeepsMapInUse(self):
        m = model()
        rebuild.candidate(m, self.stacked(cover=0.4 * WIDTH_DEG), '2026-01-01')
        assert np.allclose(m.design.updated['thtFwd'], np.radians(WIDTH_DEG / 60.0))

    def testOtherObservingRunIgnored(self):
        m = model()
        rebuild.candidate(m, self.stacked(cover=WIDTH_DEG), '2025-11-01')
        assert np.allclose(m.design.updated['phiRev'], np.radians(WIDTH_DEG / 60.0))


class TestMain:

    @pytest.mark.parametrize('argv', [['--outdir', 'x'], ['--outdir', 'x', '--scans', 'a', '--since', '2026-01-01']])
    def testScansOrSince(self, argv):
        with pytest.raises(SystemExit):
            rebuild.main(argv)

    def testBadDate(self):
        with pytest.raises(SystemExit):
            rebuild.main(['--outdir', 'x', '--since', '2026-13-01'])
