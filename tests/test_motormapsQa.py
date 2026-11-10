"""Tests of ics.cobraCharmer.motormaps.qa."""
import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer.motormaps import qa


def movesOf(speeds, cobraId=1, direction='forward', axis='theta', observing='2026-01-01'):
    return pd.DataFrame(dict(observing=observing, axis=axis, cobraId=cobraId, direction=direction,
                             speed=np.asarray(speeds, dtype=float)))


class TestMotorSpeeds:

    @pytest.mark.parametrize('ratio, off', [(1.0, False), (1.24, False), (1.26, True), (0.74, True), (0.76, False)])
    def testOnTimeOff(self, ratio, off):
        out = qa.motorSpeeds(movesOf(np.full(5, ratio * qa.TARGET_SPEED_DEG)))
        assert out.onTimeOff.item() == off and out.ratio.item() == pytest.approx(ratio)

    def testMedianPerMotorAndDirection(self):
        m = pd.concat([movesOf([0.05, 0.06, 0.2]), movesOf([0.03, 0.03], direction='reverse'),
                       movesOf([0.06], cobraId=2)])
        out = qa.motorSpeeds(m).set_index(['cobraId', 'direction'])
        assert out.speed[(1, 'forward')] == 0.06 and out.nMoves[(1, 'forward')] == 3
        assert out.speed[(1, 'reverse')] == 0.03 and len(out) == 3


class TestMapAgreement:

    def frames(self, measured, inUse):
        n = len(measured)
        stacked = pd.DataFrame(dict(observing='o', axis='phi', cobraId=1, bin=np.arange(n), direction='forward',
                                    speed=measured))
        used = pd.DataFrame(dict(axis='phi', cobraId=1, bin=np.arange(n), direction='forward', speed=inUse))
        return stacked, used

    @pytest.mark.parametrize('ratio, remap', [(1.1, False), (1.2, True), (0.8, True)])
    def testRemap(self, ratio, remap):
        out = qa.mapAgreement(*self.frames(np.full(6, 0.05 * ratio), np.full(6, 0.05)))
        assert out.remap.item() == remap and out.nBins.item() == 6

    def testUnusableBinsIgnored(self):
        """NaN measured speeds and bins the map in use does not move through are left out."""
        out = qa.mapAgreement(*self.frames([0.05, np.nan, 0.05, 0.5], [0.05, 0.05, 0.05, 0.0]))
        assert out.nBins.item() == 2 and out.ratio.item() == 1.0


class TestFailed:

    def testTheta(self):
        fits = pd.DataFrame(dict(ok=[True, False, False, False], outcome=['ok', 'partialArc', 'partialArc', 'fewPoints'],
                                 arcDeg=[350, 200, 100, np.nan]))
        assert qa.thetaFailed(fits).tolist() == [False, False, True, True]

    def testPhi(self):
        fits = pd.DataFrame(dict(travelMm=[3.0, 0.1, np.nan]))
        assert qa.phiFailed(fits).tolist() == [False, True, False]


def thetaFits(failures, n=4, cobraId=7):
    """n theta scans of one cobra, the first `failures` of them failed (fewPoints)."""
    ok = [False] * failures + [True] * (n - failures)
    return pd.DataFrame(dict(run=[f'r{i}' for i in range(n)], cobraId=cobraId, ok=ok,
                             outcome=['fewPoints' if not o else 'ok' for o in ok], arcDeg=np.nan))


EMPTY_PHI = pd.DataFrame(columns=['run', 'cobraId', 'travelMm', 'outcome'])
NO_VISIBLE = pd.DataFrame(columns=['run', 'cobraId', 'folded'])


class TestStatusProposals:

    @pytest.mark.parametrize('failures, proposal', [(0, None), (1, None), (2, 'brokenTheta'), (4, 'brokenTheta')])
    def testBrokenTheta(self, failures, proposal):
        out = qa.statusProposals(thetaFits(failures), EMPTY_PHI, NO_VISIBLE, pd.Series({7: True}))
        assert out.proposal.tolist() == ([] if proposal is None else [proposal])

    def testIntermittent(self):
        """Two failures of six: under BROKEN_SHARE, at least MIN_INTERMITTENT."""
        out = qa.statusProposals(thetaFits(2, n=6), EMPTY_PHI, NO_VISIBLE, pd.Series({7: True}))
        assert out.proposal.tolist() == ['intermittentTheta'] and 'failed in 2 of 6' in out.evidence.item()

    def testInvisibleAndRetest(self):
        visible = pd.DataFrame(dict(run=['a', 'b', 'a', 'b', 'a', 'b'], cobraId=[1, 1, 2, 2, 3, 3],
                                    folded=[False, False, True, True, True, False]))
        good = pd.Series({1: True, 2: False, 3: False})
        out = qa.statusProposals(pd.DataFrame(), EMPTY_PHI, visible, good)
        assert out[['cobraId', 'proposal']].values.tolist() == [[1, 'invisible'], [2, 'retest']]

    def testInvisibleNotAlsoBroken(self):
        visible = pd.DataFrame(dict(run=['a'], cobraId=[7], folded=[False]))
        out = qa.statusProposals(thetaFits(4), EMPTY_PHI, visible, pd.Series({7: True}))
        assert out.proposal.tolist() == ['invisible']

    def testBrokenPhi(self):
        phi = pd.DataFrame(dict(run=['a', 'b'], cobraId=5, travelMm=[0.05, 0.1], outcome='partialArc'))
        out = qa.statusProposals(pd.DataFrame(), phi, NO_VISIBLE, pd.Series({5: True}))
        assert out.proposal.tolist() == ['brokenPhi'] and 'partialArc x2' in out.evidence.item()
