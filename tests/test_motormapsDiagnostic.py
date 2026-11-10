"""Tests of ics.cobraCharmer.motormaps.diagnostic."""
import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer.motormaps import diagnostic, rebuild
from test_motormapsRebuild import FakeDesign

TYPICAL = 370.0
SPEED = dict(forward=1.0, reverse=1.0)


def fitsOf(outcomes, arcDeg=350.0, radius=2.4):
    outcomes = list(outcomes)
    return pd.DataFrame(dict(outcome=outcomes, ok=[o == 'ok' for o in outcomes], arcDeg=arcDeg, radius=radius))


def diagnose(fits, span=TYPICAL, speed=SPEED, onTimePct=50.0, proposals=(), axis='theta', moved=None):
    return diagnostic.axisDiagnostic(axis, fits, span, TYPICAL, speed, onTimePct, 2.4, set(proposals), moved=moved)


class TestAxisDiagnostic:

    def testCalibrated(self):
        assert diagnose(fitsOf(['ok'] * 7))[:2] == ('green', 'calibrated')

    def testOneFailureStillGreen(self):
        """A single failed scan is as likely the scan's as the motor's."""
        assert diagnose(fitsOf(['ok'] * 6 + ['partialArc']))[0] == 'green'

    def testIntermittent(self):
        level, diag, cause = diagnose(fitsOf(['ok'] * 5 + ['partialArc'] * 2))
        assert (level, diag) == ('orange', 'intermittent') and 'failed in 2 of 7' in cause

    def testPartialMap(self):
        assert diagnose(fitsOf(['ok'] * 7), span=0.8 * TYPICAL)[:2] == ('orange', 'partial map')

    @pytest.mark.parametrize('speed', [dict(forward=0.55, reverse=1.0), dict(forward=1.0, reverse=1.45)])
    def testSpeedOffTarget(self, speed):
        assert diagnose(fitsOf(['ok'] * 7), speed=speed)[:2] == ('orange', 'speed off target')

    def testDrifting(self):
        moved = pd.Series(dict(change=-0.2, since='2026-01-16', then=1.0, now=0.8))
        level, diag, cause = diagnose(fitsOf(['ok'] * 7), speed=dict(forward=0.8, reverse=1.0), moved=moved)
        assert (level, diag) == ('orange', 'speed drifting') and '2026-01-16' in cause and '-20%' in cause

    def testSmallDriftIgnored(self):
        moved = pd.Series(dict(change=0.1, since='2026-01-16', then=1.0, now=1.1))
        assert diagnose(fitsOf(['ok'] * 7), moved=moved)[0] == 'green'

    def testInvisible(self):
        assert diagnose(fitsOf(['noMovingSpot'] * 6), proposals=['invisible'])[:2] == ('red', 'fibre not seen')

    def testBroken(self):
        assert diagnose(fitsOf(['fewPoints'] * 5 + ['ok']), proposals=['brokenTheta'])[:2] == ('red', 'broken')

    @pytest.mark.parametrize('onTimePct, hint', [(50, 'try an on-time search'), (95, 'mechanical')])
    def testBarelyMoves(self, onTimePct, hint):
        level, diag, cause = diagnose(fitsOf(['fewPoints'] * 6), span=np.nan, speed={}, onTimePct=onTimePct)
        assert (level, diag) == ('red', 'barely moves') and hint in cause

    def testSlowMotor(self):
        """A partial sweep of a slow motor whose on-time is not high: under-driven."""
        level, diag, cause = diagnose(fitsOf(['partialArc'] * 7), span=0.4 * TYPICAL,
                                      speed=dict(forward=0.4, reverse=0.5), onTimePct=60)
        assert (level, diag) == ('red', 'slow motor') and 'on-time search' in cause

    def testPartialSweepHighOnTime(self):
        level, diag, cause = diagnose(fitsOf(['partialArc'] * 7), span=0.6 * TYPICAL, onTimePct=97)
        assert (level, diag) == ('red', 'partial sweep') and 'weak or obstructed' in cause

    def testNoMap(self):
        assert diagnose(fitsOf(['ok'] * 7), span=np.nan, speed={})[:2] == ('orange', 'no map')

    def testPhiRadiusRejected(self):
        """A phi arm that sweeps its range at a repeatable radius off the model's L2 moves fine."""
        level, diag, cause = diagnose(fitsOf(['radiusOff'] * 7, arcDeg=175, radius=2.9), span=np.nan, axis='phi')
        assert (level, diag) == ('orange', 'moves fine, radius rejected') and '+0.500' in cause

    def testPhiRadiusScatteredNotRejectedAsL2(self):
        fits = fitsOf(['radiusOff'] * 7, arcDeg=175)
        fits['radius'] = 2.4 + np.linspace(0, 0.3, 7)
        assert diagnose(fits, span=np.nan, axis='phi', speed={})[1] != 'moves fine, radius rejected'


class TestDrift:

    def history(self):
        idx = pd.MultiIndex.from_tuples([(1, 'forward'), (1, 'reverse'), (2, 'forward')], names=['cobraId', 'direction'])
        return pd.DataFrame({'2026-01-16': [1.0, 1.0, 1.0], '2026-07-10': [0.9, 1.2, np.nan], '2026-09-06': [0.8, 1.0, 1.05]},
                            index=idx)

    def testLargestChangeOfAnyDirectionAndRun(self):
        d = diagnostic.drift(self.history(), '2026-09-06')
        assert d.loc[1, 'since'] == '2026-01-16' and d.loc[1, 'change'] == pytest.approx(-0.2)
        assert d.loc[2, 'change'] == pytest.approx(0.05)

    def testNoEarlierRun(self):
        assert diagnostic.drift(self.history(), '2026-01-16').empty


class TestDiagnose:

    def output(self):
        fits = pd.DataFrame([dict(cobraId=c, outcome='ok', ok=True, arcDeg=350.0, radius=2.4, observing='o')
                             for c in (1, 2, 4) for _ in range(3)])
        widths = 3.6
        stacked = pd.DataFrame([dict(axis=a, observing='o', cobraId=c, bin=b, direction=d, cover=widths, speed=0.06)
                                for a in ('theta', 'phi') for c in (1, 2, 4) for b in range(10)
                                for d in ('forward', 'reverse')])
        speeds = pd.DataFrame([dict(observing='o', axis=a, cobraId=c, direction=d, ratio=1.0)
                               for a in ('theta', 'phi') for c in (1, 2, 4) for d in ('forward', 'reverse')])
        status = pd.DataFrame(dict(cobraId=[3], proposal=['retest'], evidence=[''], observing=['o']))
        return dict(thetaFits=fits, phiFits=fits, maps=stacked, speeds=speeds, status=status)

    def testEveryCobraOfTheModel(self):
        d = diagnostic.diagnose(self.output(), rebuild.Model(FakeDesign()), 'o')
        assert list(d.columns) == diagnostic.COLUMNS and d.cobraId.tolist() == [1, 2, 3, 4]
        assert d.thetaLevel.tolist() == ['green', 'green', 'grey', 'green']
        assert 'fibre seen folded' in d.phiCause[2] and d.thetaCause[2].startswith('model status')
