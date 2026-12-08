"""Tests of ics.cobraCharmer.motormaps.scans against fake MCS run directories: role symlinks
<axis>{Begin,End}<n>.fits and <axis>{Forward,Reverse}<n>N<k>.fits pointing at PFSC<frame>.fits,
as cobraCoach roundTripForTheta / roundTripForPhi write them, with data/steps.npy and
data/ontime.npy.
"""
import datetime
import logging
import os

import numpy as np
import pytest

from ics.cobraCharmer.motormaps import scans

N_COBRAS = 6


def makeRun(root, name, axis='theta', stepSize=120, nForward=None, nReverse=None, repeats=1,
            withBegin=True, withEnd=True, nHome=1, pfscLinks=False, steps=True, onTime=True,
            firstVisit=1000, extraLinks=()):
    """Write a fake run directory root/name/data and return the (frame, role, repeat, k) of its
    role links.

    Each repeat takes the begin frame and the forward sweep in one visit, the end frame and the
    reverse sweep in the next (MCS frame id = 100 * visit + frame in visit).  `nHome` unlabelled
    frames come first.  nForward / nReverse default to a complete sweep, TOTAL_STEPS[axis] //
    stepSize moves.  With `pfscLinks` the PFSC files are themselves symlinks into root/name/raw.
    `extraLinks` are (link name, frame) role links added as is.
    """
    nMoves = scans.TOTAL_STEPS[axis] // stepSize
    nForward = nMoves if nForward is None else nForward
    nReverse = nMoves if nReverse is None else nReverse
    data = root / name / 'data'
    data.mkdir(parents=True)
    raw = root / name / 'raw'
    raw.mkdir()

    def frameFile(frame):
        path = data / f'PFSC{frame}.fits'
        if pfscLinks:
            (raw / f'image{frame}.fits').write_bytes(b'')
            path.symlink_to(raw / f'image{frame}.fits')
        else:
            path.write_bytes(b'')
        return path

    def link(linkName, frame):
        (data / linkName).symlink_to(f'PFSC{frame}.fits')

    roles = []
    for i in range(nHome):
        frameFile(100 * firstVisit + 90 + i)
    for n in range(repeats):
        visit = firstVisit + 2 * n + 1
        frame = 100 * visit
        frameFile(frame)
        if withBegin:
            link(f'{axis}Begin{n}.fits', frame)
            roles.append((frame, 'begin', n, -1))
        for k in range(nForward):
            frameFile(frame + k + 1)
            link(f'{axis}Forward{n}N{k}.fits', frame + k + 1)
            roles.append((frame + k + 1, 'forward', n, k))
        frame = 100 * (visit + 1)
        frameFile(frame)
        if withEnd:
            link(f'{axis}End{n}.fits', frame)
            roles.append((frame, 'end', n, -1))
        for k in range(nReverse):
            frameFile(frame + k + 1)
            link(f'{axis}Reverse{n}N{k}.fits', frame + k + 1)
            roles.append((frame + k + 1, 'reverse', n, k))
    for linkName, frame in extraLinks:
        link(linkName, frame)
    if steps:
        np.save(data / 'steps', stepSize)
    if onTime:
        np.save(data / 'ontime', [np.full(N_COBRAS, 0.03), np.full(N_COBRAS, 0.04)])
    return roles


def runName(date, n):
    return f'{date:%Y%m%d}_{n:03d}'


# ------------------------------------------------------------------------------------------------
# readScan


class TestReadScan:

    @pytest.mark.parametrize('axis, stepSize', [('theta', 120), ('phi', 50)])
    def testCompleteScan(self, tmp_path, axis, stepSize):
        roles = makeRun(tmp_path, '20260912_026', axis=axis, stepSize=stepSize)
        scan = scans.readScan(tmp_path / '20260912_026')
        nMoves = scans.TOTAL_STEPS[axis] // stepSize
        assert (scan.run, scan.path, scan.axis, scan.stepSize) == ('20260912_026', tmp_path / '20260912_026', axis, stepSize)
        assert list(scan.roles.columns) == ['frame', 'role', 'repeat', 'k']
        assert [tuple(r) for r in scan.roles.itertuples(index=False)] == sorted(roles)
        assert (scan.nForward, scan.nReverse) == (nMoves, nMoves)
        assert len(scan.roles) == 2 * nMoves + 2
        assert scan.complete
        assert scan.onTimes.shape == (2, N_COBRAS)
        assert np.allclose(scan.onTimes, [[0.03] * N_COBRAS, [0.04] * N_COBRAS])

    def testRolesInFrameOrder(self, tmp_path):
        makeRun(tmp_path, '20260912_001', repeats=2)
        roles = scans.readScan(tmp_path / '20260912_001').roles
        assert roles.frame.is_monotonic_increasing and roles.index.tolist() == list(range(len(roles)))
        assert roles.role.iloc[0] == 'begin' and roles.role.iloc[-1] == 'reverse'
        assert roles.groupby('repeat').size().tolist() == [168, 168]

    def testUnlabelledFrames(self, tmp_path):
        """The home frames before the scan have no role."""
        makeRun(tmp_path, '20260912_001', nHome=2)
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.unlabelled.tolist() == [100090, 100091]

    def testPfscFilesAsSymlinks(self, tmp_path):
        roles = makeRun(tmp_path, '20260912_001', pfscLinks=True)
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.roles.frame.tolist() == sorted(r[0] for r in roles)
        assert scan.unlabelled.tolist() == [100090] and scan.complete

    def testAbsoluteLinkTarget(self, tmp_path):
        makeRun(tmp_path, '20260912_001')
        data = tmp_path / '20260912_001' / 'data'
        os.remove(data / 'thetaForward0N5.fits')
        (data / 'thetaForward0N5.fits').symlink_to(data / 'PFSC100106.fits')
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.roles.set_index('frame').loc[100106, 'k'] == 5 and scan.complete

    def testTwoRepeats(self, tmp_path):
        makeRun(tmp_path, '20260912_001', repeats=2)
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.complete and (scan.nForward, scan.nReverse) == (166, 166)

    @pytest.mark.parametrize('kwargs', [
        pytest.param(dict(nReverse=82), id='reverseShort'),
        pytest.param(dict(nForward=1, nReverse=1), id='onePlusOne'),
        pytest.param(dict(nReverse=0, withEnd=False), id='noEndNoReverse'),
        pytest.param(dict(withEnd=False), id='missingEnd'),
        pytest.param(dict(nForward=84), id='forwardLong'),
        pytest.param(dict(steps=False), id='noStepSize'),
        pytest.param(dict(stepSize=100, nForward=83, nReverse=83), id='otherStepSize'),
    ])
    def testIncomplete(self, tmp_path, kwargs):
        makeRun(tmp_path, '20260912_001', **kwargs)
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan is not None and not scan.complete

    def testSecondRepeatAborted(self, tmp_path):
        makeRun(tmp_path, '20260912_001', repeats=2)
        data = tmp_path / '20260912_001' / 'data'
        for k in range(40, 83):
            os.remove(data / f'thetaReverse1N{k}.fits')
        assert not scans.readScan(tmp_path / '20260912_001').complete

    def testMissingMoveIndex(self, tmp_path):
        """83 forward frames, but N40 missing and N83 present: not contiguous."""
        makeRun(tmp_path, '20260912_001', extraLinks=[('thetaForward0N83.fits', 100190)])
        os.remove(tmp_path / '20260912_001' / 'data' / 'thetaForward0N40.fits')
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.nForward == 83 and not scan.complete

    def testDuplicateBegin(self, tmp_path):
        makeRun(tmp_path, '20260912_001', extraLinks=[('thetaBegin0N1.fits', 100090)])
        assert not scans.readScan(tmp_path / '20260912_001').complete

    def testNoStepsNoOnTimes(self, tmp_path):
        makeRun(tmp_path, '20260912_001', steps=False, onTime=False)
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.stepSize is None and scan.onTimes is None

    def testMixedAxes(self, tmp_path):
        makeRun(tmp_path, '20260912_001', extraLinks=[('phiForward0N0.fits', 100101)])
        with pytest.raises(ValueError, match='both axes'):
            scans.readScan(tmp_path / '20260912_001')

    def testNoRoleLinks(self, tmp_path):
        (tmp_path / '20260912_001' / 'data').mkdir(parents=True)
        (tmp_path / '20260912_001' / 'data' / 'PFSC100.fits').write_bytes(b'')
        assert scans.readScan(tmp_path / '20260912_001') is None

    def testNoDataDirectory(self, tmp_path):
        (tmp_path / '20260912_001').mkdir()
        assert scans.readScan(tmp_path / '20260912_001') is None

    def testRoleNamesThatAreNotLinksIgnored(self, tmp_path):
        makeRun(tmp_path, '20260912_001')
        (tmp_path / '20260912_001' / 'data' / 'thetaForward0N99.fits').write_bytes(b'')
        scan = scans.readScan(tmp_path / '20260912_001')
        assert scan.nForward == 83 and scan.complete

    def testRunWithoutBegin0(self, tmp_path):
        """As documented: no <axis>Begin0.fits link, no scan, whatever other links it holds."""
        makeRun(tmp_path, '20260912_001', withBegin=False)
        assert scans.readScan(tmp_path / '20260912_001') is None


# ------------------------------------------------------------------------------------------------
# findScans


class TestFindScans:

    @pytest.fixture
    def root(self, tmp_path):
        """Runs: 0912_001 complete theta, 0912_002 aborted theta, 0912_003 no scan, 0913_001
        complete phi, 0915_001 complete theta (outside 0912-0913); plus names that are not runs."""
        makeRun(tmp_path, '20260912_001')
        makeRun(tmp_path, '20260912_002', nReverse=10)
        (tmp_path / '20260912_003' / 'data').mkdir(parents=True)
        makeRun(tmp_path, '20260913_001', axis='phi', stepSize=50)
        makeRun(tmp_path, '20260915_001')
        for name in ['20260912', '20260912_01', '20260912_0011', 'x20260912_001', '20260912_001.bak']:
            makeRun(tmp_path, name)
        (tmp_path / '20260912_004').write_bytes(b'')
        (tmp_path / 'latest').symlink_to(tmp_path / '20260915_001')
        return tmp_path

    def testCompleteOnly(self, root):
        found = scans.findScans(datetime.date(2026, 9, 12), until=datetime.date(2026, 9, 13), root=root)
        assert [(s.run, s.axis) for s in found] == [('20260912_001', 'theta'), ('20260913_001', 'phi')]

    def testIncludeIncomplete(self, root):
        found = scans.findScans(datetime.date(2026, 9, 12), until=datetime.date(2026, 9, 13), root=root,
                                completeOnly=False)
        assert [(s.run, s.complete) for s in found] == [('20260912_001', True), ('20260912_002', False),
                                                         ('20260913_001', True)]

    def testDatesInclusive(self, root):
        found = scans.findScans(datetime.date(2026, 9, 13), until=datetime.date(2026, 9, 15), root=str(root))
        assert [s.run for s in found] == ['20260913_001', '20260915_001']
        assert scans.findScans(datetime.date(2026, 9, 14), until=datetime.date(2026, 9, 14), root=root) == []
        assert scans.findScans(datetime.date(2026, 9, 15), until=datetime.date(2026, 9, 12), root=root) == []

    def testUntilDefaultsToToday(self, tmp_path):
        today = datetime.date.today()
        makeRun(tmp_path, runName(today, 1))
        makeRun(tmp_path, runName(today + datetime.timedelta(days=1), 1))
        found = scans.findScans(today - datetime.timedelta(days=1), root=tmp_path)
        assert [s.run for s in found] == [runName(today, 1)]

    def testRunOrderAcrossManyRuns(self, tmp_path):
        names = [runName(datetime.date(2026, 9, 12), n) for n in range(40, 0, -1)]
        for name in names:
            makeRun(tmp_path, name, stepSize=2000)
        found = scans.findScans(datetime.date(2026, 9, 12), until=datetime.date(2026, 9, 12), root=tmp_path)
        assert [s.run for s in found] == sorted(names)

    def testRunDate(self):
        assert scans.runDate('20260912_026') == datetime.date(2026, 9, 12)
        for name in ['20260912', '20260912_01', 'latest', '20260912_001.bak']:
            assert scans.runDate(name) is None

    def testImpossibleDateIgnored(self, root):
        """A name of the run pattern that is no calendar date is not a run."""
        for name in ['20261399_001', '99999999_000', '20260230_001']:
            (root / name).mkdir()
            assert scans.runDate(name) is None
        found = scans.findScans(datetime.date(2026, 9, 12), until=datetime.date(2026, 9, 13), root=root)
        assert [s.run for s in found] == ['20260912_001', '20260913_001']

    def testMixedAxisRunSkippedWithWarning(self, root, caplog):
        makeRun(root, '20260912_005', extraLinks=[('phiForward0N0.fits', 100101)])
        with caplog.at_level(logging.WARNING):
            found = scans.findScans(datetime.date(2026, 9, 12), until=datetime.date(2026, 9, 13), root=root,
                                    completeOnly=False)
        assert [s.run for s in found] == ['20260912_001', '20260912_002', '20260913_001']
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1 and '20260912_005' in warnings[0].getMessage()
