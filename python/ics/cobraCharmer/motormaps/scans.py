"""Motor-map scans on disk: which runs are scans, the role of each frame, and what was sent.

A scan (fps makeMotorMapGroups / cobraCoach roundTripForTheta, roundTripForPhi) writes its
frames as PFSC<frameId>.fits in <run>/data and names each one's role with a symlink:
<axis>Begin<n>.fits at the CCW hard stop, <axis>Forward<n>N<k>.fits after the k-th forward
move, <axis>End<n>.fits at the CW hard stop, <axis>Reverse<n>N<k>.fits after the k-th reverse
move, n being the repeat.  Frames without a link (homing, convergence) have no role.
"""
import concurrent.futures
import dataclasses
import datetime
import logging
import os
import pathlib
import re

import numpy as np
import pandas as pd

MCS_ROOT = pathlib.Path('/data/MCS')
"""Directory holding one directory per MCS run, named YYYYMMDD_NNN after the HST date."""

ROLE_LINK = re.compile(r'^(?P<axis>theta|phi)(?P<role>Begin|End|Forward|Reverse)(?P<repeat>\d+)(?:N(?P<k>\d+))?\.fits$')
FRAME_FILE = re.compile(r'^PFSC(?P<frame>\d+)\.fits$')
RUN_DIR = re.compile(r'^(?P<date>\d{8})_\d{3}$')
IO_THREADS = 16
"""Run directories read at once: the scan search waits on the file system, not on the CPU."""
TOTAL_STEPS = dict(theta=10000, phi=5000)
"""Steps of a full sweep, the totalSteps cobraCoach's runThetaMotorMaps and runPhiMotorMaps
default to and makeMotorMapGroups uses: a complete sweep has totalSteps // stepSize moves."""


@dataclasses.dataclass(frozen=True)
class Scan:
    """One motor-map scan.

    Attributes
    ----------
    run : `str`
        Run directory name, YYYYMMDD_NNN.
    path : `pathlib.Path`
        Run directory.
    axis : `str`
        'theta' or 'phi'.
    roles : `pandas.DataFrame`
        One row per labelled frame, in frame order: frame (MCS frame id), role ('begin',
        'forward', 'end', 'reverse'), repeat, k (move index within its sweep, -1 for begin and
        end).
    unlabelled : `numpy.ndarray`
        MCS frame ids of the run's frames without a role.
    stepSize : `int` or None
        Steps per sweep move, from data/steps.npy.
    onTimes : `numpy.ndarray` or None
        On-times sent to the scanned axis, (2, nCobras): forward, reverse; from data/ontime.npy.
    """
    run: str
    path: pathlib.Path
    axis: str
    roles: pd.DataFrame
    unlabelled: np.ndarray
    stepSize: int
    onTimes: np.ndarray

    @property
    def nForward(self):
        return int((self.roles.role == 'forward').sum())

    @property
    def nReverse(self):
        return int((self.roles.role == 'reverse').sum())

    @property
    def complete(self):
        """True if every repeat has its begin and end frames and forward and reverse sweeps of
        TOTAL_STEPS // stepSize moves each."""
        if self.roles.empty or not self.stepSize:
            return False
        nMoves = TOTAL_STEPS[self.axis] // self.stepSize
        for _, r in self.roles.groupby('repeat'):
            counts = r.role.value_counts()
            if counts.get('begin', 0) != 1 or counts.get('end', 0) != 1:
                return False
            fwd = np.sort(r.k[r.role == 'forward'].to_numpy())
            rev = np.sort(r.k[r.role == 'reverse'].to_numpy())
            if len(fwd) != nMoves or len(rev) != nMoves or (fwd != np.arange(nMoves)).any() or (rev != fwd).any():
                return False
        return True


def _frameOf(link):
    m = FRAME_FILE.match(os.path.basename(os.readlink(link)))
    return int(m['frame']) if m else None


def readScan(path):
    """The scan in run directory `path`, or None if the run has no begin link of the first
    repeat (<axis>Begin0.fits): a run without one cannot hold a complete scan.

    Raises
    ------
    ValueError
        If the run holds links of both axes.
    """
    path = pathlib.Path(path)
    data = path / 'data'
    if not any(os.path.lexists(data / f'{axis}Begin0.fits') for axis in TOTAL_STEPS):
        return None
    rows, frames = [], []
    for entry in os.scandir(data):
        m = ROLE_LINK.match(entry.name)
        if m and entry.is_symlink():
            frame = _frameOf(entry.path)
            if frame is not None:
                rows.append(dict(axis=m['axis'], frame=frame, role=m['role'].lower(), repeat=int(m['repeat']),
                                 k=int(m['k']) if m['k'] is not None else -1))
        elif FRAME_FILE.match(entry.name):
            frames.append(int(FRAME_FILE.match(entry.name)['frame']))
    if not rows:
        return None
    roles = pd.DataFrame(rows).sort_values('frame').reset_index(drop=True)
    axes = roles.axis.unique()
    if len(axes) != 1:
        raise ValueError(f'{path}: role links of both axes {sorted(axes)}')
    stepSize = int(np.load(data / 'steps.npy')) if (data / 'steps.npy').exists() else None
    onTimes = np.load(data / 'ontime.npy') if (data / 'ontime.npy').exists() else None
    return Scan(run=path.name, path=path, axis=str(axes[0]), roles=roles.drop(columns='axis'),
                unlabelled=np.setdiff1d(np.array(frames, dtype=int), roles.frame.to_numpy()),
                stepSize=stepSize, onTimes=onTimes)


def runDate(name):
    """HST date of a run directory name YYYYMMDD_NNN, or None if it is not one."""
    m = RUN_DIR.match(name)
    try:
        return datetime.datetime.strptime(m['date'], '%Y%m%d').date() if m else None
    except ValueError:
        return None


def findScans(since, until=None, root=MCS_ROOT, completeOnly=True):
    """The scans of the run directories dated `since` to `until` (HST dates, inclusive).

    Only the names of `root` are listed; a run directory within the dates is opened only if it
    holds a begin link.  A run whose links cannot be read as one scan is logged and left out.

    Parameters
    ----------
    since, until : `datetime.date`
        until defaults to today.
    completeOnly : `bool`
        Leave out incomplete scans.

    Returns
    -------
    `list` of `Scan`, in run order.
    """
    until = datetime.date.today() if until is None else until
    names = sorted(name for name in os.listdir(root)
                   if runDate(name) is not None and since <= runDate(name) <= until)
    with concurrent.futures.ThreadPoolExecutor(IO_THREADS) as pool:
        found = pool.map(_readOrSkip, [pathlib.Path(root) / name for name in names])
    return [scan for scan in found if scan is not None and (scan.complete or not completeOnly)]


def _readOrSkip(path):
    try:
        return readScan(path)
    except ValueError as e:
        logging.getLogger('motormaps').warning(f'skipping {path.name}: {e}')
        return None
