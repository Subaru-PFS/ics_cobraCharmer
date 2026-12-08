"""Synthetic slow theta motor-map scans with known truth, for testing ics.cobraCharmer.motormaps.

A hex patch of cobras (pitch 8 mm) is 3-coloured into theta groups so that same-group
centres are pitch*sqrt(3) = 13.86 mm apart.  A scan of group g moves only group-g theta
arms: each fibre traces an arc of a circle around its true theta axis (offset from the
catalogue centre) from the CCW hard stop to the CW stop and back.  Everything else (other
groups, fiducials, stuck cobras) stays put up to measurement noise.
"""
import dataclasses

import numpy as np
import pandas as pd

PITCH_MM = 8.0
FIRST_VISIT = 123456
"""MCS visit of the begin frame and the forward sweep; the end frame and the reverse sweep are
the next visit.  MCS frame id = 100 * visit + frame in visit, so ids jump between the legs."""

KINDS = ('normal', 'partial', 'slow', 'dwell', 'stuck')
"""Behaviour of a moved cobra.  The begin frame is at the CCW stop and the end frame at the
CW stop (homing moves) for every kind but stuck.

normal: sweeps the full range, reaching the stop of each leg stopFrames moves before the leg
ends and resting there.
partial: covers 30-60% of the range on each leg, from the stop it starts at.
slow: covers 15-25 deg on each leg.
dwell: reaches the CW stop within ~10 moves and does not leave it until the last ~8 reverse
moves, so it rests at one stop for > STILL_SHARE of the frames.
stuck: theta never moves.
"""


@dataclasses.dataclass(frozen=True)
class ScanConfig:
    """Parameters of a synthetic theta scan.  Lengths in mm, angles in degrees."""
    seed: int = 0
    nSide: int = 9
    """Cobras on a side of the (rhombic) hex patch."""
    group: int = 0
    """Theta group the scan moves."""
    nMoves: int = 83
    """Moves per leg; the scan has 2 * nMoves + 2 frames."""
    noise: float = 0.005
    """Per-axis sigma of the Gaussian core of the measurement noise of every spot (MCS still
    fibres: 2.4-7 um)."""
    tailFraction: float = 0.012
    """Share of spots displaced instead by a heavy-tail error (see measurementNoise)."""
    tailRange: tuple = (0.02, 0.2)
    """Log-uniform range of the heavy-tail displacement: with the defaults the distance of a
    still spot to its cluster median has p99 ~28 um and p99.9 ~165 um, as measured."""
    offsetMax: float = 0.2
    """Largest distance of a true theta axis from its catalogue centre."""
    radiusRange: tuple = (2.0, 4.6)
    """Fibre distance from the theta axis (phi held)."""
    rangeDeg: tuple = (370.0, 390.0)
    """Angle between the CCW and CW hard stops."""
    speedJitter: float = 0.3
    """Log-normal sigma of the per-move step size."""
    stopFrames: tuple = (25, 35)
    """Range of the frames a normal cobra rests at the stop ending each leg."""
    ccwDeflection: tuple = (0.08, 0.10)
    """Range of the radial outward deflection of the fibre at the CCW stop."""
    cwDeflection: tuple = (0.02, 0.03)
    """Range of the radial inward deflection of the fibre at the CW stop."""
    nPartial: int = 2
    nSlow: int = 1
    nDwell: int = 1
    nStuck: int = 1
    dropout: float = 0.01
    """Probability that a spot is missing from its frame."""
    nanRate: float = 0.005
    """Probability that a spot is present with NaN x, y."""
    fiducialEvery: int = 4
    """One triangle centroid in this many gets a fiducial; 0 for none."""
    spuriousRate: float = 0.03
    """Probability per frame of one extra spot at random near a moved cobra."""
    nIntermittent: int = 0
    """Still other-group fibres detected in only intermittentShare of the frames."""
    intermittentShare: float = 0.6


@dataclasses.dataclass
class Scan:
    """A synthetic scan and its truth.

    Attributes
    ----------
    config : `ScanConfig`
    frames : `numpy.ndarray` of `int`
        Labelled frame ids, in scan order.
    spots : `pandas.DataFrame`
        frame, spot, x, y (mm, NaN when unmeasured), as an MCS spot table.
    spotTruth : `pandas.DataFrame`
        Same index as spots: cobra (cobraId, -1 fiducial, -2 spurious), role ('moving',
        'still', 'fiducial', 'spurious'), angle (true theta, rad, NaN unless moving), stop
        ('ccw', 'cw' at a hard stop of a moving cobra, else ''), xTrue, yTrue (noise-free
        position, deflected at the stops).
    centres : `pandas.Series`
        Complex catalogue centre by cobraId, every cobra of the patch.
    groupOf : `pandas.Series`
        Theta group by cobraId.
    cobras : `pandas.DataFrame`
        Truth per moved cobra, indexed by cobraId: kind, xAxis, yAxis (true theta axis), radius,
        ccwDeflection, cwDeflection (mm), maxDwell (largest share of frames at one noise-free
        position).
    """
    config: ScanConfig
    frames: np.ndarray
    spots: pd.DataFrame
    spotTruth: pd.DataFrame
    centres: pd.Series
    groupOf: pd.Series
    cobras: pd.DataFrame

    @property
    def nFrames(self):
        return len(self.frames)

    @property
    def moved(self):
        """Catalogue centres of the cobras the scan moved."""
        return self.centres[self.groupOf == self.config.group]

    @property
    def roles(self):
        """The labelled frames as `scans.Scan.roles` has them."""
        return scanRoles(self.frames)


def scanRoles(frames):
    """Roles of a one-repeat scan's frames in acquisition order (begin, nMoves forward, end,
    nMoves reverse): frame, role, repeat, k, as `scans.Scan.roles`."""
    nMoves = len(frames) // 2 - 1
    moves = np.arange(nMoves)
    return pd.DataFrame(dict(frame=np.asarray(frames),
                             role=['begin'] + ['forward'] * nMoves + ['end'] + ['reverse'] * nMoves,
                             repeat=0, k=np.r_[-1, moves, -1, moves]))


def hexPatch(nSide, pitch=PITCH_MM):
    """Catalogue centres and theta groups of an nSide x nSide rhombic hex patch.

    Returns
    -------
    centres : `pandas.Series`
        Complex centre (mm) by cobraId (1-based).
    groupOf : `pandas.Series`
        Group 0, 1 or 2 by cobraId; neighbours differ, same-group centres are >= pitch*sqrt(3)
        apart.
    """
    q, r = np.meshgrid(np.arange(nSide), np.arange(nSide), indexing='ij')
    q, r = q.ravel(), r.ravel()
    z = pitch * ((q + r / 2) + 1j * r * np.sqrt(3) / 2)
    index = pd.Index(np.arange(1, len(z) + 1), name='cobraId')
    return pd.Series(z, index=index), pd.Series((q - r) % 3, index=index)


def triangleCentroids(nSide, pitch=PITCH_MM):
    """Centres (complex mm) of the up-pointing lattice triangles inside the patch."""
    q, r = np.meshgrid(np.arange(nSide - 1), np.arange(nSide - 1), indexing='ij')
    q, r = q.ravel() + 1 / 3, r.ravel() + 1 / 3
    return pitch * ((q + r / 2) + 1j * r * np.sqrt(3) / 2)


def legSteps(rng, nMoves, travel, jitter):
    """Per-move angular steps (deg) of one leg, log-normally jittered, summing to `travel`."""
    w = rng.lognormal(sigma=jitter, size=nMoves)
    return travel * w / w.sum()


def thetaTrajectory(rng, kind, nMoves, rangeDeg, jitter, stopFrames=(25, 35)):
    """Theta angle (deg from the CCW stop) in each of the 2 * nMoves + 2 frames.

    Frame 0 (begin) is at the CCW stop, frames 1..nMoves follow the forward moves, frame
    nMoves + 1 (end) is at the CW stop, reached by a homing move, then the reverse moves.
    Angles are clipped to [0, rangeDeg] (hard stops).  A normal cobra reaches the stop of each
    leg `stopFrames` (range) moves before the leg ends and rests there.
    """
    zeros = np.zeros(nMoves)

    def arriving(travel):
        m = nMoves - rng.integers(stopFrames[0], stopFrames[1] + 1)
        return np.r_[legSteps(rng, m, travel, jitter), zeros[m:]]

    if kind == 'normal':
        fwd = arriving(rangeDeg * rng.uniform(low=1.0, high=1.03))
        rev = arriving(rangeDeg * rng.uniform(low=1.0, high=1.03))
    elif kind == 'partial':
        fwd = legSteps(rng, nMoves, rangeDeg * rng.uniform(low=0.3, high=0.6), jitter)
        rev = legSteps(rng, nMoves, rangeDeg * rng.uniform(low=0.3, high=0.6), jitter)
    elif kind == 'slow':
        fwd = legSteps(rng, nMoves, rng.uniform(low=15.0, high=25.0), jitter)
        rev = legSteps(rng, nMoves, rng.uniform(low=15.0, high=25.0), jitter)
    elif kind == 'dwell':
        fwd = np.r_[legSteps(rng, 10, rangeDeg * 1.05, jitter), zeros[10:]]
        rev = np.r_[zeros[8:], legSteps(rng, 8, rangeDeg * 1.05, jitter)]
    elif kind == 'stuck':
        return np.zeros(2 * nMoves + 2)
    else:
        raise ValueError(f'unknown kind {kind}')
    angles = [0.0]
    for step in fwd:
        angles.append(min(angles[-1] + step, rangeDeg))
    angles.append(rangeDeg)
    for step in rev:
        angles.append(max(angles[-1] - step, 0.0))
    return np.array(angles)


def maxDwellShare(z):
    """Largest share of the positions `z` that are identical to one of them."""
    _, counts = np.unique(np.round(z, decimals=9), return_counts=True)
    return counts.max() / len(z)


def makeScan(config=ScanConfig()):
    """A synthetic theta scan with its truth; deterministic given config.seed."""
    rng = np.random.default_rng(config.seed)
    centres, groupOf = hexPatch(config.nSide)
    leg = np.arange(config.nMoves + 1)
    frames = np.r_[100 * FIRST_VISIT + leg, 100 * (FIRST_VISIT + 1) + leg]

    movedIds = groupOf.index[groupOf == config.group].to_numpy()
    special = rng.permutation(movedIds)
    kindOf = dict.fromkeys(movedIds, 'normal')
    pos = 0
    for kind, n in [('partial', config.nPartial), ('slow', config.nSlow),
                    ('dwell', config.nDwell), ('stuck', config.nStuck)]:
        for cobraId in special[pos:pos + n]:
            kindOf[cobraId] = kind
        pos += n

    rows, cobraRows = [], []
    for cobraId, centre in centres.items():
        offset = config.offsetMax * np.sqrt(rng.uniform()) * np.exp(2j * np.pi * rng.uniform())
        axis = centre + offset
        radius = rng.uniform(low=config.radiusRange[0], high=config.radiusRange[1])
        ccw = rng.uniform(low=0, high=2 * np.pi)
        if cobraId in kindOf:
            kind = kindOf[cobraId]
            rangeDeg = rng.uniform(low=config.rangeDeg[0], high=config.rangeDeg[1])
            ccwDeflection = rng.uniform(low=config.ccwDeflection[0], high=config.ccwDeflection[1])
            cwDeflection = rng.uniform(low=config.cwDeflection[0], high=config.cwDeflection[1])
            degrees = thetaTrajectory(rng, kind, config.nMoves, rangeDeg, config.speedJitter,
                                      stopFrames=config.stopFrames)
            role = 'still' if kind == 'stuck' else 'moving'
            stop = np.where(degrees == 0, 'ccw', np.where(degrees == rangeDeg, 'cw', ''))
            if role == 'still':
                stop[:] = ''
            r = radius + np.where(stop == 'ccw', ccwDeflection, 0) - np.where(stop == 'cw', cwDeflection, 0)
            angle = ccw + np.deg2rad(degrees)
            z = axis + r * np.exp(1j * angle)
            cobraRows.append(dict(cobraId=cobraId, kind=kind, xAxis=axis.real, yAxis=axis.imag,
                                  radius=radius, ccwDeflection=ccwDeflection,
                                  cwDeflection=cwDeflection, maxDwell=maxDwellShare(z)))
            rows.append(pd.DataFrame(dict(frame=frames, cobra=cobraId, role=role,
                                          angle=angle if role == 'moving' else np.nan, stop=stop,
                                          xTrue=z.real, yTrue=z.imag)))
        else:
            z = axis + radius * np.exp(1j * ccw)
            rows.append(pd.DataFrame(dict(frame=frames, cobra=cobraId, role='still', angle=np.nan,
                                          stop='', xTrue=z.real, yTrue=z.imag)))
    if config.fiducialEvery:
        for z in triangleCentroids(config.nSide)[::config.fiducialEvery]:
            rows.append(pd.DataFrame(dict(frame=frames, cobra=-1, role='fiducial', angle=np.nan,
                                          stop='', xTrue=z.real, yTrue=z.imag)))
    truth = pd.concat(rows, ignore_index=True)

    present = rng.uniform(size=len(truth)) >= config.dropout
    if config.nIntermittent:
        stillIds = groupOf.index[groupOf != config.group].to_numpy()
        for cobraId in rng.choice(stillIds, size=config.nIntermittent, replace=False):
            sel = (truth.cobra == cobraId).to_numpy()
            seen = rng.permutation(sel.sum()) < round(config.intermittentShare * sel.sum())
            present[np.flatnonzero(sel)[~seen]] = False
    truth = truth[present]

    nSpurious = rng.binomial(len(frames), config.spuriousRate)
    if nSpurious:
        near = centres[rng.choice(movedIds, size=nSpurious)].to_numpy()
        z = near + 4.5 * np.sqrt(rng.uniform(size=nSpurious)) * np.exp(2j * np.pi * rng.uniform(size=nSpurious))
        truth = pd.concat([truth, pd.DataFrame(dict(frame=rng.choice(frames, size=nSpurious), cobra=-2,
                                                    role='spurious', angle=np.nan, stop='',
                                                    xTrue=z.real, yTrue=z.imag))],
                          ignore_index=True)

    truth = truth.sample(frac=1.0, random_state=rng.integers(2 ** 31)).sort_values('frame', kind='stable')
    truth = truth.reset_index(drop=True)
    error = measurementNoise(rng, len(truth), config.noise, tailFraction=config.tailFraction,
                             tailRange=config.tailRange)
    x, y = truth.xTrue + error.real, truth.yTrue + error.imag
    nan = rng.uniform(size=len(truth)) < config.nanRate
    spots = pd.DataFrame(dict(frame=truth.frame.to_numpy(),
                              spot=truth.groupby('frame').cumcount().to_numpy(),
                              x=np.where(nan, np.nan, x), y=np.where(nan, np.nan, y)))
    cobras = pd.DataFrame(cobraRows).set_index('cobraId')
    return Scan(config=config, frames=frames, spots=spots,
                spotTruth=truth[['cobra', 'role', 'angle', 'stop', 'xTrue', 'yTrue']],
                centres=centres, groupOf=groupOf, cobras=cobras)


def measurementNoise(rng, n, sigma, tailFraction=0.0, tailRange=(0.02, 0.2)):
    """Complex measurement errors (mm): per-axis Gaussian of `sigma`, except a `tailFraction`
    of them displaced by a log-uniform distance within `tailRange` in a random direction."""
    error = rng.normal(scale=sigma, size=n) + 1j * rng.normal(scale=sigma, size=n)
    tail = rng.uniform(size=n) < tailFraction
    distance = np.exp(rng.uniform(low=np.log(tailRange[0]), high=np.log(tailRange[1]), size=tail.sum()))
    error[tail] = distance * np.exp(2j * np.pi * rng.uniform(size=tail.sum()))
    return error


def measured(scan):
    """The scan's spots with finite x and y, as the driver keeps them."""
    return scan.spots[np.isfinite(scan.spots.x) & np.isfinite(scan.spots.y)]


def circlePoints(rng, centre, radius, angles, noise):
    """Complex points on a circle at `angles` (rad) with per-axis Gaussian noise (mm)."""
    z = centre + radius * np.exp(1j * np.asarray(angles))
    return z + rng.normal(scale=noise, size=z.shape) + 1j * rng.normal(scale=noise, size=z.shape)


def centreCovariance(angles, noise):
    """Covariance (mm^2) of a geometric circle fit's (xc, yc, radius) for points at `angles`.

    Linearised: each point gives a radial residual with per-axis noise sigma `noise`, whose
    derivatives with respect to (xc, yc, radius) are (-cos, -sin, -1).
    """
    a = np.asarray(angles)
    J = np.c_[-np.cos(a), -np.sin(a), -np.ones(len(a))]
    return noise ** 2 * np.linalg.pinv(J.T @ J)


# ------------------------------------------------------------------------------------------------
# phi scans

PHI_KINDS = ('normal', 'partial', 'stuck', 'dead')
"""Behaviour of a cobra in a phi scan.

normal: opens phi over the full range, reaching the stop of each leg a few moves before the leg
ends and resting there.
partial: covers 40-70% of the range on each leg, from the stop it starts at.
stuck: phi never moves; the fibre stays folded near the centre.
dead: no spot at all.
"""


@dataclasses.dataclass(frozen=True)
class PhiScanConfig:
    """Parameters of a synthetic phi scan: every cobra of the patch moves phi, theta held at a
    common global angle.  Lengths in mm, angles in degrees."""
    seed: int = 0
    nSide: int = 9
    nMoves: int = 41
    """Moves per leg; the scan has 2 * nMoves + 2 frames."""
    noise: float = 0.005
    tailFraction: float = 0.012
    tailRange: tuple = (0.02, 0.2)
    offsetMax: float = 0.2
    """Largest distance of a true theta axis from its catalogue centre."""
    l1Range: tuple = (2.3, 2.5)
    l2Range: tuple = (2.25, 2.55)
    foldedRange: tuple = (0.15, 0.6)
    """Distance of the folded fibre (begin frame, CCW stop) from the theta axis."""
    rangeDeg: tuple = (180.0, 190.0)
    """Phi angle between the CCW (folded) and CW stops."""
    thetaDeg: float = 30.0
    """Global angle every theta arm is held at."""
    speedJitter: float = 0.3
    stopFrames: tuple = (2, 8)
    """Range of the frames a normal cobra rests at the stop ending each leg."""
    deflection: tuple = (0.01, 0.03)
    """Range of the radial deflection of the fibre at either stop (outward at CCW, inward at
    CW)."""
    nPartial: int = 3
    nStuck: int = 1
    nDead: int = 1
    dropout: float = 0.01
    nanRate: float = 0.005
    fiducialEvery: int = 4
    spuriousRate: float = 0.03


@dataclasses.dataclass
class PhiScan:
    """A synthetic phi scan and its truth.

    Attributes
    ----------
    config : `PhiScanConfig`
    frames : `numpy.ndarray` of `int`
        Labelled frame ids, in scan order.
    spots : `pandas.DataFrame`
        frame, spot, x, y (mm, NaN when unmeasured).
    spotTruth : `pandas.DataFrame`
        Same index as spots: cobra (cobraId, -1 fiducial, -2 spurious), role ('moving', 'still',
        'fiducial', 'spurious'), angle (phi angle opened from the CCW stop, rad, NaN unless
        moving), stop ('ccw', 'cw' or ''), xTrue, yTrue.
    centres : `pandas.Series`
        Complex catalogue centre by cobraId.
    cobras : `pandas.DataFrame`
        Truth by cobraId: kind, xAxis, yAxis (theta axis), xElbow, yElbow (phi axis), l1, l2
        (phi radius).
    """
    config: PhiScanConfig
    frames: np.ndarray
    spots: pd.DataFrame
    spotTruth: pd.DataFrame
    centres: pd.Series
    cobras: pd.DataFrame

    @property
    def nFrames(self):
        return len(self.frames)

    @property
    def roles(self):
        return scanRoles(self.frames)

    def byFrame(self):
        """frame id -> complex finite spots of the frame, and the spots' index in `spots`."""
        s = measured(self)
        z = (s.x + 1j * s.y).to_numpy()
        out, index = {}, {}
        for f, rows in s.groupby('frame').indices.items():
            out[f] = z[rows]
            index[f] = s.index[rows]
        for f in self.frames:
            out.setdefault(f, np.array([], dtype=complex))
            index.setdefault(f, s.index[:0])
        return out, index


def phiTrajectory(rng, kind, nMoves, rangeDeg, jitter, stopFrames=(2, 8)):
    """Phi angle opened from the CCW stop (deg) in each of the 2 * nMoves + 2 frames, as
    `thetaTrajectory` with the phi kinds."""
    zeros = np.zeros(nMoves)

    def arriving(travel):
        m = nMoves - rng.integers(stopFrames[0], stopFrames[1] + 1)
        return np.r_[legSteps(rng, m, travel, jitter), zeros[m:]]

    if kind == 'normal':
        fwd = arriving(rangeDeg * rng.uniform(low=1.0, high=1.03))
        rev = arriving(rangeDeg * rng.uniform(low=1.0, high=1.03))
    elif kind == 'partial':
        fwd = legSteps(rng, nMoves, rangeDeg * rng.uniform(low=0.4, high=0.7), jitter)
        rev = legSteps(rng, nMoves, rangeDeg * rng.uniform(low=0.4, high=0.7), jitter)
    elif kind in ('stuck', 'dead'):
        return np.zeros(2 * nMoves + 2)
    else:
        raise ValueError(f'unknown kind {kind}')
    angles = [0.0]
    for step in fwd:
        angles.append(min(angles[-1] + step, rangeDeg))
    angles.append(rangeDeg)
    for step in rev:
        angles.append(max(angles[-1] - step, 0.0))
    return np.array(angles)


def makePhiScan(config=PhiScanConfig()):
    """A synthetic phi scan with its truth; deterministic given config.seed."""
    rng = np.random.default_rng(config.seed)
    centres, _ = hexPatch(config.nSide)
    leg = np.arange(config.nMoves + 1)
    frames = np.r_[100 * FIRST_VISIT + leg, 100 * (FIRST_VISIT + 1) + leg]
    special = rng.permutation(centres.index.to_numpy())
    kindOf = dict.fromkeys(centres.index, 'normal')
    pos = 0
    for kind, n in [('partial', config.nPartial), ('stuck', config.nStuck), ('dead', config.nDead)]:
        for cobraId in special[pos:pos + n]:
            kindOf[cobraId] = kind
        pos += n
    theta = np.deg2rad(config.thetaDeg)

    rows, cobraRows = [], []
    for cobraId, centre in centres.items():
        kind = kindOf[cobraId]
        axis = centre + config.offsetMax * np.sqrt(rng.uniform()) * np.exp(2j * np.pi * rng.uniform())
        l1 = rng.uniform(low=config.l1Range[0], high=config.l1Range[1])
        l2 = rng.uniform(low=config.l2Range[0], high=config.l2Range[1])
        lo = max(config.foldedRange[0], abs(l1 - l2) + 0.01)
        folded = rng.uniform(low=lo, high=max(lo, config.foldedRange[1]))
        phiCcw = np.arccos((folded ** 2 - l1 ** 2 - l2 ** 2) / (2 * l1 * l2))
        rangeDeg = rng.uniform(low=config.rangeDeg[0], high=config.rangeDeg[1])
        deflection = rng.uniform(low=config.deflection[0], high=config.deflection[1], size=2)
        degrees = phiTrajectory(rng, kind, config.nMoves, rangeDeg, config.speedJitter,
                                stopFrames=config.stopFrames)
        moving = kind in ('normal', 'partial')
        stop = np.where(degrees == 0, 'ccw', np.where(degrees == rangeDeg, 'cw', ''))
        if not moving:
            stop[:] = ''
        r = l2 + np.where(stop == 'ccw', deflection[0], 0) - np.where(stop == 'cw', deflection[1], 0)
        elbow = axis + l1 * np.exp(1j * theta)
        opened = np.deg2rad(degrees)
        z = elbow + r * np.exp(1j * (theta + phiCcw - opened))
        cobraRows.append(dict(cobraId=cobraId, kind=kind, xAxis=axis.real, yAxis=axis.imag,
                              xElbow=elbow.real, yElbow=elbow.imag, l1=l1, l2=l2, folded=folded))
        if kind != 'dead':
            rows.append(pd.DataFrame(dict(frame=frames, cobra=cobraId, role='moving' if moving else 'still',
                                          angle=opened if moving else np.nan, stop=stop,
                                          xTrue=z.real, yTrue=z.imag)))
    if config.fiducialEvery:
        for z in triangleCentroids(config.nSide)[::config.fiducialEvery]:
            rows.append(pd.DataFrame(dict(frame=frames, cobra=-1, role='fiducial', angle=np.nan,
                                          stop='', xTrue=z.real, yTrue=z.imag)))
    truth = pd.concat(rows, ignore_index=True)
    truth = truth[rng.uniform(size=len(truth)) >= config.dropout]
    nSpurious = rng.binomial(len(frames), config.spuriousRate)
    if nSpurious:
        near = centres.to_numpy()[rng.integers(0, len(centres), size=nSpurious)]
        z = near + 4.5 * np.sqrt(rng.uniform(size=nSpurious)) * np.exp(2j * np.pi * rng.uniform(size=nSpurious))
        truth = pd.concat([truth, pd.DataFrame(dict(frame=rng.choice(frames, size=nSpurious), cobra=-2,
                                                    role='spurious', angle=np.nan, stop='',
                                                    xTrue=z.real, yTrue=z.imag))], ignore_index=True)
    truth = truth.sample(frac=1.0, random_state=rng.integers(2 ** 31)).sort_values('frame', kind='stable')
    truth = truth.reset_index(drop=True)
    error = measurementNoise(rng, len(truth), config.noise, tailFraction=config.tailFraction,
                             tailRange=config.tailRange)
    nan = rng.uniform(size=len(truth)) < config.nanRate
    x, y = truth.xTrue + error.real, truth.yTrue + error.imag
    spots = pd.DataFrame(dict(frame=truth.frame.to_numpy(), spot=truth.groupby('frame').cumcount().to_numpy(),
                              x=np.where(nan, np.nan, x), y=np.where(nan, np.nan, y)))
    return PhiScan(config=config, frames=frames, spots=spots,
                   spotTruth=truth[['cobra', 'role', 'angle', 'stop', 'xTrue', 'yTrue']],
                   centres=centres, cobras=pd.DataFrame(cobraRows).set_index('cobraId'))
