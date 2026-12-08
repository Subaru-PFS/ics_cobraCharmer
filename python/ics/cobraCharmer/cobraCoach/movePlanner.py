"""movePlanner.py — plan the two-step move so neighbouring cobras do not collide.

The two-step strategy sends every cobra whose target needs the arms opened beyond
60 degrees to an intermediate point first: phi at 60 degrees, on the line from the
cobra centre to its target.  There the fibre tip is close enough to its own centre
that no two neighbours can touch.  The second step then goes straight out along that
line to the target, with the motors synchronized (CobraCoach._syncArms).

Straight lines can still meet.  Simulating the second step in trajectory mode on the
real calibration shows a few neighbour pairs per configuration colliding on the way,
although both the intermediate and the final configurations are clear.  Some only
collide because they move at the same time; the others because one cobra's target lies
where its neighbour's tip waits at 60 degrees.  The planner simulates the second step,
finds the colliding pairs, and resolves each by changing, for one cobra of the pair:

  order - it moves in a later RUN (a "wave"), after its neighbour has arrived;
  fold  - it also waits more folded (phi at foldPhiDeg) so its neighbour can pass,
          then goes straight from there.

It re-simulates the whole field after every round, since fixing one pair can create a
conflict with a third cobra, and reports what it could not resolve.

Collision model: as ics_cobraOps CollisionSimulator, which checks the same moves at
target selection.  Each cobra's phi arm, the segment from its elbow to its fibre tip,
is a link of radius linkRadius (1 mm); two cobras collide when their links are closer
than the sum of their radii.  Theta arms are ignored.
Bad cobras are left out: where they really sit is not known.

Everything is simulated from the motor maps.  Real motor speeds differ, so conflicts
that are only a matter of timing are resolved less reliably than geometric ones.

Arrays follow targetValidation's convention: (nCobras,) and indexed by cobra index.
"""
import contextlib
import copy
import logging
from dataclasses import dataclass, field

import numpy as np

from ics.cobraCharmer import cobraState
from ics.cobraCharmer import targetValidation
from ics.cobraCharmer.cobraCoach.trajectory import Trajectories

logger = logging.getLogger('movePlanner')

VIA_PHI_DEG = 60.0
FOLD_PHI_DEG = 30.0
NEIGHBOUR_DISTANCE = 10.0   # mm between centres; the pitch is ~8 mm, the next ring ~14 mm
LINK_RADIUS = 1.0           # mm; ics_cobraOps CobraGroup.COBRA_LINK_RADIUS


@dataclass
class SecondStepPlan:
    """How to run the two-step move.

    thetasVia, phisVia : (nCobras,) local angles of the intermediate point; equal to the
        target for cobras that need no intermediate point, NaN for cobras not moved.
    waves : list of int arrays; the cobra indices moving in each RUN of the second
        step's first move, in order.
    folded : int array, cobras whose intermediate point was folded to foldPhiDeg.
    unresolved : list of (cobraA, cobraB, wave) pairs still colliding.
    finalCollisions : list of (cobraA, cobraB) pairs colliding at their targets, which
        no plan can fix: the targets themselves conflict.
    """
    thetasVia: np.ndarray
    phisVia: np.ndarray
    waves: list
    folded: np.ndarray
    unresolved: list = field(default_factory=list)
    finalCollisions: list = field(default_factory=list)

    def summary(self):
        return (f'{len(self.waves)} wave(s) of {[len(w) for w in self.waves]} cobras, '
                f'{len(self.folded)} folded, {len(self.unresolved)} unresolved pair(s), '
                f'{len(self.finalCollisions)} pair(s) colliding at their targets')


def viaAngles(calibModel, thetas, phis, phiDeg=VIA_PHI_DEG):
    """Intermediate point for every cobra: phi opened to phiDeg, on the line to the target.

    The point is on the ray from the cobra centre through its target, at the radius
    where the arms are phiDeg apart, r = sqrt(L1**2 + L2**2 - 2*L1*L2*cos(phiDeg)), and
    is solved for its angles exactly.  For equal arms that is theta taking up half of the
    phi given back; for real, unequal arms the half is only approximate, and the exact
    solve also never needs clipping at a theta hard stop, which would take the point off
    the line.  Where the theta range overlaps, the theta nearer the half rule's is used.

    Near theta's CW hard stop the line may only be reachable with theta about a turn
    away, which would sweep the arm right round on the way out; a point whose theta is
    more than 30 degrees from the half rule's, or that cannot be solved, falls back to
    the half rule clipped at the stop, as before.

    Cobras whose target phi is not beyond phiDeg keep their target.

    Returns (thetasVia, phisVia, needsVia), all (nCobras,).
    """
    m = calibModel
    limitPhi = np.deg2rad(phiDeg) - m.phiIn - np.pi
    with np.errstate(invalid='ignore'):
        needsVia = phis > limitPhi
    thetasVia, phisVia = thetas.copy(), phis.copy()
    thetaRange = targetValidation.thetaRange(m)

    # the half rule: the approximation, and the fallback
    idx = np.flatnonzero(needsVia)
    halfTheta = thetas[idx] + (phis[idx] - limitPhi[idx]) / 2
    thetasVia[idx] = np.minimum(halfTheta, thetaRange[idx])
    phisVia[idx] = limitPhi[idx]

    # exact: on the ray through the target, at the radius of phiDeg
    target = _anglesToPositions(m, idx, thetas[idx], phis[idx])
    ray = target - m.centers[idx]
    L1, L2 = m.L1[idx], m.L2[idx]
    radius = np.sqrt(L1**2 + L2**2 - 2 * L1 * L2 * np.cos(np.deg2rad(phiDeg)))
    with np.errstate(invalid='ignore', divide='ignore'):
        via = m.centers[idx] + radius * ray / np.abs(ray)
    tht, phi, flags = targetValidation.anglesFromPositions(m, idx, via)
    tht, phi, ok = tht[:, 0], phi[:, 0], (flags[:, 0] & targetValidation.SOLUTION_OK) != 0
    # theta is solved in [0, 2pi); past the overlap the same direction is also theta + 2pi
    alt = tht + 2 * np.pi
    useAlt = (alt <= thetaRange[idx]) & (np.abs(alt - halfTheta) < np.abs(tht - halfTheta))
    tht = np.where(useAlt, alt, tht)
    ok &= np.isfinite(tht) & np.isfinite(phi)
    with np.errstate(invalid='ignore'):
        ok &= np.abs(tht - halfTheta) < np.deg2rad(30)
    thetasVia[idx[ok]] = tht[ok]
    phisVia[idx[ok]] = phi[ok]
    if not ok.all():
        logger.info(f'{(~ok).sum()} intermediate points off the line (theta stop), half rule used')
    return thetasVia, phisVia, needsVia


def _anglesToPositions(calibModel, idx, thetas, phis):
    """Fibre positions of cobras idx at local angles (as PFI.anglesToPositions, stateless)."""
    m = calibModel
    ang1 = m.tht0[idx] + thetas
    ang2 = ang1 + phis + m.phiIn[idx]
    return m.centers[idx] + m.L1[idx] * np.exp(1j * ang1) + m.L2[idx] * np.exp(1j * ang2)


def neighbourPairs(calibModel, cobraIdx, maxDistance=NEIGHBOUR_DISTANCE):
    """Index pairs (I, J), I < J, of the given cobras whose centres are within maxDistance."""
    cobraIdx = np.asarray(cobraIdx)
    c = calibModel.centers[cobraIdx]
    d = np.abs(c[:, None] - c[None, :])
    i, j = np.where(np.triu(d < maxDistance, 1))
    return cobraIdx[i], cobraIdx[j]


def _segDist(p, a, b):
    """Distance from points p to segments a-b (complex, broadcast)."""
    ab = b - a
    t = np.clip(np.real((p - a) * np.conj(ab)) / np.maximum(np.abs(ab)**2, 1e-12), 0, 1)
    return np.abs(p - (a + t * ab))


def _cross(u, v):
    return np.imag(np.conj(u) * v)


def linkDistance(tipA, elbowA, tipB, elbowB):
    """Shortest distance (mm) between the phi arms elbow-tip of two cobras.  Arrays broadcast.

    Zero where the segments cross.
    """
    d = np.minimum(np.minimum(_segDist(tipA, elbowB, tipB), _segDist(elbowA, elbowB, tipB)),
                   np.minimum(_segDist(tipB, elbowA, tipA), _segDist(elbowB, elbowA, tipA)))
    uA, uB = tipA - elbowA, tipB - elbowB
    crossing = ((_cross(uA, elbowB - elbowA) * _cross(uA, tipB - elbowA) < 0) &
                (_cross(uB, elbowA - elbowB) * _cross(uB, tipA - elbowB) < 0))
    return np.where(crossing, 0.0, d)


def pairClearance(tipA, elbowA, tipB, elbowB, separation=2 * LINK_RADIUS):
    """Clearance (mm) of two cobras; negative means they touch.  Arrays broadcast.

    separation is the closest the two phi arms may come: the sum of their link radii.
    """
    return linkDistance(tipA, elbowA, tipB, elbowB) - separation


@contextlib.contextmanager
def _trajectorySandbox(cc, maxTotalSteps):
    """Run cc in trajectory mode, putting everything a simulated move touches back after."""
    saved = (cc.trajectoryMode, cc.trajectory, cc.cobraInfo.copy(), cc.moveInfo.copy(),
             copy.deepcopy(cobraState.motorScales), cc.maxTotalSteps)
    cc.trajectoryMode = True
    cc.maxTotalSteps = maxTotalSteps
    try:
        yield
    finally:
        cc.maxTotalSteps = saved[5]
        cc.trajectoryMode, cc.trajectory = saved[0], saved[1]
        cc.cobraInfo[:] = saved[2]
        cc.moveInfo[:] = saved[3]
        cobraState.motorScales.clear()
        cobraState.motorScales.update(saved[4])


class _Simulator:
    """Tip and elbow paths of synchronized moves, from the motor maps."""

    def __init__(self, cc, known, timeStep):
        self.cc = cc
        self.known = known              # cobras whose angles are known: the rest stay put
        self.timeStep = timeStep

    def run(self, movers, nowTh, nowPh, toTh, toPh):
        """One RUN moving `movers` from (nowTh, nowPh) to (toTh, toPh).

        Returns (tips, elbows), each (nCobras, nTimes); cobras not moving sit at now.
        """
        cc = self.cc
        known = self.known
        cc.setCurrentAngles(cc.allCobras[known], nowTh[known], nowPh[known])
        if len(movers) > 0:
            cc.trajectory = Trajectories(cc.nCobras, cc.calibModel, timeStep=self.timeStep)
            cc.moveToAngles(cc.allCobras[movers], toTh[movers], toPh[movers],
                            False, False, True, sync=True)
            thetaT, phiT = (a.copy() for a in cc.trajectory.movements[-1])
        else:
            thetaT, phiT = nowTh[:, None].copy(), nowPh[:, None].copy()
        still = np.ones(cc.nCobras, bool)
        still[movers] = False
        thetaT[still] = nowTh[still, None]
        phiT[still] = nowPh[still, None]
        thetaT[~known] = 0
        phiT[~known] = 0
        return (cc.pfi.anglesToPositions(cc.allCobras, thetaT, phiT),
                cc.pfi.anglesToElbowPositions(cc.allCobras, thetaT))


def planSecondStep(cc, cIds, thetas, phis, linkRadius=LINK_RADIUS, maxWaves=3, maxRounds=8,
                   viaPhiDeg=VIA_PHI_DEG, foldPhiDeg=FOLD_PHI_DEG, timeStep=10, maxTotalSteps=None,
                   noVia=None):
    """Plan the two-step move of cobras cIds to local angles (thetas, phis).

    Simulates the second step's first move, which carries each cobra from its
    intermediate point most of the way to its target, and resolves colliding neighbour
    pairs by order and folding (see the module docstring).  Later convergence
    iterations are small and are not planned.

    cc is left as it was: positions, move information and learned scales are restored.

    Parameters
    ----------
    cc : CobraCoach
    cIds : int array
        Cobras to move.  Other good cobras are treated as fixed where cc last saw them.
    thetas, phis : arrays, same length as cIds
        Target local angles.
    linkRadius : float or (nCobras,) array
        Radius of each phi arm link, mm; two arms collide closer than the sum of theirs.
    maxWaves : int
        Most RUNs the second step's first move may take.
    maxRounds : int
        Most simulate-and-resolve rounds.
    viaPhiDeg, foldPhiDeg : float
        Phi (angle between the arms) at the intermediate point, normal and folded.
    noVia : bool array, same length as cIds, optional
        Cobras that go straight to their targets on their own schedule (e.g. to a black
        dot): never given an intermediate point, never held or folded.  They are
        simulated standing at their targets.
    maxTotalSteps : int, optional
        Step limit for the planned moves; the waves must be run with the same limit.
        Default: twice cc.maxTotalSteps, as the first step uses, so that the first move
        reaches the target: a move cut short ends somewhere the plan did not check.

    Returns
    -------
    SecondStepPlan
    """
    m = cc.calibModel
    n = cc.nCobras
    cIds = np.asarray(cIds, dtype=int)
    linkRadius = np.broadcast_to(np.asarray(linkRadius, dtype=float), (n,))

    good = np.zeros(n, bool)
    good[cc.goodIdx] = True
    moving = np.zeros(n, bool)
    moving[cIds] = True
    if np.any(moving & ~good):
        # PFI does not move bad cobras, and where they sit is not known: leave them out
        logger.warning(f'bad cobras are not planned: {np.flatnonzero(moving & ~good)}')
        moving &= good

    # targets for everybody: commanded cobras go to their targets, others stay where they are
    toTh = cc.cobraInfo['thetaAngle'].astype(float)
    toPh = cc.cobraInfo['phiAngle'].astype(float)
    toTh[cIds] = thetas
    toPh[cIds] = phis
    known = good & np.isfinite(toTh) & np.isfinite(toPh)
    if np.any(good & ~known):
        logger.warning(f'{(good & ~known).sum()} good cobras have unknown angles and are ignored')

    straight = np.zeros(n, bool)
    if noVia is not None:
        if len(noVia) != len(cIds):
            raise RuntimeError('noVia must have one entry per cobra of cIds')
        straight[cIds] = noVia

    viaTh, viaPh, needsVia = viaAngles(m, toTh, toPh, viaPhiDeg)
    foldTh, foldPh, canFold = viaAngles(m, toTh, toPh, foldPhiDeg)
    needsVia &= moving & ~straight
    # any commanded cobra whose target opens the arms beyond foldPhiDeg can wait folded,
    # including one that needs no intermediate point and would otherwise stand still
    canFold &= moving & ~straight
    viaTh[~needsVia], viaPh[~needsVia] = toTh[~needsVia], toPh[~needsVia]

    I, J = neighbourPairs(m, np.flatnonzero(known))
    separation = linkRadius[I] + linkRadius[J]

    if maxTotalSteps is None:
        maxTotalSteps = 2 * cc.maxTotalSteps

    with _trajectorySandbox(cc, maxTotalSteps):
        sim = _Simulator(cc, known, timeStep)

        # targets that conflict are targeting's problem, not this planner's
        tips, elbows = sim.run([], toTh, toPh, toTh, toPh)
        atTarget = pairClearance(tips[I, 0], elbows[I, 0], tips[J, 0], elbows[J, 0], separation) < 0
        finalCollisions = list(zip(I[atTarget], J[atTarget]))
        if finalCollisions:
            logger.warning(f'{len(finalCollisions)} neighbour pairs collide at their targets')

        waveOf = np.full(n, -1)
        waveOf[needsVia] = 0
        folded = np.zeros(n, bool)
        given_up = set()
        conflicts = []

        for rnd in range(maxRounds + 1):
            startTh = np.where(folded, foldTh, viaTh)
            startPh = np.where(folded, foldPh, viaPh)

            # simulate the waves in order; keep every cobra's path from the RUN it moved
            # in, and where the cobras that do not move in this step stand
            nowTh, nowPh = startTh.copy(), startPh.copy()
            pathTip = np.zeros(n, object)
            pathElbow = np.zeros(n, object)
            conflicts = []
            nWaves = waveOf.max() + 1
            for w in range(nWaves):
                movers = np.flatnonzero(waveOf == w)
                tips, elbows = sim.run(movers, nowTh, nowPh, toTh, toPh)
                if w == 0:
                    for c in np.flatnonzero(known & (waveOf < 0)):
                        pathTip[c], pathElbow[c] = tips[c, :1], elbows[c, :1]
                for c in movers:
                    pathTip[c], pathElbow[c] = tips[c], elbows[c]
                clr = pairClearance(tips[I], elbows[I], tips[J], elbows[J], separation[:, None]).min(axis=1)
                involved = (waveOf[I] == w) | (waveOf[J] == w)
                hit = (clr < 0) & ~atTarget & involved
                conflicts += [(a, b, w) for a, b in zip(I[hit], J[hit])]
                nowTh[movers], nowPh[movers] = toTh[movers], toPh[movers]

            open_ = [(a, b, w) for a, b, w in conflicts if (a, b) not in given_up]
            logger.info(f'round {rnd}: {nWaves} wave(s), {len(conflicts)} conflicts, '
                        f'{len(open_)} to resolve')
            if not open_ or rnd == maxRounds:
                break

            # fold paths for the cobras that might need them: one batch, shape only
            cand = sorted({c for a, b, _ in open_ for c in (a, b) if canFold[c] and not folded[c]})
            foldTip = {}
            if cand:
                cand = np.array(cand, dtype=int)
                fNowTh, fNowPh = toTh.copy(), toPh.copy()
                fNowTh[cand], fNowPh[cand] = foldTh[cand], foldPh[cand]
                fTips, fElbows = sim.run(cand, fNowTh, fNowPh, toTh, toPh)
                for c in cand:
                    foldTip[c] = (fTips[c], fElbows[c], fTips[c, 0], fElbows[c, 0])

            changed = set()
            for a, b, w in open_:
                if a in changed or b in changed:
                    continue        # re-simulate first: its neighbourhood has changed
                fix = _resolve(a, b, w, waveOf, needsVia, canFold, folded, pathTip, pathElbow,
                               foldTip, linkRadius[a] + linkRadius[b], maxWaves)
                if fix is None:
                    given_up.add((a, b))
                    continue
                who, newWave, fold = fix
                waveOf[who] = newWave
                folded[who] |= fold
                changed.add(who)
            if not changed:
                break

    waves = [np.flatnonzero(waveOf == w) for w in range(waveOf.max() + 1)]
    waves = [w for w in waves if len(w) > 0]
    thetasVia = np.full(n, np.nan)
    phisVia = np.full(n, np.nan)
    thetasVia[cIds] = np.where(folded, foldTh, viaTh)[cIds]
    phisVia[cIds] = np.where(folded, foldPh, viaPh)[cIds]
    plan = SecondStepPlan(thetasVia=thetasVia, phisVia=phisVia, waves=waves,
                          folded=np.flatnonzero(folded),
                          unresolved=[(int(a), int(b), int(w)) for a, b, w in conflicts],
                          finalCollisions=[(int(a), int(b)) for a, b in finalCollisions])
    logger.info(f'second step plan: {plan.summary()}')
    return plan


def _resolve(a, b, w, waveOf, needsVia, canFold, folded, pathTip, pathElbow, foldTip, separation,
             maxWaves):
    """One fix for a pair colliding in wave w, or None.

    Tries, for each cobra of the pair in turn as the one that waits: moving it in the
    wave after its neighbour's, then also folding it.  A cobra that needed no
    intermediate point can still fold out of the way and move to its target in a later
    wave.  A fix is accepted when the pair alone would be clear: the neighbour's path
    against the waiting cobra standing still, and the waiting cobra's path against the
    neighbour standing at its target.
    """
    for waiter, other in ((b, a), (a, b)):
        if not (needsVia[waiter] or canFold[waiter]):
            continue                        # it has nowhere to wait
        otherTip, otherElbow = pathTip[other], pathElbow[other]
        otherEnd = (otherTip[-1], otherElbow[-1])
        otherMoves = waveOf[other] >= 0
        if otherMoves:
            later = max(waveOf[other], w) + 1
            if later >= maxWaves:
                continue
        else:
            later = waveOf[waiter]          # the other never moves: waiting cannot help
            if later < 0:
                continue

        # 1. wait in the next wave, at its current intermediate point
        wTip, wElbow = pathTip[waiter], pathElbow[waiter]
        if (otherMoves and needsVia[waiter] and
                pairClearance(otherTip, otherElbow, wTip[0], wElbow[0], separation).min() >= 0 and
                pairClearance(wTip, wElbow, otherEnd[0], otherEnd[1], separation).min() >= 0):
            return waiter, later, False

        # 2. wait folded, then go straight from there
        if folded[waiter] or waiter not in foldTip:
            continue
        fTip, fElbow, fTip0, fElbow0 = foldTip[waiter]
        if (pairClearance(otherTip, otherElbow, fTip0, fElbow0, separation).min() >= 0 and
                pairClearance(fTip, fElbow, otherEnd[0], otherEnd[1], separation).min() >= 0):
            return waiter, later, True
    return None
