#!/usr/bin/env python
"""Where do moveToPfsDesign's iterations go?  A report from its run directories.

    python tools/convergenceReport.py RUNDIR [RUNDIR ...] [--tolerance 0.01] [--plot out.png]

Reads, from each run directory that moveToPfsDesign wrote:
    moves.npy            (1, nCommanded, nIter) or (nCommanded, nIter), engineer.moveDtype
    targets.npy          (nCommanded,) complex target positions
    cobra_filtering.npz  final_moving_cobras, to_black_dot   (optional)
    motor_scales.csv     on-time scales learned by the end    (optional)

and reports, over the cobras converging to science/fiducial targets (dot cobras are
counted apart: their target moves along a ramp):

  1. reached   - fraction within tolerance after each iteration, and the iteration by
                 which 50/90/95/99% are in: what an 8-iteration budget would give.
  2. shrink    - per iteration, distance after / distance before, for cobras not yet
                 in: the error each correction leaves.  This is about the remaining
                 speed error; it should fall as the scales are learned.
  3. steps     - median steps per iteration, and how many moves hit the step limit.
  4. tail      - the cobras not in by the last iteration: undetected, stuck (not
                 moving), overshooting, or still closing in.
  5. scales    - spread of the learned on-time scales per motor and direction: how far
                 the motor maps were off at the start.

A cobra drops out of moveThetaPhi's loop once within tolerance, leaving zeros in later
columns; its last measured position is carried forward.  Iterations 0-1 of a two-step
move aim at the intermediate point, so their distances are to the final target only
for reference.
"""
import argparse
import csv
import pathlib
import sys

import numpy as np


def loadRun(runDir):
    runDir = pathlib.Path(runDir)
    moves = np.load(runDir / 'moves.npy')
    if moves.ndim == 3:
        moves = moves[0]
    targets = np.load(runDir / 'targets.npy')
    if len(targets) != len(moves):
        raise ValueError(f'{runDir}: {len(targets)} targets but {len(moves)} rows in moves.npy')

    toDot = np.zeros(len(moves), bool)
    filtering = runDir / 'cobra_filtering.npz'
    if filtering.exists():
        f = np.load(filtering)
        if 'final_moving_cobras' in f and 'to_black_dot' in f:
            idx = f['final_moving_cobras']
            if len(idx) == len(moves):
                toDot = np.asarray(f['to_black_dot'])[idx]

    scales = []
    scalesFile = runDir / 'motor_scales.csv'
    if scalesFile.exists():
        with open(scalesFile) as fh:
            scales = list(csv.DictReader(fh))
    return dict(name=runDir.name, moves=moves, targets=targets, toDot=toDot, scales=scales)


def distances(moves, targets):
    """(n, nIter) distance to target after each move, last measurement carried forward,
    and (n, nIter) whether that column was measured for the cobra."""
    pos = moves['position'].astype(complex)
    measured = pos != 0
    filled = pos.copy()
    for j in range(1, pos.shape[1]):
        filled[:, j] = np.where(measured[:, j], pos[:, j], filled[:, j - 1])
    d = np.abs(filled - targets[:, None])
    d[filled == 0] = np.nan
    return d, measured


def pct(x, q):
    x = x[np.isfinite(x)]
    return np.percentile(x, q) if len(x) else np.nan


def report(runs, tolerance):
    out = []
    p = out.append
    allD, allMeas, allMoves = [], [], []
    for r in runs:
        sel = ~r['toDot']
        d, meas = distances(r['moves'], r['targets'])
        allD.append(d[sel])
        allMeas.append(meas[sel])
        allMoves.append(r['moves'][sel])
        p(f"{r['name']}: {sel.sum()} cobras to targets, {(~sel).sum()} to dots, {d.shape[1]} iterations")
    nIter = min(d.shape[1] for d in allD)
    d = np.concatenate([x[:, :nIter] for x in allD])
    meas = np.concatenate([x[:, :nIter] for x in allMeas])
    moves = np.concatenate([x[:, :nIter] for x in allMoves])
    n = len(d)
    p(f'\n{n} cobras over {len(runs)} run(s), tolerance {tolerance} mm\n')

    # 1. reached
    inTol = d <= tolerance
    firstIn = np.where(inTol.any(axis=1), inTol.argmax(axis=1) + 1, np.inf)   # moves needed
    p('1. reached tolerance (cumulative fraction after each move)')
    p('   move  ' + ' '.join(f'{j + 1:6d}' for j in range(nIter)))
    p('   frac  ' + ' '.join(f'{(firstIn <= j + 1).mean():6.3f}' for j in range(nIter)))
    p('   median distance (mm) ' + ' '.join(f'{pct(d[:, j], 50):.4f}' for j in range(nIter)))
    for q in (50, 90, 95, 99):
        k = np.percentile(firstIn, q)
        p(f'   {q}% in by move {k:.0f}' if np.isfinite(k) else f'   {q}% not in by move {nIter}')
    p(f'   in by move 8: {(firstIn <= 8).mean():.3f}' if nIter >= 8 else '')

    # 2. shrink
    p('\n2. distance after / before each move, cobras not yet in (median, p90)')
    for j in range(1, nIter):
        live = (d[:, j - 1] > tolerance) & meas[:, j] & np.isfinite(d[:, j - 1])
        if live.sum() < 5:
            continue
        ratio = d[live, j] / d[live, j - 1]
        p(f'   move {j + 1:2d}: {live.sum():5d} cobras  median {np.median(ratio):.3f}  '
          f'p90 {np.percentile(ratio, 90):.3f}  grew {(ratio > 1).mean():.3f}')

    # 3. steps
    p('\n3. steps per move (median |theta|, |phi| of cobras that moved; at the cap)')
    for j in range(nIter):
        t, ph = np.abs(moves['thetaSteps'][:, j]), np.abs(moves['phiSteps'][:, j])
        moved = (t > 0) | (ph > 0)
        if not moved.any():
            continue
        cap = max(t.max(), ph.max())
        p(f'   move {j + 1:2d}: {moved.sum():5d} moved  theta {np.median(t[moved]):6.0f}  '
          f'phi {np.median(ph[moved]):6.0f}  at the largest step count ({cap}): '
          f'{((t == cap) | (ph == cap)).sum()}')

    # 4. tail
    last = d[:, -1]
    tail = np.isfinite(last) & (last > tolerance)
    p(f'\n4. not in by the last move: {tail.sum()} ({tail.mean():.3%})')
    if tail.any():
        det = moves['detected'][tail, -1]
        prev = d[tail, -2] if nIter > 1 else np.full(tail.sum(), np.nan)
        ratio = last[tail] / prev
        p(f'   undetected at the end        {(~det).sum()}')
        p(f'   stuck (last move < 10% gain) {((ratio > 0.9) & (ratio <= 1.1) & det).sum()}')
        p(f'   overshooting (grew)          {((ratio > 1.1) & det).sum()}')
        p(f'   still closing in             {((ratio <= 0.9) & det).sum()}')
        p(f'   final distance median {np.median(last[tail]):.3f} mm, p90 {np.percentile(last[tail], 90):.3f} mm')

    # 5. scales
    rows = [row for r in runs for row in r['scales']]
    if rows:
        p('\n5. learned on-time scales at the end (1.0 = motor map right)')
        for motor in ('theta', 'phi'):
            for direction in ('cw', 'ccw'):
                s = np.array([float(row['scale']) for row in rows
                              if row['motor'] == motor and row['direction'] == direction])
                if len(s):
                    p(f'   {motor:5s} {direction:3s} {len(s):5d}  median {np.median(s):.3f}  '
                      f'p10-p90 {np.percentile(s, 10):.3f}-{np.percentile(s, 90):.3f}  '
                      f'at clip (0.3/2.0) {((s <= 0.3) | (s >= 2.0)).sum()}')
    return '\n'.join(out), dict(firstIn=firstIn, d=d)


def plot(stats, tolerance, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d, firstIn = stats['d'], stats['firstIn']
    nIter = d.shape[1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    moves = np.arange(1, nIter + 1)
    ax[0].plot(moves, [(firstIn <= j).mean() for j in moves], marker='o')
    ax[0].axvline(8, ls=':', c='gray')
    ax[0].set(xlabel='move', ylabel='fraction within tolerance', ylim=(0, 1.02))
    for q in (50, 90, 99):
        ax[1].plot(moves, [pct(d[:, j], q) for j in range(nIter)], marker='o', label=f'p{q}')
    ax[1].axhline(tolerance, ls=':', c='gray')
    ax[1].set(xlabel='move', ylabel='distance to target (mm)', yscale='log')
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runDirs', nargs='+')
    ap.add_argument('--tolerance', type=float, default=0.01, help='mm (moveToPfsDesign default 0.01)')
    ap.add_argument('--plot', help='write a PNG summary here')
    args = ap.parse_args(argv)
    runs = [loadRun(r) for r in args.runDirs]
    text, stats = report(runs, args.tolerance)
    print(text)
    if args.plot:
        plot(stats, args.tolerance, args.plot)
        print(f'\nplot written to {args.plot}')


if __name__ == '__main__':
    sys.exit(main())
