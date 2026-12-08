# Observing flow: from target selection to a converged field

This note describes how the cobras get to a field today, across `ics_cobraOps`, `ics_cobraCharmer` and
`ics_fpsActor`, and lists what could be improved. It describes the `u/chihyi/move-improve` branches of the three
repositories. `docs/moveImprove.md` has the details and numbers of that branch's changes; this note does not repeat
them.

**Nothing on these branches has run on hardware.** Every number here comes from trajectory mode or offline simulation
with the real calibration.

---

## 1. The flow today

```
 calibration XML (pfs_instdata)          opdb: blind-move calibration
          │                                         │
          ▼                                         ▼
 ┌──────────────────────┐   pfsDesign   ┌──────────────────────────┐   pfsConfig
 │ 1. target selection  │ ────────────► │ 2. fps moveToPfsDesign   │ ──────────►
 │    ics_cobraOps      │               │    fpsActor + engineer   │
 │    collision check   │               │    MCS closed loop       │
 └──────────────────────┘               └──────────────────────────┘
                                                    │
                                                    ▼
                                         3. learning during the run
                                            motorScales (one visit only)
                                            motor_scales.csv (not read back)
                                            blind-move rows → opdb
```

### Stage 1: target selection and the collision check (`ics_cobraOps`)

- `Bench(cobraCoach)` builds the focal plane from a `CobraCoach` in trajectory mode. That `CobraCoach` uses the
  calibration XML in `pfs_instdata`, so the geometry and motor maps are the same as the FPS uses. The black dots and
  fiducials come from the `pfs.utils` butler.
- A `TargetSelector` (random, priority or distance) assigns targets to cobras.
- `CollisionSimulator.run()` simulates the move and reports colliding cobra pairs, on the way and at the targets, and
  fiducial interference.
  - **Before this branch** it simulated `engineer.createTrajectory(twoSteps=True)`: an older two-step strategy with a
    different intermediate point, no synchronized arms and no planning, and it left cobras without a target standing
    still. It checked a move the FPS no longer makes.
  - **On this branch** it simulates `engineer.createTwoStepTrajectory`, which runs `moveTwoSteps`, the function
    `moveToPfsDesign` calls. It uses the same intermediate points, synchronized second step, waves and folds. Good
    cobras without a target are parked on their black dots (`parkOnDots`), and the planner's result is kept in
    `sim.plan`. `legacy=True` keeps the old simulation for comparison.
  - The collision model is now one function, `movePlanner.pairClearance`, shared with the FPS planner. Each phi arm
    (elbow to fibre tip) is a link of radius 1 mm, and two cobras collide when their links are closer than the sum of
    their radii.
- The production caller of `CollisionSimulator` (the design tools that build a `pfsDesign`) is not in these
  repositories. How it calls the simulator, and what it does with the result, has not been checked.

### Stage 2: `fps moveToPfsDesign` (`ics_fpsActor`, `engineer.moveTwoSteps`)

1. **Read and validate the design.** `targetValidation.validateTargets` solves (x, y) → (θ, φ) and flags targets
   that are unreachable or hit a fiducial. A design with more than `maxInvalidScienceTargets` invalid science targets
   is refused.
2. **Decide what each cobra does.**
   - Science targets converge.
   - Black-spot, unassigned and invalid targets go to their black dot along a phi ramp (`dotGeometry.buildSafeRamp`),
     optionally aimed with the blind-move calibration from opdb.
   - Masked and broken cobras are not moved.
3. **Start position.**
   - With `goHome`, every cobra is assumed at home and is homed first.
   - Otherwise the move starts from the angles of the previous convergence (`atThetas` / `atPhis`).
4. **Reset the learned on-time scales to 1.0** (`pfi.resetMotorScaling`). Write the MCS target table for every
   iteration.
5. **Plan the second step** (`movePlanner.planSecondStep`; only with `iteration ≥ 4`, at most 3 waves). The planner
   simulates the second step from the motor maps and resolves colliding neighbours by moving one of each pair later or
   folding it. It reports unresolved pairs and pairs colliding at their targets **as warnings, after the design is
   already fixed**.
6. **Move** (`moveTwoSteps`, default 12 iterations, 10 µm tolerance). Each move is followed by an MCS exposure, spot
   matching and an angle update.
   - Moves 0–1 go to the intermediate points (phi at 60°, on the line to the target), unscaled.
   - Then one move per wave: the straight, synchronized second step.
   - The remaining iterations converge in a closed loop with the MCS.
   - Dot cobras follow their ramps throughout.
7. **Save and push the dots.**
   - `moves.npy` and `motor_scales.csv` are saved.
   - Dot cobras get an open-loop blind push (`dotMove.blindMoveToDots`), and their rows go to opdb
     (`cobra_blind_move`).
   - The pfsConfig is finalized and ingested.

### Stage 3: what is learned while observing

| What | Where it lives | Lifetime | Used by the next visit? |
|---|---|---|---|
| On-time scale per cobra, motor and direction | `cobraState.motorScales` (memory) | one `moveToPfsDesign`; reset to 1.0 at the start of the next | **No** |
| The same scales, written out | `motor_scales.csv` in the run directory | permanent | **No**: diagnostic only |
| Per-move angles, steps and on-times | `moves.npy` in the run directory | permanent | **No** |
| Motor maps (112 bins × motor × direction) | calibration XML | until a calibration run writes a new XML | Yes, but **never updated from observing data** |
| Blind-move gains of dot cobras | opdb `blind_move_calib`, validated before it becomes the default | permanent, versioned | **Yes** |

- Production uses the `damped` scaling rule: a quarter of the measured speed error is corrected after each move.
  `fpsActor` never calls `setScaling`, so the `adaptive` rule from this branch is not used.
- The motor maps themselves change only through explicit calibration runs (`makeThetaMotorMaps`,
  `makePhiMotorMaps`, the on-time searches), which write a new XML that has to be loaded.

In practice, "updating the motor maps while observing" means each visit re-learns one number per motor and direction,
then throws it away.

---

## 2. What could be improved

Ordered by benefit relative to effort.

### 2.1 Carry what is learned from one visit to the next (small change, direct benefit)

- Start each `moveToPfsDesign` from the previous visit's scales instead of 1.0. Shrink them toward 1.0 (for example
  `scale**0.5`), clip them, and reset when the calibration XML changes.
- Store them the way the blind-move calibration is stored: in opdb, versioned, and the default only after a validation
  on later visits. That pattern already exists in `fpsActor/utils/blindMoveCalib.py`.
- This addresses the first big move, whose speed error sets how many iterations a convergence needs
  (`moveImprove.md` Part 4). First check with `tools/convergenceReport.py` that the learned scales repeat from visit to
  visit (data set E in `moveImprove.md` Part 2). If they do not, persisting them would only carry noise forward.

### 2.2 Learn the motor maps from observing data (medium)

- Every convergence move measures a speed over an angle interval, and `moves.npy` already stores it. Over many visits
  this covers each motor's whole range at no telescope cost.
- Accumulate per-bin corrections offline, refit the maps periodically, flag persistently slow ("sticky") bins, and
  write a candidate XML that goes through the same validation as a calibration run.
- This is the lasting form of 2.1 (proposal M1 in `moveImprove.md` Part 3).

### 2.3 Make target selection and observing see the same thing (partly done on this branch)

Done on this branch:
- The simulator checks the move the FPS makes.
- The collision model is shared.

Still open:
- **Feed the result back into fibre assignment.** `sim.plan.unresolved` and `sim.plan.finalCollisions` are now
  available at selection time. The design tools should use them to re-assign targets, instead of the FPS only warning
  about them at observing time. This needs a look at the design tools, which are outside these repositories.
- **Same calibration on both sides.** Selection uses the XML only. Once 2.1 or 2.2 exists, both sides should read
  "XML + learned corrections", or selection checks timings the FPS will not have.
- **Dot cobras.** The simulator parks them on the black-dot centre; the FPS lands them at a ramp depth and then pushes
  them. On random target sets this adds about 11 pairs per field colliding at the end with a neighbour's target. Use
  the landing depth from `dotGeometry` if the design tools can depend on it.
- **Simulation settings.** The simulator runs 8 tries at 10 µm; production runs 12 iterations, and plans only when
  `iteration ≥ 4`. The convergence moves are tiny in simulation, so this matters little, but the waves budget should
  match.

### 2.4 Safety after the second step (small)

- Only the second step's first move is planned. The convergence moves after it are not checked; they are small, but a
  cobra with a bad map can overshoot.
- After each MCS exposure, check the measured neighbour distances with `movePlanner.pairClearance`. Warn, or hold the
  closer cobra for an iteration. The positions are already in `cc.cobraInfo`.

### 2.5 Validate on hardware (required before any of the above is trusted)

- Follow the order in `moveImprove.md` ("Suggested hardware validation order"): baseline with default settings, then
  adaptive scaling, synchronized moves, the planner, and `moveToPfsDesign` with and without `@planOff`.
- Use `tools/convergenceReport.py` as the yardstick.
- The constants are still guesses: `syncBalance = 0.5`, `minSyncOntime = 0.018 ms`, `positionNoise`, `speedPrior` and
  the 1 mm link radius. Synchronized moves depend most on the on-time → speed model below the knee, which has never
  been measured (`moveImprove.md` Part 2, data sets A–C).

### 2.6 Fewer iterations (follows from the above)

- With speed errors reduced by 2.1, 2.2 and 2.5, and one move to the intermediate point instead of two, a budget of
  8 iterations at 99% within 10 µm looks reachable (`moveImprove.md` Part 4).
- The dot ramps are spread over all the iterations and would need re-checking with fewer of them.

---

## 3. Summary

| Stage | Status on `u/chihyi/move-improve` | Main gap |
|---|---|---|
| Target selection | simulates the real move with the shared collision model | results not yet fed back into fibre assignment; calibration-only view |
| `moveToPfsDesign` | planned, synchronized two-step move | no check after the second step; untested on hardware |
| Learning while observing | one scale per motor and direction, per visit | discarded every visit; motor maps never updated from observing data |
