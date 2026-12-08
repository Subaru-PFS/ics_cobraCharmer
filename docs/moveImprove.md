# Branch `u/chihyi/move-improve`: summary and on-time model follow-up

The branch exists in two repositories:

- **`ics_cobraCharmer`**: seven commits on top of `master` (+1078 / −175 lines in `calculus.py`, `cobraCoach.py`,
  `engineer.py`, `speedModel.py`, `pfi.py`, and the new `movePlanner.py`).
- **`ics_fpsActor`**: two commits (+44 / −53 in `Commands/FpsCmd.py`). It needs the `ics_cobraCharmer` branch.

The goal is to converge in fewer moves and to make the two-step move to a PfsDesign safe from neighbour collisions,
with `fpsActor` calling it directly. Nothing is pushed.

**None of this has been run on hardware yet.** Every number below comes from trajectory mode or from offline
simulation on the real calibration. Several defaults are guesses that still need real data (see Part 2).

---

## Part 1: what the branch changes

### 1. Bug fixes (`d03df78`)

- `engineer.moveThetaPhi` checked `phiFast` against an undefined name, so passing a per-cobra `phiFast` array raised
  `NameError`.
- `engineer.movePositions` reported the valid cobras as the invalid ones.
- `CobraCoach.moveSteps` built a 1-D `phiSteps` from a scalar in a segmented move, and the per-segment loop then
  indexed it wrongly.
- `CobraCoach.setScaling` built a `ValueError` for a mask of the wrong length but never raised it (fixed in
  `46ffdef`).

### 2. Adaptive on-time scaling (`4c09f21`, opt-in)

Before this change, the learned on-time scale corrected a fixed quarter of the measured speed error after every move,
whether the move was long and well measured or not. It also treated speed as proportional to on-time, which it is not.

- `calculus.ontimeCorrection` keeps the old rule as `mode='damped'` (still the default, same numbers) and adds
  `'adaptive'`. The adaptive mode is a Kalman-style gain, `K = speedPrior² / (speedPrior² + relError²)`, where
  `relError` comes from MCS position noise over the measured angle. The speed is corrected by `ratio**K`, and the
  `SpeedModel` turns that speed into an on-time. A long move corrects almost all of the error; a short move near the
  target corrects almost none.
- The four copies of the scaling update in `CobraCoach` become one method, `_learnOntimeScale`.
- Enable it with `cc.setScaling(mode='adaptive', positionNoise=0.005, speedPrior=0.3)`.
- A move whose measured angle is NaN is now skipped instead of storing a NaN scale.
- 1-D simulation (30% speed error, 5 µm noise, 5% jitter): mean iterations went from 3.38 to 2.97, and cobras
  converged within 3 moves went from 62% to 81%.

### 3. Synchronized arm moves (`d23bea2`)

In the two-step strategy, the second move goes from a 60° intermediate point straight out to the target. It only
stays on that straight line if theta and phi turn together. The default RUN timing delays the motor with fewer steps
(almost always theta), so phi swings the tip off the line first. In trajectory mode the tip strayed a median 0.82 mm,
and 35% of cobras strayed by more than a tip radius.

- `CobraCoach._syncArms` gives both motors the same step count. It slows the shorter motor by lowering its on-time
  through its `SpeedModel` by the factor `n/N`.
- `PFI.moveSteps` takes per-cobra `thetaOntimeFactors` / `phiOntimeFactors` and a `syncMask`. The timing rule moves
  into `PFI.stepDelays`, which the trajectory interpolation now shares.
- A cobra is not synced when one motor does not move, or when the slowed on-time would fall below
  `minSyncOntime = 0.018` ms (a guess).
- The slowed motor does not update the learned scale, because its error comes from the speed model.
- Result: median deviation from the line drops from 0.82 to 0.12 mm, and cobras off by more than a tip radius drop
  from 35% to 2.4%.
- Not supported in constant-speed mode or in segmented moves.
- **Balanced sync** (follow-up commit): `CobraCoach.syncBalance` (default 0.5) shares the speed change between the
  two motors. Both get `N' = N·r^b` steps with `r = n/N`: the longer motor is sped up by `N/N'` and the shorter one is
  slowed to `n/N'`, so with `b = 0.5` each changes by about `√r`. `b = 0` is the original behaviour. A motor that would
  need more than `maxOntime` is sped up only to that limit, and the other motor makes up the rest. `PFI.moveSteps` now
  clips the on-time after the factor. Neither motor learns from a synced move.
  - In trajectory mode, with targets on the second step (about 1700 cobras):

    | `syncBalance` | synced | median steps | off by more than a tip radius | colliding pairs, unplanned / planned (3 target sets) |
    |---|---|---|---|---|
    | 0 | 94.1% | 1046 | 2.9% | 21 / 4 |
    | 0.25 | 97.9% | 857 | 0.6% | |
    | 0.5 | 98.8% | 697 | 0.3% | 14 / 3 |

  - Risk: if the speed model mis-extrapolates, the error is in opposite directions for the two motors. The sped-up
    motor overshoots and the slowed one lags, so their timing errors add. With a simulated unmodelled on-time offset
    t₀ ~ |N(0, 0.006)| per motor, the p99 deviation from the line grows from 0.69 mm (`b = 0`) to 1.15 mm (`b = 0.25`)
    and 2.4 mm (`b = 0.5`). At t₀ ~ |N(0, 0.003)| the difference is small. Data set C below should also test the
    speed-up direction (ratios 1.25–2) before choosing `b` on hardware.

### 4. Collision planning for the second step (`e72eed8`, new `movePlanner.py`)

Even when both ends are collision-free, a few neighbour pairs per configuration collide on the way. The planner
(`movePlanner.planSecondStep`) simulates the second step in trajectory mode and resolves each colliding pair by
changing one of its two cobras. That cobra either moves in a later RUN (**wave**), or also waits more folded
(**fold**, phi at 30°). The planner re-simulates the whole field after each round of changes, leaves `cc` as it found
it, and reports anything it cannot resolve.

- 8 random target sets × 2351 cobras: 67 colliding pairs unplanned, 10 after planning. Every plan has two waves (3–13
  cobras in the second), and planning takes about 3 s. 8 of the 10 remaining pairs have targets less than 0.3 mm
  apart. (These numbers are from the first collision model, a fibre-tip disc of half an arm length.)
- **Collision model shared with `ics_cobraOps`** (follow-up). The planner now uses the target-selection model: each
  phi arm, elbow to fibre tip, is a link of radius 1 mm (`movePlanner.LINK_RADIUS`, scalar or per cobra), and two
  cobras collide when their links are closer than the sum of their radii. `movePlanner.linkDistance` also reports
  crossing arms as touching, which cobraOps' own segment distance missed. The planner's `tipRadius` parameter becomes
  `linkRadius` (in `planSecondStep`, `moveTwoSteps` and `createTwoStepTrajectory`).
- **Target selection checks this move** (follow-up, with `ics_cobraOps` branch `u/chihyi/move-improve`).
  `engineer.createTwoStepTrajectory` runs `moveTwoSteps` in trajectory mode and leaves `cc` as it found it.
  `CollisionSimulator.run` now simulates that move (`legacy=True` keeps the old `createTrajectory` one), parks the good
  cobras without a target on their black-dot centres (`parkOnDots`), detects collisions with
  `movePlanner.pairClearance`, and keeps the plan in `sim.plan`. On 8 random target sets with the real calibration:
  the old simulation finds 8–20 colliding pairs on the way per set, the actual move 0–3 unplanned and 0–1 planned.
  The planner's `finalCollisions` and the simulator's end-point collisions now agree pair for pair.

### 5. `moveTwoSteps` ready for `moveToPfsDesign` (`77e5eca`)

The goal is that `fpsActor` can replace its own two-step code with this function.

- The waves come out of the fixed `tries` budget instead of adding to it. Move sequence: moves 0–1 go to the
  intermediate points, then one move per wave, then convergence.
- Each move uses the next row of the `phiRamp` / `thetaRamp` / `unscaledPhi` schedules. Moves are returned as
  `(len(cIds), tries)`, so the length of the MCS target table does not change.
- `noVia` cobras (black dots) go straight to their targets on their own schedule. They are never held, folded or
  synced.
- Other additions: `thetaMargin` is passed through; `beforeFirstStep` / `afterFirstStep` hooks run around the first
  step; a `SecondStepPlan` can be made beforehand and reported before anything moves; bad cobras are left out with a
  warning.

### 6. Intermediate points exactly on the target line (`46ffdef`)

- `movePlanner.viaAngles` solves the intermediate point exactly on the ray from the cobra centre to its target. The
  old "theta takes half of phi" rule is exact only for equal arm lengths, and clipping at the CW stop moved points off
  the line (median 0.9°, worst 24°). About 1% of cobras near the CW stop keep the old point.
- `PFI.stepDelays`: when phi folds in, theta now waits as long as it can in either direction. Before, a CW theta
  started at once and swept a still-open arm.
- Result: unplanned collisions drop from 67 to 57 pairs, and planned ones go from 10 to 11.

### 7. One shared speed model (`ee4bd87`)

The on-time→speed knee was defined in several places with different values: 0.088/0.072 in `CobraCoach`, and
0.09/0.07 in `PFI` and `engineer`.

- `speedModel` now holds the only defaults (`THETA_P1 = 0.088`, `PHI_P1 = 0.072`, through `SpeedModel.forMotor`).
- `CobraCoach` passes its models to `PFI` on connect, and the formulas that `PFI.scaleMotorOntimeBySpeed` and
  `calculus.calculateOntime` re-derived inline now call `SpeedModel`. Using one knee everywhere changes on-times by at
  most 0.3%.
- `SpeedModel.buildModel` no longer modifies its input, catches specific fit errors, and rejects non-finite
  parameters.

### 8. `fpsActor` uses it (`ics_fpsActor` `b1e6c88`, `f3bd0ff`)

- `moveToPfsDesign` replaces its inline two-step code with `engineer.moveTwoSteps`. It makes the plan first and
  reports it, with a warning for every unresolved pair or colliding target, before anything moves.
- At most 3 waves, and planning only with `iteration ≥ 4`. The waves come out of the iteration budget, so the MCS
  exposure count and target table are unchanged.
- Dot cobras are passed as `noVia` and keep their ramps, `unscaledPhi` and the `(1, nCobras, iteration)` moves array
  that `dotMove` reads. The short first-step exposure moves into the `beforeFirstStep` / `afterFirstStep` hooks.
- New flag `@planOff`: the straight synchronized second move without planning. `@twoStepsOff` is unchanged.
- The unused `createTrajectory(..., twoSteps=True)` dry run is gone. It simulated a full convergence with the old
  strategy on every call, and its result was overwritten before anything read it.
- Its unit tests (`pytest tests/unit`) have not been run: they need pytest and `opscore`, which the development
  machine lacks.

### New tool: `tools/convergenceReport.py` (untracked)

This reads `moveToPfsDesign` run directories and reports where the iterations go:

- fraction reached per iteration
- error shrink factor per iteration
- step usage and hits of the step limit
- the tail of unconverged cobras (stuck, overshooting, still closing)
- spread of the learned on-time scales

It is the yardstick for every item in Part 2.

### Suggested hardware validation order

1. Default settings (`damped`, no sync, no plan) to get a regression baseline with `convergenceReport.py`.
2. `setScaling(mode='adaptive')` alone.
3. `moveTwoSteps(plan=False)` with sync, to check deviation from the line and the residual after the second step.
4. `moveTwoSteps(plan=True)`.
5. `fps moveToPfsDesign` with the fpsActor branch, then with `@planOff` for comparison.

---

## Part 2: improving the on-time model with real data

### What the model is today

```
speed(t) = p0 · ( sqrt(t² + p1²) − p1 )        (p2 = 2 fixed)
```

On-times are in **milliseconds** throughout. The code never states the unit, but PFI sends `int(1000·ontime)` as
the FPGA pulse width and steps come every 2.5 ms, so the calibrated 0.02–0.14 must be ms (20–140 µs pulses).

There is one knee per motor for the whole fleet (theta 0.088 ms, phi 0.072 ms). `p0` cancels out of every speed
*ratio*, so in practice only `p1` matters. The per-cobra fit in `searchOnTime` exists, but its result is thrown away
after picking an on-time.

On this branch, more code depends on the model than before:

| Consumer | What it asks the model | Regime used |
|---|---|---|
| `_learnOntimeScale` (adaptive) | on-time that gives speed × r, with r ≈ 0.5–2 | near the calibrated on-time |
| `_syncArms` | on-time that gives speed × n/N' (slowed motor) and × N/N' (sped-up motor); with `syncBalance = 0.5`, ≈ 0.55–0.85 and ≈ 1.2–2 | **below calibrated, down to 0.018 ms, and above it** |
| `PFI.scaleMotorOntimeBySpeed` | same as adaptive | near calibrated |
| `phi/thetaOntimeScan` (`calculateOntime`) | damped step toward the target speed | across the whole range |

Sync is the most sensitive consumer. It works below the knee, where the model is quadratic and has never been checked,
and any error there shows up directly as tip deviation from the line.

### Known or suspected weaknesses

1. **No stall threshold.** The model gives speed > 0 for any t > 0. Real motors have a static-friction on-time t₀
   below which they barely move. Near t₀, the model asks for too little on-time when slowing a motor down.
2. **One knee for the whole fleet, the same in both directions.** Cobras differ, and CW and CCW differ.
3. **Separability is assumed.** Sync and the learned scales both assume the motor map's *shape* along the angle does
   not change with on-time (`speed(θ, t) = mm(θ) · g(t)`). This has not been checked, especially at low on-times.
4. **Tuning constants are guesses.** `positionNoise = 0.005 mm`, `speedPrior = 0.3`, `minSyncOntime = 0.018 ms`,
   `minTheta/PhiStepsForScaling`.
5. **Learned scales are lost.** `cobraState.motorScales` lives only in memory, so each session starts again from 1.0
   even when the maps are consistently off.

### Data to take

All of this uses existing code. Each set can be taken on one module first (57 cobras), then on the full PFI.

**A. On-time sweep: speed vs on-time, per cobra, motor and direction.**
Run `makeThetaMotorMaps(..., thetaOnTime=t)` and `makePhiMotorMaps(..., phiOnTime=t)` at fixed on-times. These
already save `thetaSpeedFW/RV`, `thetaMMFW/RV` and the phi equivalents per run.
- Theta: about 8 levels, for example 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10 ms. Phi: a similar range scaled
  to its calibrated on-times.
- Use dense levels below 0.03 ms to locate t₀. A motor that does not reach the hard stop at a low level is still
  useful data: record "did not move" rather than dropping the cobra.
- Repeat each level 2–3 times to measure repeatability, which sets the noise floor for any fit.
- Cost: one full motor map per level per motor.

**B. Separability check.** No new data is needed: use the per-angle maps from A. For each cobra, normalise each map to
its mean and compare the shapes across on-time levels. If the shape changes at low on-time, sync needs an
angle-dependent factor, or a `minSyncOntime` above where the shape breaks.

**C. Direct test of the sync factor.** Command theta-only moves of a fixed angle at the full on-time, then at the
`_syncArms` factor for ratios 0.25, 0.5 and 0.75, and for the speed-up ratios 1.25, 1.5 and 2, with steps scaled by 1/ratio. Measure the moved angle and compare it
with the expected angle. This tests the model in the exact way sync uses it, and gives the real `minSyncOntime`: the
lowest factor at which the moved/expected ratio stays within, say, ±10%.

**D. MCS position noise.** Take about 10 exposures with every cobra still, and use the per-spot scatter as
`positionNoise`. Check whether it depends on field position or spot brightness. Data that `moveToPfsDesign` already
takes can give a first estimate: cobras that have converged and stop moving.

**E. Speed prior and drift.** Run `convergenceReport.py` over existing and new `moveToPfsDesign` runs that save
`motor_scales.csv`. The spread of log(scale) per motor and direction is `speedPrior`. Repeat on different nights and
temperatures to see whether learned scales are stable enough to persist between sessions.

### How to fit and use it

1. **Extend the model with a threshold**, and keep `p2 = 2` unless the data argues against it:
   ```
   speed(t) = p0 · ( sqrt((t − t0)² + p1²) − p1 )   for t > t0,   else 0
   ```
   Fit (p0, p1, t0) per cobra, motor and direction from set A, using a robust loss such as `soft_l1` in
   `scipy.optimize.least_squares`. Pull noisy cobras toward the fleet median (hierarchical shrinkage, or simply fall
   back to the fleet values when the fit is poor).
2. **Validate on held-out levels.** Fit on all on-time levels except one, then predict the speed ratio to the
   held-out level. Compare three options: (a) today's fleet knee, (b) per-cobra knee, (c) per-cobra knee + t₀. Adopt
   the simplest option that cuts the ratio error meaningfully in the sync range (n/N = 0.3–0.7).
3. **Code changes once the data supports them.**
   - `SpeedModel` holds per-cobra arrays (`p1[cIdx]`, `t0[cIdx]`, with fleet defaults), and `forMotor` loads them
     from a file next to the calibration XML in `pfs_instdata`.
   - `_syncArms`, `_learnOntimeScale` and `scaleMotorOntimeBySpeed` pass the cobra index.
   - Replace the `minSyncOntime` constant with a per-cobra floor derived from t₀ (for example t₀ + margin).
   - Add a small `tools/fitSpeedModel.py` that reads A's run directories and writes the parameter file.
4. **Set the tuning constants** from D (`positionNoise`) and E (`speedPrior`), and optionally persist `motorScales`
   between sessions if E shows they are stable.
5. **Measure the benefit** with `convergenceReport.py`, comparing old and new models in otherwise identical
   `moveTwoSteps` runs:
   - iterations to 95% / 99% reached
   - shrink factor in iterations 1–3
   - for sync: residual distance after the second step's first move, as a proxy for staying on the line


---

## Part 3: improving the motor maps themselves

Part 2 is about the on-time → speed model. The maps it scales have their own limits.

### What the maps are today

- One map per cobra, motor and direction, in a slow and a fast version: speed per step in 112 bins of 3.6°
  (`calculus.regions`, `binSize`), stored in the calibration XML.
- Each map is measured once, at one on-time, which the on-time search chose to give a target speed of 0.06 °/step
  (slow) or 0.12 °/step (fast) (`thetaOnTimeSearch` / `phiOnTimeSearch`, `speeds=(0.06, 0.12)`).
- During a convergence, all that adapts is one scalar per cobra, motor and direction (`cobraState.motorScales`).
  `moveToPfsDesign` resets it to 1.0 at the start of every visit and writes it to `motor_scales.csv` at the end, but
  never reads it back.
- Since INSTRM-2976, `moveToPfsDesign` never uses the fast maps.

### Proposals

**M1. Learn the maps from the convergence data already taken.** Every convergence move measures a speed over an angle
interval: `moves.npy` holds the steps, on-time, and angle before and after each move. Over many visits that covers
each motor's whole range, many times, at almost no telescope cost.
- Accumulate per-bin corrections, the ratio of measured to mapped speed for the bins a move crossed, weighted by the
  move's length.
- Periodically refit the maps, and flag bins that are persistently far off (sticky regions).
- This catches drift and local defects that a single calibration run misses. A first version can be a script over
  existing run directories, next to `tools/convergenceReport.py`.

**M2. Carry the learned scales from one visit to the next.** Start each `moveToPfsDesign` from the last visit's
`motor_scales.csv` instead of 1.0.
- Shrink toward 1.0 (for example `scale**0.5`) and clip, so one bad visit cannot carry over in full.
- Reset when the calibration XML changes.
- Part 2's data set E tells whether scales are stable enough between nights for this to help. M1 is the lasting
  form: what M2 learns per visit, M1 folds into the maps.

**M3. Map shape vs on-time.** Sync and the learned scales assume a map's shape does not change with on-time. This is
Part 2's data set B; if it fails, the maps need an on-time dimension, or sync needs a higher floor.

**M4. Starts from a hard stop.** Moves that start at a hard stop lose some steps before the motor frees itself. That
is probably why the first step runs with `useScaling=False` and learns nothing. Measuring those "dead steps" per motor
(from homed runs' first moves) would let the first step's big move be predicted and learned from.
- That move turns theta CCW and opens phi CW, the same directions as the second step, so it is the best speed
  measurement for the move that matters most.

**M5. Step size vs tolerance.** At 0.06 °/step a theta step moves the tip up to about 5 µm at full reach (phi about
2.5 µm), against a 10 µm tolerance. That is adequate, but it leaves little margin if the slow speed is ever raised;
check that the final error is not dominated by step quantisation before changing it.

**M6. The fast maps.** They are unused in production. Either drop them from the on-time search to save calibration
time, or, if M4 makes the first step predictable, use them only for the first step's long move.

---

## Part 4: toward convergence within 8 iterations

The default is 12 iterations with a 10 µm tolerance. The two-step move currently spends 2 moves to the intermediate
point and 1–3 waves before convergence proper. With 8 iterations and 2 waves, only 4 moves remain for correction.

- **The first big move's speed error sets the count.** With a 30% speed error and damped learning, a 2 mm move needs
  about 4–5 corrections to reach 10 µm; with the speed known to 5%, about 2. Hence M2 and M4, and the adaptive
  scaling of Part 1 §2.
- **The intermediate point only has to be safe, not precise.** One move aimed at about 55° (so an overshoot stays
  under 60°) instead of two converging moves saves an iteration.
- **Waves cost less than they look.** In a later wave, every released cobra makes a correction move, so only the 3–13
  held cobras lose an iteration.
- **Possible budget:** 1 move to the intermediate point, 1–2 wave moves, 5–6 convergence moves.
- **State the goal as a percentile** (for example 99% within 10 µm after 8 iterations), with the rest going to the
  not-converged path. The tail is stuck cobras, cobras at hard stops, lost spots and held cobras, not the median.
- **Dot cobras:** their ramps (`dotGeometry`) are spread over all the iterations; fewer iterations means steeper
  ramps, which needs its own check.
- **Measure first:** `tools/convergenceReport.py` over 5–10 recent `moveToPfsDesign` runs shows which of these is
  worth the most, and whether 8 holds at 99%.
