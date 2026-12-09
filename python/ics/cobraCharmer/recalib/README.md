# recalib

Recomputes the FPS calibration (cobra geometry, slow motor maps, parked fibres, `FIBER_REFERENCE`,
black-dot file) from MCS pixels, with one chosen pfs_utils MCS->PFI model.  Every PFI position the calibration
uses comes from stage 2, never from the mm opdb stored online.

## Running

On pfsa01, from this directory of an ics_cobraCharmer checkout, with a configuration file (see
`configs/2026-11-24.yaml`):

```bash
./recipe.sh configs/<config>.yaml stages/s01_pixels.py
./recipe.sh configs/<config>.yaml stages/s02_positions.py
...
```

`recipe.sh` sets up the pipe2d stack, puts the configured pfs_utils first on `PYTHONPATH`, then this
checkout's `python/` (the stages run this checkout's `ics.cobraCharmer`, the motor-map rebuild
included), and sets `PFS_INSTDATA_DIR` to the configured instdata; every stage checks pfs_utils and
instdata before doing anything.  Point `pfsUtils` and `instdata` at frozen checkouts (a clone at a
commit), not at a working tree that can change during a run.

## Layout and the write-once rule

```
<dataRoot>/pixels/<pixels.name>/        stage 1, opdb snapshot (no pfs_utils): one per period
<dataRoot>/runs/<run.name>/NN_<stage>/  stages 2+, one run = one pfs_utils + instdata
<dataRoot>/logs/
```

A stage writes `<dir>.partial/` and renames it `<dir>/` once complete, with a `MANIFEST.yaml`:
configuration, counts, and git state and python hash of this checkout's `ics/cobraCharmer`, of
pfs_utils and of instdata.  A complete directory is never written again: the stage refuses to start.
To recompute, use a new `run.name`.  An interrupted stage resumes from its `.partial/` directory.

## Stages

| stage | output | reads |
|---|---|---|
| s01_pixels | `pixels/<name>/visits/<visit>_{frames,spots}.parquet` | opdb (read only) |
| s02_positions | `02_positions/`: every spot in PFI mm, per-frame fit QA | 01 |
| q02_positions | (prints) refits, fiducial residuals, agreement with opdb | 01, 02 |
| s03_rebuild base | `03_rebuildBase/`: scans identified with the model in use; fits, frame tables | 02, base XML |
| s04_anchors | `04_anchors/`: scan pfsConfigs with stage 2 positions, `anchorRef.csv` | 01, 02, opdb, pfsConfig files |
| s05_tie | `05_tie/`: reference scans tied to the anchors; `anchorTrack.csv` | 02, 03, 04 |
| s06_geometry | `06_geometry/`: `newGeometry.csv`, `geometry.xml` | 03, 04, 05, base XML |
| s18_homeReference | `18_homeReference/`: `homeReference.csv`, every fibre at zenith cobraHome; `anchorTie.csv` | 01, 02, 04, 06, home table |
| s03_rebuild final | `07_rebuildFinal/`: scans identified with the new geometry | 02, 06 |
| s08_maps A | `08_mapsA/`: profiles.npz, report.csv | 06, 07 |
| s09_recover | `09_recover/`: tables of the recovered scans, summary.csv | 02, 06, 07 |
| s08_maps B | `10_mapsB/`: profiles.npz, report.csv | 06, 07, 09 |
| s11_xml A, B | `11_xmlA/ALL.xml`, `12_xmlB/ALL.xml` | 06, 08 / 10 |
| s13_convergence A, B | `13_convA/`, `14_convB/`: moves.parquet, runs.csv | /data/MCS goHome runs, 01, 02, 11 / 12 |
| s15_select | `15_select/`: compare.csv, selectByConv.csv, profiles.npz, report.csv | 08, 10, 13, 14 |
| s11_xml final | `16_xml/ALL.xml` | 06, 15, 18 |
| s11_xml anchors | `17_xmlAnchors/ALL.xml`: **the calibration XML** | 16, 18 |
| s20_dotSpots | `20_dotSpots/visits/<visit>_{spots,frames}.parquet`: spots in the XML frame | 01, 02, 04 |
| s21_framePeak | `21_framePeak/framePeak.csv` | 20 |
| s22_crossings | `22_crossings/`: crossing visits' spots and matches | opdb (read only), 01, 02 |
| s23_dotNights | `23_dotNights/`: rims, centres, nights.csv | 22, nominal dots, 04 |
| s24_dotFrame | `24_dotFrame/dotFrame.csv` (+ ties, leaveOneOut, qaDots, report) | 22, 23, nominal dots, 06 (checks) |
| s25_darkPoints | `25_darkPoints/darkPoints.csv.gz` | 22, 23 |
| s26_dotEdge | `26_dotEdge/edgeFleet.csv` | 20, 21, 24, 25 |
| s27_dotFile | `27_dotFile/black_dots_mm.csv`: **the dot file**, edgeProvenance.csv | 24, 26 |
| q17_compare | `q17_vs_<name>.csv`: XML and dot file against a reference calibration | 17, 27 |
| q27_splitHalf | `q27_splitHalf_{visit,night}.csv`: the dot file refitted on two halves of its data | 20, 21, 24, 25, 27 |

Stage 2 refits every frame's transform on its fiducials exactly as mcs does online
(`transform.py`), with the boresight mcs used for that frame (`run.boresight: opdb`): instdata's
current boresight degrades frames taken before it was last measured.  QA in its frames table:
fiducial residuals, and `opdbDiff*`, the distance to the positions opdb stored online, ~0.01 um
(float32) wherever mcs ran an equivalent pfs_utils and instdata.  `transform.fingerprint()` of two
pfs_utils trees tells whether they are equivalent.

With `run.positions: opdbTransform` (`configs/replica.yaml`), stage 2 instead applies the transform
opdb stored for each frame: the positions the 2026-11-23 calibration was built from.  The rest of the
recipe run on it reproduces that calibration, which checks the recipe; a run with `refit` then
differs from it only by the MCS->PFI model.

pfsConfig `pfiCenter` is the online position of the cobra's spot in its visit's last MCS frame;
stage 4 checks this per pfsConfig before taking the stage 2 positions of the same spots, and lists
the pfsConfigs it cannot recompute (no MCS frame) in `configsCheck.csv`.

The fiducial positions come from instdata (the table the refit matches): they differ from opdb's
`fiducial_fiber_geometry` for fiducial 32 (flag 6), and instdata has some without a position.

Slow motor maps (`maps` section): every working cobra's four maps are fitted on all the rebuild's
moves (`mapfit`, `mapbuild`: sessions scaled to the cobra's latest, older ones down-weighted, the
model's map as a prior where moves are few) and accepted on held-out scans.  Build B adds the scans
the rebuild refused for `maps.recover.cobraIds`, recovered about the cobra's known centre
(`maprecover`).  Both builds are tested on the goHome convergences of `first..last` (`convergence`:
the first two iterations run unscaled, so the slow maps alone relate steps to angle); where B's map is
worse than A's by more than `margin` over at least `minMoves` moves, A's is taken (`mapselect`).  The
final XML is the geometry with the selected maps and `statusChanges`, the level of the `matchSpeed`
maps taken from another XML (maps patched by hand there), and the parked fibres of the non-working cobras
as their `Geometry_center` (18); then every visible fibre's FIBER_REFERENCE (18).

Stage 18 averages the first zenith cobraHome visit of each night, maps every night onto the reference
with a 2nd-order fit on the working cobras, and carries the reference into the XML frame with a 2nd-order
fit on the anchors.

Per-cobra exceptions, named in the configuration (`overrides`): `acceptPartialArc` keeps the theta fits
of a cobra whose theta a neighbour blocks (stages 3 and 5); `maps.medianOutsideSpan` gives such a cobra
its median speed beyond the arc it sweeps (stage 8).  Convergence positions come from stage 2 (each iteration's MCS frame is identified
by its online positions); `positions: movesNpy` uses fps's online positions instead, and
`createdBefore` restricts the runs to those that existed at a given time.

The black-dot file (`dots` section): phi/theta crossing pairs measure the dots and, in the same
frames, the anchors; the nominal dot file goes through the mean of K = A^-1 o D into the frame of the
XML centres (24); each dot is then moved to the centre of its edge, fitted on the brightness of its
own fibre's spots (in the XML frame through each frame's anchor fit, 20) and the crossings' hidden
points (25), where the edge fit is usable (26, 27).  Every input can be replaced through
`dots.inputs` (a path or {stage, file}).

## Order

```bash
./chain.sh configs/<config>.yaml s01_pixels s02_positions s03_rebuild:base s04_anchors s05_tie \
    s06_geometry s18_homeReference s03_rebuild:final s08_maps:A s09_recover s08_maps:B s11_xml:A s11_xml:B \
    s13_convergence:A s13_convergence:B s15_select s11_xml:final s11_xml:anchors \
    s20_dotSpots s21_framePeak s22_crossings s23_dotNights s24_dotFrame s25_darkPoints s26_dotEdge \
    s27_dotFile
```

One pixel snapshot serves several runs: when the configured snapshot exists, `s01_pixels` refuses
to run, so leave it out of the list.
