# Coffee300: reproducible physical collection and release

Target: 300 full H2/Dex3 demonstrations, **300 different seeds**, generated from
reset with hybrid-2 coffee. These are privileged teacher demonstrations, not
claims of autonomous student performance. Only the teacher plans the landing
and presses using the current simulated poses and loads. An accepted trajectory
must complete the physical audit including the final release and parking.

## Physics

Use the locked 4.1 CUDA stack and an isolated, hash-checked overlay. In addition
to the [guarded EPA candidate](warp-epa.md), the flat-face variant uses MJWarp's
analytic plane/cylinder routine **only** if the cylinder centre is exterior to a
box face and the projection of its entire bounding sphere fits strictly inside
that face. This cannot extend the face past an edge. Geometry, masses, friction,
servo limits and acceptance thresholds are unchanged. Edges, margins, sensor
queries, and non-multicontact configurations retain the convex path. Expected
SHA-256 values are in `experiments/probes/warp_epa.py` and every accepted
receipt. Both kernel files are checked before mixing any data.

The teacher uses a 0.6 mm bounded tactile wrist correction. The order of
operations (sample, compute control, solve, latch, judge) is unchanged. For the
CUDA generator `TeacherIO` stages the bus and necessary solved quantities in
pinned arrays rather than copying the full Jacobian. The compact view is only
for the bare teacher. A regression test compares its forces via `mj_contactForce`
and its state to MJWarp's standard export on the *same* solver results. There is
no contact interpolation and dropped ticks are not excused.

## Run locally

```sh
make mjlab-install
P=.venv/bin/python
D=out/mjlab/epa/epa_guarded_flat
# Only once. Requires the locked original distribution and git.
$P -m experiments.probes.warp_epa "$D" --normals --stop guarded --flat
export PYTHONPATH="$D:." COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=cuda:0
export MUJOCO_GL=egl COFOROBO_RENDER=warp COFOROBO_SENSOR=cuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
SRC=out/lerobot/coffee300-v1
OUT=out/lerobot/coffee300-render
# This example processes just four candidates. Specify non-overlapping ranges.
$P -m experiments.probes.coffee300 "$SRC" --start 19 --worlds 4 --waves 1
$P -m experiments.probes.coffee_release "$SRC" "$OUT" --action list
$P -m experiments.probes.coffee_release "$SRC" "$OUT" --action render
# Only after at least 300 accepted seeds and verification of their 900 tracks:
$P -m experiments.probes.coffee_release "$SRC" "$OUT" --action release
```

A wave is bounded by the specified number of worlds and waves, not a guarantee
that every candidate succeeds. Completed waves have `waves/*.json` receipts and
are reusable; never point the generator at another solver's source archive.

## Modal (paid, alternative to local execution)

```sh
export COFOROBO_EPA_OVERLAY=out/mjlab/epa/epa_guarded_flat PYTHONPATH=.
modal run experiments/probes/modal_apps/bare_mcp.py::coffee300 --start 19 --waves 1 --worlds 4
modal run experiments/probes/modal_apps/bare_student.py --action coffee-index
modal run experiments/probes/modal_apps/bare_student.py --action coffee-render --limit 1
modal run experiments/probes/modal_apps/bare_student.py --action coffee-release
```

Both apps use `coforobo-bare` in the same workspace. Select unique ranges when
combining local and remote work. These commands do not deploy an always-on app.

## Storage and QA

- Source captures live outside the release. They contain audited result metadata,
  10 Hz render poses, material fields and actual moving particle snapshots,
  plus the already-windowed numeric rows. The controller's millisecond history
  is used in memory, not persisted as an extra training stream. Hashes of the
  complete command and pose traces are recorded before reduction. These captures
  support rerendering, not exact 1 kHz dynamics replay.
- The capture is admitted only after the existing `bare_score` and landing gates
  pass. Additional checks include mass balance, exactly one uninterrupted 18 g
  dose, finite signals, no grip gaps, peak force in (50,115) N and the original
  bottom support / alignment criteria. Failure receipts never enter training.
- AV1 encoding and [LeRobot v2.1 timing](lerobot-v21.md) are identical to the
  ordinary export. The writer streams small batches of 608×448 stereo and depth
  directly, without intermediate JPEG. Every video is fully decoded, all PTS,
  frame counts and GOPs are checked, and sampled frames are checked for blank
  images. Final rows must equal prepared numerical values before global index
  remapping. The publication step copies video without another transcode.
- One accepted trajectory per seed; identical pose hashes, commands or complete
  video files are rejected. The release sorts seeds by a fixed digest and uses
  contiguous episode ranges `train 0:240`, `val 240:270`, `test 270:300`.
  The physical receipts, scene parameters, hashes and source IDs are indexed
  in `meta/manifest.jsonl`. Only the immutable `datasets/<id>` directory is
  the combined training dataset, not the per-episode cache.
