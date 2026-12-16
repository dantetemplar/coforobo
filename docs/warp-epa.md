# Dex3: separating lost contacts from loss of grip

This experiment concerns only the three distal left fingers and the segmented
portafilter handle. All checks use the same force thresholds, friction, mass,
inertia, commands and timestep. The default installation remains 4.1.0.

## Candidates

- **Stock** MuJoCo and MJWarp 4.1.0, Warp 1.20.1, mjlab 1.6.1.
- **4.2** paired MuJoCo and MJWarp 4.2.0 in a separate Python path. This is a
  probe, not a supported mjlab upgrade. Even a 4.2 native re-simulation of the
  press-onset window changes the archived touch trace (up to 0.247 N). Compare
  with the frozen 4.1 arrays, not a newly generated 4.2 trajectory.
- **EPA** 4.1 plus the algorithm changes from [MJWarp PR #1982](https://github.com/google-deepmind/mujoco_warp/pull/1982),
  head `8ce49c17b249653eb8955d91a804a01f22120309`. A face is represented by
  its outward unit normal and signed distance, not just the projection of the
  origin. This changes neither finger meshes nor solver acceptance criteria.
- **EPA + coplanar** adds [PR #2176](https://github.com/google-deepmind/mujoco_warp/pull/2176),
  head `03de662d221d97cab38a87b2771489be5ce6a10c`. This is a narrow GJK
  correction for triangles on coordinate planes, **not** a blanket rule to
  treat uncertain separation as penetration. See [#1866](https://github.com/google-deepmind/mujoco_warp/pull/1866)
  for the false contacts such a blanket rule can create.

`experiments/probes/warp_epa.py` applies only the `collision_gjk.py` diffs to
an isolated copy, using pinned upstream revisions and checking the SHA-256 of
the original and each output. The other production diffs in #1982 rename scratch
buffers passed positionally, not their layout. The stock venv is never edited.
New nonstock runs include `collision_gjk_sha256` in solver provenance. Keep
candidate archives separate from the stock archive.

## Fixed poses and short-window results

Capture stock 4.1 Warp CPU trajectories once from nine 100 ms windows per
case, stopping each window on its first physical failure. This gives 744 + 900
frames, **not** 1,800 independent poses. Store the pre-integration world-space
geom poses; using post-step joint positions here would give a one-tick error.
For each frame evaluate all 168 collision-enabled finger/handle geom pairs with
`mj_geomDistance` on those transforms. The 4.1 native reference has 4,891
negative distances out of 276,192 pair-frames. Replay identical poses in batches
of 16 with `mjw.collision` alone. Count a pair once if any distance is negative,
not once per contact point. These are geometric comparisons, not force errors.
A reference positive distance with negative Warp distance counts as spurious.

| Candidate | CPU misses | GTX 1650 misses | CPU windows completed | GTX 1650 windows completed |
|---|---:|---:|---:|---:|
| Stock 4.1 | 4 | 5 | 15/18 | 17/18 |
| 4.2 | 4 | 5 | 16/18 | 16/18 |
| 4.1 + EPA | 0 | 0 | 18/18 | 18/18 |
| 4.1 + EPA + coplanar | 0 | 0 | 18/18 | 18/18 |

No spurious penetrations were detected on this corpus. Both stock releases
missed Turn2 ticks 17236, 44880, 46425 and Turn3 tick 4094; on CUDA also Turn2
17221. Native depths for these five pairs were 6.39–13.72 µm. This is evidence
for the patch on this fixture, not a guarantee for other poses or materials.
With EPA, maximum basket position discrepancy vs native across the original
mesh windows was 0.0371 mm on CPU and 0.0356 mm on GTX 1650. A separate
Modal L4 run confirmed 18/18 with original meshes (0.0338 mm maximum), with
the same verified kernel hash as the local EPA overlay.

The EPA candidate with the separate inscribed thumb/index/middle colliders also
passed 18/18 windows on CPU and 18/18 on GTX 1650. Those numbers use the
corresponding native candidate, not native stock contact shapes.

## What the upstream review does and does not establish

The [NVIDIA review](https://github.com/google-deepmind/mujoco_warp/pull/1982#pullrequestreview-6090647351)
reported a reduction from 1,950 missed penetrating contacts to 360 over 35k
convex poses, not their elimination. The [inline fix](https://github.com/google-deepmind/mujoco_warp/pull/1982#discussion_r4727199485)
for zero-area horizon faces is in the pinned revision. Native MuJoCo C instead
[retained the projection representation](https://github.com/google-deepmind/mujoco_warp/pull/1982#issuecomment-7672161562).

Neither experimental overlay changes the EPA stopping rule to the proposed
[current-face bound](https://github.com/google-deepmind/mujoco_warp/pull/1982#issuecomment-7703158437).
It improved the normal on a deep sphere/ellipsoid case, but an independent
[20,480-pair CUDA test](https://github.com/google-deepmind/mujoco_warp/pull/1982#issuecomment-7775081495)
found 135 misses with the PR and 622 with that change at 24 horizon edges.
This was a different geometry and tolerance, not Dex3. [PR #1846](https://github.com/google-deepmind/mujoco_warp/pull/1846)
addresses normals reconstructed from near-coincident witness points. It is not
part of #1982 or the coplanar correction, and its effect on Dex3 is unverified.

## Closed-loop results are a separate gate

These are single non-deterministic CUDA runs on GTX 1650, no extra preload and
no replacement colliders. Do not rank success probabilities from two runs.

| Scenario | Stock 4.1 | 4.1 + EPA |
|---|---|---|
| Turn2 | Dosing interrupted at 17,379 (50.71%) | Dosing interrupted at 18,728 (89.26%) |
| Turn3 | Lost grip at 8,026 | Lost grip at 9,070 |

At the patched Turn2 stop the three finger loads were 13.65, 7.98 and 7.01 N;
rail support went from 0.298 N to zero. The finger probe cannot diagnose basket–rail
contact. At the patched Turn3 stop the index still had three reported contacts,
but its total load was 0.423 N (< 0.5 N). A second Turn2 trial with the optional
seat controller stopped at tick 9,681 with a 0.497 N index load **before** the
controller applied any correction. These are not accepted demonstrations.

With the separate thumb capsules, index/middle spheres and bounded 0.6 mm
seat controller (6 N balance), the EPA build completed both **dose-only**
checks on GTX 1650 at ticks 19,104 and 19,112. The stock kernel had already
passed those checks. Neither test runs the remaining physical cycle.

## Reproduction

Run from the repo root, after recording the original 4.1 windows for Turn2/3
as described in [mjlab-warp.md](mjlab-warp.md). Use fresh directories for each
experiment. The diagnostic NPZs are not part of any training dataset.

```sh
export COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=.venv/bin/python
D=out/mjlab/epa-repro
mkdir -p "$D"
$P -m experiments.probes.warp_epa "$D/epa"
$P -m experiments.probes.warp_epa "$D/both" --coplanar
COFOROBO_DEVICE=cpu $P -m coforobo.scripts.contact_parity "$D/poses" --record
# No project overrides when installing the comparison wheels.
uv --no-config pip install --python "$P" --target "$D/42" --no-deps \
    mujoco==4.2.0 mujoco-core==4.2.0 mujoco-warp==4.2.0
for device in cpu cuda:0; do
  export COFOROBO_DEVICE=$device
  for variant in stock 42 epa both; do
    flags=()
    if [[ $variant == 42 ]]; then flags+=(--archive-probe-42); fi
    PYTHONPATH="$D/$variant:." $P -m coforobo.scripts.contact_parity "$D/poses" \
      --check "$D/${variant}_${device}_pairs.json" --batch 16
    for number in 2 3; do
      PYTHONPATH="$D/$variant:." $P -m coforobo.scripts.mjlab_windows --case "$number" \
        "${flags[@]}" --output "$D/${variant}_${device}_turn${number}.json"
    done
  done
done
# --strict additionally exits nonzero for any missing or false penetration.
PYTHONPATH="$D/epa:." $P -m coforobo.scripts.contact_parity "$D/poses" --strict --check "$D/strict.json"
# Fails closed on a physical stop. Repeat for Turn3 and stock.
PYTHONPATH="$D/epa:." $P -m coforobo.scripts.mjlab_windows --continuous --case 2 --output "$D/feedback2.json"
# Optional paid L4 run. No deployment and no production dataset generation.
COFOROBO_EPA_OVERLAY="$D/epa" PYTHONPATH=. modal run experiments/probes/modal_apps/mjlab_check.py \
    --action windows --case 0 --output "$D/epa_l4.json"
```
