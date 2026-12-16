# LeRobot Dataset v2.1: H2 / Dex3

The training set has **one row per 10 Hz camera exposure**, 100 Hz histories
and target chunks. It contains no 1 kHz sidecar. The original simulation logs
remain separate inputs for audit, ground-truth rendering and reproducibility.

## Build and read

```sh
make mjlab-install
# Migrate verified NPZ caches to 10 Hz windowed LeRobot (existing cameras only).
make lerobot21 LEROBOT_ROOT=/new/windows LEROBOT_INPUT=out/contact_rl
# Add AV1 simulator Z to archived stereo video, verifying scene and world hashes.
make lerobot21-depth LEROBOT_STEREO=out/lerobot/h2-coffee-av1-v21 LEROBOT_DEPTH=/new/stereo-depth
# Or just migrate an older 1 kHz LeRobot video export without re-encoding RGB.
.venv/bin/python -m coforobo.scripts.repack /old/dataset /new/windows --archive out/contact_rl
```

The local combined result is `out/lerobot/h2-coffee-rgbd-av1-v21/`. All 28
training-cache episodes (15,578 rows) use 544×448 stereo and a left depth track.
The archive is one train split, not a held-out evaluation. For experiments keep
all trajectories for a seed in the same split. A destination must not exist.

For LeRobot 0.3.3 (`CODEBASE_VERSION = 'v2.1'`) use a separate environment with
matching TorchCodec (tested torch 2.11.0+cu128, torchcodec 0.11.0+cpu, FFmpeg 8).
The ordinary Parquet columns use Zstd level 9 and BYTE_STREAM_SPLIT without a
dictionary. `observation.state_hf` and other matrices are standard Hugging Face
Array2D fields stored as Parquet lists. No custom decoder is needed for telemetry.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import dataset_to_policy_features
from coforobo.lerobot21 import policy_features, unpack_depth

root = Path('out/lerobot/h2-coffee-rgbd-av1-v21').resolve()
data = LeRobotDataset('local/coforobo', root=root, video_backend='torchcodec')
inputs = dataset_to_policy_features(policy_features(data.features))
row = data[0]
sensors = row['observation.state_hf']       # [10, 221]
commands = row['action'].reshape(10, 45)    # 100 Hz position targets, radians
valid = row['target.valid'].bool()
# Decode before any image augmentation:
packed = (row['observation.images.depth_mm'].permute(1,2,0)*255).round().byte().numpy()
depth_mm = unpack_depth(packed)             # uint16 [448, 544]
```

Depth is a policy observation in this dataset. Use the allowlist above to exclude
privileged labels, including legacy privileged videos (LeRobot 0.3.3 otherwise
maps every video to a visual input). Both sample APIs expose depth in metres and
a validity mask. Recording.depth_frame(i) returns reconstructed uint16 mm.

## Modal: generation and publication

```sh
# Paid; bounded to one new cluster by default, not guaranteed to succeed.
make modal-dataset MODAL_TARGET=1 MODAL_CLUSTERS=1
# Reuse existing successful physics episodes without rerunning physics:
make modal-export
# CPU inventory only, no local manifest required:
PYTHONPATH=. modal run experiments/probes/modal_apps/bare_student.py --action inventory
# After publishing at least three independent seeds, freeze the student split:
.venv/bin/python -m experiments.student.split
```

`coforobo-bare` stores physical archives under `/bare_warp41_single_100/episodes`
on its Volume. A resumed run starts at `state.json:next_cid`. `coforobo-bare-student`
discovers completed physical results on the same Volume, checks timestamps and
receipts before scheduling L4 workers and stages each episode before renaming.
These rectified cameras are **608×448** (not the older 544×448 archive). Both RGB
views and simulator depth are AV1 observations; the extra `target.servo` field
supports existing student training. No LAS2 inference is needed.

`--action pilot` publishes the first eligible episode or a specific `--name`.
`--action export` resumes missing shards and publishes only after all succeed.
`--action assemble` reuses completed shards without GPU work. The CPU assembler
checks hashes, remaps global indices and copies MP4s without transcoding. The
immutable LeRobot root is printed as `dataset.path` in the local summary
`out/contact_rl/bare_warp41_stereo_depth_av1_v21_summary.json`; strip `/data/`
from that path when using `modal volume get coforobo-bare`. The `episodes/`
sibling is a worker cache, not the combined dataset. A new split never replaces
`split01.json` or an existing different `split_warp41.json`.

## Timing

- Row `i` uses exposure tick `e = i*100` ms. Camera timestamps are `i/10` seconds,
  starting at zero. The observation becomes available at `t = e + rgb_lag_ms`.
  The two latencies in `meta/coforobo.jsonl` come from each recorded episode.
- `observation.state_hf` contains ten packets, oldest first, at ticks
  `max(0, t - lag_ms - [90,80,...,0])`. The initial packet pads the start.
  Columns are q, dq, tau (45 each, SDK order), two IMUs (20) and two hands (66).
- `observation.state` is 266 float32 values: the most recent packet plus the
  previous nominal command at `t-1`. No future action is part of the observation.
- `action` is 450 float32 values: `[t,t+10,...,t+90]` in actuator order, flattened
  time-major. `target.valid` is a ten-element 0/1 mask. Padding uses the final
  command. An exposure arriving after the last command contributes no row.
  RGB-D-only exports also store `target.servo` for the historical student loss
  at 19, 39, 59, 79 and 99 ms. No 1 ms stream is stored. The older `Episode.sample`
  API gathers 30 targets at 20 ms spacing from consecutive rows, with a mask.

## Simulator labels

- Each episode has separate `videos/chunk-NNN/<key>/episode_NNNNNN.mp4` tracks.
  `observation.images.left` and `.right` use AV1 yuv420p, GOP 2, CRF 30. The
  existing stereo video files are copied byte-for-byte, not transcoded.
- `observation.images.depth_mm` is the left optical-axis Z buffer, not ray distance,
  SGBM, LAS2 or a stereo consistency mask. New station renders use Warp's depth
  buffer from the same exposure. For historical RGB the converter reconstructs
  the archived MuJoCo EGL geometry, coffee heights and plume with `qpos[e]`,
  `fields[i]` and the dose before the step. No trajectory re-integration.
- All cameras use the same libsvtav1 preset 8, yuv420p, GOP 2, CRF 30, 10 fps.
  Depth is lossy. Encoding raw low/high bytes through 4:2:0 would corrupt them.
  Instead av1-gray-log-mm-v1 interpolates log(1 + mm/300) at 0, 1, 3500 and
  65535 mm to gray levels 0, 16, 235 and 255. Decode green codes below 8 as
  invalid, 8–15 as 1 mm, otherwise add one code (limited-range RGB conversion bias)
  and invert the curve. Do not colour-augment it.
  Preserve archival lossless depth separately. Convert an existing windowed set
  with `python -m coforobo.scripts.depth_av1 /old/lossless /new/av1`.
  Some VS Code builds lack AV1 support; use ffplay or mpv to inspect MP4s.
- Privileged numeric labels include object poses `[2,7]` (basket then tamper;
  XYZ and wxyz with w ≥ 0), velocities `[2,6]`, seven compression depths in m,
  dispensed mass in kg (not retained mass), seed, initial qpos/qvel and scene
  parameters. `privileged.contact_force` contains ten completed-step observations
  at 10 ms intervals ending at `e-1`, zero before reset. Channel order: three
  left finger loads, basket base, fork, button, tamper, seven pressure patches (N).
  `privileged.sim_params` stores friction (3), pad time, gain, COM (3), light,
  tint (3), sensor noise, encoder lag and RGB lag in ms.
