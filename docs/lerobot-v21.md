# LeRobot Dataset v2.1: H2 / Dex3

The training set has **one row per 10 Hz camera exposure**, 100 Hz histories
and target chunks. It contains no 1 kHz sidecar. The original simulation logs
remain separate inputs for audit, ground-truth rendering and reproducibility.

## Build and read

```sh
make mjlab-install
# Migrate verified NPZ caches to 10 Hz windowed LeRobot (existing cameras only).
make lerobot21 LEROBOT_ROOT=/new/windows LEROBOT_INPUT=out/contact_rl
# Add exact simulator Z to archived stereo video, verifying scene and world hashes.
make lerobot21-depth LEROBOT_STEREO=out/lerobot/h2-coffee-av1-v21 LEROBOT_DEPTH=/new/stereo-depth
# Or just migrate an older 1 kHz LeRobot video export without re-encoding RGB.
.venv/bin/python -m coforobo.scripts.repack /old/dataset /new/windows --archive out/contact_rl
```

The local combined result is `out/lerobot/h2-coffee-sim-depth-v21/`. All 28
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

root = Path('out/lerobot/h2-coffee-sim-depth-v21').resolve()
data = LeRobotDataset('local/coforobo', root=root, video_backend='torchcodec')
inputs = dataset_to_policy_features(policy_features(data.features))
row = data[0]
sensors = row['observation.state_hf']       # [10, 221]
commands = row['action'].reshape(10, 45)    # 100 Hz position targets, radians
valid = row['target.valid'].bool()
# Teacher / offline supervision only, before image augmentation:
packed = (row['privileged.depth_mm'].permute(1,2,0)*255).round().byte().numpy()
depth_mm = unpack_depth(packed)             # uint16 [448, 544]
```

**Do not pass the full feature dictionary to a policy.** LeRobot 0.3.3 maps
all video keys to visual features before checking their prefix. Use the allowlist
above and pass only its keys as model inputs. The deployment path must not use
`privileged.*`, `target.*` or `observation.environment_state`. Coforobo's
`Episode.sample` excludes the depth camera. `Recording(root, episode).depth_frame(i)`
reads a single label with PyAV; the standard RGB-D student also keeps simulator
labels out of the default `sample` observation.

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
- `privileged.depth_mm` is the left optical-axis Z buffer, not ray distance,
  SGBM, LAS2 or a stereo consistency mask. New station renders use Warp's depth
  buffer from the same exposure. For historical RGB the converter reconstructs
  the archived MuJoCo EGL geometry, coffee heights and plume with `qpos[e]`,
  `fields[i]` and the dose before the step. No trajectory re-integration.
- Units: uint16 mm, rounded once, 0 for no surface, saturated at 65535. The
  per-episode count of out-of-range pixels is `depth_saturated_pixels` for
  archive conversions. Lossless H.264 RGB, GOP 2, CRF 0: R = low byte, G = high
  byte, B = 255 for valid. The third byte is a mask, not extra precision. SHA-256
  before/after decoding must match. Do not apply colour transforms to this track.
- Privileged numeric labels include object poses `[2,7]` (basket then tamper;
  XYZ and wxyz with w ≥ 0), velocities `[2,6]`, seven compression depths in m,
  dispensed mass in kg (not retained mass), seed, initial qpos/qvel and scene
  parameters. `privileged.contact_force` contains ten completed-step observations
  at 10 ms intervals ending at `e-1`, zero before reset. Channel order: three
  left finger loads, basket base, fork, button, tamper, seven pressure patches (N).
  `privileged.sim_params` stores friction (3), pad time, gain, COM (3), light,
  tint (3), sensor noise, encoder lag and RGB lag in ms.
