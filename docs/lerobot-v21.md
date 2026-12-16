# LeRobot Dataset v2.1 — H2 / Dex3

`coforobo.dataset.export` and `experiments.probes.bare_student.export_episode` write
**LeRobot v2.1** training data. The raw physics replay, sensor archive, audit
receipts, optimizer checkpoints and derived feature tensors are different
artifacts; they are not replaced with LeRobot samples.

## Convert an existing training cache

```sh
make mjlab-install
make lerobot21 LEROBOT_ROOT=out/lerobot/h2-coffee-av1-v21 LEROBOT_INPUT=out/contact_rl
# Or specify one or more cache directories, not the raw physical trajectory:
.venv/bin/python -m coforobo.scripts.lerobot21 /new/dataset /path/to/il /path/to/other/il
```

The converter checks `ready.json` / `info.json` hashes, sorts source paths,
rejects an existing destination, and publishes `meta/info.json` last. Do not mix
stereo and RGB-D caches in one dataset. The output has a single `train` split;
this is a conversion, not a held-out evaluation or permission to train on test
seeds. Build separate roots per split when performing experiments. The existing
student train/validation/test protocol remains in `experiments/student/split.py`.

## Reading

Use `lerobot==0.3.3` (which defines `CODEBASE_VERSION = 'v2.1'`) in a separate
consumer environment. Installing the modern v3 package into the simulator is
neither required nor recommended. Use TorchCodec matching your PyTorch build
(tested with torch 2.11.0+cu128, torchcodec 0.11.0+cpu and FFmpeg 8). A local
load can run fully offline:

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path('out/lerobot/h2-coffee-av1-v21').resolve()
data = LeRobotDataset('local/coforobo', root=root, video_backend='torchcodec')
sample = data[0]
state = sample['observation.state']  # [266], float32
command = sample['action']          # [45], position targets, radians
left = sample['observation.images.left']  # [3,448,544] for the stereo archive
```

For Coforobo's native causal history and action chunks (no LeRobot dependency):

```python
from coforobo.dataset import Episode

sequence = Episode(root, episode=0)
x, targets, valid = sequence.sample(0)  # 10x221 history, 30x45 targets, 30 mask
```

For RGB-D use `experiments.probes.bare_student.StudentEpisode(root, episode=0)`.
The dataset contains the left rectified exposure and a **lossless H.264 RGB MP4** under
`observation.images.depth_mm`. This is not an RGB camera. Decode unaugmented
RGB bytes as `R + 256*G` millimetres (`B == 255` valid; `0` mm invalid). When
using the official loader first convert CHW floats with
`(depth.permute(1,2,0)*255).round().byte().numpy()`, then use
`coforobo.lerobot21.unpack_depth`. Never apply colour augmentation to this field.
The production cloud cache requires LAS2-H; local SGBM debug exports are labelled
separately and are not accepted as LAS2. The stereo archive instead contains
separate AV1 tracks `observation.images.left` and `.right`. RGB is lossy: validate
perception again before comparing checkpoints to the earlier image-backed data.

## Timing and layout

- `meta/info.json`, `tasks.jsonl`, `episodes.jsonl`, `episodes_stats.jsonl` and
  `data/chunk-NNN/episode_NNNNNN.parquet` use the v2.1 video layout. Each
  completed episode gets one MP4 per camera in
  `videos/chunk-NNN/<video_key>/episode_NNNNNN.mp4`. Legacy image-backed datasets
  remain readable. The new writer uses PyAV with libsvtav1, yuv420p, GOP 2,
  CRF 30, preset 8. Depth uses libx264rgb CRF 0 (GBRP, no chroma subsampling),
  also GOP 2. Depth bytes and validity are hashed before encoding and after full
  decode. A mismatch fails export. Every track is checked for codec, format,
  timestamps, frame count and keyframe spacing before publishing metadata.
- 10 Hz row `i` uses exposure tick `100*i` and decision tick
  `t = 100*i + rgb_lag_ms`. The first timestamp is zero. No frame is duplicated
  at 1 kHz or matched to a future decision. Exposures arriving after the final
  command are omitted. `index` is global; `frame_index` starts at zero per episode.
- `observation.state` contains q, dq, tau (45 each in SDK order), both IMUs (20),
  left/right pressure cells (66) from `max(0,t-lag_ms)`, plus the previous issued
  target (45, actuator order, tick `t-1`). `action` is the nominal target at `t`,
  not simulator `ctrl`. See the exact joint names in `meta/info.json`.
- `meta/coforobo.jsonl` records lag and source information. An optional-to-LeRobot
  extension `coforobo/telemetry/episode_NNNNNN.parquet` keeps every original
  millisecond of the robot channels and nominal targets. The Coforobo reader uses
  this sidecar for 10 ms sensor histories and 20 ms action horizons. Never use
  arbitrary future rows as observations. No object poses, task judge, simulator
  contact IDs, privileged control forces or ground-truth depth enter these tables.
