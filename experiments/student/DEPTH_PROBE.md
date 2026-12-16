# Training-only depth substitution

The default student camera and physical evaluator still use LAS2-H. These two
read-only probes never put renderer depth into the online observation stream.
Run from the repository root in a workspace with L4 access:

```sh
PYTHONPATH=. modal run --detach experiments/student/depth_probe.py --output out/student03/depth_masks.json
PYTHONPATH=. modal run --detach experiments/student/depth_replay.py --output out/student03/depth_replay_single.json
```

## Paired visual features

229 paired images from eight development trajectories in out/contact_rl/v3_01/probe2.
The reference is the archived, left-right checked LAS2 depth. DeFM is frozen;
projected depth tokens also include geometry, validity and the Dense08 projection.
Compare the same spatial patch; for centered cosine subtract the reference mean
at each patch across images from both inputs. Mean similarity alone is misleading:
even another episode has cosine 0.690 before centering, -0.027 after centering.

| Depth variant | DeFM cosine | Centered | Projected cosine | Invalid pixels | Invalid-mask IoU |
|---|---:|---:|---:|---:|---:|
| Clean | .511 | .121 | .671 | 0% | 0 |
| Clean + one invalid corner | .533 | .129 | .687 | <.01% | ~0 |
| Right-eye z-buffer, radius 0 | .765 | .340 | .852 | 8.7% | .510 |
| Radius 1 | .775 | .345 | .858 | 11.0% | .540 |
| Radius 1 + expand holes by 1 | .764 | .314 | .850 | 14.8% | .507 |
| Radius 2 | .751 | .302 | .840 | 15.6% | .482 |
| Radius 3 | .705 | .243 | .805 | 20.6% | .422 |
| Clean + actual LAS2 mask (diagnostic only) | .889 | .669 | .934 | 14.8% | 1 |

Matching only the number of missing pixels did not improve similarity. The radius-1
proxy projects calibrated disparity into a right-eye z-buffer and compares the
nearest surface in a 3×3 footprint with a one-pixel tolerance. It uses no learned
model and cannot reproduce correspondence errors on shiny or textureless surfaces.
The same sample was used to compare radii, not as an independent test set.

## Offline policy sensitivity

The reference rollout uses out/student08/bc.pt and LAS2 for the first 32 decisions
of ep0000_s17950000_l0_f0. The probe records exposure states, then renders synthetic
images **after** the rollout. It reuses recorded sensors and a clamped eight-frame
history. Report absolute changes in the 100 ms predicted joint position increments
(knot 4, JOINTS), not task errors. Incomplete is expected at the 3.2 s cutoff.

Compare rgb_only (replace RGB and all its preprocessing), clean_depth_only,
geo_depth_only, clean_both, and geo_both. synthetic_single_ms includes the raw
left and depth renders plus per-frame mask and encoding; synthetic_capture_ms
uses batched encoding. Neither includes physics or the policy. Before adopting
this for training, compare equal-budget training runs with LAS2-only validation.
