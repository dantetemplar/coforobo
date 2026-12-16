# RGB-D Transformer student

The **multimodal Transformer is the deployment policy**. MotorField and its derivatives are restricted to training, expert work and historical comparisons. They must not be used to select, generate, blend or replace deployed actions, even on failure.

**Direction A:** [Ψ₀ + SONIC v1.1 selected for H2 fine-tuning](../../journal/2026-12-16-foundation-models.md). Transfer the pretrained weights and adapt the action projections for direct joint control, without the G1 decoder. [H2 training plan and A/B/C comparison](../../journal/2026-12-16-psi-h2-plan.md): test rank-16 LoRA in all 12 Action Expert blocks against projections only and first/last block tuning. LoRA support remains unverified.

## Multi-scale memory (10)

[Design, sources and local probes](../../journal/2026-12-16-archive-transformer.md). The decoder has exactly 256 visual and 256 robot observation slots, plus 15 action queries. Eight recent observations stay separate in time. Up to 24 older groups are consolidated online. Use the separate `--archive` mode, not the 08 or 09 weights. This is a memory experiment, not a trained or accepted robot policy.

## Streaming inference (08/09)

[KV cache, constraints and measurements](../../journal/2026-12-16-streaming-transformer.md). Create a separate `model.stream()` for each environment and pass just the new observation to `stream.step(frame, sensors)`. Reset between episodes. Version 08 reuses image K/V and encoded motor inputs. Version 09 also caches motor K/V and requires separate training with `--streaming`.

## Native-grid Transformer 08

[Experiment, limits and reproduction](../../journal/2026-12-16-dense-transformer.md). Separate RGB and depth grids at 12×16 plus four distinct robot tokens per frame. The decoder sees the complete eight-frame window without a one-token-per-image bottleneck. Prefix BC only; the physical pilot is not full-cycle acceptance. The 4×5 feature caches and weights of 07 are not compatible.

## Scene Transformer 07

The student consumes live StereoPatch RGB-D tokens, sensor/command history, and a persistent projection of its first delivered RGB-D frame. See [training and diagnostics](../../journal/2026-12-16-scene-transformer.md). The separate Solo PPO pilot is a training-only expert, not this student. Its results do not count toward acceptance.

## RGB-D student 01

[Experiment report and limitations](../../journal/2026-12-16-visual-student.md). The student run used the **old** fit01 teacher. [Fresh PPO comparison](../../journal/2026-12-16-ppo02.md) and [contact expert 03](../../journal/2026-12-16-contact-ppo03.md) are separate, subsequent experiments. The latter uses a **different** label schema; see [aligned datasets](ALIGNED.md).

Use the existing `bare-student-rgbd-1` export, matching privileged episodes only for the teacher and referee. The deterministic grouping is frozen in `split01.json` (43/9/9 seeds). `split.py` generates the file once and refuses to replace it. Branches with a shared seed stay together.

## Visual motor field 04 (historical, expert use only)

[Experiment, limitations and reproduction](../../journal/2026-12-16-motor-field.md). This separate BC policy fits local motor regressors from 43 training scenes. It uses one initial rectified stereo pair and delayed encoder readings, not Transformer checkpoints. The two evaluation tasks end at pickup (6.25 s) and filling (20 s). Neither tests a full barista cycle.

Follow-up on seating, self-imitation, memory and tamping: [full-cycle attempts](../../journal/2026-12-16-motor-field-cycle.md). Models 04–05 did not complete validation cycles. See the later [expert-only work](../../journal/2026-12-16-scene-transformer.md) for the separate contact-calibrated baseline.

## Aligned student 03

[Experiment report and reproduction](../../journal/2026-12-16-drive-student.md). The aligned learner uses current sensor histories, with 45 desired deltas and 45 actuator trims per knot. Do not mix its checkpoints with those of student 01.

## Reproduction

Run from the root with Modal CLI and `PYTHONPATH=.`. Each stage below is a separate **paid** job. Check reports before proceeding. Use fresh output directories/volume names for a new experiment: this runner resumes missing episodes, does not retrain over existing weights, and assumes the fixed snapshot, code and checkpoint of this run. The remote volumes are `coforobo-bare`, `coforobo-stereopatch` (inputs) and `coforobo-visual-bc01` (outputs); local artifacts go to `out/student01/`. The source `out/pickup.xml`, assets and `out/expert/fit01/checkpoint_0024.pt` are required. The CPU image also mounts the existing `out/expert/hybrid` files. No raw image dataset download is needed.

```bash
mkdir -p out/student01
job() {
  tmux new-session -d -s "student_$1" "PYTHONPATH=. modal run experiments/student/cloud.py --action $1 >out/student01/$1.log 2>&1"
}
# Run one job at a time; each command returns immediately.
# job pilot       # sample compatibility
# job compat      # one representative per train/validation seed
# job variants    # remaining train/validation branches
# job vision      # one training episode on L4
# job cache       # 118 independent caches, no data-dependent fitting
# job bc          # 24 epochs, select by validation loss
# job roll_pilot  # 400 ms of live rendering/control; not scored
# job val         # one BC rollout per validation seed
# job collect     # eight training-only BC rollouts
# job labels      # restore actual prefix, ask expert and audit continuation
# job dagger      # 5 epochs mixing original demonstrations and accepted queries
# job compat_test # remaining expert audits after model freeze
# job offline     # both models, all test episodes
# job test        # paired physical evaluation on nine test seeds
.venv/bin/python -m experiments.student.report
```

`coforobo/policy/visual_student.py` consumes only the frozen visual tokens, ten lagged proprioceptive samples and the previous command. Images are 608×448 after rectification. DINOv3 and DeFM use a reduced 12×16 patch grid; masked geometry and spatial pooling reduce storage to 20 tokens per frame. The two StereoPatch fusion blocks remain trainable, not cached. The temporal transformer sees eight past/current frames and no future frames. It outputs deltas on 29 axes, 15 knots at 20 ms, of which the first five are executed. Training masks truncated tails and clamps history at episode boundaries.

`physical.py` uses live simulated eyes, LAS2-H left/right consistency, JPEG Q96, noisy proprioception, taxels, lagged delivery, velocity/bias compensation, nominal slew and actuator limits. The fixed pelvis is not the floating-base teacher's original dynamics. Student control never invokes the hybrid teacher. A separate recovery process replays logged PD commands and verifies exact qpos/qvel before requesting the expert. It converts expert PD targets back to bounded nominal student targets. Acceptance concerns the expert branch, not a guarantee that a student following sparse interpolated knots reproduces it. No `teacher_ff` is used in evaluation or correction. An episode only succeeds if the full physical audit passes.
