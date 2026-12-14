# CPU workflow. Keep the MuJoCo 4 teacher separate from the 3.11 Warp runtime.
.DEFAULT_GOAL := stream
WBC = OMP_NUM_THREADS=2 uv run --project wbc --locked --extra cpu

.PHONY: pickup pickup-video pickup-check pickup-warp pickup-warp-full wbc teacher prepare check video train-smoke library clone clone-check ppo barista

.PHONY: vision-scene vision-train vision vision-retry vision-check vision-video vision-warp
VISION = COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python

DINO = COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run --locked --extra dino python
STREAM = COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra dino python
STREAM_NAME ?= stream_v1
# Reruns must not replace the independently audited artifacts under out/night.
STREAM_RUN ?= out/$(STREAM_NAME)_demo.npz
STREAM_WARP ?= out/$(STREAM_NAME)_warp.npz
.PHONY: stream stream-data stream-train stream-ready stream-check stream-video stream-warp stream-warp-video stream-pairs

stream-data: dino-ready
	@test -f out/policy/policy_images.npz && test -f out/policy/policy_actions.npz && test -f out/policy/motor_bc.npz || $(MAKE) policy-train
	@set -e; for seed in 3301 3302 3303 3304 3305 3306 3307 3308 3309 3310; do \
		test -s out/night/tracks_$$seed.npz || $(STREAM) -m coforobo.policies.stream_data --seed $$seed --count 128; \
	done

stream-train: stream-data
	$(STREAM) -m coforobo.policies.train_stream --name $(STREAM_NAME) --epochs 120

stream-ready: dino-ready
	@test -s out/night/$(STREAM_NAME).pt || $(MAKE) stream-train

stream: stream-ready
	$(STREAM) -m coforobo.night.night_trial $(STREAM_NAME) push 7910 0 --save $(STREAM_RUN) --require-success

stream-check: stream-ready
	@test -s $(STREAM_RUN) || $(MAKE) stream
	$(STREAM) -m unittest -v coforobo.tests.test_stream coforobo.tests.test_night coforobo.tests.test_stream_audit coforobo.tests.test_compliance
	$(STREAM) -m coforobo.night.audit_stream $(STREAM_RUN) --actor $(STREAM_NAME)

# Recompose the saved runs without modifying the archived evidence.
.PHONY: replay-videos
replay-videos:
	$(STREAM) -m coforobo.render.early_video --output out/replays/early.mp4
	$(STREAM) -m coforobo.render.stream_video out/night/demo_v1.npz --output out/replays/stream.mp4
	$(STREAM) -m coforobo.render.warp_video out/night/warp_stream_v1.npz --output out/replays/warp_stream_v1.mp4
	$(STREAM) -m coforobo.render.warp_video out/night/warp_compliant_1.npz --output out/replays/warp_compliant_1.mp4
	$(STREAM) -m experiments.feedback.video --output out/replays/touch.mp4

stream-video:
	@test -s $(STREAM_RUN) || $(MAKE) stream
	$(STREAM) -m coforobo.render.stream_video $(STREAM_RUN) --output $(basename $(STREAM_RUN)).mp4

stream-warp: stream-ready
	@test -f out/wbc_pickup_h2.xml && test -f out/wbc_holder.xml || $(MAKE) pickup
	@mkdir -p $(dir $(STREAM_WARP))
	MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 $(WBC) python -m coforobo.policies.policy_warp --stream $(STREAM_NAME) --push --scene .384 .045 48 .004 -.003 --full --relief-mm 1 --output $(STREAM_WARP)
	$(STREAM) -m coforobo.night.audit_warp $(STREAM_WARP)

stream-warp-video:
	@test -s $(STREAM_WARP) || $(MAKE) stream-warp
	$(STREAM) -m coforobo.render.warp_video $(STREAM_WARP)

stream-pairs:
	$(STREAM) -m coforobo.night.night_pairs --require $(STREAM_NAME)

# New paired MuJoCo simulations and independent replay. Each run has its own output.
.PHONY: stream-early
stream-early: stream-ready
	@test -s out/night/wrist_observer_v1.npz && test -s out/night/stream_v1.pt
	@set -e; dest=$$(mktemp -d out/early_XXXXXX); echo "Results: $$dest"; \
		$(STREAM) -m coforobo.night.dual_load --early --first-pair --directory "$$dest"; \
		$(STREAM) -m coforobo.night.audit_early --directory "$$dest" --output "$$dest/audit.json"; \
		$(STREAM) -m coforobo.render.early_video --directory "$$dest" --output "$$dest/early.mp4"

# CUDA is optional. Isolate it from the CPU environments and use new files.
ACCEL = COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --project accel --locked python
.PHONY: stream-gpu stream-gpu-check
stream-gpu: stream-ready
	$(ACCEL) -m coforobo.night.night_trial $(STREAM_NAME) push 7910 0 --cuda --require-success --save out/$(STREAM_NAME)_cuda.npz

stream-gpu-check: stream-ready
	@test -s out/night/demo_v1.npz || $(STREAM) -m coforobo.night.night_trial stream_v1 push 7910 0 --save out/night/demo_v1.npz --require-success
	$(ACCEL) -m unittest -v coforobo.tests.test_accel
	$(ACCEL) -m coforobo.policies.profile_stream --cuda --output out/cuda_latency.json

.PHONY: night-report night-verify night-preflight
night-report:
	$(STREAM) -m coforobo.night.night_report

# Read-only: never retrain models or refresh a sealed snapshot during verification.
NIGHT_CHECK = COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python
night-verify night-preflight:
	ruff check --no-cache wbc/src wbc/tests coforobo
	uv lock --check
	uv lock --project wbc --check
	uv lock --project accel --check
	$(NIGHT_CHECK) -m unittest -q coforobo.tests.test_stream coforobo.tests.test_night coforobo.tests.test_stream_audit coforobo.tests.test_compliance coforobo.tests.test_sensor coforobo.tests.test_night_report coforobo.tests.test_warp_audit coforobo.tests.test_grip_guard
	COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 wbc/.venv/bin/python -m unittest discover -s wbc/tests -p test_pickup_wbc.py -q
	$(NIGHT_CHECK)-u  -m coforobo.night.night_verify $(if $(filter night-preflight,$@),--live)

.PHONY: dino dino-ready dino-train dino-check dino-video dino-warp

dino-train: policy-ready
	@test -f out/policy/policy_images.npz && test -f out/policy/policy_actions.npz || $(MAKE) policy-train
	$(DINO) -m coforobo.perception.dino_encoder
	$(DINO) -m coforobo.perception.dino_features
	$(DINO) -m coforobo.perception.dino_history
	$(DINO) -m coforobo.policies.train_dino

dino-ready: vision-scene
	@test -f out/dino_chunks.pt && test -f out/dino_history.npy && test -f out/policy_referee.npz || $(MAKE) dino-train
	$(DINO) -m coforobo.perception.dino_encoder --fetch-only

dino: dino-ready
	$(DINO) -m coforobo.policies.run_dino

dino-check: dino-ready
	@test -f out/dino_run.npz || $(MAKE) dino
	$(DINO) -m unittest -v coforobo.tests.test_dino
	$(DINO) -m coforobo.policies.run_dino --test 6

dino-video:
	@test -f out/dino_run.npz || $(MAKE) dino
	$(DINO) -m coforobo.render.replay --pickup dino
	$(DINO) -m coforobo.render.replay --pickup dino --eyes

dino-warp: dino-ready
	@test -f out/wbc_pickup_h2.xml && test -f out/wbc_holder.xml || $(MAKE) pickup
	MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 $(WBC) python -m coforobo.policies.policy_warp --dino

.PHONY: feedback feedback-ready feedback-train feedback-check feedback-compare feedback-video feedback-warp
feedback-train: policy-ready
	@test -f out/policy/policy_actions.npz || $(MAKE) policy-train
	$(VISION) -m coforobo.policies.feedback_data
	OPENBLAS_NUM_THREADS=1 $(WBC) python -m coforobo.policies.train_feedback

feedback-ready: policy-ready
	@test -f out/feedback/feedback.npz || $(MAKE) feedback-train

feedback: feedback-ready
	$(VISION) -m coforobo.policies.run_feedback --gated

feedback-check: feedback-ready
	@test -f out/feedback/feedback_run.npz || $(MAKE) feedback
	$(VISION) -m unittest -v coforobo.tests.test_feedback
	$(VISION) -m coforobo.policies.run_feedback --test 9 --workers 3 --gated

feedback-compare: feedback-ready
	$(VISION) -m coforobo.policies.run_feedback --test 9 --workers 3

feedback-video:
	@test -f out/feedback/feedback_run.npz || $(MAKE) feedback
	$(VISION) -m coforobo.render.replay --pickup feedback
	$(VISION) -m coforobo.render.replay --pickup feedback --eyes

feedback-warp: feedback-ready
	@test -f out/wbc_pickup_h2.xml && test -f out/wbc_holder.xml || $(MAKE) pickup
	MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 $(WBC) --extra feedback python -m coforobo.policies.policy_warp --feedback --push --scene .384 .045 48 .004 -.003

.PHONY: policy policy-ready policy-train policy-check policy-video policy-warp policy-warp-full
policy-train: vision-scene
	$(VISION) -m coforobo.policies.policy_data --images 1792 --actions 96 --physical 12 --workers 3
	$(WBC) python -m coforobo.policies.train_stereo
	$(VISION) -m coforobo.policies.train_motor

policy-ready: vision-scene
	@test -f out/vision/stereo_net.npz && test -f out/policy/motor_bc.npz && test -f out/policy_referee.npz || $(MAKE) policy-train

policy: policy-ready
	$(VISION) -m coforobo.policies.run_policy

policy-check: policy-ready
	@test -f out/policy/policy.npz || $(MAKE) policy
	$(VISION) -m unittest -v coforobo.tests.test_policy
	$(VISION) -m coforobo.policies.run_policy --test 8 --seed 1517 --workers 2

policy-video:
	@test -f out/policy/policy.npz || $(MAKE) policy
	$(VISION) -m coforobo.render.replay --pickup policy
	$(VISION) -m coforobo.render.replay --pickup policy --eyes

policy-warp policy-warp-full: policy-ready
	@test -f out/wbc_pickup_h2.xml && test -f out/wbc_holder.xml || $(MAKE) pickup
	MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 $(WBC) python -m coforobo.policies.policy_warp $(if $(filter policy-warp-full,$@),--full)

# Expert demo for the WBC reference and visual pickup training.
pickup: prepare
	COFOROBO_ROBOT=h2 OPENBLAS_NUM_THREADS=1 uv run --locked python -m coforobo.world.pickup
	$(WBC) python -m coforobo_wbc.pickup

pickup-video:
	@test -f out/pickup/pickup.npz || $(MAKE) pickup
	COFOROBO_ROBOT=h2 MUJOCO_GL=egl uv run --locked python -m coforobo.render.replay --pickup

pickup-check:
	@test -f out/pickup/pickup.npz || $(MAKE) pickup
	COFOROBO_ROBOT=h2 OPENBLAS_NUM_THREADS=1 uv run --locked python -m unittest -v coforobo.tests.test_pickup
	$(WBC) python -m unittest discover -s wbc/tests -p test_pickup_wbc.py -v

pickup-warp pickup-warp-full:
	@test -f wbc/data/h2pickup/pickup/npz/pickup.npz || $(MAKE) pickup
	$(WBC) python -m coforobo_wbc.pickup_check $(if $(filter pickup-warp-full,$@),--full)

vision-scene:
	@grep -qs 'camera name="head_right"' out/cycle/scene.xml || $(MAKE) teacher
	@grep -qs 'camera name="head_right"' out/pickup.xml || $(MAKE) pickup

vision-train: vision-scene
	$(VISION) -m coforobo.world.pickup_bc --workers 4

vision vision-retry: vision-scene
	@test -f out/pickup/pickup_bc.npz && test -f out/pickup.xml || $(MAKE) vision-train
	$(VISION) -m coforobo.world.visual_pickup $(if $(filter vision-retry,$@),--block-first)

vision-check: vision-scene
	@test -f out/pickup/pickup_bc.npz && test -f out/pickup.xml || $(MAKE) vision-train
	$(VISION) -m unittest -v coforobo.tests.test_vision
	$(VISION) -m coforobo.world.visual_pickup --test 24 --workers 3
	$(VISION) -m coforobo.world.visual_pickup --test 8 --noisy --full --workers 3

vision-video:
	@test -f out/vision/vision.npz || $(MAKE) vision
	@test -f out/retry/retry.npz || $(MAKE) vision-retry
	$(VISION) -m coforobo.render.replay --pickup vision
	$(VISION) -m coforobo.render.replay --pickup vision --eyes
	$(VISION) -m coforobo.render.replay --pickup retry

vision-warp:
	@test -f out/vision/vision.npz || $(MAKE) vision
	$(WBC) python -m coforobo_wbc.pickup_check --source vision

wbc: prepare
	$(WBC) coffee-check --cycle

teacher:
	COFOROBO_ROBOT=h2 uv run --locked python -m coforobo.world.fetch
	COFOROBO_ROBOT=h2 uv run --locked python -m coforobo.world.retarget
	COFOROBO_ROBOT=h2 uv run --locked python -m coforobo.world.grind

prepare:
	@test -f out/cycle/grind.npz && test -f out/cycle/grind.xml && test -f out/cycle/scene.xml || $(MAKE) teacher
	$(WBC) coffee-prepare

check: prepare
	$(WBC) python -m unittest discover -s wbc/tests -v
	$(WBC) coffee-check

video:
	COFOROBO_ROBOT=h2 MUJOCO_GL=egl uv run --locked python -m coforobo.render.replay --wbc

library: prepare
	uv run --locked python -m coforobo.world.demonstrations
	COFOROBO_ROBOT=h2 OPENBLAS_NUM_THREADS=1 uv run --locked python -m coforobo.world.generate_library
	$(WBC) python -m coforobo_wbc.library

clone:
	@test -f out/wbc/wbc_rollout.npz || $(MAKE) wbc
	@test -d wbc/data/h2coffee/dk1-train/npz || $(MAKE) library
	OPENBLAS_NUM_THREADS=1 $(WBC) python -m coforobo_wbc.clone

clone-check:
	@test -f out/bc/arms_bc.pt || $(MAKE) clone
	@set -e; for f in wbc/data/h2coffee/dk1-test/npz/dk1_*.npz; do \
		$(WBC) coffee-check --clone --held-out "$$(basename "$$f" .npz)"; \
	done

ppo:
	@test -d wbc/data/h2coffee/dk1-train/npz || $(MAKE) library
	cd wbc && OMP_NUM_THREADS=2 uv run --locked --extra cpu wbc-mjlab-train --task Wbc-H2-Coffee --dataset dk1-train --gpu-ids None --env.scene.num-envs 4 --agent.max-iterations 60 --agent.save-interval 10 --agent.num-steps-per-env 16 --agent.logger tensorboard

barista:
	uv run --locked python -m coforobo.world.barista --preview

train-smoke: prepare
	cd wbc && OMP_NUM_THREADS=2 uv run --locked --extra cpu wbc-mjlab-train --task Wbc-H2-Coffee --dataset grinder --gpu-ids None --env.scene.num-envs 2 --agent.max-iterations 1 --agent.num-steps-per-env 8 --agent.logger tensorboard
