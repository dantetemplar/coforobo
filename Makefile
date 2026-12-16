# Coforobo v3: native MuJoCo H2 + frozen stereo RGB-D + WBC-Mjlab.
# All commands run from the repository root. No output is overwritten.
.DEFAULT_GOAL := help
PY = MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python
WBC = OMP_NUM_THREADS=2 wbc/.venv/bin/python
MJLAB_DEVICE ?= cpu
MJLAB_ENV = COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=$(MJLAB_DEVICE) MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
MJLAB = $(MJLAB_ENV) $(WBC)
MJLAB41 = $(MJLAB_ENV) OMP_NUM_THREADS=2 uv run --project wbc --no-sync --with-requirements wbc/warp41.txt python
MODAL = ~/.local/bin/modal
DATA = out/contact_rl/v3_01/bench0
PROBE = out/contact_rl/v3_01/probe1

.PHONY: help check lock lint typecheck h2-test wbc-test v3-test stereo-bench stereo-nets probe-data probe-train fisheye-preview
help:
	@echo "targets: lock lint typecheck check h2-test wbc-test v3-test mjlab-install mjlab-test mjlab-check mjlab-parity mjlab41-check mjlab41-test mjlab41-parity mjlab41-record mjlab41-windows stereo-bench stereo-nets probe-data probe-train fisheye-preview replay-videos"

# Replay only: simulator depth is never a policy input.
DEMO ?= out/contact_rl/bare_01/turn2_official
VIDEO ?= out/replays/$(notdir $(DEMO)).webm
.PHONY: replay-videos
replay-videos:
	$(PY) -m experiments.eval.demo_video $(DEMO) $(VIDEO) $(if $(DURATION_MS),--duration-ms $(DURATION_MS))

lint:
	uv run ruff check --no-cache h2 wbc coforobo experiments

typecheck:
	uv run ty check coforobo h2

lock:
	uv lock --check
	uv lock --project wbc --check

h2-test:
	$(PY) -m unittest discover -s h2/tests -q

.PHONY: mjlab-install mjlab-test mjlab-check mjlab-parity
mjlab-install:
	uv sync --project wbc --frozen --extra station --extra $(if $(filter cuda%,$(MJLAB_DEVICE)),cu128,cpu)

mjlab-test:
	$(MJLAB) -m unittest -q coforobo.tests.test_mjlab experiments.student.test_warp_camera

mjlab-check:
	$(MJLAB) -m coforobo.scripts.mjlab_check --device $(MJLAB_DEVICE) --balance

# Experimental dependency overlay: never rewrite the supported 3.11 WBC lock.
.PHONY: mjlab41-check mjlab41-test mjlab41-parity mjlab41-record mjlab41-windows
mjlab41-record:
	COFOROBO_ROBOT=h2 COFOROBO_SIM=native $(PY) -m coforobo.scripts.mjlab_windows --record

mjlab41-windows:
	$(MJLAB41) -m coforobo.scripts.mjlab_windows --output out/mjlab/windows41_$(MJLAB_DEVICE).json

mjlab41-check:
	$(MJLAB41) -m coforobo.scripts.mjlab_check --device $(MJLAB_DEVICE) --balance

mjlab41-test:
	$(MJLAB41) -m unittest -q coforobo.tests.test_mjlab coforobo.tests.test_bare experiments.student.test_warp_camera

# Same thresholds for both versions; the 3.11 contact regression is intentional evidence.
PARITY_TESTS = coforobo.tests.test_bare coforobo.tests.test_granules coforobo.tests.test_press_cell coforobo.tests.test_cell coforobo.tests.test_drives coforobo.tests.test_tool_geometry
mjlab-parity:
	$(MJLAB) -m unittest -q $(PARITY_TESTS)

mjlab41-parity:
	$(MJLAB41) -m unittest -q $(PARITY_TESTS)

wbc-test:
	$(WBC) -m unittest discover -s wbc/tests -q

v3-test:
	$(PY) -m unittest -q coforobo.tests.test_fisheye coforobo.tests.test_drives coforobo.tests.test_press_cell coforobo.tests.test_tool_geometry coforobo.tests.test_finger_caps coforobo.tests.test_bare coforobo.tests.test_cell coforobo.tests.test_cell_data coforobo.tests.test_press coforobo.tests.test_tamp coforobo.tests.test_held_press coforobo.tests.test_structure coforobo.tests.test_video coforobo.tests.test_granules
	ruff check --no-cache h2/src h2/tests wbc/src coforobo experiments

check: lock h2-test wbc-test v3-test

# Stage 0: stereo depth benchmark on development turn episodes (renderer truth only used for scoring).
stereo-bench:
	$(PY) -m experiments.probes.stereo_bench collect out/contact_rl/bare_01 $(DATA)
	$(PY) -m experiments.probes.stereo_bench sgbm $(DATA)
	$(PY) -m experiments.probes.stereo_bench score $(DATA) sgbm

# Frozen LAS2-H on Modal L4 (writes las2_h_{dense,masked}.npz next to frames).
stereo-nets:
	$(MODAL) run experiments/probes/modal_apps/lite_stereo.py --frames $(DATA)/frames.npz --sizes h

# Stage 1: RGB-D encoder probe on 48 synthetic scenes.
probe-data:
	$(PY) -m experiments.probes.probe_frames  out/contact_rl/bare_01 $(PROBE) --scenes 48 --start 18121000

probe-train:
	$(PY) -m experiments.probes.probe_train $(PROBE) fs_vits_masked.npz $(PROBE)/probe_full.json --epochs 80 --full-res

fisheye-preview:
	$(PY) -m experiments.probes.fisheye_preview out/contact_rl/v3_01/camera
