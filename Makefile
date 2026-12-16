# Coforobo v3: mjlab + Warp GPU H2 + frozen stereo RGB-D + WBC-Mjlab.
# All commands run from the repository root. No output is overwritten.
.DEFAULT_GOAL := help
PY = $(MJLAB_ENV) OMP_NUM_THREADS=1 .venv/bin/python
REFERENCE = COFOROBO_SIM=native COFOROBO_ROBOT=h2 MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python
WBC = OMP_NUM_THREADS=2 wbc/.venv/bin/python
MJLAB_DEVICE ?= cuda:0
MJLAB_ENV = COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=$(MJLAB_DEVICE) MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
MJLAB = $(PY)
MJLAB41 = $(MJLAB)
MODAL = ~/.local/bin/modal
DATA = out/contact_rl/v3_01/bench0
PROBE = out/contact_rl/v3_01/probe1

.PHONY: help check lock lint typecheck h2-test wbc-test v3-test stereo-bench stereo-nets probe-data probe-train fisheye-preview
help:
	@echo "targets: lock lint typecheck check reference-test mcp-test lerobot21 lerobot21-depth modal-dataset modal-export h2-test wbc-test v3-test mjlab-install mjlab-test mjlab-check mjlab-parity mjlab41-check mjlab41-test mjlab41-parity mjlab41-record mjlab41-windows mjlab-continuous stereo-bench stereo-nets probe-data probe-train fisheye-preview replay-videos"

# Replay only: simulator depth is never a policy input.
DEMO ?= out/contact_rl/bare_01/turn2_official
VIDEO ?= out/replays/$(notdir $(DEMO)).webm
.PHONY: replay-videos
replay-videos:
	$(PY) -m experiments.eval.demo_video $(DEMO) $(VIDEO) $(if $(DURATION_MS),--duration-ms $(DURATION_MS))

lint:
	uv run --no-sync ruff check --no-cache h2 wbc coforobo experiments

typecheck:
	uv run --no-sync ty check coforobo h2

lock:
	uv lock --check
	uv lock --project wbc --check

h2-test:
	$(PY) -m unittest discover -s h2/tests -q

.PHONY: mjlab-install mjlab-test mjlab-check mjlab-parity
mjlab-install:
	uv sync --frozen --extra teacher
	uv sync --project wbc --frozen --extra station --extra $(if $(filter cuda%,$(MJLAB_DEVICE)),cu128,cpu)

mjlab-test:
	$(MJLAB) -m unittest -q coforobo.tests.test_mjlab coforobo.tests.test_warp_material coforobo.tests.test_warp_stereo experiments.student.test_warp_camera

mjlab-check:
	$(MJLAB) -m coforobo.scripts.mjlab_check --device $(MJLAB_DEVICE) --balance

# Versioned targets remain aliases for historical experiment commands.
.PHONY: mjlab41-check mjlab41-test mjlab41-parity mjlab41-record mjlab41-windows
mjlab41-record:
	$(REFERENCE) -m coforobo.scripts.mjlab_windows --record --case $(CASE)

mjlab41-windows:
	$(MJLAB41) -m coforobo.scripts.mjlab_windows --case $(CASE) $(OPTIONS)

mjlab41-check:
	$(MJLAB41) -m coforobo.scripts.mjlab_check --device $(MJLAB_DEVICE) --balance

mjlab41-test:
	$(MJLAB41) -m unittest -q coforobo.tests.test_mjlab coforobo.tests.test_bare coforobo.tests.test_expert experiments.student.test_warp_camera

CASE ?= 2
.PHONY: mjlab-continuous
mjlab-continuous:
	$(MJLAB) -m coforobo.scripts.mjlab_windows --continuous --case $(CASE) $(OPTIONS)
PARITY_TESTS = coforobo.tests.test_bare coforobo.tests.test_granules coforobo.tests.test_press_cell coforobo.tests.test_cell coforobo.tests.test_drives coforobo.tests.test_tool_geometry
mjlab-parity:
	$(MJLAB) -m unittest -q $(PARITY_TESTS)

mjlab41-parity:
	$(MJLAB41) -m unittest -q $(PARITY_TESTS)

wbc-test:
	$(WBC) -m unittest discover -s wbc/tests -q

v3-test:
	$(PY) -m unittest -q coforobo.tests.test_fisheye coforobo.tests.test_drives coforobo.tests.test_press_cell coforobo.tests.test_tool_geometry coforobo.tests.test_finger_caps coforobo.tests.test_seat_support coforobo.tests.test_bare coforobo.tests.test_cell coforobo.tests.test_cell_data coforobo.tests.test_lerobot21 coforobo.tests.test_press coforobo.tests.test_tamp coforobo.tests.test_held_press coforobo.tests.test_structure coforobo.tests.test_video coforobo.tests.test_granules
	ruff check --no-cache h2/src h2/tests wbc/src coforobo experiments

check: lock h2-test wbc-test v3-test mjlab-test

.PHONY: reference-test mcp-test lerobot21 lerobot21-depth
mcp-test:
	$(PY) -m unittest -q mcp_flow.test_bare mcp_flow.test_teacher

LEROBOT_ROOT ?= out/lerobot/h2-coffee-windows-v21
LEROBOT_INPUT ?= out/contact_rl
lerobot21:
	$(PY) -m coforobo.scripts.lerobot21 $(LEROBOT_ROOT) $(LEROBOT_INPUT)

LEROBOT_STEREO ?= out/lerobot/h2-coffee-av1-v21
LEROBOT_DEPTH ?= out/lerobot/h2-coffee-rgbd-av1-v21
lerobot21-depth:
	$(PY) -m coforobo.scripts.sim_depth $(LEROBOT_STEREO) $(LEROBOT_DEPTH) --archive $(LEROBOT_INPUT)

.PHONY: modal-dataset modal-export
MODAL_TARGET ?= 1
MODAL_CLUSTERS ?= 1
MODAL_WORLDS ?= 2
modal-dataset:
	PYTHONPATH=. $(MODAL) run experiments/probes/modal_apps/bare_mcp.py::batch --target $(MODAL_TARGET) --max-clusters $(MODAL_CLUSTERS) --worlds $(MODAL_WORLDS)
	$(MAKE) modal-export

modal-export:
	PYTHONPATH=. $(MODAL) run experiments/probes/modal_apps/bare_student.py --action export

reference-test:
	$(MAKE) v3-test PY="$(REFERENCE)"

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
