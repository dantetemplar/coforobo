# Coforobo v3: native MuJoCo H2 + frozen stereo RGB-D + WBC-Mjlab.
# All commands run from the repository root. No output is overwritten.
.DEFAULT_GOAL := help
PY = MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python
WBC = OMP_NUM_THREADS=2 wbc/.venv/bin/python
MODAL = ~/.local/bin/modal
DATA = out/contact_rl/v3_01/bench0
PROBE = out/contact_rl/v3_01/probe1

.PHONY: help check lock lint typecheck h2-test wbc-test v3-test stereo-bench stereo-nets probe-data probe-train fisheye-preview
help:
	@echo "targets: lock lint typecheck check h2-test wbc-test v3-test stereo-bench stereo-nets probe-data probe-train fisheye-preview"

lint:
	uv run ruff check --no-cache h2 wbc coforobo experiments

typecheck:
	uv run ty check coforobo h2

lock:
	uv lock --check
	uv lock --project wbc --check

h2-test:
	$(PY) -m unittest discover -s h2/tests -q

wbc-test:
	$(WBC) -m unittest discover -s wbc/tests -q

v3-test:
	$(PY) -m unittest -q coforobo.tests.test_fisheye coforobo.tests.test_drives coforobo.tests.test_press_cell coforobo.tests.test_tool_geometry coforobo.tests.test_bare coforobo.tests.test_cell coforobo.tests.test_cell_data coforobo.tests.test_press coforobo.tests.test_tamp coforobo.tests.test_held_press coforobo.tests.test_structure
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
