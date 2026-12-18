# Kaggle runner (2×T4) for cycle_ppo probes and training

Used when Modal credits ran out. Private datasets of the account in KAGGLE_OWNER:
`coforobo-static` (h2 assets, out/ scenes, mujoco_warp EPA/packed-CCD overlay, aligned banks, tracker nominal),
`coforobo-code` (tar of `coforobo/` + `experiments/`), `coforobo-warpcache` (sm75 Warp kernels).

`make_kernel.py NAME jobs.json` writes a script kernel (GPU T4×2, internet) from `runner_template.py`;
each job is `{name, gpu: 0|1, mode: probe|scratch|bc, label, overrides, seconds}`; one worker per GPU.
Push with `kaggle kernels push -p <dir>`; at most 2 GPU sessions run at once; `kaggle kernels delete -y` stops one.
Results: `kaggle kernels output <owner>/<name>` (`out/*.json`, `out/worker*.log`). T4 ≈ 0.7 s per decision at 2048 worlds.
