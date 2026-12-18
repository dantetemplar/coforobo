import json, sys, pathlib
name, jobs_json, *rest = sys.argv[1:]
K = pathlib.Path(''+__import__("os").environ.get("KAGGLE_STAGE","/tmp/kaggle")+'')
d = K/'kernels'/name; d.mkdir(parents=True, exist_ok=True)
jobs = json.loads(pathlib.Path(jobs_json).read_text()) if jobs_json.endswith('.json') else json.loads(jobs_json)
(d/'run.py').write_text((K/'runner/template.py').read_text().replace('__JOB__', repr(jobs)))
meta = dict(id=f'dantetemplarwhowas/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape=rest[0] if rest else 'NvidiaTeslaT4',
    dataset_sources=['dantetemplarwhowas/coforobo-static','dantetemplarwhowas/coforobo-code','dantetemplarwhowas/coforobo-warpcache'], competition_sources=[], kernel_sources=[], model_sources=[])
(d/'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
print(d)
