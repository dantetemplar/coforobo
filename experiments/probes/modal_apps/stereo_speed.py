"""Read-only A/B test of sensor fidelity and LAS2 speed on identical scene inputs."""
import json
from pathlib import Path

import modal

from experiments.probes.modal_apps.bare_student import image, setup

app = modal.App('coforobo-stereo-speed')


@app.function(image=image, gpu='L4', cpu=2, memory=8192, timeout=300, retries=0)
def compare():
    import time

    import cv2
    import numpy as np
    import torch

    setup()
    from coforobo.env.bare import BareStation
    from coforobo.perception import fisheye as fe
    from coforobo.perception import stereo_rgbd as s
    from coforobo.perception.stereo_torch import TensorSensor
    from experiments.probes.modal_apps.las2 import load_las2
    from experiments.probes.stereo_inference import consistent_disparity

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cfg = BareStation.draw(17950000)
    m, _ = cfg.build()
    g = s.Geometry()
    eyes = s.Eyes(m, g)
    try:
        raw = eyes._render(m.qpos0, np.zeros(812), 0., 0)
    finally:
        eyes.close()
    sensor = TensorSensor(g)
    gain = fe.gain(cfg.noise)

    def cpu(i):
        rng = np.random.default_rng(i)
        return np.stack([s.rectify(g, s.develop(cv2.remap(a, g.renderx, g.rendery, cv2.INTER_LINEAR), gain, rng))
                         for a in raw])

    def gpu(i):
        return sensor.pair(raw, gain, np.random.default_rng(i))

    def bench(fn, count):
        fn(42)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = [fn(i) for i in range(count)]
        torch.cuda.synchronize()
        return 1000*(time.perf_counter()-start)/count, result

    cpu_ms, a = bench(cpu, 6)
    gpu_ms, b = bench(gpu, 6)
    def metrics(pairs):
        data = np.stack(pairs).astype('f')
        return dict(mean=float(data.mean()), noise_rms=float(data.var(0, ddof=1).mean()**.5))
    report = dict(cpu_ms=cpu_ms, gpu_ms=gpu_ms, cpu=metrics(a), gpu=metrics(b),
                  seeded=bool(np.array_equal(gpu(0), b[0])))
    # Compare deterministic stages independent of differences in RNG engines.
    win = cv2.remap(raw[0], g.renderx, g.rendery, cv2.INTER_LINEAR)
    y, x = np.indices(win.shape[:2])
    mosaic = sensor.mosaic(torch.from_numpy(raw[0][None]).cuda())[0].cpu().numpy()
    report['mosaic_identical'] = bool(np.array_equal(fe._LUT[win[y, x, y%2+x%2]], mosaic))
    dn = np.random.default_rng(42).integers(0, 4096, win.shape[:2], dtype=np.uint16)
    rgb = cv2.cvtColor(dn, cv2.COLOR_BayerRGGB2RGB).astype('f')*(fe.FULL_WELL/(4095*fe.WHITE))
    tensor = sensor.demosaic(torch.from_numpy(dn[None].astype('f')).cuda())
    report['demosaic_max'] = float(np.abs(rgb-tensor[0].permute(1,2,0).cpu().numpy()).max())
    error = np.abs(s.rectify(g,rgb).astype(int)-sensor.rectify(tensor)[0].cpu().numpy())
    report.update(rectify_mae=float(error.mean()), rectify_max=int(error.max()))
    las = load_las2()
    from core import liteanystereov2_H as network

    from experiments.probes.las2_volume import correlation
    original = network.build_gwc_volume_fast
    pairs = np.stack(b[:4])
    for batch in (1, 4):
        left, right = pairs[:batch,0], pairs[:batch,1]
        ref, mask = consistent_disparity(lambda x,y: las(x,y), left, right)
        for mode in ('fp32', 'fused', 'fused_fp16'):
            network.build_gwc_volume_fast = original if mode=='fp32' else correlation
            with torch.autocast('cuda', dtype=torch.float16, enabled=mode=='fused_fp16'):
                ms, results = bench(lambda _: las.stereo(left, right), 4)
            pred, valid = results[-1]
            both = valid & mask
            report[f'{mode}_{batch}'] = dict(ms_per_pair=ms/batch, mask_diff=float((mask!=valid).mean()),
                                             mae=float(np.abs(ref[both]-pred[both]).mean()),
                                             valid=float(valid.mean()))
        network.build_gwc_volume_fast = original
    return report


@app.local_entrypoint()
def main(output: str = 'out/student03/stereo_speed.json'):
    report = compare.remote()
    Path(output).parent.mkdir(exist_ok=True, parents=True)
    Path(output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
