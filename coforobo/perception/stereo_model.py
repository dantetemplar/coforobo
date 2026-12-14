"""Portable NumPy inference for two small stereo regressors. No camera pose input."""
import numpy as np

CENTER = np.array([.378, .05, 45., 0., 0.])
SCALE = np.array([.014, .014, 6., .006, .006])


def features(patches, name):
    # Fixed fields of view at the scan posture, NOT crops around a known object.
    if name == 'tool':
        crop = patches[:, :, 56:132, 82:158]
    else:
        crop = patches[:, :, 4:64, 10:76]
    gray = crop.mean(-1, dtype=np.float32)
    if name == 'tool':
        # Preserve the low contrast handle on the dark mat.
        gray = np.log(4 + gray)
    n, eyes, h, w = gray.shape
    return gray.reshape(n, eyes, h//2, 2, w//2, 2).mean((3, 5)).reshape(n, -1)


class StereoNet:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.params = dict(archive)

    def __call__(self, rgb):
        if rgb.shape != (2, 448, 544, 3) or rgb.dtype != np.uint8:
            raise ValueError('Expected two head RGB frames')
        patches = rgb[:, 200:344, 164:340]
        if np.any(patches.std((1, 2, 3)) < 10) or np.array_equal(*patches):
            raise ValueError('Missing stereo input')
        outputs = []
        for name in ('tool', 'station'):
            p = self.params
            x = features(patches[None], name)[0]
            x = (x - p[name+'mean']) / p[name+'scale']
            if np.mean(x*x) > p[name+'limit']:
                raise ValueError(f'Unfamiliar {name} view')
            x = x @ p[name+'w0'] + p[name+'b0']
            x = np.tanh(x)
            outputs.append(x @ p[name+'w1'] + p[name+'b1'])
        state = np.concatenate(outputs)
        if not np.isfinite(state).all() or abs(state).max() > 1.12:
            raise ValueError('Prediction outside training envelope')
        return state.astype(float)
