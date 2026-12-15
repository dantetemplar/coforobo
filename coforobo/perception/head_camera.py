"""Coffee station perception from the rectified H2 head stereo."""
from __future__ import annotations

import cv2
import numpy as np
from coforobo_h2.stereo import COLS, EYES, FOCAL, PRINCIPAL, ROWS, StereoPair, on_plane, project
from coforobo_h2.stereo import capture as capture
from scipy.optimize import least_squares

MAT_Z = 1.039
RIM_Z = MAT_Z + .0395
SLEEVE_Z = MAT_Z + .034


def rim(gray: np.ndarray, origin: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    # A bright 58 mm insert surrounded by a thin dark annulus. Fit the
    # annulus in table coordinates to avoid foreshortening and stem bias.
    mask = (gray > max(128., np.percentile(gray, 99.95) * .9)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=4)
    candidates = []
    for (x, y, width, height, area), uv in zip(stats[1:], centers[1:]):
        if not (110 < area < 280 and .75 < width / height < 1.3 and 11 <= width <= 20):
            continue
        if x < 5 or y < 5 or x + width + 5 > COLS or y + height + 5 > ROWS:
            continue
        if (rotation @ np.r_[(uv - PRINCIPAL) / FOCAL, 1])[2] >= -.4:
            continue
        seed = on_plane(uv, origin, rotation, RIM_Z)[:2]
        if np.max(np.abs(seed - [.38, .05])) > .08:
            continue
        v, u = np.mgrid[y-5:y+height+5, x-5:x+width+5]
        xy = on_plane(np.stack((u, v), axis=-1), origin, rotation, RIM_Z)[..., :2]
        light = gray[v, u].astype(float)
        light /= np.percentile(light, 97)

        def residual(center: np.ndarray) -> np.ndarray:
            radii = np.linalg.norm(xy - center, axis=-1)
            band = np.exp(-.5 * ((radii - .031) / .0019)**2)
            weight = np.clip((.036 - radii) / .002, 0, 1)
            return ((.77 * band + light - 1) * weight).ravel()

        fit = least_squares(residual, seed, loss="soft_l1", f_scale=.1,
                            bounds=(seed - .005, seed + .005))
        if fit.success and np.sqrt(np.mean(fit.fun**2)) < .16:
            candidates.append(fit.x)
    if len(candidates) != 1:
        raise ValueError(f"Expected a single visible rim in each eye; got {len(candidates)}")
    return candidates[0]


def handle_angle(pair: StereoPair, gray: np.ndarray, center: np.ndarray) -> float:
    # Score the sleeve's two dark edges and brighter central ridge jointly.
    # Project hypotheses into each view instead of measuring an image angle.
    degrees = np.arange(20., 70., .125)
    angles = np.radians(degrees)
    axes = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    normal = axes[:, ::-1] * [-1, 1]
    along = np.arange(.087, .171, .002)
    across = np.array([-.021, -.013, .002, .013, .021])
    xy = (center - axes[:, None, None] * along[None, :, None, None]
          + normal[:, None, None] * across[None, None, :, None])
    xyz = np.concatenate((xy, np.full((*xy.shape[:-1], 1), SLEEVE_Z)), axis=-1)
    scores = []
    for image, origin, rotation in zip(gray, pair.origins, pair.rotations):
        uv = project(xyz, origin, rotation).reshape(len(degrees), -1, 2)
        values = cv2.remap(image, uv.astype(np.float32), None, cv2.INTER_LINEAR)
        profile = values.reshape(len(degrees), len(along), len(across)).clip(0, 30).mean(axis=1)
        scores.append(profile @ [.5, -1, 1, -1, .5])
    best = np.argmax(np.sum(scores, axis=0))
    if min(s[best] for s in scores) < 4:
        raise ValueError("Handle is occluded or has insufficient contrast")
    return degrees[best]


def estimate(pair: StereoPair) -> np.ndarray:
    if pair.rgb.shape != (2, ROWS, COLS, 3) or pair.rgb.dtype != np.uint8:
        raise ValueError("Expected a rectified stereo pair of RGB8 images")
    if pair.origins.shape != (2, 3) or pair.rotations.shape != (2, 3, 3):
        raise ValueError("Missing stereo calibration")
    if not np.allclose(pair.rotations[0], pair.rotations[1], atol=1e-5):
        raise ValueError("Images must be rectified")
    gray = pair.rgb.mean(axis=-1, dtype=np.float32)
    centers = np.array([rim(np.asarray(g), np.asarray(o), np.asarray(r))
                        for g, o, r in zip(gray, pair.origins, pair.rotations)])
    pixels = np.array([project(np.r_[c, RIM_Z], o, r)
                       for c, o, r in zip(centers, pair.origins, pair.rotations)])
    # Stereo range must agree with the known mat surface. The two ray/plane
    # intersections give the finer XY estimate needed for the grasp.
    disparity, vertical = pixels[0] - pixels[1]
    baseline = np.linalg.norm(pair.origins[0] - pair.origins[1])
    if disparity <= 0 or abs(vertical) > 1 or baseline <= 0:
        raise ValueError("Invalid stereo correspondence")
    xyz = pair.origins[0] + pair.rotations[0] @ np.r_[pixels[0] - PRINCIPAL, FOCAL] * (baseline / disparity)
    if abs(xyz[2] - RIM_Z) > .025 or np.linalg.norm(centers[0] - centers[1]) > .003:
        raise ValueError("Stereo observations disagree on basket position")
    center = centers.mean(axis=0)
    return np.r_[center, handle_angle(pair, gray, center)]


def preview(pair: StereoPair, pose: np.ndarray) -> np.ndarray:
    """Both complete frames plus a marked detail crop from each eye."""
    angle = np.deg2rad(pose[2])
    axis = np.array([np.cos(angle), np.sin(angle)])
    points = np.array([np.r_[pose[:2], RIM_Z], np.r_[pose[:2] - .12 * axis, SLEEVE_Z],
                       np.r_[pose[:2] - .18 * axis, SLEEVE_Z]])
    row = []
    for name, image, origin, rotation in zip(EYES, pair.rgb, pair.origins, pair.rotations):
        uv = project(points, origin, rotation)
        top = cv2.resize(image, (280, 230), interpolation=cv2.INTER_AREA)
        cv2.putText(top, name.upper(), (8, 20), cv2.FONT_HERSHEY_DUPLEX, .48, (255, 215, 86), 1)
        x, y = np.rint(uv.mean(axis=0)).astype(int) - 48
        detail = cv2.resize(image[y:y+96, x:x+96], (280, 280))
        center, grip, end = np.rint((uv - [x, y] + .5) * (280 / 96) - .5).astype(int)
        cv2.circle(detail, center, 30, (70, 235, 186), 2)
        cv2.line(detail, center, end, (70, 235, 186), 2)
        cv2.drawMarker(detail, grip, (255, 170, 35), cv2.MARKER_CROSS, 26, 2)
        row.append(np.vstack([top, detail]))
    return np.hstack(row)
