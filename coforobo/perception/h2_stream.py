"""Read a synchronized H2 head frame (TeleImager color or an SBS file).

Read-only: never connects to a motor controller. For a stationary, calibrated
head, world_head is the pose of head_yaw_link in the station frame at exposure.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from coforobo.perception.head_camera import COLS, EYES, FOCAL, PRINCIPAL, ROWS, StereoPair, estimate, preview


def transform(matrix):
    value = np.asarray(matrix, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1])
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(value[:3, :3]) < 0):
        raise ValueError("Expected a rigid 4x4 transform in metres")
    return value


def rectify(rgb, calibration, world_head):
    """Rectify raw left|right pinhole RGB using Unitree uni_calib hand-eye transforms."""
    head = calibration["handeye"]["head"]
    if head["parent_link"] != "head_yaw_link" or not head["usable"]:
        raise ValueError("Missing usable H2 head calibration")
    poses = [transform(world_head) @ transform(head[k]) for k in ("T_link_cam", "T_link_cam_right")]
    origins = np.array([p[:3, 3] for p in poses])
    baseline = origins[1] - origins[0]
    if not .04 < np.linalg.norm(baseline) < .08:
        raise ValueError("Check stereo baseline and units")
    right = baseline / np.linalg.norm(baseline)
    down = np.cross(poses[0][:3, 2] + poses[1][:3, 2], right)
    if down @ poses[0][:3, 1] < 1:
        raise ValueError("Check eye order and optical axes")
    down /= np.linalg.norm(down)
    axes = np.column_stack((right, down, np.cross(right, down)))
    common = np.array([[FOCAL, 0, PRINCIPAL[0]], [0, FOCAL, PRINCIPAL[1]], [0, 0, 1]])
    images = []
    for i, name in enumerate(EYES):
        eye = calibration["intrinsics"][name]
        if not eye["usable"] or eye["camera_model"].lower() != "pinhole":
            raise ValueError(f"Expected a calibrated pinhole lens for {name}")
        h, w = eye["image_size"]
        if rgb.shape != (h, 2 * w, 3):
            raise ValueError(f"Expected left|right RGB at {2*w} x {h}, not a mono or resized frame")
        p = eye["intrinsic"]
        k = np.array([[p["fx"], 0, p["cx"]], [0, p["fy"], p["cy"]], [0, 0, 1]], dtype=float)
        distortion = np.array([p[key] for key in ("k1", "k2", "p1", "p2", "k3")], dtype=float)
        maps = cv2.initUndistortRectifyMap(k, distortion, axes.T @ poses[i][:3, :3],
                                          common, (COLS, ROWS), cv2.CV_32FC1)
        images.append(cv2.remap(rgb[:, i*w:(i+1)*w], *maps, cv2.INTER_LINEAR))
    return StereoPair(np.stack(images), origins, np.stack((axes, axes)))


def receive(endpoint):
    # TeleImager's color PUB sends one JPEG per message. Do not fetch a depth stream.
    import zmq

    with zmq.Context() as context, context.socket(zmq.SUB) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.connect(f"tcp://{endpoint}")
        if not socket.poll(5000, zmq.POLLIN):
            raise TimeoutError("No head-camera color frame received in five seconds")
        return socket.recv()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Raw side-by-side left|right image")
    source.add_argument("--teleimager", metavar="HOST:PORT", help="Head camera ZMQ color endpoint")
    parser.add_argument("--calibration", type=Path, required=True, help="Unitree uni_calib JSON")
    parser.add_argument("--world-head", type=Path, required=True, help="JSON 4x4 world-from-head matrix")
    parser.add_argument("--output", type=Path, default=Path("out/h2_detection.jpg"))
    args = parser.parse_args()
    payload = args.image.read_bytes() if args.image else receive(args.teleimager)
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error("Cannot decode the head camera frame")
    pair = rectify(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), json.loads(args.calibration.read_text()),
                   json.loads(args.world_head.read_text()))
    pose = estimate(pair)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    cv2.imwrite(str(args.output), preview(pair, pose)[:, :, ::-1])
    print(json.dumps(dict(x_m=pose[0], y_m=pose[1], yaw_deg=pose[2])))


if __name__ == "__main__":
    main()
