"""Additional human-annotated DK1 basket tracks, first camera-0 shard."""
import cv2
import numpy as np
import pyarrow.parquet as pq

from coforobo.world.fetch import DATA, HF, STATES, fetch
from coforobo.world.track import FPS, images, track

VIDEO = DATA / "camera0.mp4"
EPISODES = DATA / "episodes.parquet"
TRACKS = DATA / "tracks"
# Each row: 11 hand-labelled rim centres (u,v) at equally spaced frames of
# the single left-only grasp. Original 640x480 pixels; not robot joint labels.
LABELS = {
    1: [(250,220),(256,223),(225,260),(139,278),(99,272),(57,248),
        (48,219),(45,187),(49,167),(50,154),(51,153)],
    2: [(260,226),(261,233),(251,232),(250,234),(153,268),(77,252),
        (43,220),(36,187),(46,170),(50,151),(51,151)],
    3: [(275,193),(251,207),(248,226),(192,252),(138,264),(84,244),
        (56,210),(42,175),(45,157),(51,151),(51,151)],
    4: [(264,211),(268,216),(255,216),(256,216),(204,243),(101,261),
        (74,230),(44,191),(43,167),(50,153),(50,153)],
    5: [(255,194),(257,198),(253,200),(255,202),(245,214),(135,262),
        (81,226),(51,194),(44,164),(49,151),(51,151)],
    6: [(267,195),(271,198),(269,204),(186,237),(117,273),(90,259),
        (64,217),(53,198),(44,170),(51,153),(51,151)],
    7: [(271,196),(260,200),(243,219),(208,231),(140,270),(89,260),
        (67,224),(51,184),(44,160),(51,152),(50,151)],
    8: [(242,186),(259,191),(265,195),(277,207),(194,231),(149,244),
        (92,230),(47,188),(44,165),(50,153),(50,152)],
}


def download():
    fetch(f"{HF}/videos/observation.images.camera_0/chunk-000/file-000.mp4", VIDEO,
          "53fae87d4b82780eca87db3059c1d3e9d0458cc085e9820c0ee8d6dac0b99f02")
    fetch(f"{HF}/meta/episodes/chunk-000/file-000.parquet", EPISODES,
          "4d5a41bf31b4ebadb8fedf389f2f732a6bab0d4b836ce6074335093837070ef0")


def extract(ep):
    filters = [("episode_index", "=", ep)]
    rows = pq.read_table(EPISODES, filters=filters).to_pylist()
    row, = rows
    key = "videos/observation.images.camera_0/"
    if row[key+"chunk_index"] or row[key+"file_index"]:
        raise ValueError("Not in first shard")
    table = pq.read_table(STATES, columns=["observation.state", "frame_index"], filters=filters)
    left, right = np.stack(table["observation.state"].to_numpy())[:, [6, 13]].T > .7
    local = table["frame_index"].to_numpy()[left & ~right]
    if not len(local) or not np.all(np.diff(local) == 1):
        raise ValueError(f"Episode {ep}: ambiguous handoff")
    frames = local + round(row[key+"from_timestamp"] * FPS)
    labels = LABELS[ep]
    times = np.linspace(frames[0], frames[-1], len(labels)).round().astype(int)
    anchors = np.column_stack((times, labels))
    uv, drift = track(frames, anchors, VIDEO)
    return dict(uv=uv, anchors=anchors, drift=drift, frame=frames, local=local)


# Independent manual checks at intermediate frames, not optical-flow anchors.
CHECKS = [(2293, 76, 266), (3591, 111, 266), (4798, 114, 254), (5944, 144, 263),
          (7083, 197, 247), (8385, 106, 273), (9473, 121, 268), (10390, 163, 238)]


def review():
    tiles, errors = [], []
    for ep, (frame, x, y) in enumerate(CHECKS, 1):
        with np.load(TRACKS / f"dk1_{ep:02d}.npz") as data:
            if frame in data["anchors"][:, 0]:
                raise ValueError("A validation label was used as an anchor")
            uv = data["uv"]
            center = uv[data["frame"] == frame].reshape(2)
        errors.append(np.linalg.norm(center - [x, y]))
        im = next(images([frame], VIDEO))
        color = (90, 214, 255) if ep < 7 else (172, 245, 109)
        cv2.polylines(im, [uv.round().astype(np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.circle(im, center.round().astype(int), 24, color, 2, cv2.LINE_AA)
        label = f"DK1 / {ep:02d} / " + ("TRAIN" if ep < 7 else "TEST")
        cv2.putText(im, label, (12, 340), cv2.FONT_HERSHEY_DUPLEX, .56, color, 1, cv2.LINE_AA)
        tiles.append(im[80:360, :320])
    print(f"Extra labels: mean/max {np.mean(errors):.2f}/{max(errors):.2f} px")
    if max(errors) > 8:
        raise ValueError("Track failed independent pixel check")
    board = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    out = DATA.parent / "out"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "cycle/dk1_tracks.jpg"), board)


if __name__ == "__main__":
    download()
    TRACKS.mkdir(exist_ok=True)
    for ep in LABELS:
        item = extract(ep)
        print(ep, len(item["frame"]), item["drift"].round(1), flush=True)
        np.savez_compressed(TRACKS / f"dk1_{ep:02d}.npz", **item)
    review()
