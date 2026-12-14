"""Optional non-commercial human reference tracks. Never loaded by training.

Derived from Knab et al., BARISTA (CC BY-NC 4.0), see docs/sources.md.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from coforobo.world.fetch import DATA, fetch

BASE = "https://huggingface.co/datasets/ramblr/BARISTA/resolve/236cfba2f05b7dec6177cbf2179e6beaf2aafec9"
INDEX = Path(__file__).resolve().parent / "barista.csv"
CACHE = DATA / "barista"
PREVIEW = {"019cf692-bf72-764d-83a3-4cbf391452c5", "70248c4a-b13e-467b-aed8-aaf326ec7a4b"}


def intervals(metadata):
    classes = {x["id"]: x["name"] for x in metadata["categories"]}
    objects = {k: classes.get(v) for k, v in metadata["object_id_to_category_id"].items()}
    for link in metadata["relations"]:
        src, dst = link["source_object_id"], link["target_object_id"]
        if (objects.get(src), link["value"], objects.get(dst)) != ("portafilter", "under", "coffee mill"):
            continue
        for interval in link["image_ranges"]:
            yield interval["image_id_start"], interval["image_id_end"], src, dst


def extract(video_id, rows, preview):
    path = CACHE / f"{video_id}.json"
    fetch(f"{BASE}/{video_id}/coco_annotation.json", path)
    ann = json.loads(path.read_text())
    info, = ann["video_metadata"]
    if ann["split"] != "train" or info["document_id"] != video_id:
        raise ValueError(f"Not a training video: {video_id}")
    segments = list(intervals(ann))
    if {(start, end) for start, end, _, _ in segments} != set(rows):
        raise ValueError(f"Annotation mismatch: {video_id}")
    if preview and video_id in PREVIEW:
        fetch(f"{BASE}/{video_id}/video.mp4", CACHE / f"{video_id}.mp4")
    for start, end, src, dst in segments:
        # Two seconds of approach and withdrawal. Retain occlusions as NaN.
        first = max(0, start - 60)
        frames = np.arange(first, min(info["frame_count"], end + 61))
        boxes = np.full((len(frames), 2, 4), np.nan)
        for item in ann["annotations"]:
            at = item["image_id"] - first
            if 0 <= at < len(frames) and item["object_id"] in (src, dst):
                boxes[at, int(item["object_id"] == dst)] = item["bbox"]
        centers = boxes[:, :, :2] + .5 * boxes[:, :, 2:]
        width = boxes[:, 1, 2:3]
        relative = (centers[:, 0] - centers[:, 1]) / np.where(width > 0, width, np.nan)
        target = CACHE / f"{video_id}_{start}.npz"
        np.savez_compressed(target, frame=frames, fps=info["fps"], boxes=boxes,
                            relative_xy=relative, under=(frames >= start) & (frames <= end))
        print(target.name, np.isfinite(relative).all(1).sum(), "/", len(frames), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Also fetch the two reviewed videos")
    args = parser.parse_args()
    groups = {}
    with INDEX.open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                groups.setdefault(row["video_id"], []).append((int(row["first"]), int(row["last"])))
    CACHE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(extract, uid, rows, args.preview) for uid, rows in groups.items()]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
