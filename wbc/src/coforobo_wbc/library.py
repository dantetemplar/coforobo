"""Convert only accepted teachers, splitting by recording before augmentation."""
import json
from pathlib import Path
import re

import mujoco as mj
import numpy as np

from . import OUT, PROJECT, ROBOT_ID, ROBOT_XML
from .prepare import convert

LIBRARY = PROJECT / "data" / ROBOT_ID


def offset(name):
    """The WBC bundle preserves clip stems, but not arbitrary NPZ fields."""
    if name == "grind":
        return (0., 0.)
    match = re.fullmatch(r"dk1_[0-9]+_x([+-][0-9]+)_y([+-][0-9]+)", name)
    if match is None:
        raise ValueError(f"Missing grinder offset in clip name: {name}")
    return tuple(int(mm) / 1000 for mm in match.groups())


def directory(split):
    return LIBRARY / f"dk1-{split}" / "npz"


def main():
    model = mj.MjModel.from_xml_path(str(ROBOT_XML))
    teacher = mj.MjModel.from_xml_path(str(OUT / "cycle/grind.xml"))
    root = OUT / "teachers"
    records = json.loads((root / "manifest.json").read_text())
    for split in ("train", "test"):
        saved = set()
        for row in records:
            if row["split"] != split or "failed" in row:
                continue
            name = row["name"]
            np.testing.assert_allclose(offset(name), np.array(row["grinder_mm"]) / 1000)
            if Path(name).name != name or (row["episode"] < 7) != (split == "train"):
                raise ValueError(f"Invalid split or name {row}")
            output = directory(split) / f"{name}.npz"
            with np.load(root / output.name) as log:
                convert(model, teacher, log, output)
            saved.add(output)
        if not saved:
            raise ValueError(f"No usable {split} recordings")
        # Never leave previously accepted variants in a rebuilt split.
        for old in directory(split).glob("dk1_*.npz"):
            if old not in saved:
                old.unlink()
        print(f"{split}: {len(saved)} clips")


if __name__ == "__main__":
    main()
