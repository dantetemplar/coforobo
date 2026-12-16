"""Independent host checkpoints for branches of a physical BareCell teacher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco as mj

from coforobo.env.bare import BareCell


@dataclass
class RunState:
    model: mj.MjModel
    cell: BareCell


MODEL_ARRAYS = ("body_mass", "body_ipos", "body_inertia", "geom_contype", "geom_size",
                "geom_rgba", "geom_pos", "geom_quat")


def _clone_cell(frozen: BareCell) -> BareCell:
    """A fresh independent branch cell sharing only the compiled MjModel."""
    import copy
    memo = {}
    for item in (frozen, frozen.controller.state):
        model = item.model
        data = mj.MjData(model)
        mj.mj_copyData(data, model, item.data)
        memo[id(model)] = model
        memo[id(item.data)] = data
    result = copy.deepcopy(frozen, memo)
    observer = result.controller.fusion
    def read_touch():
        if observer.packet is None:
            raise RuntimeError('No latched tactile packet')
        return observer.packet.touch
    observer.read = read_touch
    return result


def _capture(run: RunState) -> dict[str, Any]:
    model = run.model
    return dict(
        arrays={key: getattr(model, key).copy() for key in MODEL_ARRAYS},
        cell=_clone_cell(run.cell),
    )


def _restore(run: RunState, snapshot: dict[str, Any]) -> None:
    for key, value in snapshot["arrays"].items():
        getattr(run.model, key)[:] = value
    run.cell = _clone_cell(snapshot["cell"])
