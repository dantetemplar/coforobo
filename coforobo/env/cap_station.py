"""Opt-in experimental H2 finger contact profile. Never used for archive restoration."""
from dataclasses import dataclass

import mujoco as mj

from coforobo.env.bare import BareStation
from coforobo.scene.finger_caps import install


@dataclass(frozen=True)
class CapStation(BareStation):
    radius_mm: float = 2.
    capsules: bool = True
    digits: tuple[str,...] = ('thumb_2', 'index_1')

    def configure(self, spec: mj.MjSpec) -> None:
        super().configure(spec)
        install(spec, self.digits, self.radius_mm, self.capsules)
