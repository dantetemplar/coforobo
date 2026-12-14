"""Bundled H2 and Dex3-1 assets shipped with the robot package."""

from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
H2_DIR = ASSETS / "h2"
G1_DIR = ASSETS / "g1"
G1_HAND_ASSETS = G1_DIR / "assets"

H2_MJCF = H2_DIR / "h2_mujoco.xml"
H2_URDF = H2_DIR / "H2.urdf"
G1_DONOR_XML = G1_DIR / "g1_with_hands.xml"
