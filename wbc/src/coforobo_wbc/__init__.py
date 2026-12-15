"""Coforobo H2 extension for WBC-Mjlab (editable installation)."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT.parent / "out"
ROBOT_ID = "h2coffee"
TASK = "Wbc-H2-Coffee"
ROBOT_XML = OUT / "wbc/wbc_h2.xml"
STATION_XML = OUT / "wbc_station.xml"
CLIP = PROJECT / "data" / ROBOT_ID / "grinder" / "npz" / "grind.npz"
FPS = 50
PICK_TASK = "Wbc-H2-Pickup"
PICK_ID = "h2pickup"
PICK_XML = OUT / "wbc_pickup_h2.xml"
HOLDER_XML = OUT / "wbc_holder.xml"
PICK_CLIP = PROJECT / "data" / PICK_ID / "pickup" / "npz" / "pickup.npz"

# mjlab entity/task conventions used by this extension.
IMU_SENSOR = 'robot/imu_ang_vel'
ACTION_SCALE = .08
