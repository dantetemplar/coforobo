"""Unitree H2 robot metadata shared by plain MuJoCo scripts and the wbc-mjlab registration."""

ROBOT_ID = 'h2'
ALIASES = ('unitree_h2',)
ANCHOR_BODY = 'torso_link'
PELVIS_Z = 1.04252
# Ankle pitch links bound the sole pads; 58 mm below the link frame.
FOOT_BODY_NAMES = ('left_ankle_pitch_link', 'right_ankle_pitch_link')
FOOT_SOLE_Z = .058
IMU_SENSOR = 'robot/imu_ang_vel'
ACTION_SCALE = .08
# H2 stereo head cameras (see assembly.mount_eyes).
CAMERA_NAMES = ('head_left', 'head_right')
CAMERA_ROWS = 448
CAMERA_COLS = 544
CAMERA_FOCAL = 143.
# Articulated Dex3-1 hands bolted to *_wrist_yaw_link.
HAND_SIDES = ('left', 'right')
HAND_DONOR_CLASS = 'g1'
