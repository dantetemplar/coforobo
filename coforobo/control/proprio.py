"""Compatibility re-export: the H2 proprioception boundary lives in coforobo_h2.proprio."""
from coforobo_h2.proprio import (
    ARMS,
    BODY,
    HANDS,
    IMUS,
    INERTIAL,
    JOINTS,
    LEGS,
    MOTORS,
    SIDES,
    Packet,
    SensorBus,
    actuator_map,
    imu_offsets,
    instrument,
)

__all__ = ['ARMS', 'BODY', 'HANDS', 'IMUS', 'INERTIAL', 'JOINTS', 'LEGS', 'MOTORS', 'SIDES',
           'Packet', 'SensorBus', 'actuator_map', 'imu_offsets', 'instrument']
