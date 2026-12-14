"""Compatibility re-export: the H2 drive table lives in coforobo_h2.drives."""
from coforobo_h2.drives import (
    GROUPS,
    RL_LAB,
    VERSION,
    apply,
    apply_spec,
    params,
    sync_servo,
    table,
)

__all__ = ['GROUPS', 'RL_LAB', 'VERSION', 'apply', 'apply_spec', 'params', 'sync_servo', 'table']
