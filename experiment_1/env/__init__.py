from env.garbage_env import ACTIONS, MASK_SLICE, GarbageTruckEnv, IllegalActionError
from env.graph_env import GraphTruckEnv

__all__ = [
    "ACTIONS",
    "MASK_SLICE",
    "GarbageTruckEnv",
    "GraphTruckEnv",
    "IllegalActionError",
    "make_env",
]


def make_env(cfg):
    """Environment for a grid config (EnvConfig) or a road graph config (GraphConfig)."""
    from config import GraphConfig

    return GraphTruckEnv(cfg) if isinstance(cfg, GraphConfig) else GarbageTruckEnv(cfg)
