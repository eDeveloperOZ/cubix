"""Cubix. The task API imports neither Steel nor a learning framework."""


def make(name, *, scene, task=None, num_envs=1, device="metal", seed=42):
    """Create the fixed-horizon JointReach task on a saved Newton scene."""
    if name != "JointReach" or device != "metal":
        raise ValueError("Expected JointReach on metal")
    from .native import Environment

    return Environment(scene, task, num_envs, seed)
