"""Cubix. The task API imports neither Steel nor a learning framework."""


def register_task(name, factory, *, overwrite=False):
    """Register a custom task factory discoverable through `cubix.make(name, ...)`."""
    from .env import register_task as _register

    return _register(name, factory, overwrite=overwrite)


def list_tasks():
    """List built-in and registered Cubix task names."""
    from .env import list_tasks as _list

    return _list()


def make(name, *, scene=None, task=None, num_envs=1, device="metal", seed=42, **kwargs):
    """Create a Cubix environment by name (`JointReach`, `Planar2DOF`, or registered custom task)."""
    from .env import get_task_factory

    factory = get_task_factory(name)
    if factory is not None:
        return factory(scene=scene, task=task, num_envs=num_envs, device=device, seed=seed, **kwargs)
    if name == "Planar2DOF":
        if device != "cpu":
            raise ValueError("Planar2DOF runs on cpu")
        from .sim_planar import Planar2DOFEnv

        return Planar2DOFEnv(num_envs=num_envs, seed=seed, task_path=task, **kwargs)
    if name != "JointReach" or device != "metal":
        raise ValueError("Expected JointReach on metal, Planar2DOF on cpu, or a registered task")
    if scene is None:
        raise ValueError("JointReach requires a saved Newton scene path")
    from .native import Environment

    return Environment(scene, task, num_envs, seed)


__all__ = ["make", "register_task", "list_tasks"]
