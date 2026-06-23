import importlib.resources
import os
from pathlib import Path


def get_model_path(robot_name, model_name):
    base = importlib.resources.files(f"dial_mpc.models.{robot_name}")
    rel = Path(model_name)
    target = base
    for part in rel.parts:
        target = target.joinpath(part)
    with importlib.resources.as_file(target) as path:
        return path


def get_example_path(example_name):
    with importlib.resources.path(f"dial_mpc.examples", example_name) as path:
        return path


def load_dataclass_from_dict(dataclass, data_dict, convert_list_to_array=False):
    keys = dataclass.__dataclass_fields__.keys() & data_dict.keys()
    kwargs = {key: data_dict[key] for key in keys}
    if convert_list_to_array:
        import jax.numpy as jnp

        for key, value in kwargs.items():
            if isinstance(value, list):
                kwargs[key] = jnp.array(value)
    return dataclass(**kwargs)
