"""Reproducibility helpers for Python, NumPy, and TensorFlow."""

import os
import random
import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds and configure TensorFlow determinism when possible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    if deterministic:
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        try:
            tf.config.experimental.enable_op_determinism()
        except AttributeError:
            pass