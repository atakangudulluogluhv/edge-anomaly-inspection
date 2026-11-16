"""One place to seed every random number generator we use."""
from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # the numpy-only tests and tools still work without torch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        # Slower, but GPU runs become repeatable. Feature extraction does not
        # need this; autoencoder training might.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
