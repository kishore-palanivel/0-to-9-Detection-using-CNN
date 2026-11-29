import json
import random
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def config(path=None):
    return json.loads(Path(path or ROOT / 'configs/default.json').read_text())


def seed_all(seed, threads=6):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def load_arrays(path):
    """Read compressed arrays once; repeated NPZ indexing re-decompresses data."""
    with np.load(path,allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}
