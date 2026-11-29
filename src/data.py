import json
import numpy as np
from src.common import ROOT


def load_split(split, negatives=True):
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    ids = manifest['splits'][split]
    with np.load(ROOT/'data/originals.npz') as z:
        x = z['images'][ids]
    y = np.array([manifest['rows'][i]['label'] for i in ids],np.int64)
    valid = np.ones(len(y),bool)
    if negatives:
        with np.load(ROOT/f'data/negatives_{split}.npz') as z:
            x = np.concatenate([x,z['images']])
            valid = np.concatenate([valid,z['valid']])
            y = np.concatenate([y,np.full(len(z['images']),10,np.int64)])
    return x,y,valid
