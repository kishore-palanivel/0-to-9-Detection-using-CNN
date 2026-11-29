import numpy as np
import torch
from src.calibrate import fit_temperature


def test_temperature_fit_accepts_inference_tensors():
    torch.set_num_threads(2)
    with torch.inference_mode():
        logits=torch.eye(11)*3
    labels=(np.arange(11)+1)%11
    temperature=fit_temperature(logits,labels)
    assert .2<=temperature<=5
    plain=logits.clone()
    before=torch.nn.functional.cross_entropy(plain,torch.from_numpy(labels))
    after=torch.nn.functional.cross_entropy(plain/temperature,torch.from_numpy(labels))
    assert after<=before
