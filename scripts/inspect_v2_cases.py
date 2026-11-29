"""Diagnostic validation runs; never changes models, thresholds or test data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import hashlib
import numpy as np
import torch
from PIL import Image
from src.common import ROOT,save_json
from src.preprocessing_v2 import prepare
from src.model import model_for_checkpoint


def main():
    import io
    payload=(ROOT/'models/v2/candidate.pt').read_bytes()
    cp=torch.load(io.BytesIO(payload),weights_only=True,map_location='cpu')
    model=model_for_checkpoint(cp); model.load_state_dict(cp['state_dict']); model.eval(); torch.set_num_threads(2)
    cases=['dataset0to9/0/Zero_full (1998).jpg','dataset0to9/4/Four_full (1437).jpg','dataset0to9/9/Nine_full (1195).jpg','nine-706889_1280.jpg']
    out={'epoch':cp['epoch'],'model_sha256':hashlib.sha256(payload).hexdigest(),'uncalibrated':True,'cases':[]}
    with torch.inference_mode():
        for path in cases:
            pp=prepare(ROOT/path,size=cp['config']['image_size'])
            p=model(torch.from_numpy(pp.image[None,None].astype(np.float32)/255)).softmax(1)[0]
            out['cases'].append({'image':path,'top_class':int(p.argmax()),'probabilities':p.tolist(),'valid':pp.valid})
    save_json(ROOT/f'results/v2/validation_cases_epoch_{cp["epoch"]}.json',out)
    print(json.dumps(out,indent=2))


if __name__=='__main__': main()
