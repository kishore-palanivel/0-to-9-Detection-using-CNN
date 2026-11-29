"""Validation-selected experiment: refresh BN statistics on training data only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import copy
import hashlib
import shutil
import numpy as np
import torch
from torch.optim.swa_utils import update_bn
from torch.utils.data import DataLoader
from src.common import ROOT,config,seed_all,save_json
from src.data import load_split
from src.model import DigitCNN
from src.train import score


def main():
    cfg=config(); seed_all(cfg['seed'],cfg['threads'])
    path=ROOT/'models/best.pt'; checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint['manifest_sha256']!=hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest():
        raise ValueError('Frozen dataset manifest changed')
    model=DigitCNN(); model.load_state_dict(checkpoint['state_dict']); model.eval()
    x,y,_=load_split('train'); vx,vy,_=load_split('validation')
    tx=torch.from_numpy(x[:,None].astype(np.float32)/255)
    vx=torch.from_numpy(vx[:,None].astype(np.float32)/255); vy=torch.from_numpy(vy)
    before=score(model,vx,vy)
    candidate=copy.deepcopy(model)
    loader=DataLoader(tx,batch_size=256,shuffle=True,drop_last=True,generator=torch.Generator().manual_seed(cfg['seed']))
    update_bn(loader,candidate)
    after=score(candidate,vx,vy)
    selected=after[0]<before[0]
    shutil.copy2(path,ROOT/'models/best_before_bn.pt')
    report={'experiment':'Unaugmented training-only batch-normalization statistic refresh',
            'before':{'validation_loss':before[0],'validation_accuracy':before[1]},
            'after':{'validation_loss':after[0],'validation_accuracy':after[1]},
            'selected':selected,'selection_criterion':'Lower validation multiclass loss',
            'training_images_used':len(loader)*256,'test_data_loaded':False}
    checkpoint['state_dict']=candidate.state_dict(); checkpoint['validation_loss']=after[0]
    checkpoint['batchnorm_recalibrated']=True
    candidate_path=ROOT/'models/bn_candidate.pt'; torch.save(checkpoint,candidate_path)
    if selected:
        shutil.copy2(candidate_path,path)
    report['selected_by_validation_loss']=selected
    save_json(ROOT/'results/bn_experiment.json',report)
    print(report,flush=True)


if __name__=='__main__': main()
