"""Temperature and rejection tuning use validation only. Test is never loaded."""
import hashlib
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.common import ROOT, seed_all, config, save_json
from src.model import DigitCNN
from src.data import load_split
from src.predict import signals
from src.inference import forward_views


@torch.inference_mode()
def infer(model,x,inference_mode='single'):
    outputs,embeddings=[],[]
    for start in range(0,len(x),256):
        xx=torch.from_numpy(x[start:start+256,None].astype(np.float32)/255)
        a,b=forward_views(model,xx,inference_mode); outputs.append(a); embeddings.append(b)
    return torch.cat(outputs),torch.cat(embeddings)


def fit_temperature(logits,labels):
    # Inference tensors cannot be saved by autograd; copy them outside inference
    # mode before fitting the single calibration parameter.
    logits=logits.detach().clone()
    yy=torch.as_tensor(labels,dtype=torch.long).clone()
    log_t=torch.zeros((),requires_grad=True)
    optimizer=torch.optim.LBFGS([log_t],lr=.1,max_iter=60)
    def closure():
        optimizer.zero_grad()
        loss=F.cross_entropy(logits/log_t.exp().clamp(.2,5),yy)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_t.exp().clamp(.2,5).detach())


def calibrate(model_path=None,output_path=None,search_path=None):
    seed_all(config()['seed'])
    path=Path(model_path or ROOT/'models/best.pt'); ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('manifest_sha256')!=hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest():
        raise ValueError('Dataset manifest changed after training; restore the frozen manifest')
    model=DigitCNN(); model.load_state_dict(ck['state_dict']); model.eval()
    x,y,_=load_split('train',False); _,z=infer(model,x)
    means=[]; variances=[]
    for digit in range(10):
        zz=z.numpy()[y==digit]; means.append(zz.mean(0).tolist()); variances.append(np.maximum(zz.var(0),.05).tolist())
    xv,yv,valid=load_split('validation'); logits,zv=infer(model,xv)
    # Scalar temperature minimizes held-out multiclass negative log likelihood.
    temperature=fit_temperature(logits,yv)
    cal={'temperature':temperature,'means':means,'variances':variances,
         'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'confidence_threshold':0.,'margin_threshold':0.,'distance_threshold':1e9}
    pred,conf,dist,base=signals(logits,zv,cal)
    digit=yv<10; negative=~digit
    best=None; curve=[]
    # Search fixed finite grid, including embedding outlier cutoffs. No test-driven decisions.
    for threshold in [0.,.5,.7,.8,.9,.95,.975,.99,.995,.999]:
        for margin in [0.,.15,.3]:
            for distance in [2.,4.,8.,16.,1e9]:
                c={**cal,'confidence_threshold':threshold,'margin_threshold':margin,'distance_threshold':distance}
                _,_,_,accept=signals(logits,zv,c); accept &=valid
                fpr=float(accept[negative].mean()); correct=float(((pred==yv)&accept)[digit].mean())
                wrong=float(((pred!=yv)&accept)[digit].mean())
                n=int(negative.sum()); z95=1.96
                upper=(fpr+z95*z95/(2*n)+z95*np.sqrt(fpr*(1-fpr)/n+z95*z95/(4*n*n)))/(1+z95*z95/n)
                row={'confidence':threshold,'margin':margin,'distance':distance,'false_positive_rate':fpr,'false_positive_upper95':float(upper),'correct_accept_rate':correct,'wrong_accept_rate':wrong}
                curve.append(row)
                # First constrain FPR; then maximize correct acceptance with error penalty.
                score=(upper<=.01, correct-2*wrong if upper<=.01 else -fpr, -wrong, -threshold)
                if best is None or score>best[0]:
                    best=(score,c,row)
    cal=best[1]; cal['validation_selection']=best[2]
    cal['selection_policy']='95% Wilson FPR upper bound <=1% on synthetic validation negatives; maximize correct_accept - 2*wrong_accept. If infeasible, minimize observed FPR.'
    save_json(output_path or ROOT/'models/calibration.json',cal); save_json(search_path or ROOT/'results/calibration_search.json',curve)
    print({k:v for k,v in cal.items() if k not in ('means','variances')},flush=True)
    return cal


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--model'); parser.add_argument('--output'); parser.add_argument('--search-output')
    args=parser.parse_args(); calibrate(args.model,args.output,args.search_output)


if __name__=='__main__':
    main()
