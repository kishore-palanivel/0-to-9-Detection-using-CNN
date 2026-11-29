"""Select inference views and rejection gates exclusively on v2 validation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import hashlib
from dataclasses import asdict
import numpy as np
import torch
from src.common import ROOT,seed_all,save_json
from src.model import model_for_checkpoint
from src.calibrate import infer,fit_temperature
from src.predict import signals,Recognizer


def upper95(rate,n):
    z=1.96
    return (rate+z*z/(2*n)+z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--name',default='candidate'); args=parser.parse_args()
    path=ROOT/f'models/v2/{args.name}.pt'; cp=torch.load(path,weights_only=True,map_location='cpu')
    seed_all(cp['config']['seed'],cp['config']['threads']); directory=ROOT/cp['config']['data_dir']
    manifest=json.loads((directory/'manifest.json').read_text()); rows=manifest['rows']
    assert cp['manifest_sha256']==hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    model=model_for_checkpoint(cp); model.load_state_dict(cp['state_dict']); model.eval()
    train=np.load(directory/'train.npz'); val=np.load(directory/'validation.npz'); stress=np.load(directory/'validation_stress.npz')
    keep=(train['labels']<10)&train['valid']; tx=train['images'][keep]; ty=train['labels'][keep]
    vx=np.concatenate((val['images'],stress['images'])); vy=np.concatenate((val['labels'],stress['labels']))
    valid=np.concatenate((val['valid'],stress['valid'])); domains=np.concatenate((val['domains'],np.full(len(stress['labels']),'stress')))
    categories=np.array([rows[int(i)]['source'].get('category','') for i in val['row_ids']]+['']*len(stress['labels']))
    weights={'local':.4,'mnist':.2,'printed':.1,'stress':.3}
    candidates=[]
    for mode in ('single','tta3'):
        print('Calibrating inference mode',mode,flush=True)
        _,tz=infer(model,tx,mode); means=[]; variances=[]
        for digit in range(10):
            features=tz.numpy()[ty==digit]; means.append(features.mean(0).tolist()); variances.append(np.maximum(features.var(0),.05).tolist())
        logits,z=infer(model,vx,mode)
        usable=valid|(vy==10); temperature=fit_temperature(logits[usable],vy[usable])
        cal={'temperature':temperature,'means':means,'variances':variances,'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'confidence_threshold':0.,'margin_threshold':0.,'distance_threshold':1e9,'inference_mode':mode,
             'preprocessing':'canonical-v2','manifest_sha256':cp['manifest_sha256']}
        pred,conf,distance,_=signals(logits,z,cal)
        probability=torch.softmax(logits/temperature,1).numpy(); margin=conf-np.partition(probability,-2,axis=1)[:,-2]
        base=(probability.argmax(1)<10)&valid; negative=vy==10; best=None; curve=[]
        for confidence in (0.,.5,.7,.8,.9,.95,.975,.99,.995,.999,.9999):
            for margin_cut in (0.,.15,.3,.5):
                for distance_cut in (4.,8.,16.,32.,64.,1e9):
                    accepted=base&(conf>=confidence)&(margin>=margin_cut)&(distance<=distance_cut)
                    fpr=float(accepted[negative].mean()); upper=float(upper95(fpr,int(negative.sum())))
                    correct=0.; wrong=0.; detail={}
                    for domain,weight in weights.items():
                        ix=(domains==domain)&(vy<10)
                        cc=float(((pred==vy)&accepted)[ix].mean()); ww=float(((pred!=vy)&accepted)[ix].mean())
                        correct+=weight*cc; wrong+=weight*ww; detail[domain]={'correct_accept_rate':cc,'wrong_accept_rate':ww,'rejection_rate':float((~accepted)[ix].mean())}
                    category_fpr={cat:float(accepted[(categories==cat)&negative].mean()) for cat in set(categories[negative])}
                    category_ok=all(rate<=.01 for cat,rate in category_fpr.items() if np.count_nonzero((categories==cat)&negative)>=50)
                    feasible=upper<=.01 and category_ok
                    row={'confidence':confidence,'margin':margin_cut,'distance':distance_cut,'false_positive_rate':fpr,'false_positive_upper95':upper,
                         'weighted_correct_accept_rate':correct,'weighted_wrong_accept_rate':wrong,'domains':detail,'negative_categories':category_fpr,'feasible':feasible}
                    score=(feasible,correct-3*wrong if feasible else -fpr,-wrong,-fpr)
                    curve.append(row)
                    if best is None or score>best[0]: best=(score,row)
        selection=best[1]; cal.update(confidence_threshold=selection['confidence'],margin_threshold=selection['margin'],distance_threshold=selection['distance'],validation_selection=selection)
        cal['selection_policy']='Validation only: global Wilson FPR upper95 <=1% and category FPR <=1% for categories with >=50 cases; maximize domain-weighted correct acceptance - 3*wrong acceptance.'
        out=ROOT/f'models/v2/calibration_{args.name}_{mode}.json'; save_json(out,cal)
        save_json(ROOT/f'results/v2/calibration_search_{args.name}_{mode}.json',curve)
        candidates.append({'mode':mode,'score':best[0],'calibration':str(out.relative_to(ROOT)),'validation':selection})
        print(mode,selection,flush=True)
    chosen=max(candidates,key=lambda x:x['score'])
    selected=json.loads((ROOT/chosen['calibration']).read_text())
    save_json(ROOT/f'models/v2/calibration_{args.name}.json',selected)
    recognizer=Recognizer(path,ROOT/f'models/v2/calibration_{args.name}.json')
    cases=[]
    for source in manifest['known_regressions']+['nine-706889_1280.jpg']:
        row=next(r for r in rows if r['source'].get('path')==source)
        assert row['split']!='train'
        cases.append({'image':source,'expected':row['label'],'prediction':asdict(recognizer.predict(ROOT/source))})
    save_json(ROOT/f'results/v2/selection_{args.name}.json',{'selected':chosen['mode'],'candidates':candidates,'known_cases':cases,'test_model_inference_executed':False})
    print('Selected',chosen['mode'],'; known cases:',cases,flush=True)


if __name__=='__main__': main()
