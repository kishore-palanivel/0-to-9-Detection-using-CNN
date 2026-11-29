"""Validation-only selection of neural views, learned shape fusion and rejection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import hashlib
from dataclasses import asdict
import numpy as np
import torch
from src.common import ROOT,seed_all,save_json,load_arrays,config
from src.model import model_for_checkpoint
from src.calibrate import infer,fit_temperature
from src.predict import signals,Recognizer
from src.shape import ShapeHead


def upper95(rate,n):
    z=1.96
    return (rate+z*z/(2*n)+z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)


def search_gates(logits,z,cal,y,valid,domains,categories,protected=None):
    policy=config(ROOT/'configs/calibration_v2.json')
    target_fpr=policy['validation_false_positive_target']
    penalty=policy['wrong_digit_penalty']
    if protected is None: protected=np.zeros(len(y),bool)
    pred,conf,distance,_=signals(logits,z,cal)
    probability=torch.softmax(logits/cal['temperature'],1).numpy()
    margin=conf-np.partition(probability,-2,axis=1)[:,-2]
    base=(probability.argmax(1)<10)&valid; negative=y==10
    weights=policy['domain_weights']
    best=None; curve=[]
    for confidence in (0.,.5,.7,.8,.9,.95,.975,.99,.995,.999,.9999):
        for margin_cut in (0.,.15,.3,.5):
            for distance_cut in (4.,8.,16.,32.,64.,1e9):
                accepted=base&(conf>=confidence)&(margin>=margin_cut)&(distance<=distance_cut)
                fpr=float(accepted[negative].mean()); upper=float(upper95(fpr,int(negative.sum())))
                correct=0.; wrong=0.; detail={}
                for domain,weight in weights.items():
                    ix=(domains==domain)&(y<10)
                    cc=float(((pred==y)&accepted)[ix].mean()); ww=float(((pred!=y)&accepted)[ix].mean())
                    correct+=weight*cc; wrong+=weight*ww
                    detail[domain]={'correct_accept_rate':cc,'wrong_accept_rate':ww,'rejection_rate':float((~accepted)[ix].mean())}
                category_fpr={str(cat):float(accepted[(categories==cat)&negative].mean()) for cat in set(categories[negative])}
                category_ok=all(rate<=.05 for cat,rate in category_fpr.items() if np.count_nonzero((categories==cat)&negative)>=50)
                feasible=fpr<=target_fpr and category_ok
                row={'confidence':confidence,'margin':margin_cut,'distance':distance_cut,'false_positive_rate':fpr,'false_positive_upper95':upper,
                     'weighted_correct_accept_rate':correct,'weighted_wrong_accept_rate':wrong,'domains':detail,'negative_categories':category_fpr,'feasible':feasible,
                     'shape_weight':cal['shape_weight'],'shape_max_neural_probability':cal['shape_max_neural_probability'],'threshold_policy':'global'}
                guard=bool(np.all(accepted[protected]&(pred[protected]==y[protected])))
                row['required_regressions_pass']=guard
                score=(feasible,guard,correct-penalty*wrong if feasible else -fpr,-wrong,-fpr)
                curve.append(row)
                if best is None or score>best[0]: best=(score,row)
    # Allocate the validation false-positive budget between classes instead of
    # imposing the hardest class's threshold on every digit. Dynamic programming
    # maximizes the same domain-weighted correct-minus-wrong objective.
    n=int(negative.sum())
    budget=int(np.floor(target_fpr*n))
    if budget<0:
        return best,curve
    reward=np.zeros(len(y),float)
    for domain,weight in weights.items():
        ix=(domains==domain)&(y<10)
        reward[ix]=weight/int(ix.sum())*np.where(pred[ix]==y[ix],1.,-float(penalty))
    cuts=(.5,.7,.8,.9,.95,.975,.99,.995,.999,.9999,1.)
    state={0:(0.,[])}
    for digit in range(10):
        options={}
        for cutoff in cuts:
            for margin_cut in (0.,.15,.3,.5):
                for distance_cut in (4.,8.,16.,32.,64.,1e9):
                    mask=base&(pred==digit)&(conf>=cutoff)&(margin>=margin_cut)&(distance<=distance_cut)
                    if np.any(protected&(pred==digit)&~mask): continue
                    cost=int(mask[negative].sum()); value=float(reward[mask].sum())
                    if cost<=budget and (cost not in options or value>options[cost][0]):
                        options[cost]=(value,(cutoff,margin_cut,distance_cut))
        following={}
        for prior,(value,gates) in state.items():
            for cost,(gain,gate) in options.items():
                total=prior+cost
                if total<=budget and (total not in following or value+gain>following[total][0]):
                    following[total]=(value+gain,gates+[gate])
        state=following
        if not state: break
    if state:
        _,gates=max(state.items(),key=lambda item:(item[1][0],-item[0]))[1]
        thresholds=[g[0] for g in gates]; margins=[g[1] for g in gates]; distances=[g[2] for g in gates]
        accepted=base&(conf>=np.asarray(thresholds)[pred])&(margin>=np.asarray(margins)[pred])&(distance<=np.asarray(distances)[pred])
        fpr=float(accepted[negative].mean()); upper=float(upper95(fpr,n)); detail={}; correct=0.; wrong=0.
        for domain,weight in weights.items():
            ix=(domains==domain)&(y<10); cc=float(((pred==y)&accepted)[ix].mean()); ww=float(((pred!=y)&accepted)[ix].mean())
            correct+=weight*cc; wrong+=weight*ww
            detail[domain]={'correct_accept_rate':cc,'wrong_accept_rate':ww,'rejection_rate':float((~accepted)[ix].mean())}
        category_fpr={str(cat):float(accepted[(categories==cat)&negative].mean()) for cat in set(categories[negative])}
        feasible=fpr<=target_fpr and all(rate<=.05 for cat,rate in category_fpr.items() if np.count_nonzero((categories==cat)&negative)>=50)
        row={'confidence':0.,'per_class_confidence_thresholds':thresholds,'per_class_margin_thresholds':margins,'per_class_distance_thresholds':distances,
             'margin':0.,'distance':1e9,'false_positive_rate':fpr,'false_positive_upper95':upper,'weighted_correct_accept_rate':correct,'weighted_wrong_accept_rate':wrong,
             'domains':detail,'negative_categories':category_fpr,'feasible':feasible,'shape_weight':cal['shape_weight'],
             'shape_max_neural_probability':cal['shape_max_neural_probability'],'threshold_policy':'per_class_all_gates'}
        guard=bool(np.all(accepted[protected]&(pred[protected]==y[protected])))
        row['required_regressions_pass']=guard
        score=(feasible,guard,correct-penalty*wrong if feasible else -fpr,-wrong,-fpr); curve.append(row)
        if best is None or score>best[0]: best=(score,row)
    return best,curve


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--name',default='candidate'); args=parser.parse_args()
    path=ROOT/f'models/v2/{args.name}.pt'; cp=torch.load(path,weights_only=True,map_location='cpu')
    seed_all(cp['config']['seed'],cp['config']['threads']); directory=ROOT/cp['config']['data_dir']
    manifest=json.loads((directory/'manifest.json').read_text()); rows=manifest['rows']
    assert cp['manifest_sha256']==hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    model=model_for_checkpoint(cp); model.load_state_dict(cp['state_dict']); model.eval()
    train=load_arrays(directory/'train.npz'); val=load_arrays(directory/'validation.npz'); stress=load_arrays(directory/'validation_stress.npz')
    keep=(train['labels']<10)&train['valid']; tx=train['images'][keep]; ty=train['labels'][keep]
    vx=np.concatenate((val['images'],stress['images'])); y=np.concatenate((val['labels'],stress['labels']))
    valid=np.concatenate((val['valid'],stress['valid'])); domains=np.concatenate((val['domains'],np.full(len(stress['labels']),'stress')))
    categories=np.array([rows[int(i)]['source'].get('category','') for i in val['row_ids']]+['']*len(stress['labels']))
    required=set(config(ROOT/'configs/calibration_v2.json').get('required_validation_examples',[]))
    protected=np.array([rows[int(i)]['source'].get('path') in required for i in val['row_ids']]+[False]*len(stress['labels']))
    if int(protected.sum())!=len(required): raise ValueError('Required validation examples missing or duplicated')
    usable=valid|(y==10); shape_path=ROOT/cp['config'].get('shape_path','models/v2/shape_weights.npz'); shape=ShapeHead(shape_path)
    assert shape.manifest_sha256==cp['manifest_sha256']
    shape_logits=torch.from_numpy(shape.logits(vx)); shape_temperature=fit_temperature(shape_logits[usable],y[usable])
    candidates=[]
    profiles=[(0.,1.)]+[(weight,limit) for weight in (.15,.3,.45,.6,1.) for limit in (1.,.9,.95)]
    for mode in ('single','tta3'):
        print('Calibrating inference mode',mode,flush=True)
        _,tz=infer(model,tx,mode); means=[]; variances=[]
        for digit in range(10):
            features=tz.numpy()[ty==digit]; means.append(features.mean(0).tolist()); variances.append(np.maximum(features.var(0),.05).tolist())
        neural,z=infer(model,vx,mode); neural_temperature=fit_temperature(neural[usable],y[usable])
        neural=neural/neural_temperature; neural_confidence=neural.softmax(1).max(1).values
        all_curve=[]
        for profile,(weight,limit) in enumerate(profiles):
            row_weight=weight*(neural_confidence<=limit).to(neural.dtype)[:,None]
            logits=(1-row_weight)*neural+row_weight*shape_logits/shape_temperature
            temperature=fit_temperature(logits[usable],y[usable])
            cal={'temperature':temperature,'means':means,'variances':variances,'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                 'confidence_threshold':0.,'margin_threshold':0.,'distance_threshold':1e9,'inference_mode':mode,'preprocessing':'canonical-v2',
                 'manifest_sha256':cp['manifest_sha256'],'neural_temperature':neural_temperature,'shape_temperature':shape_temperature,
                 'shape_weight':weight,'shape_max_neural_probability':limit,'shape_path':shape_path.relative_to(ROOT).as_posix(),
                 'shape_sha256':hashlib.sha256(shape_path.read_bytes()).hexdigest()}
            best,curve=search_gates(logits,z,cal,y,valid,domains,categories,protected); all_curve.extend(curve)
            row=best[1]; cal.update(confidence_threshold=row['confidence'],margin_threshold=row['margin'],distance_threshold=row['distance'],validation_selection=row)
            for key in ('per_class_confidence_thresholds','per_class_margin_thresholds','per_class_distance_thresholds'):
                if key in row: cal[key]=row[key]
            cal['calibration_policy']=config(ROOT/'configs/calibration_v2.json')
            cal['selection_policy']='Validation only: empirical aggregate FPR <=0.65%, category FPR <=5% where n>=50; preserve declared validation regressions, then maximize domain-weighted correct acceptance minus wrong acceptance. Uncertainty intervals reported separately.'
            out=ROOT/f'models/v2/calibration_{args.name}_{mode}_{profile}.json'; save_json(out,cal)
            candidates.append({'mode':mode,'shape_weight':weight,'shape_max_neural_probability':limit,'score':best[0],
                               'calibration':str(out.relative_to(ROOT)),'validation':row})
            print(mode,'shape weight',weight,'confidence limit',limit,'correct',row['weighted_correct_accept_rate'],'wrong',row['weighted_wrong_accept_rate'],'FPR',row['false_positive_rate'],flush=True)
        save_json(ROOT/f'results/v2/calibration_search_{args.name}_{mode}.json',all_curve)
    chosen=max(candidates,key=lambda x:x['score'])
    selected=json.loads((ROOT/chosen['calibration']).read_text()); save_json(ROOT/f'models/v2/calibration_{args.name}.json',selected)
    recognizer=Recognizer(path,ROOT/f'models/v2/calibration_{args.name}.json'); cases=[]
    feedback=manifest.get('feedback_examples',[])
    for source in manifest['known_regressions']+feedback+['nine-706889_1280.jpg']:
        row=next(r for r in rows if r['source'].get('path')==source)
        if source not in feedback: assert row['split']!='train'
        cases.append({'image':source,'expected':row['label'],'used_for_training':source in feedback,'prediction':asdict(recognizer.predict(ROOT/source))})
    save_json(ROOT/f'results/v2/selection_{args.name}.json',{'selected':chosen,'candidates':candidates,'known_cases':cases,'test_model_inference_executed':False})
    print('Selected',chosen,'; known cases:',cases,flush=True)


if __name__=='__main__': main()
