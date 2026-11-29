"""Frozen final evaluation, including every held-out preprocessing failure."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import time
from dataclasses import asdict
import numpy as np
import cv2
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,classification_report
from src.common import ROOT,save_json,load_arrays,seed_all
from src.calibrate import infer
from src.predict import Recognizer,signals
from src.inference import infer_bundle
from src.evaluate import plot_matrix,plot_prediction_samples
import matplotlib.pyplot as plt

OUT=ROOT/'results/v2'


def measure(y,pred,accept):
    y=np.asarray(y); digit=y<10; negative=~digit; out=np.where(accept,pred,10)
    precision,recall,f1,_=precision_recall_fscore_support(y,out,labels=list(range(10)),average='macro',zero_division=0)
    dn=int(digit.sum()); nn=int(negative.sum()); fp=int(accept[negative].sum())
    rate=fp/nn if nn else None; interval=None
    if nn:
        z=1.96; center=(rate+z*z/(2*nn))/(1+z*z/nn)
        half=z*np.sqrt(rate*(1-rate)/nn+z*z/(4*nn*nn))/(1+z*z/nn)
        interval=[max(0.,center-half),min(1.,center+half)]
    return {'samples':len(y),'digit_samples':dn,'negative_samples':nn,
        'closed_set_digit_accuracy':float((pred[digit]==y[digit]).mean()) if dn else None,
        'end_to_end_digit_accuracy':float(((pred==y)&accept)[digit].mean()) if dn else None,
        'accepted_digit_accuracy':float((pred[digit&accept]==y[digit&accept]).mean()) if (digit&accept).any() else None,
        'digit_rejection_rate':float((~accept[digit]).mean()) if dn else None,
        'false_negative_rate':float((~accept[digit]).mean()) if dn else None,
        'digit_wrong_accept_rate':float(((pred!=y)&accept)[digit].mean()) if dn else None,
        'false_positive_rate':rate,'false_positive_count':fp,'fpr_95_percent_wilson':interval,
        'macro_precision_digits':float(precision),'macro_recall_digits':float(recall),'macro_f1_digits':float(f1),
        'per_digit_accuracy':{str(i):float(((pred==y)&accept)[y==i].mean()) if (y==i).any() else None for i in range(10)},
        'confusion_matrix':confusion_matrix(y,out,labels=list(range(11))).tolist(),
        'classification_report':classification_report(y,out,labels=list(range(11)),output_dict=True,zero_division=0)}


def raw_image(row,mnist):
    source=row['source']
    if 'mnist' in source: return mnist['x_'+source['mnist']][source['index']]
    return np.asarray(Image.open(ROOT/source['path']).convert('RGB'))


def distortion(a,kind,rng):
    h,w=a.shape[:2]
    if kind=='rotation_12': return cv2.warpAffine(a,cv2.getRotationMatrix2D((w/2,h/2),12,1),(w,h),borderValue=(255,255,255))
    if kind=='blur': return cv2.GaussianBlur(a,(7,7),2)
    if kind=='low_light': return (a*.35).astype(np.uint8)
    if kind=='low_resolution': return cv2.resize(cv2.resize(a,(20,20)),(w,h))
    if kind=='noise': return np.clip(a.astype(float)+rng.normal(0,16,a.shape),0,255).astype(np.uint8)
    if kind=='perspective':
        src=np.float32([[0,0],[w-1,0],[0,h-1],[w-1,h-1]]); dst=np.float32([[w*.08,0],[w*.92,h*.07],[0,h-1],[w-1,h*.9]])
        return cv2.warpPerspective(a,cv2.getPerspectiveTransform(src,dst),(w,h),borderValue=(255,255,255))
    if kind=='partial':
        a=a.copy(); a[:h//3]=255; return a
    return a


def main():
    p=argparse.ArgumentParser(); p.add_argument('--name',default='candidate'); args=p.parse_args()
    model_path=ROOT/f'models/v2/{args.name}.pt'; cal_path=ROOT/f'models/v2/calibration_{args.name}.json'
    cp=torch.load(model_path,weights_only=True,map_location='cpu'); cfg=cp['config']; seed_all(cfg['seed'],cfg['threads'])
    r=Recognizer(model_path,cal_path); directory=ROOT/cfg['data_dir']; manifest=json.loads((directory/'manifest.json').read_text()); rows=manifest['rows']
    assert hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()==cp['manifest_sha256']
    for folder in ('graphs','confusion_matrix','prediction_samples'): (OUT/folder).mkdir(parents=True,exist_ok=True)
    report={'generation':2,'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'model_bytes':model_path.stat().st_size,
            'model_parameters':sum(p.numel() for p in r.model.parameters()),'manifest_sha256':cp['manifest_sha256'],
            'test_scope':manifest['scope'],'calibration':{k:v for k,v in r.calibration.items() if k not in ('means','variances')},
            'hardware_camera_test':'NOT EXECUTED','source_model':model_path.relative_to(ROOT).as_posix(),'data_dir':cfg['data_dir']}
    for split in ('train','validation','test'):
        data=load_arrays(directory/f'{split}.npz'); x=data['images']; y=data['labels']; valid=data['valid']
        logits,z=infer_bundle(r.model,x,r.calibration,r.shape_head); pred,conf,distance,accept=signals(logits,z,r.calibration); accept &=valid
        report[split]=measure(y,pred,accept)
        report[split]['multiclass_raw_accuracy']=float((logits.argmax(1).numpy()==y).mean())
        report[split]['multiclass_loss']=float(torch.nn.functional.cross_entropy(logits,torch.from_numpy(y)))
        if split=='test':
            test=data; cached=(x,y,pred,conf,accept)
            np.savez_compressed(OUT/'test_predictions.npz',labels=y,predictions=pred,confidence=conf,accepted=accept,distance=distance,row_ids=data['row_ids'])
            domains=data['domains']; report['domains']={}
            for domain in ('local','mnist','printed'):
                ix=domains==domain; report['domains'][domain]=measure(y[ix],pred[ix],accept[ix])
            official=np.array([rows[int(i)]['source'].get('mnist')=='test' for i in data['row_ids']])
            report['mnist_official_test']=measure(y[official],pred[official],accept[official])
            neg=y==10; categories=np.array([rows[int(i)]['source'].get('category','') for i in data['row_ids']])
            report['negative_categories']={str(cat):{'count':int(((categories==cat)&neg).sum()),'false_positive_rate':float(accept[(categories==cat)&neg].mean())} for cat in sorted(set(categories[neg]))}
    mnist=load_arrays(directory/'mnist.npz'); ids=test['row_ids']; rng=np.random.default_rng(cfg['seed']+901)
    local=[int(i) for i in ids if rows[int(i)]['domain']=='local']; printed=[int(i) for i in ids if rows[int(i)]['domain']=='printed']; handwritten=[int(i) for i in ids if rows[int(i)]['domain']=='mnist']
    latency_ids=np.concatenate((rng.choice(local,min(100,len(local)),replace=False),rng.choice(printed,min(50,len(printed)),replace=False),rng.choice(handwritten,min(50,len(handwritten)),replace=False)))
    for i in latency_ids[:10]: r.predict(raw_image(rows[int(i)],mnist))
    times=[]
    for i in latency_ids:
        image=raw_image(rows[int(i)],mnist); tick=time.perf_counter(); r.predict(image); times.append((time.perf_counter()-tick)*1000)
    report['performance']={'single_image_end_to_end_mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),
        'sequential_images_per_second':float(1000/np.mean(times)),'camera_fps':None,'samples':len(times),'device':'CPU','torch_threads':torch.get_num_threads(),
        'definition':'Already-decoded images: preprocessing + selected inference views + rejection gates; excludes disk decoding, acquisition and display.'}
    stress_ids=rng.choice(local,min(300,len(local)),replace=False); stress={}
    for kind in ('original','rotation_12','blur','low_light','low_resolution','noise','perspective','partial'):
        correct=0; rejected=0; wrong=0
        for i in stress_ids:
            row=rows[int(i)]; result=r.predict(distortion(raw_image(row,mnist),kind,rng))
            correct+=result.digit==row['label']; rejected+=result.digit is None; wrong+=result.digit is not None and result.digit!=row['label']
        stress[kind]={'samples':len(stress_ids),'end_to_end_accuracy':correct/len(stress_ids),'rejection_rate':rejected/len(stress_ids),'wrong_accept_rate':wrong/len(stress_ids)}
    report['stress_diagnostics']=stress
    save_json(OUT/'metrics.json',report)
    x,y,pred,conf,accept=cached
    plot_matrix(report['test']['confusion_matrix'],OUT/'confusion_matrix/test.png')
    plot_prediction_samples(x,y,pred,conf,accept,OUT/'prediction_samples')
    stages=[]; stage_name=args.name
    while stage_name:
        log=json.loads((OUT/f'history_{stage_name}.json').read_text())
        stages.append((stage_name,log['epochs']))
        stage_name=log['config'].get('training_parent_name')
        if stage_name is None and stages[-1][0]=='feedback': stage_name='candidate'
    stages.reverse()
    for metric in ('accuracy','loss'):
        fig,axes=plt.subplots(1,len(stages),figsize=(5*len(stages),4),squeeze=False)
        for ax,(stage,history) in zip(axes.flat,stages):
            values=[h['train_'+metric] for h in history]
            if metric=='accuracy': vv=[sum(d['accuracy']*d['samples'] for d in h['validation_domains'].values())/sum(d['samples'] for d in h['validation_domains'].values()) for h in history]
            else: vv=[h['validation_loss'] for h in history]
            ax.plot([h['epoch'] for h in history],values,label='Augmented training'); ax.plot([h['epoch'] for h in history],vv,label='Validation'); ax.set(xlabel='Stage epoch',ylabel=metric,title=stage); ax.legend()
        fig.suptitle('Each refinement starts from the preceding best checkpoint; loss weights differ by domain')
        fig.tight_layout(); fig.savefig(OUT/f'graphs/{metric}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.bar(list('0123456789'),list(report['domains']['local']['per_digit_accuracy'].values())); ax.set(ylim=(0,1),xlabel='Digit',ylabel='Correct acceptance / all local test digits'); fig.tight_layout(); fig.savefig(OUT/'graphs/per_digit.png',dpi=150); plt.close(fig)
    selection=r.calibration['validation_selection']; curve=json.loads((OUT/f'calibration_search_{args.name}_{r.inference_mode}.json').read_text()); curve=[c for c in curve if c['margin']==selection['margin'] and c['distance']==selection['distance'] and c['shape_weight']==r.calibration.get('shape_weight',0) and c['shape_max_neural_probability']==r.calibration.get('shape_max_neural_probability',1) and c.get('threshold_policy','global')=='global']
    fig,ax=plt.subplots(); ax.plot([c['confidence'] for c in curve],[c['false_positive_rate'] for c in curve],marker='o',label='Unified threshold sweep'); ax.axhline(.01,color='r',linestyle='--',label='1% target'); ax.axhline(selection['false_positive_rate'],color='g',linestyle=':',label='Selected validation FPR'); ax.set(xlabel='Unified validation probability threshold',ylabel='Negative false positive rate'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'graphs/threshold_fpr.png',dpi=150); plt.close(fig)
    audit=json.loads((OUT/'dataset_audit.json').read_text()); oldaudit=json.loads((ROOT/'backups/iteration1/results/dataset_audit.json').read_text())
    fig,ax=plt.subplots(); ax.bar(['First pipeline','Revised pipeline'],[oldaudit['invalid_preprocessing']/oldaudit['total_files'],audit['positive_preprocessing_rejections'].get('local',0)/len([q for q in rows if q['domain']=='local'])]); ax.set(ylabel='Supplied local images rejected by preprocessing',title='Same full source corpus; excludes classification errors'); fig.tight_layout(); fig.savefig(OUT/'graphs/comparison.png',dpi=150); plt.close(fig)
    summary={'local':{k:v for k,v in report['domains']['local'].items() if k not in ('confusion_matrix','classification_report')},
             'mnist_official_accuracy':report['mnist_official_test']['closed_set_digit_accuracy'],'negative_fpr':report['test']['false_positive_rate'],'performance':report['performance'],'stress':stress}
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
