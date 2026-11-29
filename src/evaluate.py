"""Final frozen test evaluation. Never changes checkpoint or calibration."""
import json
import os
import time
import hashlib
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
import torch
from src.common import ROOT, config, seed_all, save_json
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, classification_report
from src.data import load_split
from src.calibrate import infer
from src.predict import Recognizer, signals


def metrics(y,pred,accept):
    out=np.where(accept,pred,10); digit=y<10; neg=~digit
    pr,re,f1,_=precision_recall_fscore_support(y,out,labels=list(range(10)),zero_division=0,average='macro')
    count=int(neg.sum()); fp=int(accept[neg].sum())
    # Wilson interval makes a small synthetic-negative denominator explicit.
    rate=fp/count if count else 0.; z=1.96
    denom=1+z*z/max(count,1)
    center=(rate+z*z/(2*max(count,1)))/denom
    half=z*np.sqrt(rate*(1-rate)/max(count,1)+z*z/(4*max(count,1)**2))/denom
    return {'samples':len(y),'digit_samples':int(digit.sum()),'negative_samples':count,
        'closed_set_digit_accuracy':float((pred[digit]==y[digit]).mean()),
        'end_to_end_digit_accuracy':float((out[digit]==y[digit]).mean()),
        'accepted_digit_accuracy':float((pred[digit & accept]==y[digit & accept]).mean()) if (digit & accept).any() else None,
        'digit_rejection_rate':float((~accept[digit]).mean()),
        'digit_wrong_accept_rate':float(((pred!=y)&accept)[digit].mean()),
        'false_negative_rate':float((~accept[digit]).mean()),
        'false_positive_rate':rate,'false_positive_count':fp,'fpr_95_percent_wilson':[max(0.,center-half),min(1.,center+half)],
        'macro_precision_digits':float(pr),'macro_recall_digits':float(re),'macro_f1_digits':float(f1),
        'per_digit_accuracy':{str(i):float((out[y==i]==i).mean()) for i in range(10)},
        'confusion_matrix':confusion_matrix(y,out,labels=list(range(11))).tolist(),
        'classification_report':classification_report(y,out,labels=list(range(11)),output_dict=True,zero_division=0)}


def plot_matrix(matrix,output_path=None):
    fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(matrix,cmap='Blues'); fig.colorbar(im,ax=ax)
    ax.set(xticks=range(11),yticks=range(11),xticklabels=list('0123456789')+['unknown'],yticklabels=list('0123456789')+['non-digit'],xlabel='Predicted (unknown includes rejection)',ylabel='True label')
    for i in range(11):
        for j in range(11):
            ax.text(j,i,str(matrix[i][j]),ha='center',va='center',fontsize=7,color='white' if matrix[i][j]>np.max(matrix)*.5 else 'black')
    fig.tight_layout(); fig.savefig(output_path or ROOT/'results/confusion_matrix/test.png',dpi=150); plt.close(fig)


def main():
    seed_all(config()['seed']); r=Recognizer()
    checkpoint=torch.load(ROOT/'models/best.pt',map_location='cpu',weights_only=True)
    if checkpoint.get('manifest_sha256')!=hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest():
        raise ValueError('Dataset manifest changed after training; evaluation stopped')
    report={'test_scope':'Group-held-out supplied handwriting photos and procedural negative samples; no new writers or real-world negative photo corpus available.',
            'model_sha256':hashlib.sha256((ROOT/'models/best.pt').read_bytes()).hexdigest(),
            'model_bytes':(ROOT/'models/best.pt').stat().st_size,
            'model_parameters':sum(parameter.numel() for parameter in r.model.parameters()),
            'calibration':{k:v for k,v in r.calibration.items() if k not in ('means','variances')},
            'hardware_camera_test':'NOT EXECUTED; no physical camera required or assumed.'}
    test_cache=None
    for split in ('train','validation','test'):
        x,y,valid=load_split(split); logits,emb=infer(r.model,x); pred,conf,dist,accept=signals(logits,emb,r.calibration); accept &=valid
        report[split]=metrics(y,pred,accept)
        report[split]['multiclass_raw_accuracy']=float((logits.argmax(1).numpy()==y).mean())
        report[split]['multiclass_loss']=float(torch.nn.functional.cross_entropy(logits,torch.from_numpy(y)))
        if split=='test':
            test_cache=(x,y,pred,conf,accept)
            np.savez_compressed(ROOT/'results/test_predictions.npz',labels=y,predictions=pred,confidence=conf,accepted=accept,distance=dist)
    x,y,pred,conf,accept=test_cache
    neg=np.load(ROOT/'data/negatives_test.npz'); cats=neg['categories']; accepted_neg=accept[y==10]
    report['negative_categories']={cat:{'count':int((cats==cat).sum()),'false_positive_rate':float(accepted_neg[cats==cat].mean())} for cat in sorted(set(cats))}
    # End-to-end latency includes image decoding/segmentation and the rejection gates.
    manifest=json.loads((ROOT/'data/manifest.json').read_text()); ids=manifest['splits']['test']
    sample_ids=np.random.default_rng(config()['seed']+850).choice(ids,min(300,len(ids)),replace=False).tolist()
    for i in sample_ids[:10]: r.predict(ROOT/manifest['rows'][i]['path'])
    timings=[]
    for i in sample_ids:
        t=time.perf_counter(); r.predict(ROOT/manifest['rows'][i]['path']); timings.append((time.perf_counter()-t)*1000)
    report['performance']={'single_image_end_to_end_mean_ms':float(np.mean(timings)),'p95_ms':float(np.percentile(timings,95)),
                           'sequential_images_per_second':float(1000/np.mean(timings)),'samples':len(timings),
                           'camera_fps':None,'torch_threads':torch.get_num_threads(),'device':'CPU'}
    # Fixed stress tests are diagnostic only: no further tuning on final test outcomes.
    rng=np.random.default_rng(config()['seed']+900)
    stress_ids=rng.choice(ids,min(300,len(ids)),replace=False)
    stress={}
    def variant(gray,kind):
        h,w=gray.shape
        if kind=='rotation_12': return cv2.warpAffine(gray,cv2.getRotationMatrix2D((w/2,h/2),12,1),(w,h),borderValue=255)
        if kind=='blur': return cv2.GaussianBlur(gray,(7,7),2)
        if kind=='low_light': return (gray*.35).astype(np.uint8)
        if kind=='low_resolution': return cv2.resize(cv2.resize(gray,(20,20)),(w,h))
        if kind=='noise': return np.clip(gray.astype(float)+rng.normal(0,16,gray.shape),0,255).astype(np.uint8)
        if kind=='perspective':
            a=np.float32([[0,0],[w-1,0],[0,h-1],[w-1,h-1]]); b=np.float32([[w*.08,0],[w*.92,h*.07],[0,h-1],[w-1,h*.9]])
            return cv2.warpPerspective(gray,cv2.getPerspectiveTransform(a,b),(w,h),borderValue=255)
        if kind=='partial':
            a=gray.copy(); a[:h//3]=255; return a
        return gray
    from src.preprocessing import read_image
    for kind in ('original','rotation_12','blur','low_light','low_resolution','noise','perspective','partial'):
        correct,rejected=0,0
        for i in stress_ids:
            row=manifest['rows'][int(i)]; gray=np.asarray(read_image(ROOT/row['path']))
            pp=r.predict(variant(gray,kind)); correct+=pp.digit==row['label']; rejected+=pp.digit is None
        stress[kind]={'samples':len(stress_ids),'end_to_end_accuracy':correct/len(stress_ids),'rejection_rate':rejected/len(stress_ids)}
    report['stress_diagnostics']=stress
    reference=ROOT/'nine-706889_1280.jpg'
    if reference.is_file():
        diagnostic={'scope':'Single supplied 3D printed digit; diagnostic only, outside handwriting support',
                    'prediction':asdict(r.predict(reference)),'model_sha256':report['model_sha256']}
        save_json(ROOT/'results/reference_prediction.json',diagnostic)
    save_json(ROOT/'results/metrics.json',report)
    plot_matrix(report['test']['confusion_matrix'])
    history=json.loads((ROOT/'results/history_best.json').read_text())['epochs']
    for metric in ('accuracy','loss'):
        fig,ax=plt.subplots(); ax.plot([a['epoch'] for a in history],[a['train_'+metric] for a in history],label='Training (augmented)'); ax.plot([a['epoch'] for a in history],[a['validation_'+metric] for a in history],label='Validation'); ax.set(xlabel='Epoch',ylabel=metric); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/f'results/graphs/{metric}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.bar(list('0123456789'),list(report['test']['per_digit_accuracy'].values())); ax.set(ylim=(0,1),ylabel='Correct accepted / all digits',xlabel='Digit'); fig.tight_layout(); fig.savefig(ROOT/'results/graphs/per_digit.png',dpi=150); plt.close(fig)
    curve=json.loads((ROOT/'results/calibration_search.json').read_text())
    selected=r.calibration
    c=[a for a in curve if a['margin']==selected['margin_threshold'] and a['distance']==selected['distance_threshold']]
    fig,ax=plt.subplots(); ax.plot([a['confidence'] for a in c],[a['false_positive_rate'] for a in c],marker='o'); ax.axhline(.01,color='r',linestyle='--',label='1% target'); ax.set(xlabel='Confidence threshold (validation)',ylabel='Synthetic non-digit false positive rate'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'results/graphs/threshold_fpr.png',dpi=150); plt.close(fig)
    baseline=json.loads((ROOT/'results/baseline.json').read_text())
    fig,ax=plt.subplots(figsize=(9,5)); ax.bar(['Original app*','Original grayscale*','Improved closed set','Improved with rejection'],[baseline['original_app_threshold_inverted']['accuracy'],baseline['notebook_grayscale']['accuracy'],report['test']['closed_set_digit_accuracy'],report['test']['end_to_end_digit_accuracy']]); ax.set(ylim=(0,1),ylabel='Digit accuracy',title='*Original checkpoint may have seen these images during training'); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(ROOT/'results/graphs/comparison.png',dpi=150); plt.close(fig)
    plot_prediction_samples(x,y,pred,conf,accept)
    print(json.dumps({'test':{k:v for k,v in report['test'].items() if k not in ('confusion_matrix','classification_report')},'performance':report['performance'],'stress':stress},indent=2),flush=True)


def plot_prediction_samples(x,y,pred,conf,accept,output_dir=None):
    for name,mask in [('correct',(pred==y)&accept&(y<10)),('incorrect_or_rejected',((pred!=y)|~accept)&(y<10)),('false_positive',(y==10)&accept)]:
        if name=='false_positive':
            choices=np.flatnonzero(mask)[:36]
        else:
            choices=np.concatenate([np.flatnonzero(mask&(y==digit))[:3] for digit in range(10)])
        if not len(choices): continue
        columns=min(6,len(choices)); rows=(len(choices)+columns-1)//columns
        fig,axes=plt.subplots(rows,columns,figsize=(columns*1.7,rows*1.9),squeeze=False)
        for ax in axes.flat: ax.axis('off')
        for ax,i in zip(axes.flat,choices):
            ax.imshow(x[i],cmap='gray')
            truth='non-digit' if y[i]==10 else str(y[i])
            ax.set_title(f'True:{truth} Pred:{pred[i] if accept[i] else "?"}\np={conf[i]:.2f}',fontsize=8)
        directory=Path(output_dir) if output_dir else ROOT/'results/prediction_samples'
        directory.mkdir(parents=True,exist_ok=True)
        fig.tight_layout(); fig.savefig(directory/f'{name}.png',dpi=150); plt.close(fig)


if __name__=='__main__':
    main()
