"""Independent shape-feature trial on the same frozen training/validation split."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import time
import cv2
import numpy as np
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
import joblib
import argparse
from src.common import ROOT,load_arrays,save_json
from src.preprocessing_v2 import prepare
from src.shape import features


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',default='data/v2'); parser.add_argument('--name',default='trial'); args=parser.parse_args()
    directory=ROOT/args.data_dir; train=load_arrays(directory/'train.npz'); val=load_arrays(directory/'validation.npz')
    keep=train['valid']|(train['labels']==10); seen=set(); ids=[]
    for i in np.flatnonzero(keep):
        key=(int(train['labels'][i]),hashlib.sha256(train['images'][i].tobytes()).hexdigest())
        if key not in seen: seen.add(key); ids.append(i)
    x=features(train['images'][ids]); y=train['labels'][ids]; vx=features(val['images'])
    print('Fitting HOG + linear SVM:',x.shape,flush=True); tick=time.perf_counter()
    model=LinearSVC(C=.5,class_weight='balanced',max_iter=4000,random_state=20261129)
    with threadpool_limits(limits=1): model.fit(x,y); pred=model.predict(vx)
    report={'model':'HOG + linear SVM','training_examples':len(y),'seconds':time.perf_counter()-tick,'test_model_inference_executed':False,'domains':{},'known_cases':[]}
    for domain in sorted(set(val['domains'])):
        ix=val['domains']==domain; report['domains'][str(domain)]={'samples':int(ix.sum()),'accuracy':float(((pred==val['labels'])&(val['valid']|(val['labels']==10)))[ix].mean())}
    manifest=json.loads((directory/'manifest.json').read_text())
    for path in manifest['known_regressions']+['nine-706889_1280.jpg']:
        row=next(r for r in manifest['rows'] if r['source'].get('path')==path)
        pp=prepare(ROOT/path,size=40); answer=int(model.predict(features([pp.image]))[0])
        report['known_cases'].append({'image':path,'expected':row['label'],'raw_class':answer})
    report['manifest_sha256']=hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    joblib.dump(model,ROOT/f'models/v2/hog_{args.name}.joblib')
    suffix='' if args.name=='trial' else '_'+args.name
    np.savez_compressed(ROOT/f'models/v2/shape_weights{suffix}.npz',coef=model.coef_,intercept=model.intercept_,classes=model.classes_,manifest_sha256=np.array(report['manifest_sha256']))
    save_json(ROOT/f'results/v2/hog_{args.name}.json',report); print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
