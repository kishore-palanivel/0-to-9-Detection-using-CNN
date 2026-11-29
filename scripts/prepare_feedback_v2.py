"""Active-learning update: one labelled failure enters training, never testing.

All members of its existing duplicate group move together. The locked test
cache is copied unchanged; affected validation/stress rows are removed.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import copy
import json
import shutil
import hashlib
import argparse
import numpy as np
from PIL import Image
from src.common import ROOT,load_arrays,save_json,config
from src.preprocessing_v2 import prepare
from scripts.prepare_v2 import perturb


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--source',default='data/v2'); parser.add_argument('--target',default='data/v2_feedback'); parser.add_argument('--image',default='dataset0to9/9/Nine_full (1195).jpg'); parser.add_argument('--name',default='feedback'); parser.add_argument('--epochs',type=int,default=4); parser.add_argument('--weight',type=float,default=16.); args=parser.parse_args()
    source=ROOT/args.source; target=ROOT/args.target; target.mkdir(exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text()); rows=manifest['rows']
    feedback=args.image
    group=next(r['group'] for r in rows if r['source'].get('path')==feedback)
    moved={i for i,r in enumerate(rows) if r['group']==group}
    assert all(rows[i]['split']=='validation' for i in moved)
    train=load_arrays(source/'train.npz'); val=load_arrays(source/'validation.npz'); stress=load_arrays(source/'validation_stress.npz')
    mask=np.isin(val['row_ids'],list(moved)); additions={key:value[mask] for key,value in val.items()}
    rng=np.random.default_rng(20261130); augmented=additions['images'].copy()
    for k,i in enumerate(additions['row_ids']):
        a=np.asarray(Image.open(ROOT/rows[int(i)]['source']['path']).convert('RGB'))
        pp=prepare(perturb(a,rng,k%6),size=manifest['size'])
        if pp.valid: augmented[k]=pp.image
    for key in val: val[key]=val[key][~mask]
    prior_weights=train.get('sampling_weights',np.ones(len(train['labels']),np.float32))
    for key in ('images','labels','valid','domains','row_ids'):
        train[key]=np.concatenate((train[key],additions[key]))
    train['raw_augmented']=np.concatenate((train['raw_augmented'],augmented))
    train['sampling_weights']=np.concatenate((prior_weights,np.full(len(additions['labels']),args.weight,np.float32)))
    retain=~np.isin(stress['row_ids'],list(moved))
    stress={key:value[retain] for key,value in stress.items()}
    for i in moved: rows[i]['split']='train'
    manifest['splits']={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ('train','validation','test')}
    manifest.setdefault('demonstration_cases',manifest['known_regressions'].copy())
    manifest['known_regressions']=[p for p in manifest['known_regressions'] if p!=feedback]
    manifest['feedback_examples']=list(dict.fromkeys(manifest.get('feedback_examples',[])+[feedback]))
    manifest['parent_manifest_sha256']=hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()
    manifest['feedback_note']='One labelled validation failure and its duplicate group are now training feedback; no independent success claim for that example.'
    np.savez_compressed(target/'train.npz',**train); np.savez_compressed(target/'validation.npz',**val); np.savez_compressed(target/'validation_stress.npz',**stress)
    shutil.copy2(source/'test.npz',target/'test.npz'); shutil.copy2(source/'mnist.npz',target/'mnist.npz')
    hashes={name:hashlib.sha256((target/name).read_bytes()).hexdigest() for name in ('train.npz','validation.npz','validation_stress.npz','test.npz')}
    assert hashes['test.npz']==manifest['cache_sha256']['test.npz']
    manifest['parent_test_sha256']=hashes['test.npz']; manifest['cache_sha256']=hashes
    save_json(target/'manifest.json',manifest)
    protocol='results/v2/feedback_protocol.json' if args.name=='feedback' else f'results/v2/feedback_protocol_{args.name}.json'
    cfg=config(ROOT/'configs/v2.json'); cfg.update(data_dir=args.target,epochs=args.epochs,patience=3,learning_rate=.00015,hard_mining=True,shape_path=f'models/v2/shape_weights_{args.name}.npz',feedback_protocol_path=protocol)
    if args.name=='final': cfg.update(label_smoothing=0.,training_parent_name='feedback')
    save_json(ROOT/f'configs/v2_{args.name}.json',cfg)
    save_json(ROOT/protocol,{'feedback_examples':manifest['feedback_examples'],'moved_group_rows':len(moved),'test_cache_unchanged':True,
              'parent_test_sha256':manifest['parent_test_sha256'],'removed_stress_examples':int((~retain).sum()),'manifest_sha256':hashlib.sha256((target/'manifest.json').read_bytes()).hexdigest()})
    print('Prepared labelled feedback; held-out test cache unchanged. Moved rows:',len(moved),flush=True)


if __name__=='__main__': main()
