"""Verify the frozen v2 protocol and quarantine contradictory training groups."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import defaultdict,Counter
import hashlib
import json
import numpy as np
from src.common import ROOT,save_json


def main():
    directory=ROOT/'data/v2'; path=directory/'manifest.json'
    manifest=json.loads(path.read_text()); rows=manifest['rows']; groups=defaultdict(list)
    for i,row in enumerate(rows): groups[row['group']].append(i)
    move=set()
    for ids in groups.values():
        assert len({rows[i]['split'] for i in ids})==1
        if len({rows[i]['label'] for i in ids})>1 and rows[ids[0]]['split']=='train': move.update(ids)
    if move:
        train=dict(np.load(directory/'train.npz')); val=dict(np.load(directory/'validation.npz'))
        selected=np.isin(train['row_ids'],list(move))
        for key in val:
            val[key]=np.concatenate((val[key],train[key][selected]))
        for key in train: train[key]=train[key][~selected]
        np.savez_compressed(directory/'train.npz',**train); np.savez_compressed(directory/'validation.npz',**val)
        for i in move: rows[i]['split']='validation'
        manifest['splits']={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ('train','validation','test')}
    known=set(manifest['known_regressions']); seen={}; canonical={}
    for split in ('train','validation','test'):
        data=np.load(directory/f'{split}.npz')
        assert set(map(int,data['row_ids']))==set(manifest['splits'][split])
        for array,i in zip(data['images'],data['row_ids']):
            i=int(i); row=rows[i]
            sha=hashlib.sha256(array.tobytes()).hexdigest()
            assert sha==row['canonical_sha256']
            assert seen.setdefault(row['group'],split)==split
            if row['valid']: assert canonical.setdefault(sha,split)==split
            source=row['source']
            if source.get('mnist')=='test': assert split=='test'
            if source.get('path') in known: assert split!='train'
    stress=np.load(directory/'validation_stress.npz')
    assert all(rows[int(i)]['split']=='validation' for i in stress['row_ids'])
    manifest['cache_sha256']={f:hashlib.sha256((directory/f).read_bytes()).hexdigest() for f in ('train.npz','validation.npz','test.npz','validation_stress.npz')}
    save_json(path,manifest)
    audit_path=ROOT/'results/v2/dataset_audit.json'; audit=json.loads(audit_path.read_text())
    audit['counts']={s:dict(Counter(rows[i]['domain'] for i in ids)) for s,ids in manifest['splits'].items()}
    audit['training_conflict_rows_moved_to_validation']=len(move)
    audit['class_counts']={s:dict(Counter(rows[i]['label'] for i in ids)) for s,ids in manifest['splits'].items()}
    audit['manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(audit_path,audit)
    print('Verified grouping, canonical hashes, official test isolation and regression exclusion.',flush=True)
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__': main()
