"""Train a new model from scratch; select epochs with validation data only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import time
import numpy as np
import torch
from torch.nn import functional as F
from src.common import ROOT,config,seed_all,save_json,load_arrays
from src.model import RobustDigitCNN


def augment(x):
    n=len(x); angle=(torch.rand(n)*30-15)*np.pi/180
    scale=torch.rand(n)*.22+.89; theta=torch.zeros(n,2,3)
    theta[:,0,0]=angle.cos()*scale; theta[:,0,1]=-angle.sin()*scale
    theta[:,1,0]=angle.sin()*scale; theta[:,1,1]=angle.cos()*scale
    theta[:,:,2]=torch.rand(n,2)*.12-.06
    theta[:,0,1]+=torch.rand(n)*.12-.06
    x=F.grid_sample(x,F.affine_grid(theta,x.size(),align_corners=False),align_corners=False)
    if torch.rand(())<.3:
        edge=int(torch.randint(14,29,()).item())
        x=F.interpolate(F.interpolate(x,size=(edge,edge),mode='area'),size=x.shape[-2:],mode='bilinear',align_corners=False)
    if torch.rand(())<.2: x=F.avg_pool2d(x,3,1,1)
    return (x*(torch.rand(n,1,1,1)*.18+.82)+torch.randn_like(x)*.012).clamp(0,1)


@torch.inference_mode()
def validation(model,x,y,valid,domains,batch=256):
    model.eval(); losses=[]; predictions=[]
    for start in range(0,len(y),batch):
        logits=model(x[start:start+batch]); yy=y[start:start+batch]
        losses.extend(F.cross_entropy(logits,yy,reduction='none').tolist())
        predictions.extend(logits.argmax(1).tolist())
    losses=np.array(losses); pred=np.array(predictions); yy=y.numpy()
    domains=np.asarray(domains); valid=np.asarray(valid)
    result={}; weighted=0.; denominator=0.
    weights={'local':.35,'mnist':.2,'printed':.1,'negative':.1,'stress':.25,'reference':0.}
    for domain in sorted(set(domains)):
        ix=domains==domain; usable=ix&(valid|(yy==10))
        loss=float(losses[usable].mean()) if usable.any() else 0.
        accuracy=float(((pred==yy)&(valid|(yy==10)))[ix].mean())
        result[domain]={'samples':int(ix.sum()),'accuracy':accuracy,'loss':loss}
        weight=weights[domain]; weighted+=weight*loss; denominator+=weight
    return weighted/denominator,result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config',default=str(ROOT/'configs/v2.json')); parser.add_argument('--name',default='candidate'); parser.add_argument('--initialize'); args=parser.parse_args()
    cfg=config(args.config); seed_all(cfg['seed'],cfg['threads'])
    directory=ROOT/cfg['data_dir']; train=load_arrays(directory/'train.npz'); val=load_arrays(directory/'validation.npz'); stress=load_arrays(directory/'validation_stress.npz')
    keep=train['valid']|(train['labels']==10)
    seen=set()
    for i in range(len(keep)):
        if not keep[i]: continue
        key=(int(train['labels'][i]),hashlib.sha256(train['images'][i].tobytes()).hexdigest())
        if key in seen: keep[i]=False
        else: seen.add(key)
    x=torch.from_numpy(train['images'][keep,None].astype(np.float32)/255)
    raw=torch.from_numpy(train['raw_augmented'][keep,None].astype(np.float32)/255)
    y=torch.from_numpy(train['labels'][keep].astype(np.int64))
    vx=torch.from_numpy(np.concatenate((val['images'],stress['images']))[:,None].astype(np.float32)/255)
    vy=torch.from_numpy(np.concatenate((val['labels'],stress['labels'])).astype(np.int64))
    vv=np.concatenate((val['valid'],stress['valid'])); domains=np.concatenate((val['domains'],np.full(len(stress['labels']),'stress')))
    model=RobustDigitCNN(cfg['image_size'])
    initial_sha=None
    if args.initialize:
        initial_path=Path(args.initialize); initial=torch.load(initial_path,weights_only=True,map_location='cpu')
        manifest=__import__('json').loads((directory/'manifest.json').read_text())
        if initial['architecture']!='RobustDigitCNN-v2-11class' or initial['manifest_sha256']!=manifest.get('parent_manifest_sha256'):
            raise ValueError('Fine-tuning requires the recorded parent checkpoint and data protocol')
        if hashlib.sha256((directory/'test.npz').read_bytes()).hexdigest()!=manifest['parent_test_sha256']:
            raise ValueError('Locked test cache changed during feedback update')
        model.load_state_dict(initial['state_dict']); initial_sha=hashlib.sha256(initial_path.read_bytes()).hexdigest()
    sampling_weights=None
    if cfg.get('hard_mining'):
        sampling_weights=torch.from_numpy(train.get('sampling_weights',np.ones(len(keep),np.float32))[keep]).float()
        model.eval(); difficulty=[]
        with torch.inference_mode():
            for start in range(0,len(y),256):
                p=model(x[start:start+256]).softmax(1); truth=y[start:start+256]
                difficulty.extend((1+5*(1-p[torch.arange(len(p)),truth])**2).tolist())
        sampling_weights*=torch.tensor(difficulty)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.0002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['epochs'])
    counts=np.bincount(y.numpy(),minlength=11)
    weights=torch.tensor(len(y)/(11*counts),dtype=torch.float32)
    history=[]; best=float('inf'); stale=0; started=time.perf_counter()
    manifest_sha=hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    for epoch in range(cfg['epochs']):
        tick=time.perf_counter(); model.train(); loss_total=0.; correct=0
        order=torch.multinomial(sampling_weights,len(y),replacement=True) if sampling_weights is not None else torch.randperm(len(y))
        for ids in order.split(cfg['batch_size']):
            choose=torch.rand(len(ids),1,1,1)<.5
            batch=torch.where(choose,raw[ids],x[ids])
            optimizer.zero_grad(set_to_none=True)
            logits=model(augment(batch)); loss=F.cross_entropy(logits,y[ids],weight=weights,label_smoothing=cfg.get('label_smoothing',.005))
            loss.backward(); optimizer.step()
            loss_total+=loss.item()*len(ids); correct+=(logits.argmax(1)==y[ids]).sum().item()
        vl,detail=validation(model,vx,vy,vv,domains)
        row={'epoch':epoch+1,'train_loss':loss_total/len(y),'train_accuracy':correct/len(y),'validation_loss':vl,'validation_domains':detail,'seconds':time.perf_counter()-tick,'learning_rate':optimizer.param_groups[0]['lr']}
        history.append(row); print(row,flush=True)
        if vl<best-1e-5:
            best=vl; stale=0
            checkpoint={'state_dict':model.state_dict(),'config':cfg,'architecture':'RobustDigitCNN-v2-11class','preprocessing':'canonical-v2','epoch':epoch+1,'validation_loss':vl,'manifest_sha256':manifest_sha,'initial_checkpoint_sha256':initial_sha}
            path=ROOT/f'models/v2/{args.name}.tmp'; torch.save(checkpoint,path); path.replace(ROOT/f'models/v2/{args.name}.pt')
        else: stale+=1
        save_json(ROOT/f'results/v2/history_{args.name}.json',{'config':cfg,'epochs':history,'elapsed_seconds':time.perf_counter()-started,'parameters':sum(p.numel() for p in model.parameters()),'unique_training_examples':len(y)})
        scheduler.step()
        if stale>=cfg['patience']: break


if __name__=='__main__': main()
