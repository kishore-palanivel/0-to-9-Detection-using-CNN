"""Train on training only; select checkpoint using validation loss only."""
import argparse
import time
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from src.common import ROOT, config, seed_all, save_json
from src.data import load_split
from src.model import DigitCNN


def augment(x):
    n = len(x)
    angle = (torch.rand(n)*24-12)*np.pi/180
    scale = torch.rand(n)*.22+.89
    theta = torch.zeros(n,2,3)
    theta[:,0,0] = angle.cos()*scale; theta[:,0,1] = -angle.sin()*scale
    theta[:,1,0] = angle.sin()*scale; theta[:,1,1] = angle.cos()*scale
    theta[:,:,2] = torch.rand(n,2)*.14-.07
    # Small shear, without flips or rotations which swap identities.
    theta[:,0,1] += torch.rand(n)*.12-.06
    grid = F.affine_grid(theta,x.size(),align_corners=False)
    x = F.grid_sample(x,grid,align_corners=False,padding_mode='zeros')
    x = x*(torch.rand(n,1,1,1)*.2+.8)
    return (x+torch.randn_like(x)*.018).clamp(0,1)


@torch.inference_mode()
def score(model,x,y,batch=256):
    model.eval()
    loss,correct = 0.,0
    for start in range(0,len(y),batch):
        logits = model(x[start:start+batch])
        yy = y[start:start+batch]
        loss += F.cross_entropy(logits,yy,reduction='sum').item()
        correct += (logits.argmax(1)==yy).sum().item()
    return loss/len(y),correct/len(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--name',default='best')
    args = parser.parse_args()
    cfg = config(args.config); seed_all(cfg['seed'],cfg['threads'])
    xa,ya,_ = load_split('train'); xv,yv,_ = load_split('validation')
    x = torch.from_numpy(xa[:,None].astype(np.float32)/255); y = torch.from_numpy(ya)
    vx = torch.from_numpy(xv[:,None].astype(np.float32)/255); vy = torch.from_numpy(yv)
    model = DigitCNN()
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['epochs'])
    weights = torch.tensor(len(y)/(11*np.bincount(ya,minlength=11)),dtype=torch.float32)
    history, best, stale = [],float('inf'),0
    started = time.perf_counter()
    for epoch in range(cfg['epochs']):
        t = time.perf_counter(); model.train()
        order = torch.randperm(len(y)); loss_sum=0.; correct=0
        for ids in order.split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(x[ids]))
            loss = F.cross_entropy(logits,y[ids],weight=weights)
            loss.backward(); optimizer.step()
            loss_sum += loss.item()*len(ids); correct += (logits.argmax(1)==y[ids]).sum().item()
        vl,va = score(model,vx,vy)
        row = dict(epoch=epoch+1,train_loss=loss_sum/len(y),train_accuracy=correct/len(y),validation_loss=vl,validation_accuracy=va,seconds=time.perf_counter()-t,learning_rate=optimizer.param_groups[0]['lr'])
        history.append(row); print(row,flush=True)
        if vl < best-1e-5:
            best=vl; stale=0
            temporary=ROOT/f'models/{args.name}.tmp'
            torch.save({'state_dict':model.state_dict(),'config':cfg,'epoch':epoch+1,'validation_loss':vl,'architecture':'DigitCNN-v1-11class','preprocessing':'canonical-v1','manifest_sha256':hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest()},temporary)
            temporary.replace(ROOT/f'models/{args.name}.pt')
        else:
            stale += 1
        save_json(ROOT/f'results/history_{args.name}.json',{'config':cfg,'epochs':history,'elapsed_seconds':time.perf_counter()-started})
        scheduler.step()
        if stale>=cfg['patience']:
            break
    print('Saved best validation checkpoint:',args.name,flush=True)


if __name__ == '__main__':
    main()
