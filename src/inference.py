"""Shared inference views for calibration, batch evaluation and the application."""
import torch
import math
from torch.nn import functional as F


def forward_views(model, x, mode="single"):
    if mode=="single":
        return model(x,embedding=True)
    if mode!="tta3":
        raise ValueError("Unsupported inference mode")
    views=[x]
    for angle in (-4.,4.):
        radians=angle*torch.pi/180
        theta=torch.tensor([[math.cos(radians),-math.sin(radians),0.],
                            [math.sin(radians),math.cos(radians),0.]],dtype=x.dtype,device=x.device).repeat(len(x),1,1)
        grid=F.affine_grid(theta,x.shape,align_corners=False)
        views.append(F.grid_sample(x,grid,align_corners=False))
    logits,z=model(torch.cat(views),embedding=True)
    return logits.reshape(3,len(x),-1).mean(0),z.reshape(3,len(x),-1).mean(0)


def forward_bundle(model,x,calibration,shape_head=None):
    logits,z=forward_views(model,x,calibration.get('inference_mode','single'))
    if 'neural_temperature' in calibration:
        logits=logits/float(calibration['neural_temperature'])
    weight=float(calibration.get('shape_weight',0.))
    if weight:
        if shape_head is None: raise ValueError('Calibrated shape head is missing')
        pixels=(x[:,0].cpu().numpy()*255).round().clip(0,255).astype('uint8')
        shape_logits=torch.from_numpy(shape_head.logits(pixels)).to(logits.device)/float(calibration['shape_temperature'])
        limit=float(calibration.get('shape_max_neural_probability',1.))
        row_weight=weight*(logits.softmax(1).max(1).values<=limit).to(logits.dtype)[:,None]
        logits=(1-row_weight)*logits+row_weight*shape_logits
    return logits,z


@torch.inference_mode()
def infer_bundle(model,images,calibration,shape_head=None,batch=256):
    import numpy as np
    logits=[]; embeddings=[]
    for start in range(0,len(images),batch):
        x=torch.from_numpy(images[start:start+batch,None].astype(np.float32)/255)
        a,b=forward_bundle(model,x,calibration,shape_head)
        logits.append(a); embeddings.append(b)
    return torch.cat(logits),torch.cat(embeddings)
