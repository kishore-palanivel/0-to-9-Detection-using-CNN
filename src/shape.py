"""Small learned shape head using gradient histograms, without pickle at runtime."""
import cv2
import numpy as np


def descriptor(image):
    if image.shape!=(40,40) or image.dtype!=np.uint8:
        raise ValueError('Shape descriptor requires a 40x40 uint8 image')
    gx=cv2.Sobel(image,cv2.CV_32F,1,0,ksize=1)
    gy=cv2.Sobel(image,cv2.CV_32F,0,1,ksize=1)
    magnitude=np.hypot(gx,gy); bins=(np.degrees(np.arctan2(gy,gx))%180)/20
    cells=np.zeros((5,5,9),np.float32)
    for y in range(5):
        for x in range(5):
            orientation=bins[y*8:y*8+8,x*8:x*8+8].ravel(); weights=magnitude[y*8:y*8+8,x*8:x*8+8].ravel()
            lo=np.floor(orientation).astype(int); fraction=orientation-lo
            cells[y,x]=np.bincount(lo%9,weights=weights*(1-fraction),minlength=9)+np.bincount((lo+1)%9,weights=weights*fraction,minlength=9)
    blocks=[]
    for y in range(4):
        for x in range(4):
            block=cells[y:y+2,x:x+2].ravel(); block=block/np.sqrt((block*block).sum()+1e-6)
            block=np.minimum(block,.2); blocks.append(block/np.sqrt((block*block).sum()+1e-6))
    return np.concatenate(blocks)


def features(images):
    return np.array([descriptor(a) for a in images],np.float32)


class ShapeHead:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.coef=data['coef'].astype(np.float32); self.intercept=data['intercept'].astype(np.float32)
            self.manifest_sha256=str(data['manifest_sha256'])
            if self.coef.shape!=(11,576) or self.intercept.shape!=(11,) or not np.array_equal(data['classes'],np.arange(11)):
                raise ValueError('Invalid shape-head format')
            if not np.isfinite(self.coef).all() or not np.isfinite(self.intercept).all():
                raise ValueError('Invalid shape-head weights')

    def logits(self,images):
        return features(images)@self.coef.T+self.intercept
