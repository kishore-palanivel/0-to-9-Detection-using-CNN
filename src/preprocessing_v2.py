"""Contrast-based ink extraction that preserves disconnected pen strokes."""
import cv2
import numpy as np
from src.preprocessing import Prepared, read_image

VERSION = "canonical-v2"


def _page_edge(points, box, shape):
    """Remove long boundary lines using their orientation, including tilted ones."""
    x, y, width, height, area = map(int, box)
    h, w = shape
    touches = x <= 2 or y <= 2 or x+width >= w-2 or y+height >= h-2
    if not touches:
        return False
    if width > .8*w and height > .8*h and area/(width*height) < .18:
        return True
    if len(points) < 8:
        return False
    covariance = np.cov(points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    linear = eigenvalues[-1] / max(eigenvalues[0], .1) > 25
    direction = eigenvectors[:, -1]
    cy, cx = points.mean(axis=0)
    vertical = abs(direction[0]) > .85 and height > .5*h and (cx < .18*w or cx > .82*w)
    horizontal = abs(direction[1]) > .85 and width > .5*w and (cy < .18*h or cy > .82*h)
    return linear and (vertical or horizontal)


def prepare(source, size=32):
    rgb = np.asarray(read_image(source, mode="RGB"))
    scale = min(1., 512/max(rgb.shape[:2]))
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    blank = np.zeros((size, size), np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if np.percentile(gray, 99)-np.percentile(gray, 1) < 12:
        return Prepared(blank, False, "low_contrast")
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(border, axis=0)
    bg_gray = float(np.median(np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]))))
    dark_ink = bg_gray-np.percentile(gray,1) >= np.percentile(gray,99)-bg_gray
    delta = background-rgb.astype(np.float32) if dark_ink else rgb.astype(np.float32)-background
    contrast = np.clip(delta.max(axis=2), 0, 255).astype(np.uint8)
    contrast = cv2.GaussianBlur(contrast, (3,3), .6)
    # Page edges must be removed before Otsu. Otherwise their black pixels can
    # determine the threshold and erase faint blue/gray pen strokes.
    coarse = (contrast >= 10).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(coarse)
    for idx in range(1,n):
        if _page_edge(np.column_stack(np.where(labels==idx)), stats[idx], (h,w)):
            contrast[labels==idx] = 0
    if contrast.max() < 12:
        return Prepared(blank, False, "no_foreground")
    _, mask = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if min(h,w) >= 32:
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    components=[]
    for idx in range(1,n):
        x,y,bw,bh,area=map(int,stats[idx])
        if area < max(3,h*w*.0004):
            continue
        points=np.column_stack(np.where(labels==idx))
        if _page_edge(points,stats[idx],(h,w)):
            continue
        components.append((area,idx,x,y,bw,bh))
    if not components:
        return Prepared(blank,False,"no_foreground")
    components.sort(reverse=True)
    main_area=components[0][0]
    components=[c for c in components if c[0]>=max(3,main_area*.02)]
    # Group nearby pieces using bounding-box gaps. Keep their original pixels;
    # do not invent a stroke or reduce a broken 4 to only its lower component.
    selected={components[0][1]}
    changed=True
    while changed:
        changed=False
        for a in components:
            if a[1] in selected: continue
            for b in components:
                if b[1] not in selected: continue
                _,_,ax,ay,aw,ah=a; _,_,bx,by,bw,bh=b
                dx=max(0,ax-(bx+bw),bx-(ax+aw))
                dy=max(0,ay-(by+bh),by-(ay+ah))
                if np.hypot(dx,dy)<=max(3,.12*max(h,w)):
                    selected.add(a[1]); changed=True; break
    if any(c[1] not in selected and c[0]>.25*main_area for c in components):
        return Prepared(blank,False,"multiple_regions")
    ink=np.isin(labels,list(selected)).astype(np.uint8)*255
    yy,xx=np.where(ink)
    x,y=int(xx.min()),int(yy.min()); bw,bh=int(xx.max()-x+1),int(yy.max()-y+1)
    if ink.sum()/255/(h*w)>.75 or bh<h*.10 or max(bw,bh)<7:
        return Prepared(blank,False,"invalid_region")
    factor=(size-8)/max(bw,bh)
    rw,rh=max(1,round(bw*factor)),max(1,round(bh*factor))
    roi=cv2.resize(ink[y:y+bh,x:x+bw],(rw,rh),interpolation=cv2.INTER_AREA)
    ox,oy=(size-rw)//2,(size-rh)//2
    blank[oy:oy+rh,ox:ox+rw]=roi
    box=tuple(round(v/scale) for v in (x,y,bw,bh))
    return Prepared(blank,True,"candidate",box)
