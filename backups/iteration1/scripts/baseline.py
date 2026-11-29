"""Measure frozen original checkpoint, including its exact app preprocessing."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import time
import re
import numpy as np
import torch
import cv2
from PIL import Image
from src.model import OriginalCNN
from src.common import ROOT, seed_all, config, save_json


def main():
    seed_all(config()['seed'])
    model=OriginalCNN(); model.load_state_dict(torch.load(ROOT/'backups/original/digit_cnn.pth',map_location='cpu',weights_only=True)); model.eval()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    ids=manifest['splits']['test']; yy=np.array([manifest['rows'][i]['label'] for i in ids])
    raw=np.load(ROOT/'data/originals.npz')['raw'][ids]
    negatives=np.load(ROOT/'data/negatives_test.npz')['raw']
    notebook=json.loads((ROOT/'model.ipynb').read_text(encoding='utf-8'))
    recorded=[]
    for cell in notebook['cells']:
        for output in cell.get('outputs',[]):
            match=re.search(r'Validation Accuracy:\s*([0-9.]+)%',''.join(output.get('text',[])))
            if match: recorded.append(float(match.group(1))/100)
    report={'caveat':'Original checkpoint trained on an unsaved random 80% of this corpus. These are retrospective familiar-corpus comparisons, NOT independent original-model test estimates.',
            'notebook_recorded_validation_accuracy':recorded[-1] if recorded else None,'notebook_split_reproducible':False,'model_bytes':(ROOT/'digit_cnn.pth').stat().st_size}
    app_images=[]
    for i in ids:
        image=np.asarray(Image.open(ROOT/manifest['rows'][i]['path']).convert('RGB'))
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        _,mask=cv2.threshold(gray,127,255,cv2.THRESH_BINARY_INV)
        app_images.append(np.asarray(Image.fromarray(mask).resize((64,64),Image.Resampling.BILINEAR)))
    for name,x,y in [('notebook_grayscale',raw,yy),('original_app_threshold_inverted',np.array(app_images),yy),('original_app_negatives',negatives,None)]:
        if name=='original_app_negatives':
            x=(x<=127).astype(np.uint8)*255
        x=torch.from_numpy(x[:,None].astype(np.float32)/127.5-1)
        pred=[]; times=[]
        with torch.inference_mode():
            for start in range(0,len(x),128):
                t=time.perf_counter(); out=model(x[start:start+128]); times.append(time.perf_counter()-t)
                pred.extend(out.argmax(1).tolist())
        r={'samples':len(x),'batch_amortized_ms':sum(times)*1000/len(x)}
        if y is not None:
            r['accuracy']=float((np.array(pred)==y).mean())
            r['per_class_accuracy']={str(i):float((np.array(pred)[y==i]==i).mean()) for i in range(10)}
        else:
            r['false_positive_rate']=float(np.mean(np.array(pred)<10))
        report[name]=r; print(name,r,flush=True)
    save_json(ROOT/'results/baseline.json',report)


if __name__=='__main__':
    main()
