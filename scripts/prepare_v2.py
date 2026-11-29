"""Freeze a grouped second-iteration protocol, including official MNIST test.

Previously demonstrated local cases are forced into validation, never training.
All test examples, including preprocessing failures, stay in evaluation caches.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collections import defaultdict, Counter
import hashlib
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from src.common import ROOT, config, save_json
from src.preprocessing_v2 import prepare
from src.negatives import generate_negative, font_list
from scripts.prepare_data import BKTree, near_duplicate

DIR = ROOT / "data/v2"
CFG = config(ROOT / "configs/v2.json")
SIZE = CFG["image_size"]


def perturb(a, rng, kind):
    h, w = a.shape[:2]
    edge=np.concatenate((a[0].reshape(-1,a.shape[2]) if a.ndim==3 else a[0],
                         a[-1].reshape(-1,a.shape[2]) if a.ndim==3 else a[-1]),axis=0)
    fill=tuple(map(int,np.median(edge,axis=0))) if a.ndim==3 else int(np.median(edge))
    if kind == 0:
        mat = cv2.getRotationMatrix2D((w/2,h/2), float(rng.uniform(-18,18)), float(rng.uniform(.9,1.05)))
        return cv2.warpAffine(a,mat,(w,h),borderValue=fill)
    if kind == 1:
        lo=int(rng.integers(20,42)); small=cv2.resize(a,(lo,max(8,round(lo*h/w))),interpolation=cv2.INTER_AREA)
        return cv2.resize(small,(w,h),interpolation=cv2.INTER_CUBIC)
    if kind == 2:
        return cv2.GaussianBlur(a,(5,5),float(rng.uniform(.7,1.5)))
    if kind == 3:
        source=np.float32([[0,0],[w-1,0],[0,h-1],[w-1,h-1]])
        target=source+rng.uniform(-.07,.07,(4,2))*np.array([w,h])
        return cv2.warpPerspective(a,cv2.getPerspectiveTransform(source,target.astype(np.float32)),(w,h),borderValue=fill)
    if kind == 4:
        return np.clip(a.astype(float)+rng.normal(0,12,a.shape),0,255).astype(np.uint8)
    return (a*float(rng.uniform(.3,.8))).astype(np.uint8)


def main():
    DIR.mkdir(parents=True,exist_ok=True)
    generated=DIR/"generated"; generated.mkdir(exist_ok=True)
    mnist_path=DIR/"mnist.npz"
    expected="731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    if hashlib.sha256(mnist_path.read_bytes()).hexdigest()!=expected:
        raise ValueError("MNIST archive SHA256 mismatch")
    with np.load(mnist_path,allow_pickle=False) as archive:
        mnist={key:archive[key] for key in archive.files}
    rng=np.random.default_rng(CFG['seed'])
    old=json.loads((ROOT/'data/manifest.json').read_text())
    demos=json.loads((ROOT/'results/live_demo/predictions.json').read_text())
    regression={e['image'] for e in demos['examples'] if e['expected'] is not None}
    rows=[]; images=[]; parents=[]; tree=BKTree(); hashes={}; oldgroups={}

    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    def join(a,b): parents[find(a)]=find(b)
    def add(a,label,domain,source,anchor=None,oldgroup=None):
        pp=prepare(a,size=SIZE); i=len(rows); parents.append(i)
        sha=hashlib.sha256(pp.image.tobytes()).hexdigest()
        row={'source':source,'label':int(label),'domain':domain,'anchor':anchor,'valid':pp.valid,'reason':pp.reason,'canonical_sha256':sha}
        rows.append(row); images.append(pp.image)
        if oldgroup is not None:
            if oldgroup in oldgroups: join(i,oldgroups[oldgroup])
            oldgroups[oldgroup]=i
        # A rejected digit is not the same source image as every other blank
        # canonical tensor. Use source pixels to group such cases.
        if pp.valid:
            if sha in hashes:
                join(i,hashes[sha]); return
            hashes[sha]=i
        elif label==10:
            blank_key='negative_blank'
            if blank_key in hashes: join(i,hashes[blank_key])
            hashes[blank_key]=i
            return
        else:
            return
        dct=cv2.dct(pp.image.astype(np.float32))[:8,:8].flatten()[1:]
        ph=int(''.join('1' if x else '0' for x in dct>np.median(dct)),2)
        for j in tree.insert_query(ph,i):
            if near_duplicate(pp.image,images[j]): join(i,j)

    for i,row in enumerate(old['rows']):
        path=ROOT/row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Supplied source changed: '+str(path))
        a=np.asarray(Image.open(path).convert('RGB'))
        add(a,row['label'],'local',{'path':row['path']},'validation' if row['path'] in regression else None,'local_'+row['group'])
        if i%4000==0: print('Local images',i,flush=True)
    for digit in range(10):
        ids=np.flatnonzero(mnist['y_train']==digit); rng.shuffle(ids)
        train_n=CFG['mnist_train_per_class']; val_n=CFG['mnist_validation_per_class']
        for pos,idx in enumerate(ids[:train_n+val_n]):
            add(mnist['x_train'][idx],digit,'mnist',{'mnist':'train','index':int(idx)},'train' if pos<train_n else 'validation')
    print('MNIST training/validation prepared',flush=True)
    for idx,(a,label) in enumerate(zip(mnist['x_test'],mnist['y_test'])):
        add(a,label,'mnist',{'mnist':'test','index':idx},'test')
    fonts=font_list()
    if len(fonts)<3: raise ValueError('At least three installed fonts are required for held-out-font evaluation')
    for fi,font_path in enumerate(fonts):
        anchor='validation' if fi==len(fonts)-2 else ('test' if fi==len(fonts)-1 else 'train')
        for digit in range(10):
            for variant in range(CFG['printed_per_font_class']):
                im=Image.new('RGB',(96,112),tuple([int(rng.integers(210,256))]*3))
                draw=ImageDraw.Draw(im); font=ImageFont.truetype(str(font_path),int(rng.integers(58,90)))
                box=draw.textbbox((0,0),str(digit),font=font)
                x=(96-box[2]+box[0])//2-box[0]; y=(112-box[3]+box[1])//2-box[1]
                if variant%3==0:
                    draw.text((x+4,y+3),str(digit),font=font,fill=(70,70,70),stroke_width=2)
                color=tuple(map(int,rng.integers(0,140,3)))
                draw.text((x,y),str(digit),font=font,fill=color,stroke_width=variant%3)
                a=perturb(np.array(im),rng,variant%6) if variant%4==0 else np.array(im)
                name=f'printed_{fi}_{digit}_{variant}.png'; im=Image.fromarray(a); im.save(generated/name)
                add(a,digit,'printed',{'path':(generated/name).relative_to(ROOT).as_posix()},anchor)
    print('Printed domains prepared',flush=True)
    add(np.asarray(Image.open(ROOT/'nine-706889_1280.jpg').convert('RGB')),9,'reference',{'path':'nine-706889_1280.jpg'},'validation')
    for i in range(CFG['negative_candidates']):
        a,category=generate_negative(rng,i,fonts)
        # Add multi-character regions; the application supports a single digit.
        if i%9==0:
            im=Image.new('L',(120,96),255); draw=ImageDraw.Draw(im)
            f=ImageFont.truetype(str(fonts[i%len(fonts)]),54)
            draw.text((10,10),str(int(rng.integers(10,100))),font=f,fill=0); a=np.asarray(im); category='multiple_digits'
        name=f'negative_{i}.png'; Image.fromarray(a).save(generated/name)
        add(a,10,'negative',{'path':(generated/name).relative_to(ROOT).as_posix(),'category':category})
        if i%3000==0: print('Negative images',i,flush=True)

    groups=defaultdict(list)
    for i in range(len(rows)): groups[find(i)].append(i)
    split_ids=defaultdict(list); conflicts=[]; decisions={}
    for group,ids in groups.items():
        anchors={rows[i]['anchor'] for i in ids}-{None}
        if len({rows[i]['label'] for i in ids})>1: conflicts.append(group)
        if 'test' in anchors: split='test'
        elif 'validation' in anchors: split='validation'
        elif 'train' in anchors: split='train'
        else:
            q=float(rng.random()); split='train' if q<.7 else ('validation' if q<.85 else 'test')
        if group in conflicts and split=='train':
            split='validation'
        decisions[str(group)]=split
        for i in ids:
            rows[i]['group']=str(group); rows[i]['split']=split
            split_ids[split].append(i)
    manifest={'seed':CFG['seed'],'size':SIZE,'rows':rows,'splits':dict(split_ids),'known_regressions':sorted(regression),
              'grouping':'Union of first-iteration local groups and content-verified pHash/canonical equality across domains; fixed MNIST test and held-out-font anchors take priority.',
              'scope':'New model trained from scratch; local source corpus is familiar from iteration 1. Official MNIST test is not used for tuning.'}
    save_json(DIR/'manifest.json',manifest)
    for split,ids in split_ids.items():
        x=np.array([images[i] for i in ids]); y=np.array([rows[i]['label'] for i in ids],np.int64)
        valid=np.array([rows[i]['valid'] for i in ids]); domains=np.array([rows[i]['domain'] for i in ids])
        args={'images':x,'labels':y,'valid':valid,'domains':domains,'row_ids':np.array(ids)}
        if split=='train':
            aug=x.copy(); aug_good=0
            for j,i in enumerate(ids):
                row=rows[i]
                if row['label']==10: continue
                source=row['source']
                a=mnist['x_'+source['mnist']][source['index']] if 'mnist' in source else np.asarray(Image.open(ROOT/source['path']).convert('RGB'))
                pp=prepare(perturb(a,rng,j%6),size=SIZE)
                if pp.valid: aug[j]=pp.image; aug_good+=1
            args['raw_augmented']=aug
        np.savez_compressed(DIR/f'{split}.npz',**args)
    # Validation stress examples use local validation sources only.
    stress_x=[]; stress_y=[]; stress_valid=[]; conditions=[]; stress_sources=[]
    validation_local=[i for i in split_ids['validation'] if rows[i]['domain']=='local']
    chosen=rng.choice(validation_local,min(300,len(validation_local)),replace=False)
    for kind in range(6):
        for i in chosen:
            row=rows[int(i)]; a=np.asarray(Image.open(ROOT/row['source']['path']).convert('RGB'))
            pp=prepare(perturb(a,rng,kind),size=SIZE)
            stress_x.append(pp.image); stress_y.append(row['label']); stress_valid.append(pp.valid); conditions.append(kind); stress_sources.append(int(i))
    np.savez_compressed(DIR/'validation_stress.npz',images=np.array(stress_x),labels=np.array(stress_y),valid=np.array(stress_valid),conditions=np.array(conditions),row_ids=np.array(stress_sources))
    report={'counts':{s:dict(Counter(rows[i]['domain'] for i in ids)) for s,ids in split_ids.items()},
            'positive_preprocessing_rejections':dict(Counter(r['domain'] for r in rows if r['label']<10 and not r['valid'])),
            'ambiguous_content_groups':len(conflicts),'group_count':len(groups),'mnist_archive_sha256':expected,
            'mnist_source':'https://keras.io/api/datasets/mnist/','mnist_license':'CC BY-SA 3.0; Yann LeCun and Corinna Cortes',
            'font_paths':[str(f) for f in fonts],'manifest_sha256':hashlib.sha256((DIR/'manifest.json').read_bytes()).hexdigest(),
            'known_cases_all_excluded_from_training':all(r['split']!='train' for r in rows if r['source'].get('path') in regression)}
    save_json(ROOT/'results/v2/dataset_audit.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
