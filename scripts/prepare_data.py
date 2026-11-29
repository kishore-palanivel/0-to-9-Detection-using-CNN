"""Audit originals, group duplicates, freeze splits, generate procedural negatives."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import json
from collections import Counter, defaultdict
import cv2
import numpy as np
from PIL import Image, ImageDraw
from src.preprocessing import prepare, read_image
from src.common import ROOT, config, save_json
from src.negatives import generate_negative, font_list


def near_duplicate(a,b):
    """pHash is only a candidate filter; verify that the actual ink overlaps."""
    aa=a>100; bb=b>100
    union=np.count_nonzero(aa|bb)
    if union==0:
        return True
    if np.count_nonzero(aa&bb)/union<.92:
        return False
    return np.abs(a.astype(np.float32)-b.astype(np.float32)).mean()/255<=.015


class BKTree:
    def __init__(self):
        self.root = None

    def query(self, value, radius=4):
        matches, stack = [], [self.root] if self.root else []
        while stack:
            node = stack.pop()
            dist = (value ^ node[0]).bit_count()
            if dist <= radius:
                matches.extend(node[1])
            stack.extend(child for edge, child in node[2].items() if dist-radius <= edge <= dist+radius)
        return matches

    def insert_query(self, value, idx, radius=4):
        if self.root is None:
            self.root = [value, [idx], {}]
            return []
        matches = self.query(value, radius)
        node = self.root
        while True:
            dist = (value ^ node[0]).bit_count()
            if dist == 0:
                node[1].append(idx)
                break
            if dist not in node[2]:
                node[2][dist] = [value, [idx], {}]
                break
            node = node[2][dist]
        return matches


def main():
    cfg = config()
    rng = np.random.default_rng(cfg['seed'])
    rows, images, raw, invalid, corrupt = [], [], [], [], []
    parents, tree, exacts, raw_hashes = [], BKTree(), {}, {}
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(a,b):
        parents[find(a)] = find(b)
    sizes, modes = Counter(), Counter()
    duplicates = 0
    for p in sorted((ROOT/'dataset0to9').glob('*/*')):
        if not p.is_file():
            continue
        try:
            with Image.open(p) as im:
                sizes[str(im.size)] += 1
                modes[im.mode] += 1
            gray = read_image(p)
            result = prepare(gray)
        except (ValueError, OSError) as exc:
            corrupt.append({'path':str(p.relative_to(ROOT)), 'error':str(exc)})
            continue
        i = len(rows)
        parents.append(i)
        original_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        sha = hashlib.sha256(result.image.tobytes()).hexdigest()
        row = {'path':p.relative_to(ROOT).as_posix(),'label':int(p.parent.name),
               'sha256':original_hash,'canonical_sha256':sha,'valid':result.valid,'reason':result.reason}
        rows.append(row)
        images.append(result.image)
        raw.append(np.asarray(gray.resize((64,64),Image.Resampling.BILINEAR)))
        if not result.valid:
            invalid.append(i)
            continue
        duplicate = sha in exacts
        if duplicate:
            union(i,exacts[sha]); duplicates += 1
        exacts[sha] = i
        if original_hash in raw_hashes:
            union(i,raw_hashes[original_hash])
        raw_hashes[original_hash] = i
        if duplicate:
            continue
        dct = cv2.dct(result.image.astype(np.float32))[:8,:8].flatten()[1:]
        ph = int(''.join('1' if b else '0' for b in dct > np.median(dct)),2)
        for j in tree.insert_query(ph,i):
            if near_duplicate(result.image,images[j]):
                union(i,j)
        if i % 3000 == 0:
            print('Audited',i,flush=True)
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        if row['valid']:
            groups[find(i)].append(i)
    conflicts = [v for v in groups.values() if len({rows[i]['label'] for i in v}) > 1]
    conflict_ids = {i for g in conflicts for i in g}
    split_indices = defaultdict(list)
    group_counts = Counter()
    for label in range(10):
        gs = [v for v in groups.values() if rows[v[0]]['label'] == label and v[0] not in conflict_ids]
        rng.shuffle(gs)
        for pos,g in enumerate(gs):
            split = 'train' if pos < int(.70*len(gs)) else ('validation' if pos < int(.85*len(gs)) else 'test')
            # Exact duplicates stay in manifest but only one canonical copy is used.
            unique = {}
            for i in g:
                unique.setdefault(rows[i]['canonical_sha256'],i)
                rows[i]['group'] = str(find(i)); rows[i]['split'] = split
            split_indices[split].extend(unique.values())
            group_counts[split] += 1
    for i in invalid + sorted(conflict_ids):
        rows[i]['split'] = 'quarantine'
        rows[i]['group'] = str(find(i))
    np.savez_compressed(ROOT/'data/originals.npz', images=np.array(images), raw=np.array(raw))
    manifest = {'seed':cfg['seed'],'grouping':'canonical SHA256 + (63-bit DCT pHash Hamming <=4 AND ink IoU >=0.92 AND mean absolute pixel difference <=0.015), transitive closure',
                'rows':rows,'splits':dict(split_indices)}
    save_json(ROOT/'data/manifest.json',manifest)
    audit={
        'total_files':len(rows)+len(corrupt),'readable':len(rows),'class_counts':dict(Counter(r['label'] for r in rows)),
        'image_sizes':dict(sizes),'modes':dict(modes),'corrupt':corrupt,'invalid_preprocessing':len(invalid),
        'exact_canonical_duplicate_count':duplicates,'perceptual_groups':len(groups),'cross_label_conflicting_groups':conflicts,
        'conflict_images':len(conflict_ids),'split_counts':{s:dict(Counter(rows[i]['label'] for i in ids)) for s,ids in split_indices.items()},
        'split_groups':dict(group_counts),
        'label_audit':'Cross-label duplicate conflicts quarantined; remaining labels not exhaustively human verified.',
        'provenance':'No author/writer IDs, source or license supplied; writer independence cannot be certified.'}
    save_json(ROOT/'results/positive_audit.json',audit)
    finish(rows,images,tree,manifest,audit)


def finish(rows,images,tree,manifest,audit):
    cfg=config(); rng=np.random.default_rng(cfg['seed'])
    fonts = font_list()
    neg_report = {}
    ntree, nparents, nx, nr, nc, nv, seen = BKTree(), [], [], [], [], [], set()
    def nf(i):
        while nparents[i] != i:
            nparents[i] = nparents[nparents[i]]; i = nparents[i]
        return i
    omitted_digit_matches = 0
    nrng = np.random.default_rng(cfg['seed']+100)
    for attempt in range(cfg['negative_train']+cfg['negative_validation']+cfg['negative_test']):
        a,cat = generate_negative(nrng,attempt,fonts); pp = prepare(a)
        if attempt%2000==0:
            print('Negative candidates',attempt,flush=True)
        sha = hashlib.sha256(pp.image.tobytes()).hexdigest()
        # Dedupe negatives too, including the all-zero canonical blank.
        if sha in seen:
            continue
        seen.add(sha)
        dct = cv2.dct(pp.image.astype(np.float32))[:8,:8].flatten()[1:]
        ph = int(''.join('1' if b else '0' for b in dct > np.median(dct)),2)
        if pp.valid and any(near_duplicate(pp.image,images[j]) for j in tree.query(ph)):
            omitted_digit_matches += 1
            continue
        i=len(nx); nparents.append(i)
        for j in ntree.insert_query(ph,i):
            if near_duplicate(pp.image,nx[j]):
                nparents[nf(i)]=nf(j)
        nx.append(pp.image); nr.append(cv2.resize(a,(64,64))); nc.append(cat); nv.append(pp.valid)
    ngroups = defaultdict(list)
    for i in range(len(nx)):
        ngroups[nf(i)].append(i)
    nsplits=defaultdict(list)
    for cat in sorted(set(nc)):
        gs=[g for g in ngroups.values() if nc[g[0]]==cat]; nrng.shuffle(gs)
        for pos,g in enumerate(gs):
            s='train' if pos<int(.6*len(gs)) else ('validation' if pos<int(.8*len(gs)) else 'test')
            nsplits[s].extend(g)
    for split in ('train','validation','test'):
        ids=nsplits[split]
        neg_report[split]={'count':len(ids),'categories':dict(Counter(nc[i] for i in ids)), 'cross_split_canonical_overlap':0,
                           'groups':len({nf(i) for i in ids})}
        np.savez_compressed(ROOT/f'data/negatives_{split}.npz', images=np.array([nx[i] for i in ids]),
                            raw=np.array([nr[i] for i in ids]),valid=np.array([nv[i] for i in ids]),categories=np.array([nc[i] for i in ids]),
                            groups=np.array([nf(i) for i in ids]))
    neg_report['omitted_digit_perceptual_matches']=omitted_digit_matches
    # Visual inspection sheet, including every class and multiple styles.
    sheet = Image.new('RGB',(10*96,10*112),'white')
    draw = ImageDraw.Draw(sheet)
    for label in range(10):
        choices = [i for i,r in enumerate(rows) if r['label']==label and r['valid']]
        picks = rng.choice(choices,min(10,len(choices)),replace=False)
        for j,i in enumerate(picks):
            im = Image.open(ROOT/rows[int(i)]['path']).convert('RGB'); im.thumbnail((90,90))
            sheet.paste(im,(j*96,label*112)); draw.text((j*96,label*112+91),f'{label} #{i}',fill='black')
    sheet.save(ROOT/'results/prediction_samples/dataset_contact_sheet.png')
    audit.update(negative_samples=neg_report,fonts=[str(p) for p in fonts])
    save_json(ROOT/'results/dataset_audit.json',audit)
    print('DONE', {s:len(ids) for s,ids in manifest['splits'].items()},'invalid',audit['invalid_preprocessing'],'conflicts',audit['conflict_images'],flush=True)


def resume():
    """Resume after interruption only when every cached source hash still matches."""
    manifest=json.loads((ROOT/'data/manifest.json').read_text()); rows=manifest['rows']
    images=np.load(ROOT/'data/originals.npz')['images']
    tree=BKTree(); groups=defaultdict(list); sizes=Counter(); modes=Counter(); seen=set()
    for i,row in enumerate(rows):
        p=ROOT/row['path']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Source changed; full audit required: '+str(p))
        with Image.open(p) as im: sizes[str(im.size)]+=1; modes[im.mode]+=1
        if not row['valid']: continue
        groups[row['group']].append(i)
        if row['canonical_sha256'] in seen: continue
        seen.add(row['canonical_sha256'])
        dct=cv2.dct(images[i].astype(np.float32))[:8,:8].flatten()[1:]
        ph=int(''.join('1' if b else '0' for b in dct>np.median(dct)),2)
        tree.insert_query(ph,i,radius=0)
    conflicts=[g for g in groups.values() if len({rows[i]['label'] for i in g})>1]
    audit={'total_files':len(rows),'readable':len(rows),'class_counts':dict(Counter(r['label'] for r in rows)),
           'image_sizes':dict(sizes),'modes':dict(modes),'corrupt':[],'invalid_preprocessing':sum(not r['valid'] for r in rows),
           'exact_canonical_duplicate_count':sum(r['valid'] for r in rows)-len(seen),'perceptual_groups':len(groups),
           'cross_label_conflicting_groups':conflicts,'conflict_images':sum(map(len,conflicts)),
           'split_counts':{s:dict(Counter(rows[i]['label'] for i in ids)) for s,ids in manifest['splits'].items()},
           'split_groups':{s:len({rows[i]['group'] for i in ids}) for s,ids in manifest['splits'].items()},
           'label_audit':'Cross-label duplicate conflicts quarantined; remaining labels not exhaustively human verified.',
           'provenance':'No author/writer IDs, source or license supplied; writer independence cannot be certified.'}
    if len(list((ROOT/'dataset0to9').glob('*/*')))!=len(rows):
        raise ValueError('Corpus file count changed; run a full audit')
    save_json(ROOT/'results/positive_audit.json',audit)
    print('Verified cached positive audit; generating negatives',flush=True)
    finish(rows,images,tree,manifest,audit)


if __name__ == '__main__':
    resume() if '--reuse-positives' in sys.argv else main()
