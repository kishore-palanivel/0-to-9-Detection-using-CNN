"""Activate a locally evaluated model bundle; preserve original backups."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import shutil
from src.common import ROOT,save_json
from src.predict import Recognizer


def main():
    p=argparse.ArgumentParser(); p.add_argument('--name',default='feedback'); args=p.parse_args()
    model=ROOT/f'models/v2/{args.name}.pt'; calibration=ROOT/f'models/v2/calibration_{args.name}.json'
    cal=json.loads(calibration.read_text()); metrics=json.loads((ROOT/'results/v2/metrics.json').read_text())
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    if digest!=cal['model_sha256'] or digest!=metrics['model_sha256']:
        raise ValueError('Model, calibration and evaluation do not describe the same checkpoint')
    Recognizer(model,calibration)
    shape=ROOT/cal['shape_path']; shape_target=ROOT/'models/shape_weights.npz'
    shutil.copy2(shape,shape_target); cal['shape_path']=shape_target.relative_to(ROOT).as_posix()
    temp_model=ROOT/'models/deploy.tmp'; shutil.copy2(model,temp_model)
    temp_cal=ROOT/'models/calibration.tmp'; save_json(temp_cal,cal)
    temp_model.replace(ROOT/'models/best.pt'); temp_cal.replace(ROOT/'models/calibration.json')
    for filename in ('metrics.json','test_predictions.npz'):
        shutil.copy2(ROOT/'results/v2'/filename,ROOT/'results'/filename)
    for folder in ('graphs','confusion_matrix','prediction_samples'):
        for file in (ROOT/'results/v2'/folder).glob('*'):
            if file.is_file(): shutil.copy2(file,ROOT/'results'/folder/file.name)
    shutil.copy2(ROOT/f'results/v2/history_{args.name}.json',ROOT/'results/history_best.json')
    save_json(ROOT/'models/deployment.json',{'generation':2,'source_name':args.name,'model_sha256':digest,'calibration_sha256':hashlib.sha256((ROOT/'models/calibration.json').read_bytes()).hexdigest(),
              'data_dir':metrics['data_dir'],'test_manifest_sha256':metrics['manifest_sha256']})
    Recognizer()
    print('Activated evaluated bundle:',args.name,flush=True)


if __name__=='__main__': main()
