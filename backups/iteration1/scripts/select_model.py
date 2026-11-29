"""Select base vs BN-refreshed checkpoint by calibrated validation behavior."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import shutil
import torch
from src.common import ROOT,save_json
from src.calibrate import calibrate


def main():
    candidates=[]
    for name,filename in [('base','best_before_bn.pt'),('bn','bn_candidate.pt')]:
        model_path=ROOT/'models'/filename
        calibration_path=ROOT/f'models/calibration_{name}.json'
        search_path=ROOT/f'results/calibration_search_{name}.json'
        cal=calibrate(model_path,calibration_path,search_path)
        row=cal['validation_selection']
        feasible=row['false_positive_upper95']<=.01
        loss=torch.load(model_path,map_location='cpu',weights_only=True)['validation_loss']
        score=(feasible,row['correct_accept_rate']-2*row['wrong_accept_rate'] if feasible else -row['false_positive_rate'],-row['wrong_accept_rate'],-loss)
        candidates.append({'name':name,'model':filename,'validation':row,'validation_loss':loss,'score':score})
    chosen=max(candidates,key=lambda x:x['score'])
    shutil.copy2(ROOT/'models'/chosen['model'],ROOT/'models/best.pt')
    shutil.copy2(ROOT/f'models/calibration_{chosen["name"]}.json',ROOT/'models/calibration.json')
    shutil.copy2(ROOT/f'results/calibration_search_{chosen["name"]}.json',ROOT/'results/calibration_search.json')
    save_json(ROOT/'results/model_selection.json',{'selected':chosen['name'],'candidates':candidates,'criterion':'Validation Wilson FPR upper95 <=1%, then correct acceptance - 2*wrong acceptance; no test data used'})
    bn_path=ROOT/'results/bn_experiment.json'; bn=json.loads(bn_path.read_text()); bn['selected']=chosen['name']=='bn'; bn['final_selection_criterion']='Calibrated validation rejection behavior'; save_json(bn_path,bn)
    print('Selected final model:',chosen['name'],flush=True)


if __name__=='__main__': main()
