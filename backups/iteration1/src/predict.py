import argparse
import json
import pickle
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
import torch
from src.model import DigitCNN
from src.preprocessing import prepare
from src.common import ROOT


@dataclass
class Prediction:
    digit: int | None
    confidence: float
    status: str
    reason: str
    bbox: tuple | None


def signals(logits, embeddings, calibration):
    p = torch.softmax(logits/float(calibration['temperature']),1).numpy()
    pred = p[:,:10].argmax(1)
    conf = p[np.arange(len(p)),pred]
    margin = conf - np.partition(p,-2,axis=1)[:,-2]
    means = np.asarray(calibration['means'])
    variances = np.asarray(calibration['variances'])
    z = embeddings.numpy()
    distance = ((z-means[pred])**2/variances[pred]).mean(1)
    accepted = (p.argmax(1)<10) & (conf>=calibration['confidence_threshold']) & (margin>=calibration['margin_threshold']) & (distance<=calibration['distance_threshold'])
    return pred,conf,distance,accepted


class Recognizer:
    def __init__(self,model_path=None,calibration_path=None):
        path = Path(model_path or ROOT/'models/best.pt')
        cp = Path(calibration_path or ROOT/'models/calibration.json')
        if not path.is_file() or not cp.is_file():
            raise FileNotFoundError('Model/calibration missing. Run training, then python -m src.calibrate.')
        try:
            checkpoint = torch.load(path,map_location='cpu',weights_only=True)
        except (OSError,RuntimeError,EOFError,pickle.UnpicklingError,ValueError) as exc:
            raise ValueError('Cannot load model checkpoint; file is corrupt or incompatible') from exc
        if not isinstance(checkpoint,dict) or checkpoint.get('architecture')!='DigitCNN-v1-11class' or checkpoint.get('preprocessing')!='canonical-v1' or 'state_dict' not in checkpoint:
            raise ValueError('Unsupported model format')
        self.model = DigitCNN()
        self.model.load_state_dict(checkpoint['state_dict']); self.model.eval()
        self.calibration = json.loads(cp.read_text())
        required={'temperature','means','variances','confidence_threshold','margin_threshold','distance_threshold','model_sha256'}
        if not isinstance(self.calibration,dict) or not required.issubset(self.calibration):
            raise ValueError('Invalid calibration format')
        means=np.asarray(self.calibration['means'],dtype=float)
        variances=np.asarray(self.calibration['variances'],dtype=float)
        if means.shape!=(10,96) or variances.shape!=(10,96) or not np.isfinite(means).all() or not np.isfinite(variances).all() or (variances<=0).any():
            raise ValueError('Invalid calibration feature statistics')
        if not .2<=float(self.calibration['temperature'])<=5 or not 0<=float(self.calibration['confidence_threshold'])<=1 or not 0<=float(self.calibration['margin_threshold'])<=1 or not 0<float(self.calibration['distance_threshold'])<=1e9:
            raise ValueError('Invalid calibration threshold')
        import hashlib
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.calibration['model_sha256']:
            raise ValueError('Calibration does not match model checkpoint')
        torch.set_num_threads(6)

    @torch.inference_mode()
    def predict(self,source):
        pp = prepare(source)
        if not pp.valid:
            return Prediction(None,0.,'No Digit Detected',pp.reason,pp.bbox)
        x = torch.from_numpy(pp.image[None,None].astype(np.float32)/255)
        logits,z = self.model(x,embedding=True)
        pred,conf,dist,accept = signals(logits,z,self.calibration)
        digit = int(pred[0]) if accept[0] else None
        return Prediction(digit,float(conf[0]),str(digit) if digit is not None else 'Unknown','accepted' if digit is not None else 'rejection_gate',pp.bbox)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('image'); args=parser.parse_args()
    try:
        print(json.dumps(asdict(Recognizer().predict(args.image)),indent=2))
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        parser.exit(2,f'Error: {exc}\n')


if __name__=='__main__':
    main()
