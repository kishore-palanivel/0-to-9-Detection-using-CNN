import argparse
import json
import pickle
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
import torch
from src.model import model_for_checkpoint
from src.preprocessing import prepare
from src.preprocessing_v2 import prepare as prepare_v2
from src.inference import forward_bundle
from src.shape import ShapeHead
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
    thresholds=calibration.get('per_class_confidence_thresholds')
    cutoff=np.asarray(thresholds)[pred] if thresholds is not None else calibration['confidence_threshold']
    margins=calibration.get('per_class_margin_thresholds')
    margin_cut=np.asarray(margins)[pred] if margins is not None else calibration['margin_threshold']
    distances=calibration.get('per_class_distance_thresholds')
    distance_cut=np.asarray(distances)[pred] if distances is not None else calibration['distance_threshold']
    accepted = (p.argmax(1)<10) & (conf>=cutoff) & (margin>=margin_cut) & (distance<=distance_cut)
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
        supported={('DigitCNN-v1-11class','canonical-v1'),('RobustDigitCNN-v2-11class','canonical-v2')}
        if not isinstance(checkpoint,dict) or (checkpoint.get('architecture'),checkpoint.get('preprocessing')) not in supported or 'state_dict' not in checkpoint:
            raise ValueError('Unsupported model format')
        self.model = model_for_checkpoint(checkpoint)
        self.model_config=checkpoint.get('config',{})
        self.preprocessing_version=checkpoint['preprocessing']
        self.image_size=checkpoint.get('config',{}).get('image_size',32)
        self.model.load_state_dict(checkpoint['state_dict']); self.model.eval()
        self.calibration = json.loads(cp.read_text())
        required={'temperature','means','variances','confidence_threshold','margin_threshold','distance_threshold','model_sha256'}
        if not isinstance(self.calibration,dict) or not required.issubset(self.calibration):
            raise ValueError('Invalid calibration format')
        self.inference_mode=self.calibration.get('inference_mode','single')
        if self.inference_mode not in ('single','tta3'):
            raise ValueError('Unsupported calibration inference mode')
        for name in ('neural_temperature','shape_temperature'):
            if name in self.calibration and not .2<=float(self.calibration[name])<=5:
                raise ValueError('Invalid branch calibration temperature')
        if not 0<=float(self.calibration.get('shape_weight',0))<=1 or not 0<=float(self.calibration.get('shape_max_neural_probability',1))<=1:
            raise ValueError('Invalid shape fusion calibration')
        if 'per_class_confidence_thresholds' in self.calibration:
            thresholds=np.asarray(self.calibration['per_class_confidence_thresholds'],dtype=float)
            if thresholds.shape!=(10,) or not np.isfinite(thresholds).all() or (thresholds<0).any() or (thresholds>1).any():
                raise ValueError('Invalid per-class confidence thresholds')
        for name,lower,upper in [('per_class_margin_thresholds',0.,1.),('per_class_distance_thresholds',1e-9,1e9)]:
            if name in self.calibration:
                values=np.asarray(self.calibration[name],dtype=float)
                if values.shape!=(10,) or not np.isfinite(values).all() or (values<lower).any() or (values>upper).any():
                    raise ValueError('Invalid per-class rejection thresholds')
        means=np.asarray(self.calibration['means'],dtype=float)
        variances=np.asarray(self.calibration['variances'],dtype=float)
        if means.shape!=(10,96) or variances.shape!=(10,96) or not np.isfinite(means).all() or not np.isfinite(variances).all() or (variances<=0).any():
            raise ValueError('Invalid calibration feature statistics')
        if not .2<=float(self.calibration['temperature'])<=5 or not 0<=float(self.calibration['confidence_threshold'])<=1 or not 0<=float(self.calibration['margin_threshold'])<=1 or not 0<float(self.calibration['distance_threshold'])<=1e9:
            raise ValueError('Invalid calibration threshold')
        import hashlib
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.calibration['model_sha256']:
            raise ValueError('Calibration does not match model checkpoint')
        self.shape_head=None
        if self.calibration.get('shape_weight',0):
            if not 0<float(self.calibration['shape_weight'])<=1 or self.image_size!=40:
                raise ValueError('Invalid shape-head configuration')
            shape_path=ROOT/self.calibration['shape_path']
            if not shape_path.is_file() or hashlib.sha256(shape_path.read_bytes()).hexdigest()!=self.calibration['shape_sha256']:
                raise ValueError('Shape head does not match calibration')
            self.shape_head=ShapeHead(shape_path)
            if self.shape_head.manifest_sha256!=checkpoint['manifest_sha256']:
                raise ValueError('Shape head dataset does not match neural model')
        torch.set_num_threads(6)

    @torch.inference_mode()
    def predict(self,source):
        pp = self.preprocess(source)
        if not pp.valid:
            return Prediction(None,0.,'No Digit Detected',pp.reason,pp.bbox)
        x = torch.from_numpy(pp.image[None,None].astype(np.float32)/255)
        logits,z = forward_bundle(self.model,x,self.calibration,self.shape_head)
        pred,conf,dist,accept = signals(logits,z,self.calibration)
        digit = int(pred[0]) if accept[0] else None
        return Prediction(digit,float(conf[0]),str(digit) if digit is not None else 'Unknown','accepted' if digit is not None else 'rejection_gate',pp.bbox)

    def preprocess(self,source):
        function=prepare if self.preprocessing_version=='canonical-v1' else prepare_v2
        return function(source,size=self.image_size)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('image'); args=parser.parse_args()
    try:
        print(json.dumps(asdict(Recognizer().predict(args.image)),indent=2))
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        parser.exit(2,f'Error: {exc}\n')


if __name__=='__main__':
    main()
