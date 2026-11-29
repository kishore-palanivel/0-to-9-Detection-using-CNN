"""Release regression cases. Benchmark evaluation remains a separate command."""
import json
import hashlib
import numpy as np
import pytest
from src.common import ROOT
from src.predict import Recognizer


@pytest.fixture(scope='module')
def candidate():
    return Recognizer(ROOT/'models/v2/final.pt',ROOT/'models/v2/calibration_final.json')


@pytest.mark.parametrize('path,digit',[
    ('dataset0to9/0/Zero_full (1998).jpg',0),
    ('dataset0to9/4/Four_full (1437).jpg',4),
    ('dataset0to9/9/Nine_full (1195).jpg',9),
    ('nine-706889_1280.jpg',9),
])
def test_previously_demonstrated_cases(candidate,path,digit):
    assert candidate.predict(ROOT/path).digit==digit


@pytest.mark.parametrize('number',range(4))
def test_demonstrated_negatives(candidate,number):
    assert candidate.predict(ROOT/f'results/live_demo/negative_{number}.png').digit is None


def test_feedback_did_not_change_independent_test():
    before=ROOT/'data/v2/test.npz'; after=ROOT/'data/v2_final/test.npz'
    assert hashlib.sha256(before.read_bytes()).digest()==hashlib.sha256(after.read_bytes()).digest()
    m=json.loads((ROOT/'data/v2_final/manifest.json').read_text()); feedback=set(m['feedback_examples'])
    assert feedback
    assert all(r['split']=='train' for r in m['rows'] if r['source'].get('path') in feedback)
    assert all(r['split']!='train' for r in m['rows'] if r['source'].get('path') in m['known_regressions'])


def test_online_and_batch_paths_match(candidate):
    from src.inference import infer_bundle
    from src.predict import signals
    from PIL import Image
    paths=[ROOT/'dataset0to9/0/Zero_full (1998).jpg',ROOT/'dataset0to9/4/Four_full (1437).jpg',ROOT/'dataset0to9/9/Nine_full (1195).jpg']
    images=np.array([candidate.preprocess(path).image for path in paths])
    logits,z=infer_bundle(candidate.model,images,candidate.calibration,candidate.shape_head)
    pred,conf,dist,accept=signals(logits,z,candidate.calibration)
    for i,path in enumerate(paths):
        result=candidate.predict(path)
        assert result.digit==(int(pred[i]) if accept[i] else None)
        assert abs(result.confidence-float(conf[i]))<1e-4
