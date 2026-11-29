import json
import hashlib
import numpy as np
import pytest
import torch
from src.common import ROOT
from src.predict import Recognizer,signals
from src.realtime_detection import StabilityFilter,process_video

def test_original_preserved():
    original=ROOT/'backups/original'
    assert hashlib.sha256((ROOT/'digit_cnn.pth').read_bytes()).digest()==hashlib.sha256((original/'digit_cnn.pth').read_bytes()).digest()
    assert (original/'model.ipynb').is_file() and (original/'app.py').is_file()

def test_split_integrity():
    m=json.loads((ROOT/'data/manifest.json').read_text()); rows=m['rows']
    hashes={}; groups={}
    for r in rows:
        if r['split']=='quarantine': continue
        for key,lookup in [('canonical_sha256',hashes),('group',groups)]:
            assert lookup.setdefault(r[key],r['split'])==r['split']
    for split,ids in m['splits'].items():
        assert set(rows[i]['label'] for i in ids)==set(range(10))
        assert len(ids)==len(set(ids))
    nh={}; ng={}
    for split in ('train','validation','test'):
        with np.load(ROOT/f'data/negatives_{split}.npz') as z:
            for a,g in zip(z['images'],z['groups']):
                assert nh.setdefault(hashlib.sha256(a.tobytes()).hexdigest(),split)==split
                assert ng.setdefault(int(g),split)==split

def test_evaluation_artifact_consistency():
    metrics=json.loads((ROOT/'results/metrics.json').read_text())
    assert metrics['model_sha256']==hashlib.sha256((ROOT/'models/best.pt').read_bytes()).hexdigest()
    data=np.load(ROOT/'results/test_predictions.npz')
    y=data['labels']; accepted=data['accepted']; pred=data['predictions']
    matrix=np.asarray(metrics['test']['confusion_matrix'])
    assert matrix.shape==(11,11) and matrix.sum()==len(y)
    assert np.array_equal(matrix.sum(1),np.bincount(y,minlength=11))
    assert metrics['test']['end_to_end_digit_accuracy']==float(((pred==y)&accepted)[y<10].mean())
    assert metrics['test']['false_positive_rate']==float(accepted[y==10].mean())

def test_required_figures_are_readable():
    from PIL import Image
    names=['graphs/accuracy.png','graphs/loss.png','graphs/per_digit.png','graphs/comparison.png','graphs/threshold_fpr.png','confusion_matrix/test.png']
    for name in names:
        with Image.open(ROOT/'results'/name) as image:
            image.verify()

@pytest.mark.parametrize('digit',range(10))
def test_every_digit_inference(recognizer,digit):
    m=json.loads((ROOT/'data/manifest.json').read_text()); row=next(m['rows'][i] for i in m['splits']['validation'] if m['rows'][i]['label']==digit)
    a=recognizer.predict(ROOT/row['path']); b=recognizer.predict(ROOT/row['path'])
    assert a==b and 0<=a.confidence<=1
    assert a.digit is None or a.digit in range(10)

def test_blank_end_to_end(recognizer):
    assert recognizer.predict(np.full((128,128,3),255,np.uint8)).status=='No Digit Detected'

def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError): Recognizer(tmp_path/'missing.pt')

def test_corrupt_model(tmp_path):
    p=tmp_path/'bad.pt'; p.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='corrupt'): Recognizer(p)

def test_calibration_model_binding(tmp_path):
    p=tmp_path/'calibration.json'; c=json.loads((ROOT/'models/calibration.json').read_text()); c['model_sha256']='bad'; p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='does not match'): Recognizer(calibration_path=p)

def test_invalid_checkpoint_format(tmp_path):
    p=tmp_path/'bad.pt'; torch.save([1,2,3],p)
    with pytest.raises(ValueError,match='format'): Recognizer(p)

def test_invalid_calibration(tmp_path):
    p=tmp_path/'bad.json'; p.write_text('{}')
    with pytest.raises(ValueError,match='format'): Recognizer(calibration_path=p)

def test_non_digit_class_rejection(recognizer):
    logits=torch.full((1,11),-30.); logits[0,10]=30.
    _,_,_,accepted=signals(logits,torch.zeros(1,96),recognizer.calibration)
    assert not accepted[0]

def test_stability_and_no_stale_predictions():
    f=StabilityFilter(3)
    assert [f.update(x) for x in [2,2,2,None,2,3,3,3]]==[None,None,2,None,None,None,None,3]

def test_unavailable_camera(tmp_path):
    class Closed:
        def isOpened(self): return False
        def release(self): self.released=True
    with pytest.raises(OSError,match='Cannot open'): process_video(999,tmp_path/'out.avi',capture_factory=lambda _:Closed())

def test_disconnect_releases_camera(tmp_path,recognizer):
    class Disconnected:
        released=False
        def isOpened(self): return True
        def read(self): return False,None
        def release(self): self.released=True
    c=Disconnected()
    with pytest.raises(OSError,match='disconnected'): process_video(0,tmp_path/'out.avi',recognizer,capture_factory=lambda _:c)
    assert c.released

def test_recorded_video_end_to_end(tmp_path,recognizer):
    import cv2
    source=tmp_path/'input.avi'; target=tmp_path/'output.avi'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),20,(160,120))
    assert writer.isOpened()
    for _ in range(12): writer.write(np.full((120,160,3),255,np.uint8))
    writer.release()
    result=process_video(str(source),target,recognizer)
    assert result['frames']==12 and target.stat().st_size>0
    cap=cv2.VideoCapture(str(target)); ok,frame=cap.read(); cap.release()
    assert ok and frame.shape==(120,160,3)

def test_streamlit_startup():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=60)
    assert not app.exception
    assert any('Upload an image' in a.value for a in app.info)

def test_streamlit_corrupt_upload():
    from streamlit.testing.v1 import AppTest
    script="""
import app as application
from io import BytesIO
from unittest.mock import patch
with patch.object(application.st,'file_uploader',return_value=BytesIO(b'corrupt image')):
    application.main()
"""
    result=AppTest.from_string(script).run(timeout=60)
    assert not result.exception
    assert any('Unable to process' in e.value for e in result.error)

def test_streamlit_valid_upload():
    from streamlit.testing.v1 import AppTest
    script="""
import app as application
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
p=next(Path('dataset0to9/3').glob('*.jpg'))
with patch.object(application.st,'file_uploader',return_value=BytesIO(p.read_bytes())):
    application.main()
"""
    result=AppTest.from_string(script).run(timeout=60)
    assert not result.exception and not result.error
    assert result.success or result.warning

@pytest.mark.parametrize('sample,expected',[
    ('Difficult digit 0','0'),
    ('Difficult digit 4','4'),
    ('Difficult digit 9','9'),
    ('Printed 9','9'),
    ('Triangle',None),
])
def test_streamlit_included_sample(sample,expected):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=60)
    app.selectbox[0].select(sample).run(timeout=60)
    assert not app.exception and not app.error
    if expected is None:
        assert app.warning and not app.success
    else:
        assert any(a.value==f'Digit: {expected}' for a in app.success)
    if sample in ('Difficult digit 4','Difficult digit 9'):
        assert any('used for fine-tuning' in a.value for a in app.caption)


def test_physical_camera():
    pytest.skip('Physical webcam not exercised; recorded-video and simulated disconnection tests are separate.')
