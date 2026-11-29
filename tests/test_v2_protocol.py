import json
import hashlib
import numpy as np
import torch
from src.common import ROOT
from src.model import RobustDigitCNN,model_for_checkpoint
from src.inference import forward_views
from src.inference import forward_bundle
from src.shape import ShapeHead,descriptor
import pytest


def test_v2_model_shapes_and_inference_views():
    torch.set_num_threads(2)
    model=RobustDigitCNN(40).eval()
    with torch.inference_mode():
        for mode in ('single','tta3'):
            logits,embedding=forward_views(model,torch.rand(2,1,40,40),mode)
            assert logits.shape==(2,11) and embedding.shape==(2,96)
            assert torch.isfinite(logits).all() and torch.isfinite(embedding).all()


def test_v2_cache_fingerprints():
    directory=ROOT/'data/v2'; manifest=json.loads((directory/'manifest.json').read_text())
    for name,expected in manifest['cache_sha256'].items():
        assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==expected


def test_official_mnist_test_and_known_cases_excluded_from_training():
    m=json.loads((ROOT/'data/v2/manifest.json').read_text()); known=set(m['known_regressions'])
    official=[r for r in m['rows'] if r['source'].get('mnist')=='test']
    archive=np.load(ROOT/'data/v2/mnist.npz')
    assert len(official)==len(archive['y_test'])
    assert all(r['split']=='test' for r in official)
    assert all(r['split']!='train' for r in m['rows'] if r['source'].get('path') in known)
    for split in ('train','validation','test'):
        labels=np.load(ROOT/f'data/v2/{split}.npz')['labels']
        assert set(range(11)).issubset(set(map(int,labels)))


def test_shape_descriptor_rejects_wrong_size():
    with pytest.raises(ValueError): descriptor(np.zeros((32,32),np.uint8))
    assert np.array_equal(descriptor(np.zeros((40,40),np.uint8)),np.zeros(576))


def test_calibrated_fusion_is_batch_independent():
    torch.set_num_threads(2)
    head=ShapeHead(ROOT/'models/v2/shape_weights.npz'); model=RobustDigitCNN(40).eval()
    pixels=np.load(ROOT/'data/v2/validation.npz')['images'][:4]
    x=torch.from_numpy(pixels[:,None].astype(np.float32)/255)
    calibration={'inference_mode':'tta3','neural_temperature':1.4,'shape_temperature':1.1,'shape_weight':.45,'shape_max_neural_probability':.95}
    with torch.inference_mode():
        batch,z=forward_bundle(model,x,calibration,head)
        separate=torch.cat([forward_bundle(model,a[None],calibration,head)[0] for a in x])
    assert torch.allclose(batch,separate,atol=1e-4,rtol=1e-4)
