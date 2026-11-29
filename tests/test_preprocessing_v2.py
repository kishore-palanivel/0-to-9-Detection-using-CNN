import cv2
import numpy as np
import pytest
from src.preprocessing_v2 import prepare
from scripts.prepare_v2 import perturb


def test_faint_ink_survives_black_page_edge():
    a=np.full((140,90,3),255,np.uint8)
    cv2.ellipse(a,(40,70),(22,35),0,0,360,(215,215,215),3)
    a[:,87:]=0
    r=prepare(a,size=40)
    assert r.valid and r.bbox[2]>35 and r.bbox[3]>60


def test_disconnected_four_keeps_upper_and_lower_strokes():
    a=np.full((140,90),255,np.uint8)
    cv2.line(a,(40,30),(28,65),0,3)
    cv2.line(a,(25,82),(75,82),0,3)
    cv2.line(a,(53,82),(53,116),0,3)
    r=prepare(a,size=40)
    assert r.valid and r.bbox[1]<35 and r.bbox[3]>80


def test_tilted_page_line_is_removed():
    a=np.full((96,96),255,np.uint8)
    cv2.circle(a,(42,48),21,0,4)
    cv2.line(a,(93,0),(73,95),0,3)
    r=prepare(a,size=40)
    assert r.valid and r.bbox[2]<50


@pytest.mark.parametrize('kind',[0,3])
def test_raw_augmentation_preserves_dark_background(kind):
    a=np.zeros((28,28),np.uint8); a[7:21,12:16]=255
    out=perturb(a,np.random.default_rng(42),kind)
    assert out[0,0]==0


def test_separate_digits_are_rejected():
    a=np.full((96,96),255,np.uint8); a[20:75,20:28]=0; a[20:75,64:72]=0
    assert prepare(a).reason=='multiple_regions'
