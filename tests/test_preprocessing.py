from io import BytesIO
import numpy as np
import pytest
from PIL import Image,ImageDraw
from src.preprocessing import read_image,prepare

@pytest.mark.parametrize('value',[0,20,127,255])
def test_blank_rejected(value):
    r=prepare(np.full((96,96),value,np.uint8))
    assert not r.valid and r.image.shape==(32,32)

@pytest.mark.parametrize('mode',['L','RGB','RGBA','P'])
def test_modes(mode):
    im=Image.new('RGB',(96,96),'white'); ImageDraw.Draw(im).line([(35,20),(60,20),(45,75)],fill='black',width=6)
    r=prepare(im.convert(mode)); assert r.valid and r.image.dtype==np.uint8
    assert np.all(r.image[:3]==0) and np.all(r.image[-3:]==0)

def test_polarity():
    a=np.full((96,96),255,np.uint8); a[20:76,43:51]=0
    assert np.array_equal(prepare(a).image,prepare(255-a).image)

def test_low_light_polarity():
    a=np.full((96,96),255,np.uint8); a[20:76,43:51]=0
    assert prepare((a*.35).astype(np.uint8)).valid
    assert np.mean(np.abs(prepare(a).image.astype(float)-prepare((a*.35).astype(np.uint8)).image))<2

@pytest.mark.parametrize('source',[BytesIO(b'not an image'),np.zeros((10,10),np.float32),np.zeros((4,4),np.uint8),None,12,np.zeros((32,32,2),np.uint8)])
def test_invalid(source):
    with pytest.raises(ValueError): read_image(source)

def test_missing_image():
    with pytest.raises(ValueError): read_image('does-not-exist.png')

def test_multiple_regions():
    a=np.full((96,96),255,np.uint8); a[20:75,20:28]=0; a[20:75,64:72]=0
    assert prepare(a).reason=='multiple_regions'

def test_paper_border_does_not_count_as_second_digit():
    import cv2
    a=np.full((96,96),255,np.uint8)
    cv2.circle(a,(45,48),23,0,5); a[:,91:95]=0
    assert prepare(a).valid

def test_small_pen_gap_is_repaired():
    import cv2
    a=np.full((96,96),255,np.uint8)
    cv2.circle(a,(48,48),24,0,4); a[22:26,45:52]=255
    assert prepare(a).valid
