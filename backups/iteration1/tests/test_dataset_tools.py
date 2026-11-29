import numpy as np
from scripts.prepare_data import BKTree,near_duplicate


def test_hash_collision_candidates_are_preserved():
    tree=BKTree()
    assert tree.insert_query(17,0)==[]
    assert tree.insert_query(17,1)==[0]
    assert set(tree.query(17,0))=={0,1}


def test_hash_radius():
    tree=BKTree(); tree.insert_query(0,0); tree.insert_query(255,1)
    assert tree.query(1,1)==[0]


def test_pixel_check_prevents_shape_hash_overmerge():
    a=np.zeros((32,32),np.uint8); a[8:24,12:17]=255
    b=a.copy(); b[8:12,17:25]=255
    assert near_duplicate(a,a.copy())
    assert not near_duplicate(a,b)
