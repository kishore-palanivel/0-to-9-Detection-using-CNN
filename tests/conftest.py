import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from src.predict import Recognizer

@pytest.fixture(scope='session')
def recognizer():
    return Recognizer()
