"""Fetch the official Keras MNIST archive and verify its published checksum."""
from pathlib import Path
import hashlib
import urllib.request

DESTINATION=Path(__file__).resolve().parents[1]/'data/v2/mnist.npz'
EXPECTED='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
URL='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'


def main():
    if DESTINATION.is_file() and hashlib.sha256(DESTINATION.read_bytes()).hexdigest()==EXPECTED:
        print('Verified existing MNIST archive'); return
    DESTINATION.parent.mkdir(parents=True,exist_ok=True)
    temporary=DESTINATION.with_suffix('.download')
    with urllib.request.urlopen(URL,timeout=30) as response, temporary.open('wb') as handle:
        for block in iter(lambda:response.read(1024*1024),b''):
            handle.write(block)
    if hashlib.sha256(temporary.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('MNIST checksum mismatch; existing archive was not overwritten')
    temporary.replace(DESTINATION)
    print('Downloaded and verified MNIST. Source/license: https://keras.io/api/datasets/mnist/')


if __name__=='__main__': main()
