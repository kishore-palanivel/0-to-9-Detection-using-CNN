"""Streamlit front end; run with streamlit run app.py."""
import time
from dataclasses import asdict
import streamlit as st
from src.predict import Recognizer
from src.preprocessing import read_image
from src.common import ROOT
import json

st.set_page_config(page_title='Digit recognition',page_icon='🔢',layout='wide')
st.title('Digit recognition')
st.write('Use one complete upright digit on a contrasting background. Leave space around the strokes.')
st.caption('Unknown means the model rejected the input. Confidence is a calibrated class probability, not proof that an object is a digit. Arbitrary objects, letters, digit strings and partial digits are outside the validated scope.')


@st.cache_resource
def load_recognizer(bundle_version=None):
    return Recognizer()


def main():
    try:
        signature=((ROOT/'models/best.pt').stat().st_mtime_ns,(ROOT/'models/calibration.json').stat().st_mtime_ns,'pipeline-v2')
        recognizer=load_recognizer(signature)
    except (FileNotFoundError,ValueError,RuntimeError) as exc:
        st.error(f'Cannot load recognizer: {exc}')
        return
    source=st.file_uploader('Choose a digit image',type=['jpg','jpeg','png','bmp','webp'])
    demo_file=ROOT/'results/live_demo/predictions.json'
    examples=[]
    if demo_file.is_file():
        examples=[e for e in json.loads(demo_file.read_text())['examples'] if (ROOT/e['image']).is_file()]
    sample=st.selectbox('Or try an included sample',['Choose a sample']+[e['name'] for e in examples])
    if source is None and sample!='Choose a sample':
        entry=next(e for e in examples if e['name']==sample)
        source=ROOT/entry['image']
        expected=entry.get('expected')
        st.caption(f'Expected: {expected}' if expected is not None else 'Expected: reject this input')
        if entry.get('used_for_training'):
            st.caption('This sample was used for fine-tuning; it is not an independent test.')
    if source is None:
        st.info('Upload an image to start, or choose a sample.')
        return
    try:
        image=read_image(source,mode='RGB')
        start=time.perf_counter(); result=recognizer.predict(image); elapsed=time.perf_counter()-start
        left,right=st.columns(2)
        left.image(image,caption='Input',width=320)
        right.image(recognizer.preprocess(image).image,caption='Normalized foreground',width=256)
        if result.digit is None:
            st.warning(result.status)
        else:
            st.success(f'Digit: {result.digit}')
            st.metric('Calibrated class probability',f'{result.confidence:.1%}')
        st.caption(f'Processing time: {elapsed*1000:.1f} ms')
        with st.expander('Prediction details'):
            st.json(asdict(result))
    except (ValueError,OSError,RuntimeError) as exc:
        st.error(f'Unable to process this image: {exc}')


if __name__=='__main__':
    main()
