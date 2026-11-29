"""Streamlit front end; run with streamlit run app.py."""
import time
from dataclasses import asdict
import streamlit as st
from src.predict import Recognizer
from src.preprocessing import read_image, prepare

st.set_page_config(page_title='Handwritten digit recognition',page_icon='🔢',layout='wide')
st.title('Handwritten digit recognition')
st.write('Upload a cropped photo of one complete handwritten digit, 0–9, on plain contrasting paper. Keep the digit upright and clearly visible.')
st.caption('Unknown means the model rejected the input. Confidence is a calibrated class probability, not proof that an object is a digit. Arbitrary objects, letters, printed text and partial digits are outside the validated scope.')


@st.cache_resource
def load_recognizer():
    return Recognizer()


def main():
    try:
        recognizer=load_recognizer()
    except (FileNotFoundError,ValueError,RuntimeError) as exc:
        st.error(f'Cannot load recognizer: {exc}')
        return
    source=st.file_uploader('Choose a digit image',type=['jpg','jpeg','png','bmp','webp'])
    if source is None:
        st.info('Upload an image to start.')
        return
    try:
        image=read_image(source)
        start=time.perf_counter(); result=recognizer.predict(image); elapsed=time.perf_counter()-start
        left,right=st.columns(2)
        left.image(image,caption='Input',width=320)
        right.image(prepare(image).image,caption='Normalized foreground',width=256)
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
