"""Optional headless camera/video processor with central single-digit ROI.

Original app was upload-only. Physical hardware is not assumed validated.
"""
import argparse
import logging
import time
from collections import deque
import cv2
from src.predict import Recognizer

LOG=logging.getLogger(__name__)


class StabilityFilter:
    def __init__(self,window=5):
        if window<1: raise ValueError('window must be positive')
        self.values=deque(maxlen=window)

    def update(self,digit):
        if digit is None:
            self.values.clear(); return None
        self.values.append(digit)
        return digit if len(self.values)==self.values.maxlen and len(set(self.values))==1 else None


def process_video(source,output,recognizer=None,max_frames=None,capture_factory=cv2.VideoCapture):
    cap=capture_factory(source)
    writer=None; count=0; started=time.perf_counter(); stable=StabilityFilter()
    if not cap.isOpened():
        cap.release(); raise OSError(f'Cannot open camera/video source: {source}')
    try:
        model=recognizer or Recognizer()
        while max_frames is None or count<max_frames:
            ok,frame=cap.read()
            if not ok:
                if isinstance(source,int): raise OSError('Camera disconnected or failed to deliver a frame')
                break
            h,w=frame.shape[:2]; side=min(h,w)*3//4; x=(w-side)//2; y=(h-side)//2
            t=time.perf_counter()
            result=model.predict(cv2.cvtColor(frame[y:y+side,x:x+side],cv2.COLOR_BGR2RGB))
            digit=stable.update(result.digit); fps=1/max(time.perf_counter()-t,1e-9)
            label=f'{digit} ({result.confidence:.1%})' if digit is not None else ('No Digit Detected' if result.status=='No Digit Detected' else 'Unknown / stabilizing')
            cv2.rectangle(frame,(x,y),(x+side,y+side),(0,200,0),2)
            cv2.putText(frame,f'{label} | {fps:.1f} processing FPS',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,160,0),2)
            if writer is None:
                rate=cap.get(cv2.CAP_PROP_FPS)
                if not 1<=rate<=120: rate=25
                writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'MJPG'),rate,(w,h))
                if not writer.isOpened(): raise OSError('Cannot create annotated output video')
            writer.write(frame); count+=1
        if count==0: raise OSError('Source contains no decodable video frames')
    finally:
        cap.release()
        if writer is not None: writer.release()
    return {'frames':count,'elapsed_seconds':time.perf_counter()-started,'source':str(source),'output':str(output)}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',default='0'); p.add_argument('--output',default='results/annotated.avi'); p.add_argument('--max-frames',type=int)
    args=p.parse_args(); logging.basicConfig(level=logging.INFO)
    try:
        source=int(args.source) if args.source.isdecimal() else args.source
        LOG.info('%s',process_video(source,args.output,max_frames=args.max_frames))
    except (OSError,ValueError,RuntimeError) as exc: p.exit(2,f'Error: {exc}\n')


if __name__=='__main__': main()
