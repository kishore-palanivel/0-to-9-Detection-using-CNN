"""Deterministic procedural negatives; these are not representative real photos."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


def generate_negative(rng, index, fonts=None):
    a = np.full((96, 96), int(rng.integers(175, 256)), np.uint8)
    kind = index % 8
    ink = int(rng.integers(0, 90))
    if kind == 0:
        pass
    elif kind == 1:
        a = rng.integers(0, 256, a.shape, dtype=np.uint8)
    elif kind == 2:
        cv2.rectangle(a, (18, 16), (78, 77), ink, int(rng.integers(2, 9)))
    elif kind == 3:
        pts = np.array([[48,12],[12,78],[82,78]], np.int32)
        cv2.polylines(a, [pts], True, ink, int(rng.integers(2, 8)))
    elif kind == 4:
        # Alphabet confusables (O/I/S/Z) deliberately retained: report ambiguity.
        image = Image.fromarray(a)
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(fonts[int(rng.integers(len(fonts)))]), int(rng.integers(45, 80))) if fonts else ImageFont.load_default(size=65)
        ch = chr(65 + int(rng.integers(26)))
        box = draw.textbbox((0,0), ch, font=font)
        draw.text(((96-(box[2]-box[0]))//2-box[0], (96-(box[3]-box[1]))//2-box[1]), ch, font=font, fill=ink)
        a = np.array(image)
    elif kind == 5:
        for _ in range(int(rng.integers(5,20))):
            x,y = rng.integers(0,96,2)
            cv2.circle(a, (int(x),int(y)), int(rng.integers(1,8)), ink, -1)
    elif kind == 6:
        for _ in range(8):
            pts = rng.integers(0,96,(2,2))
            cv2.line(a, tuple(map(int,pts[0])), tuple(map(int,pts[1])), ink, 2)
    else:
        # Cross and filled object silhouettes, no digit labels.
        cv2.line(a, (18,18), (78,78), ink, 9)
        cv2.line(a, (18,78), (78,18), ink, 9)
    if kind not in (0, 1):
        mat = cv2.getRotationMatrix2D((48,48), float(rng.uniform(-12,12)), float(rng.uniform(.75,1.05)))
        a = cv2.warpAffine(a, mat, (96,96), borderValue=int(a[0,0]))
    return a, ('blank','noise','rectangle','triangle','alphabet','dots','texture','cross')[kind]


def font_list():
    # Use installed fonts; record chosen paths for reproducibility, never require them at runtime.
    root = Path('C:/Windows/Fonts')
    preferred = ['arial.ttf','times.ttf','cour.ttf','calibri.ttf','verdana.ttf','tahoma.ttf']
    return [root / x for x in preferred if (root / x).is_file()]
