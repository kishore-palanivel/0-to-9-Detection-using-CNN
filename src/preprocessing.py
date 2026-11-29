"""One preprocessing implementation shared by data preparation and inference."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

cv2.setNumThreads(1)


@dataclass
class Prepared:
    image: np.ndarray
    valid: bool
    reason: str
    bbox: tuple | None = None


def read_image(source, mode="L"):
    try:
        if isinstance(source, np.ndarray):
            if source.dtype != np.uint8 or source.ndim not in (2, 3) or (source.ndim==3 and source.shape[2] not in (3,4)):
                raise ValueError("Array must be uint8 grayscale, RGB or RGBA")
            image = Image.fromarray(source)
        elif isinstance(source, Image.Image):
            image = source.copy()
        elif isinstance(source,(str,Path)) or hasattr(source,'read'):
            image = Image.open(source)
        else:
            raise ValueError('Expected an image, path, image stream or uint8 array')
        image = ImageOps.exif_transpose(image)
        if min(image.size) < 8 or max(image.size) > 8192 or image.width * image.height > 20_000_000:
            raise ValueError("Image dimensions must be 8..8192, at most 20 megapixels")
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(bg, rgba).convert("RGB")
        return image.convert(mode)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read image: {exc}") from exc


def prepare(source, size=32):
    gray = np.asarray(read_image(source))
    # Bounded processing cost; preserve aspect ratio before finding foreground.
    scale = min(1., 512 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blank = np.zeros((size, size), np.uint8)
    if np.percentile(gray, 99) - np.percentile(gray, 1) < 18:
        return Prepared(blank, False, "low_contrast")
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(border) > threshold:
        mask = 255 - mask
    # Repair one-pixel pen gaps before extracting connected ink components.
    # Keep very low-resolution inputs untouched to avoid closing digit holes.
    if min(gray.shape)>=32:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    h, w = gray.shape
    candidates = []
    for idx in range(1, n):
        x, y, bw, bh, area = map(int, stats[idx])
        # Thin camera/frame edges are common in the supplied photographs.
        if area < max(4, h * w * .001) or (bw < w * .025 and bh > h * .7) or (bh < h * .025 and bw > w * .7):
            continue
        near_vertical_edge=x<w*.06 or x+bw>w*.94
        near_horizontal_edge=y<h*.06 or y+bh>h*.94
        if near_vertical_edge and bh>h*.5 and bh/max(bw,1)>5:
            continue
        if near_horizontal_edge and bw>w*.5 and bw/max(bh,1)>5:
            continue
        # A joined L-shaped page frame can have a square bounding box.
        if near_vertical_edge and near_horizontal_edge and bw>w*.8 and bh>h*.8 and area/(bw*bh)<.12:
            continue
        candidates.append((area, idx, x, y, bw, bh))
    if not candidates:
        return Prepared(blank, False, "no_foreground")
    candidates.sort(reverse=True)
    area, idx, x, y, bw, bh = candidates[0]
    if area / (h * w) > .75 or bh < h * .12 or max(bh, bw) < 7:
        return Prepared(blank, False, "invalid_region")
    if len(candidates) > 1 and candidates[1][0] > area * .30:
        return Prepared(blank, False, "multiple_regions")
    roi = (labels[y:y+bh, x:x+bw] == idx).astype(np.uint8) * 255
    factor = (size - 8) / max(bw, bh)
    rw, rh = max(1, round(bw * factor)), max(1, round(bh * factor))
    roi = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
    ox, oy = (size-rw)//2, (size-rh)//2
    blank[oy:oy+rh, ox:ox+rw] = roi
    box = tuple(round(v / scale) for v in (x, y, bw, bh))
    return Prepared(blank, True, "candidate", box)
