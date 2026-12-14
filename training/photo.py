"""Convert a photo to the padded network input and map its prediction back."""

import numpy as np
from PIL import Image, ImageOps


def prepare(path):
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    s = min(720 / img.width, 480 / img.height)
    wh = tuple(max(1, round(i * s)) for i in img.size)
    canvas = Image.new("RGB", (720, 480), (127,) * 3)
    offset = ((720 - wh[0]) // 2, (480 - wh[1]) // 2)
    canvas.paste(img.resize(wh, Image.Resampling.LANCZOS), offset)
    frame = np.asarray(canvas.resize((144, 96), Image.Resampling.BOX))[None, ...]
    return frame, offset, wh


def coordinates(xy, offset, wh):
    point = (np.asarray(xy) * [720, 480] - offset) / wh
    return dict(
        x=round(point[0], 5),
        y=round(point[1], 5),
        in_frame=bool(np.all((point >= 0) & (point < 1))),
    )
