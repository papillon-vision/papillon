"""Prepare RGB training inputs and public annotations only. No model dependencies."""

import hashlib

import numpy as np
from PIL import Image, ImageOps

W, H = 144, 96


def decode(row, source):
    raw = (source / row["source"] / (row["id"] + ".jpg")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(row["id"])
    from io import BytesIO

    with Image.open(BytesIO(raw)) as f:
        photo = ImageOps.exif_transpose(f).convert("RGB")
    s = min(720 / photo.width, 480 / photo.height)
    wh = (min(720, round(photo.width * s)), min(480, round(photo.height * s)))
    full = Image.new("RGB", (720, 480), (127, 127, 127))
    full.paste(
        photo.resize(wh, Image.Resampling.LANCZOS),
        ((720 - wh[0]) // 2, (480 - wh[1]) // 2),
    )
    return np.array(full.resize((W, H), Image.Resampling.BOX))
