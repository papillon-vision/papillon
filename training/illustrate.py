"""Trace one FP32 prediction on the public Dog in Chacachacare example."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare import decode
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin
from train import Block, norm
from trials import build

PHOTO = Path(__file__).resolve().parents[1] / "web/examples/beach.jpg"
SOURCE = "https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg"
SIZE = (432, 288)
INK, MUTED, ACCENT = "#14242b", "#475b65", "#ac3d10"


def font(size, bold=False):
    for name, index in [
        ("/System/Library/Fonts/HelveticaNeue.ttc", int(bold)),
        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0),
        ("arialbd.ttf" if bold else "arial.ttf", 0),
    ]:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size)


def prepare(photo):
    scale = min(720 / photo.width, 480 / photo.height)
    size = tuple(max(1, round(side * scale)) for side in photo.size)
    offset = ((720 - size[0]) // 2, (480 - size[1]) // 2)
    canvas = Image.new("RGB", (720, 480), (127,) * 3)
    canvas.paste(photo.resize(size, Image.Resampling.LANCZOS), offset)
    return canvas.resize((144, 96), Image.Resampling.BOX), size, offset


def colorize(values, colors, size):
    data = values.numpy()
    unit = (data - data.min()) / max(float(np.ptp(data)), 1e-8)
    stops = np.linspace(0, 1, len(colors))
    rgb = np.stack([np.interp(unit, stops, channel) for channel in zip(*colors)], -1)
    return Image.fromarray(rgb.astype(np.uint8)).resize(size, Image.Resampling.NEAREST)


def features(tensor):
    # Pick high-variance responses while avoiding near-duplicate spatial patterns.
    planes = tensor[0]
    flat = planes.flatten(1)
    unit = torch.nn.functional.normalize(flat - flat.mean(1, keepdim=True))
    variance = flat.var(1)
    ids = []
    for _ in range(4):
        choice = int(variance.argmax())
        ids.append(choice)
        variance *= (1 - (unit @ unit[choice]).square()).clamp_min(0)
        variance[ids] = -1
    grid = Image.new("RGB", SIZE, "white")
    for pos, i in enumerate(ids):
        tile = colorize(
            planes[i], [(13, 28, 39), (110, 165, 184), (252, 253, 251)], (213, 142)
        )
        grid.paste(tile, (219 * (pos % 2), 146 * (pos // 2)))
    channels, h, w = planes.shape
    return grid, f"{w} × {h}  ·  {channels} channels"


def score_map(logits):
    # The prior changes which cell wins. The local average still uses raw logits.
    grid = torch.arange(216)
    location = torch.stack([grid % 18, grid // 18], 1) + 0.5
    penalty = ((location / torch.tensor([18.0, 12.0]) - 0.5) * 2).square().sum(1)
    score = (logits[0] - penalty).reshape(12, 18)
    return colorize(
        score, [(13, 28, 39), (42, 85, 105), (214, 92, 40), (255, 232, 118)], SIZE
    )


def overlay(photo, xy):
    preview = ImageOps.contain(photo, SIZE, Image.Resampling.LANCZOS)
    x, y = np.rint(xy * preview.size).astype(int)
    if np.all((xy >= 0) & (xy < 1)):
        draw = ImageDraw.Draw(preview)
        draw.circle((x, y), 16, outline="#102027", width=6)
        draw.circle((x, y), 15, outline="#ffe661", width=4)
        draw.circle((x, y), 3, fill="#ffe661")
    return preview


@torch.inference_mode()
def render(checkpoint, output):
    if output.suffix.lower() != ".png":
        raise ValueError("Choose a PNG output file")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arch = state.get("architecture", "base")
    net = build(arch)
    net.load_state_dict(state["state"])
    net.eval()
    with Image.open(PHOTO) as src:
        photo = ImageOps.exif_transpose(src).convert("RGB")
    frame, size, offset = prepare(photo)
    x = norm(torch.from_numpy(np.array(frame)).permute(2, 0, 1)[None])
    activations = []
    for layer in net:
        x = layer(x)
        activations.append(x)
    blocks = [i for i, layer in enumerate(net) if isinstance(layer, Block)]
    logits = x.flatten(1)
    xy = (decode(logits, 1.0)[0].numpy() * [720, 480] - offset) / size

    stages = [
        (
            "RGB input",
            frame.resize(SIZE, Image.Resampling.NEAREST),
            "144 × 96  ·  3 channels",
        ),
        ("First layer", *features(activations[0])),
        ("Stem output", *features(activations[blocks[0] - 1])),
        (f"Residual block {len(blocks)}", *features(activations[blocks[-1]])),
        ("Peak selection", score_map(logits), "18 × 12  ·  scores with center prior"),
        ("Focus point", overlay(photo, xy), f"x = {xy[0]:.3f}     y = {xy[1]:.3f}"),
    ]
    image = Image.new("RGB", (1440, 1030), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 30), "Papillon", INK, font(42, True), anchor="lt")
    count = sum(p.numel() for p in net.parameters())
    draw.text(
        (1392, 44),
        f"{arch}   /   {count:,} parameters   /   FP32",
        MUTED,
        font(26),
        anchor="rt",
    )
    for i, (label, view, detail) in enumerate(stages):
        left, top = 48 + 456 * (i % 3), 112 + 408 * (i // 3)
        draw.text((left, top), f"{i + 1:02}", ACCENT, font(30, True), anchor="lt")
        draw.text((left + 53, top), label, INK, font(30, True), anchor="lt")
        image.paste(
            view, (left + (432 - view.width) // 2, top + 46 + (288 - view.height) // 2)
        )
        draw.text((left, top + 351), detail, MUTED, font(24), anchor="lt")
    draw.line((48, 923, 1392, 923), fill="#ccd5db", width=2)
    draw.text(
        (48, 944),
        "Stages 2–4 show four channels per layer, selected for variance and diversity. Each has its own scale.",
        INK,
        font(24),
        anchor="lt",
    )
    draw.text(
        (48, 980),
        "Dog in Chacachacare by Wilfredor  ·  CC0 1.0",
        MUTED,
        font(23),
        anchor="lt",
    )
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Source", SOURCE)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, pnginfo=metadata)
    print(output, arch, "source coordinates", xy)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.checkpoint, args.output)
