"""PFL1-compatible alternatives for the 18 by 12 score map."""

from torch import nn
from train import Block, conv

VARIANTS = ("aligned", "pyramid", "context")


def build_variant(name):
    if name == "aligned":
        # Even downsampling kernels center the first cell at (4, 4).
        # The last kernel uses all 320 entries of the C runtime's tile.
        stem = [conv(3, 16, 4, 4), conv(16, 20, 3, 1, 1), conv(20, 32, 4, 2, 1)]
    elif name == "pyramid":
        # Delay the first 4x reduction. The first plane holds 72 * 48 * 6 bytes.
        stem = [conv(3, 6, 4, 2, 1), conv(6, 20, 4, 2, 1), conv(20, 32, 4, 2, 1)]
    elif name == "context":
        stem = [conv(3, 16, 5, 4, 2), conv(16, 24, 3, 1, 1), conv(24, 32, 3, 2, 1)]
    else:
        raise ValueError(name)

    blocks = [Block(32) for _ in range(4)]
    if name == "context":
        # Keep overlap's stem and replace two pointwise convolutions.
        for i in (1, 3):
            blocks[i].path[1] = nn.Conv2d(32, 32, 3, padding=1, bias=False)
    return nn.Sequential(*stem, *blocks, nn.Conv2d(32, 1, 1))
