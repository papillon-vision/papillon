"""Check training, PFL1 export, C inference and decoding on synthetic RGB frames."""

import struct
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from compare import decode
from export_model import export, layers
from native import Native, compile_c
from torch.nn import functional as F
from train import norm
from trials import build
from variants import VARIANTS


def profile(net):
    h, w = 96, 144
    field, offset, jump, macs = 1, 0.5, 1, 0
    for op, _, _ in layers(net):
        k, s, p = op.kernel_size[0], op.stride[0], op.padding[0]
        h, w = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
        field += (k - 1) * jump
        offset += ((k - 1) / 2 - p) * jump
        jump *= s
        macs += h * w * op.weight.numel()
    return macs, field, offset, jump


def reference(blob, rgb):
    """Evaluate packed PFL1 parameters with PyTorch, rounding after each layer."""
    magic, count = struct.unpack_from("<4sI", blob)
    if magic != b"PFL1":
        raise ValueError("Invalid PFL1")
    data = bytearray(blob)
    pos = 8
    x = rgb.float() * 2 - 255
    skip = None
    for _ in range(count):
        ci, co, k, step, pad, add, last, _, carry = struct.unpack_from(
            "<8Bf", data, pos
        )
        pos += 12
        scale, bias = (
            torch.frombuffer(data, dtype=torch.float32, count=2 * co, offset=pos)
            .view(co, 2)
            .T
        )
        pos += 8 * co
        n = ci * co * k * k
        weight = torch.frombuffer(data, dtype=torch.int8, count=n, offset=pos)
        pos += n
        weight = weight.view(co, k, k, ci).permute(0, 3, 1, 2)
        # Integer dot products for these layer dimensions fit exactly in FP64.
        acc = F.conv2d(x.double(), weight.double(), stride=step, padding=pad)
        y = acc.float() * scale[:, None, None] + bias[:, None, None]
        if add:
            y += carry * skip
        skip = x
        x = y if last else (y + 0.5).floor().clamp(0, 255)
    if pos != len(blob):
        raise ValueError("Trailing bytes")
    return x.flatten(1)


class VariantTest(unittest.TestCase):
    def test_variants(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp, chdir(tmp), torch.random.fork_rng(devices=[]):
            for filename in ("runtime.c", "runtime.h"):
                Path(filename).symlink_to(source / filename)
            compile_c()  # All generated files stay in the temporary directory.
            for name in ("base", "overlap", *VARIANTS):
                with self.subTest(name=name):
                    self.check_model(name)

    def check_model(self, name):
        torch.manual_seed(143)
        rgb = torch.randint(256, (12, 3, 96, 144), dtype=torch.uint8)
        net = build(name)
        logits = net(norm(rgb))
        self.assertEqual(logits.shape, (12, 1, 12, 18))
        F.cross_entropy(logits.flatten(1), torch.arange(12)).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        macs, field, offset, jump = profile(net)
        self.assertEqual(jump, 8)
        self.assertEqual(offset, 0.5 if name in ("overlap", "context") else 4)
        path = Path(name + ".pt")
        packed = path.with_suffix(".pfl")
        torch.save(dict(architecture=name, state=net.state_dict()), path)
        export(path, rgb, packed)
        runtime = Native(packed)
        self.assertEqual(runtime.size, 62848)
        frames = rgb.permute(0, 2, 3, 1).contiguous().numpy()
        runtime.run(frames[:1], prior=True)
        start = perf_counter()
        scores, points = runtime.run(frames, prior=True)
        ms = (perf_counter() - start) * 1000 / len(rgb)
        expected = reference(packed.read_bytes(), rgb)
        torch.testing.assert_close(torch.from_numpy(scores), expected, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.from_numpy(points), decode(expected, 1.0), atol=2e-6, rtol=0
        )
        print(
            name,
            sum(p.numel() for p in net.parameters()),
            "parameters,",
            macs,
            "MACs, field",
            field,
            "offset",
            offset,
            f"{ms:.3f} ms/frame",
        )


if __name__ == "__main__":
    unittest.main()
