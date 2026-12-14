import ctypes as ct
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np


_build = None


class Native:
    def __init__(self, path):
        self.blob = Path(path).read_bytes()
        if _build is None:
            compile_c()
        self.lib = ct.CDLL(str(Path(_build.name) / "pfl.so"))
        self.lib.pfl_bytes.restype = ct.c_size_t
        self.lib.pfl_run.argtypes = [ct.c_void_p, ct.c_size_t] + [ct.c_void_p] * 3
        self.lib.pfl_point.argtypes = [ct.c_void_p] * 2
        self.lib.pfl_point_prior.argtypes = [ct.c_void_p] * 2
        self.size = self.lib.pfl_bytes()
        self.work = ct.create_string_buffer(self.size)

    def run(self, x, prior=False):
        decoder = self.lib.pfl_point_prior if prior else self.lib.pfl_point
        x = np.ascontiguousarray(x)
        assert x.dtype == np.uint8 and x.shape[1:] == (96, 144, 3)
        out = np.empty((len(x), 216), np.float32)
        pts = np.empty((len(x), 2), np.float32)
        for frame, scores, pair in zip(x, out, pts):
            status = self.lib.pfl_run(
                self.blob,
                len(self.blob),
                frame.ctypes.data,
                self.work,
                scores.ctypes.data,
            )
            if status:
                raise ValueError(status)
            if decoder(scores.ctypes.data, pair.ctypes.data):
                raise ValueError("invalid scores")
        return out, pts


def compile_c():
    global _build
    build = TemporaryDirectory(prefix="papillon-")
    subprocess.run(
        [
            "clang",
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "runtime.c",
            "-o",
            str(Path(build.name) / "pfl.so"),
            "-lm",
        ],
        check=True,
    )
    _build = build
