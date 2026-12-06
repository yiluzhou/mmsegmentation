# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmseg.models.segmentors.base import BaseSegmentor


class _Seg(BaseSegmentor):

    def extract_feat(self, inputs):
        pass

    def encode_decode(self, inputs, batch_data_samples):
        pass

    def loss(self, inputs, data_samples):
        pass

    def predict(self, inputs, data_samples=None):
        pass

    def _forward(self, inputs, data_samples=None):
        pass


def _benchmark_inside(seg, h, w):
    with seg._cudnn_autotune_guard(torch.zeros(1, 3, h, w)):
        return torch.backends.cudnn.benchmark


def test_cudnn_autotune_guard():
    old = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = True
        seg = _Seg()
        # the same size again and again keeps autotuning
        for _ in range(10):
            assert _benchmark_inside(seg, 64, 64)
        # up to _max_autotune_shapes sizes autotune
        sizes = [(64, 64 + 8 * i) for i in range(seg._max_autotune_shapes)]
        for h, w in sizes:
            assert _benchmark_inside(seg, h, w)
        # then autotuning is off at inference and restored afterwards
        assert not _benchmark_inside(seg, 32, 32)
        assert torch.backends.cudnn.benchmark
        assert not _benchmark_inside(seg, 64, 64)
        # an exception inside restores the flag too
        try:
            with seg._cudnn_autotune_guard(torch.zeros(1, 3, 16, 16)):
                raise RuntimeError
        except RuntimeError:
            pass
        assert torch.backends.cudnn.benchmark
        # without benchmark mode, nothing changes
        torch.backends.cudnn.benchmark = False
        assert not _benchmark_inside(_Seg(), 64, 64)
        assert not torch.backends.cudnn.benchmark
    finally:
        torch.backends.cudnn.benchmark = old
