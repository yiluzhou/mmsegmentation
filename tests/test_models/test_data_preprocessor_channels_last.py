# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmseg.models import SegDataPreProcessor
from mmseg.structures import SegDataSample


def test_channels_last():
    inputs = [
        torch.randint(0, 256, (3, 32, 48), dtype=torch.uint8) for _ in range(2)
    ]
    data = dict(inputs=inputs, data_samples=[SegDataSample(), SegDataSample()])
    kw = dict(mean=[1., 2., 3.], std=[2., 3., 4.], size=(32, 48))
    ref = SegDataPreProcessor(**kw)(dict(data), training=True)['inputs']
    out = SegDataPreProcessor(
        channels_last=True, **kw)(
            dict(data), training=True)['inputs']
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, ref)
    out = SegDataPreProcessor(
        channels_last=True, **kw)(dict(inputs=inputs,
                                       data_samples=None))['inputs']
    assert out.is_contiguous(memory_format=torch.channels_last)
