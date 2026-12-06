# Copyright (c) OpenMMLab. All rights reserved.
"""Convert an MMSegmentation model to ONNX Runtime and TensorRT with MMDeploy.

    python tools/deployment/convert.py CONFIG CHECKPOINT \
        --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/segformer

For each target, picks MMDeploy's segmentation deploy config, sets the
range of input sizes, saves it as ``<work-dir>/<target>/deploy_cfg.py`` and
runs MMDeploy's ``tools/deploy.py``, which writes the backend model
(``end2end.onnx`` or ``end2end.engine``) and the files of the MMDeploy SDK
into the same folder. ``tools/deployment/benchmark.py`` then compares the
speed and the outputs of the converted models with the PyTorch model.

Targets:

============  ===================================================  ======
Target        Backend model                                        Device
============  ===================================================  ======
ort-fp32      ONNX Runtime, FP32 (runs on the CPU and the CUDA EP)  any
ort-fp16      ONNX Runtime, FP16 weights and compute               any
ort-int8      ONNX Runtime, static INT8 (calibrated)               any
trt-fp32      TensorRT engine, FP32                                 GPU
trt-fp16      TensorRT engine, FP16                                 GPU
trt-int8      TensorRT engine, INT8                                 GPU
============  ===================================================  ======

By default the models take images of any size (dynamic height and width),
like the PyTorch model: the test pipeline of most configs resizes an image
so that it fits the config's ``scale`` and keeps its aspect ratio (ADE20K:
short side 512, long side at most 2048). TensorRT engines are built for a range
of sizes, by default from the smallest to the largest size the test
pipeline can produce (``--min-size``, ``--opt-size`` and ``--max-size``
change it); larger ranges take longer to build. The models predict the
class of every pixel (``argmax`` inside the model), so their output is a
label map of the network input's size. ``--static H W`` exports for a
single input size instead; images are then resized to exactly H x W.

Configs whose test mode is ``slide`` (sliding-window inference, used by
some Cityscapes and high-resolution configs) are exported with ``whole``
inference: the backend model sees the whole resized image at once. Static
INT8 targets calibrate on the first ``--calib-samples`` (256) images of the
model config's validation dataset (``--calib-dataset-cfg`` to use another
one). TensorRT engines run only on
the GPU model and TensorRT version that built them.
"""
import argparse
import os
import os.path as osp
import subprocess
import sys
import time

from mmengine.config import Config

# MMDeploy deploy configs for each target: the task config in MMDeploy's
# configs/mmseg and the backend config in configs/_base_/backends. MMDeploy
# has no ONNX Runtime INT8 config for segmentation; the generic backend
# config works with the segmentation task config.
DEPLOY_CFGS = {
    'ort-fp32': ('mmseg/segmentation_dynamic.py', 'onnxruntime.py'),
    'ort-fp16': ('mmseg/segmentation_dynamic.py', 'onnxruntime-fp16.py'),
    'ort-int8': ('mmseg/segmentation_dynamic.py', 'onnxruntime-int8.py'),
    'trt-fp32': ('mmseg/segmentation_dynamic.py', 'tensorrt.py'),
    'trt-fp16': ('mmseg/segmentation_dynamic.py', 'tensorrt-fp16.py'),
    'trt-int8': ('mmseg/segmentation_dynamic.py', 'tensorrt-int8.py'),
}
TARGETS = list(DEPLOY_CFGS)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert an MMSegmentation model with MMDeploy')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--targets',
        nargs='+',
        default=['ort-fp32'],
        choices=TARGETS,
        help='backends and precisions to convert to')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='output folder; each target gets a subfolder')
    parser.add_argument(
        '--mmdeploy',
        default=os.environ.get('MMDEPLOY_DIR'),
        help='MMDeploy source folder (with tools/ and configs/). Defaults '
        'to $MMDEPLOY_DIR, or the folder of the installed mmdeploy package')
    parser.add_argument(
        '--img',
        default=osp.join(osp.dirname(__file__), '../../demo/demo.png'),
        help='image for the export and the check of tools/deploy.py')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for the conversion (TensorRT needs cuda)')
    parser.add_argument(
        '--calib-dataset-cfg',
        help='config whose val_dataloader gives the INT8 calibration '
        'images (default: the model config\'s)')
    parser.add_argument(
        '--deploy-cfg',
        help='use this deploy config instead of picking one (one target)')
    parser.add_argument(
        '--opset',
        type=int,
        default=13,
        help='ONNX opset version. MMDeploy\'s configs use 11, but PyTorch '
        '2.x exports nn.MultiheadAttention (SegFormer, Mask2Former, ...) '
        'with aten::unflatten, which needs opset 13')
    parser.add_argument(
        '--calib-samples',
        type=int,
        default=256,
        help='number of images that INT8 targets calibrate on (MMDeploy\'s '
        'TensorRT INT8 config uses the whole validation set, which takes '
        'about an hour for a ResNet-50 model on ADE20K)')
    parser.add_argument(
        '--static',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='export for one input size: images are resized to H x W '
        'without keeping the aspect ratio. Needed by models that MMDeploy '
        'cannot export with dynamic sizes (see the deployment guide)')
    parser.add_argument(
        '--min-size',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='smallest input of TensorRT engines (default: from the test '
        'pipeline)')
    parser.add_argument(
        '--opt-size',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='input size TensorRT optimizes for (default: the test '
        'pipeline\'s scale in landscape orientation)')
    parser.add_argument(
        '--max-size',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        help='largest input of TensorRT engines (default: from the test '
        'pipeline)')
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='skip targets whose backend model exists already')
    return parser.parse_args()


def find_mmdeploy(path):
    if path is None:
        try:
            import mmdeploy
        except ImportError:
            sys.exit('mmdeploy is not installed; install it (see '
                     'docs/en/user_guides/5_deployment.md) or pass '
                     '--mmdeploy')
        path = osp.dirname(osp.dirname(osp.abspath(mmdeploy.__file__)))
    if not osp.isfile(osp.join(path, 'tools', 'deploy.py')):
        sys.exit(f'{path} is not an MMDeploy source folder (no '
                 'tools/deploy.py); pass --mmdeploy /path/to/mmdeploy')
    return osp.abspath(path)


def resize_scale(cfg):
    """The ``scale`` of the test pipeline's Resize, as (long, short) for
    ``keep_ratio=True`` or (w, h) otherwise, and ``keep_ratio``."""
    pipeline = cfg.get('test_pipeline') or \
        cfg.test_dataloader.dataset.pipeline
    for t in pipeline:
        if t['type'] in ('Resize', 'RandomResize') and 'scale' in t:
            scale = t['scale']
            if isinstance(scale, int):
                scale = (scale, scale)
            return tuple(scale), t.get('keep_ratio', False)
    sys.exit('Could not find a Resize with a scale in the test pipeline; '
             'pass --min-size, --opt-size and --max-size')


def size_range(cfg, args, divisor=32):
    """(min, opt, max) input shapes [h, w] for TensorRT engines."""
    (a, b), keep_ratio = resize_scale(cfg)
    if keep_ratio:
        long, short = max(a, b), min(a, b)
        # an image fits into long x short: its short side is at most
        # `short` and its long side at most `long`; very elongated images
        # get a short side below `short`
        lo = max(divisor, (short // 4) // divisor * divisor)
        min_hw = [lo, lo]
        opt_hw = [short, (short * 4 // 3 + divisor - 1) // divisor * divisor]
        max_hw = [long, long]
    else:
        w, h = a, b
        min_hw = opt_hw = max_hw = [h, w]
    min_hw = list(args.min_size or min_hw)
    opt_hw = list(args.opt_size or opt_hw)
    max_hw = list(args.max_size or max_hw)
    return min_hw, opt_hw, max_hw


def build_deploy_cfg(mmdeploy_dir, target, model_cfg, args, out_path):
    task_cfg, backend_cfg = DEPLOY_CFGS[target]
    base = [
        osp.join(mmdeploy_dir, 'configs', task_cfg),
        osp.join(mmdeploy_dir, 'configs', '_base_', 'backends', backend_cfg)
    ]
    merged = Config.fromfile(base[0])
    merged.merge_from_dict(Config.fromfile(base[1]).to_dict())
    deploy_cfg = merged
    deploy_cfg.onnx_config.opset_version = args.opset
    if deploy_cfg.get('calib_config'):
        deploy_cfg.calib_config.num_samples = args.calib_samples
    if args.static:
        h, w = args.static
        deploy_cfg.onnx_config.input_shape = [w, h]
        deploy_cfg.onnx_config.pop('dynamic_axes', None)
    if target.startswith('trt'):
        if args.static:
            min_hw = opt_hw = max_hw = list(args.static)
        else:
            min_hw, opt_hw, max_hw = size_range(model_cfg, args)
        deploy_cfg.backend_config.common_config = dict(
            deploy_cfg.backend_config.get('common_config', {}),
            max_workspace_size=1 << 32)
        deploy_cfg.backend_config.model_inputs = [
            dict(
                input_shapes=dict(
                    input=dict(
                        min_shape=[1, 3] + min_hw,
                        opt_shape=[1, 3] + opt_hw,
                        max_shape=[1, 3] + max_hw)))
        ]
    deploy_cfg.dump(out_path)
    return ' + '.join(osp.basename(b) for b in base)


def prepare_model_cfg(config, out_path):
    """The model config with whole-image inference (see the module doc)."""
    cfg = Config.fromfile(config)
    if cfg.model.get('test_cfg', {}).get('mode') == 'slide':
        cfg.model.test_cfg = dict(mode='whole')
        cfg.dump(out_path)
        return out_path, cfg
    return config, cfg


def main():
    args = parse_args()
    mmdeploy_dir = find_mmdeploy(args.mmdeploy)
    os.makedirs(args.work_dir, exist_ok=True)
    config, model_cfg = prepare_model_cfg(
        args.config, osp.join(osp.abspath(args.work_dir), 'model_cfg.py'))
    if args.deploy_cfg and len(args.targets) != 1:
        sys.exit('--deploy-cfg needs exactly one target')
    print(f'Test resize: {resize_scale(model_cfg)}, '
          f'MMDeploy: {mmdeploy_dir}')

    failed = []
    for target in args.targets:
        out = osp.abspath(osp.join(args.work_dir, target))
        os.makedirs(out, exist_ok=True)
        deploy_cfg = osp.join(out, 'deploy_cfg.py')
        if args.deploy_cfg:
            Config.fromfile(args.deploy_cfg).dump(deploy_cfg)
            base = args.deploy_cfg
        else:
            base = build_deploy_cfg(mmdeploy_dir, target, model_cfg, args,
                                    deploy_cfg)
        model_file = 'end2end.engine' if target.startswith('trt') \
            else 'end2end.onnx'
        if args.skip_existing and osp.exists(osp.join(out, model_file)):
            print(f'[{target}] exists: {out}')
            continue
        device = 'cuda' if target.startswith('trt') else args.device
        cmd = [
            sys.executable,
            osp.join(mmdeploy_dir, 'tools',
                     'deploy.py'), deploy_cfg, config, args.checkpoint,
            args.img, '--work-dir', out, '--device', device, '--dump-info'
        ]
        if args.calib_dataset_cfg and target in ('ort-int8', 'trt-int8'):
            cmd += ['--calib-dataset-cfg', args.calib_dataset_cfg]
        print(f'[{target}] {base} -> {out}', flush=True)
        t0 = time.time()
        with open(osp.join(out, 'convert.log'), 'w') as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        ok = ret.returncode == 0 and osp.exists(osp.join(out, model_file))
        if not ok:
            # a failed FP16/INT8 conversion can leave the FP32 export as
            # end2end.onnx; remove it so that it is not taken for the target
            for f in ('end2end.onnx', 'end2end.engine'):
                if osp.exists(osp.join(out, f)):
                    os.remove(osp.join(out, f))
        print(f'[{target}] {"done" if ok else "FAILED"} in '
              f'{time.time() - t0:.0f} s (log: {out}/convert.log)')
        if not ok:
            failed.append(target)
    if failed:
        sys.exit(f'Failed: {" ".join(failed)}')


if __name__ == '__main__':
    main()
