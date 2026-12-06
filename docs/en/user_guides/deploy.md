# Deploy models with MMDeploy (optimize-2026 branch)

This page shows how to convert MMSegmentation models to ONNX Runtime and
TensorRT with [MMDeploy](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026),
run them, and compare their speed and predictions with the PyTorch model.
On this branch use the `optimize-2026` branch of MMDeploy, which runs on
the same stack (Python 3.13+, PyTorch 2.10+, CUDA 13) with ONNX Runtime 1.32
(on the CPU and with the CUDA execution provider) and TensorRT 11.5, in FP32,
FP16 and INT8, and adds opt-in CUDA graphs (see below). The released
MMDeploy 1.3.1 does not run on this stack. The
older page [Model Deployment](./5_deployment.md) describes MMDeploy's own
tools in general.

MMSegmentation has two scripts for it in `tools/deployment/`:

- `convert.py` converts a model: it builds MMDeploy's deploy config for the
  backend and precision you choose, sets the input sizes, and runs
  MMDeploy's converter.
- `benchmark.py` compares the converted models with the PyTorch model: the
  speed of each, and how many pixels get the same class.

MMDeploy supports the encoder-decoder segmentors of MMSegmentation
(MMDeploy's
[list](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/04-supported-codebases/mmseg.md));
see [Which models export with dynamic sizes](#which-models-export-with-dynamic-sizes)
for the limits found on this branch.

## Install MMDeploy

Install MMDeploy into the environment where MMSegmentation is installed (see
[Get Started](../get_started.md)), so that it uses your MMSegmentation, also
an editable clone. Building MMDeploy's custom operators needs a C++
compiler, CMake, Ninja, `wget`, `unzip` and `zstd`, and its SDK also the
OpenCV C++ library. On Ubuntu:

```shell
sudo apt install build-essential cmake ninja-build wget unzip zstd libopencv-dev
```

Without root rights, `pip install cmake ninja` and
`conda install -c conda-forge --override-channels zstd` give the tools.
With the environment active:

```shell
# ONNX Runtime and TensorRT for Python, and the FP16/INT8 converters
pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
# CPU only, instead: pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
```

Then build MMDeploy's custom operators and the SDK, and install the Python
package, as described in MMDeploy's
[Build the custom operators and the SDK](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#build-the-custom-operators-and-the-sdk)
(on a CPU-only machine:
[CPU only](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#cpu-only)).
The SDK must be built with MMSegmentation's code base (`mmseg`, or `all`):

```shell
PPLCV_CUDA_ARCHS="86" bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn pplcv
# set the variables it prints (ONNXRUNTIME_DIR, TENSORRT_DIR, CUDNN_DIR, PPLCV_DIR
# and LD_LIBRARY_PATH), then build the operators and the SDK
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR -DTENSORRT_DIR=$TENSORRT_DIR \
    -DCUDNN_DIR=$CUDNN_DIR -Dpplcv_DIR=$PPLCV_DIR/lib/cmake/ppl \
    -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
    -DMMDEPLOY_CODEBASES="mmseg" -DPython_EXECUTABLE=$(which python)
cmake --build build -j 8 && cmake --install build
pip install --no-build-isolation -e .
export PYTHONPATH=$PWD/build/lib:$PYTHONPATH          # the SDK's Python API
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
export MMDEPLOY_DIR=$PWD                              # for MMSegmentation's scripts
```

`86` is the compute capability of an RTX 30 series GPU; use your GPU's
(`nvidia-smi --query-gpu=compute_cap --format=csv`). An SDK built without
`mmseg` in `MMDEPLOY_CODEBASES` has no `Segmentor`
(`ImportError: cannot import name 'Segmentor' from 'mmdeploy_runtime'`).

Check it from the MMSegmentation folder:

```shell
python -c "import mmdeploy, mmseg; print(mmdeploy.__file__, mmseg.__file__)"
python -c "from mmdeploy_runtime import Segmentor"   # only with the SDK
```

## Convert a model

```shell
python tools/deployment/convert.py configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-80k_ade20k-512x512.py \
    https://download.openmmlab.com/mmsegmentation/v0.5/deeplabv3plus/deeplabv3plus_r50-d8_512x512_80k_ade20k/deeplabv3plus_r50-d8_512x512_80k_ade20k_20200614_185028-bf1400d8.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/deeplabv3plus
```

| Target     | Backend model                                                  | Runs on  |
| ---------- | -------------------------------------------------------------- | -------- |
| `ort-fp32` | ONNX Runtime, FP32                                             | CPU, GPU |
| `ort-fp16` | ONNX Runtime, FP16 weights and compute: half the file size     | CPU, GPU |
| `ort-int8` | ONNX Runtime, static INT8, calibrated on 256 validation images | CPU      |
| `trt-fp32` | TensorRT engine, FP32                                          | GPU      |
| `trt-fp16` | TensorRT engine, FP16                                          | GPU      |
| `trt-int8` | TensorRT engine, INT8, calibrated on 256 validation images     | GPU      |

Each target gets a folder in `--work-dir` with the backend model
(`end2end.onnx` or `end2end.engine`), the deploy config the script used
(`deploy_cfg.py`), the files of the SDK (`deploy.json`, `pipeline.json`,
`detail.json`), the conversion log, and `output_pytorch_0.png` and
`output_<backend>_0.png`, which show the prediction of both on the test
image.

- **Input size.** By default the converted model takes images of any size,
  like the PyTorch model: the test pipeline resizes each image to fit the
  config's `scale` and keeps its aspect ratio (ADE20K: short side 512, long
  side at most 2048). TensorRT engines are built for the range of sizes the
  pipeline can produce; `--min-size`, `--opt-size` and `--max-size` change
  it. `--static H W` exports for one size instead: images are resized to
  exactly H x W, without keeping the aspect ratio. Use `--static` for the
  models listed below.
- The models compute the class of every pixel inside the network (the
  `argmax`), so their output is a label map, which MMDeploy then resizes to
  the image size.
- `--mmdeploy` (or the variable `MMDEPLOY_DIR`) is the MMDeploy folder;
  without it the script uses the folder of the installed `mmdeploy`.
- TensorRT engines run only on the GPU model and the TensorRT version that
  built them: convert them on the machine that runs them.
- `ort-int8` and `trt-int8` calibrate on the first `--calib-samples` (256)
  images of the model config's validation dataset, which must be there; pass
  `--calib-dataset-cfg calib.py` with a config whose `val_dataloader` reads
  your own images to calibrate on those.
- Configs with sliding-window inference (`test_cfg=dict(mode='slide')`, used
  by some Cityscapes configs) are exported with whole-image inference.
- The script uses ONNX opset 13 (`--opset`); MMDeploy's configs default to
  11, which cannot export the attention layers of SegFormer and Mask2Former
  with PyTorch 2.

The script runs MMDeploy's `tools/deploy.py`; the command it ran is at the
top of the conversion log.

### Which models export with dynamic sizes

Checked on ADE20K images of different sizes, against PyTorch:

| Model           | Dynamic sizes                                                                                                                    | Use                   |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| DeepLabV3+-R50  | work: 99.5 % of the pixels as PyTorch                                                                                            | dynamic (the default) |
| OCRNet-HR18s    | work: 99.6 % of the pixels as PyTorch                                                                                            | dynamic (the default) |
| PSPNet-R50      | wrong results: the pyramid pooling is exported for the size of the export image (95.4 % of the pixels as PyTorch on other sizes) | `--static 512 512`    |
| UPerNet-Swin-T  | wrong results, as PSPNet (UPerNet's pyramid pooling): 96.3 %                                                                     | `--static 512 512`    |
| SegFormer-B0    | the model fails on any other size than the export image (its attention layers are exported with fixed sizes)                     | `--static 512 512`    |
| SegNeXt-T       | the output keeps the padding to a multiple of 32 (512 x 704 for a 512 x 683 image)                                               | `--static 512 512`    |
| Mask2Former-R50 | the output keeps the padding, and some sizes give different results                                                              | `--static 512 512`    |

These are limits of MMDeploy, not of the models. With `--static`, all images
are resized to the export size without keeping the aspect ratio, which
changes the predictions a little: SegFormer-B0 gives 36.78 mIoU on ADE20K val
in PyTorch with a 512 x 512 resize, against 37.41 with the config's resize.
The accuracy tables below compare each converted model with PyTorch on the
same resize.

Even at a static size, MMDeploy replaces adaptive average pooling (the
pyramid pooling of PSPNet and UPerNet) by plain average pooling with the
kernel of the export size, which matches PyTorch only when the feature map
divides evenly into the pooling bins. At 512 x 512 the feature map of
PSPNet-R50 is 64 x 64 and its bins are 1, 2, 3 and 6, so the converted
model loses 0.6 mIoU (40.17 instead of 40.74); UPerNet-Swin-T loses 0.1.

## Run a converted model

With MMDeploy's Python API, which uses MMSegmentation's pre- and
post-processing:

```python
from mmdeploy.apis import inference_model

result = inference_model(
    model_cfg='configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-80k_ade20k-512x512.py',
    deploy_cfg='work_dirs/deploy/deeplabv3plus/trt-fp16/deploy_cfg.py',
    backend_files=['work_dirs/deploy/deeplabv3plus/trt-fp16/end2end.engine'],
    img='demo/demo.png',
    device='cuda')
print(result[0].pred_sem_seg.data.shape)   # (1, H, W): one class per pixel
```

To run with CUDA graphs, add `backend_config = dict(cuda_graph=True)`
to the deploy config (in `deploy_cfg.py`, or a config that has it as
`_base_`); they apply to the Python API (`inference_model`, `tools/test.py`),
not to the SDK. Use them with models converted with `--static`, or check
the results: with dynamic sizes, OCRNet-HR18s in TensorRT FP32 gave other
predictions with CUDA graphs (96.9 % of the pixels as PyTorch instead of
99.6 %).

With the SDK, without PyTorch at run time (C, C++, C# and Java have the
same API):

```python
import cv2
from mmdeploy_runtime import Segmentor

segmentor = Segmentor('work_dirs/deploy/deeplabv3plus/trt-fp16', 'cuda', 0)
labels = segmentor(cv2.imread('demo/demo.png'))   # (H, W) array of class indices
```

Evaluate a converted model on a dataset with MMDeploy's `tools/test.py`:

```shell
python $MMDEPLOY_DIR/tools/test.py work_dirs/deploy/deeplabv3plus/trt-fp16/deploy_cfg.py \
    configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-80k_ade20k-512x512.py \
    --model work_dirs/deploy/deeplabv3plus/trt-fp16/end2end.engine --device cuda
```

and the same model through the SDK, with MMDeploy's SDK deploy config and
the folder of the converted model:

```shell
python $MMDEPLOY_DIR/tools/test.py $MMDEPLOY_DIR/configs/mmseg/segmentation_sdk_dynamic.py \
    configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-80k_ade20k-512x512.py \
    --model work_dirs/deploy/deeplabv3plus/trt-fp16 --device cuda
```

For a model converted with `--static H W`, evaluate with a model config whose
test pipeline resizes to the same size, for example:

```python
_base_ = ['configs/segformer/segformer_mit-b0_8xb2-160k_ade20k-512x512.py']
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=False),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='PackSegInputs')
]
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
```

## Compare speed and predictions with PyTorch

```shell
python tools/deployment/benchmark.py configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-80k_ade20k-512x512.py \
    deeplabv3plus_r50-d8_512x512_80k_ade20k_20200614_185028-bf1400d8.pth \
    --work-dir work_dirs/deploy/deeplabv3plus --device cuda --sdk \
    --images data/ade/ADEChallengeData2016/images/validation --num-images 50
```

runs PyTorch FP32, PyTorch with automatic mixed precision (FP16), and every
model converted into `--work-dir` (ONNX Runtime with the CUDA execution
provider on the GPU) on the same images, and prints a table such as:

| Model              | Network ms (batch 1) | End-to-end ms/img | Same class as PyTorch FP32: pixels / worst image | SDK ms/img | SDK vs PyTorch FP32 |
| ------------------ | -------------------- | ----------------- | ------------------------------------------------ | ---------- | ------------------- |
| PyTorch FP32       | 25.86                | 29.53             | 100.00 % / 100.00 %                              | -          | -                   |
| PyTorch AMP (FP16) | 17.68                | 21.28             | 99.97 % / 99.87 %                                | -          | -                   |
| ort-fp32           | 28.08                | 34.15             | 99.62 % / 97.75 %                                | 32.33      | 99.59 % / 97.68 %   |
| ort-fp16           | 17.69                | 27.96             | 99.61 % / 97.76 %                                | 26.68      | 99.58 % / 97.67 %   |
| trt-fp32           | 19.98                | 22.14             | 99.62 % / 97.77 %                                | 21.42      | 99.58 % / 97.68 %   |
| trt-fp16           | 7.24                 | 9.07              | 99.59 % / 97.65 %                                | 8.23       | 99.56 % / 97.63 %   |
| trt-int8           | 4.36                 | 6.68              | 93.89 % / 64.73 %                                | 5.44       | 94.03 % / 66.67 %   |

(DeepLabV3+-R50, 50 ADE20K validation images, RTX 3090.)

- **Network**: the network alone, from the preprocessed input on the device
  to the label map (batch `--batch-size`, default 1, the first image). This
  is what the backends speed up.
- **End-to-end**: from a decoded image to the label map at the image's size
  through the Python API (test pipeline, normalization, network, resize back
  to the image size), per image.
- **SDK** (`--sdk`): the same with the SDK, whose pre- and post-processing
  run in C++.
- **Same class**: the share of all pixels of the `--num-images` images that
  get the same class as with PyTorch FP32, and the share on the image that
  agrees least.

With `--device cpu`, it compares PyTorch on the CPU with the ONNX Runtime
models on the CPU. `--out results.json` saves the numbers.

Measured with this script on an RTX 3090 and an i9-10850K (10 cores,
AVX2), batch 1, ADE20K validation images: on the GPU 50 images, 100 warm-up
and 300 timed calls; on the CPU 10 images, 5 warm-up and 30 timed calls.
"Input" is how the model was converted: `dynamic` takes the config's
resize (ADE20K images are about 512 x 683), `512x512` was converted with
`--static 512 512`. Times in ms; `-`: the conversion fails (see below).

Network on the GPU, ms per image (ORT CUDA: ONNX Runtime with the CUDA execution provider):

| Model           | Input   | PyTorch FP32 | PyTorch AMP | ORT CUDA FP32 | TensorRT FP32 | TensorRT FP16 | TensorRT INT8 |
| --------------- | ------- | ------------ | ----------- | ------------- | ------------- | ------------- | ------------- |
| DeepLabV3+-R50  | dynamic | 25.9         | 17.7        | 28.1          | 20.0          | 7.2           | 4.4           |
| OCRNet-HR18s    | dynamic | 28.0         | 34.9        | 21.6          | 8.8           | 5.7           | 5.7           |
| PSPNet-R50      | 512x512 | 18.3         | 14.6        | 18.0          | 13.9          | 4.9           | 3.6           |
| UPerNet-Swin-T  | 512x512 | 33.6         | 32.6        | 30.4          | 19.3          | 7.2           | 5.6           |
| SegFormer-B0    | 512x512 | 11.6         | 17.0        | 9.7           | 3.1           | 2.7           | 3.9           |
| SegNeXt-T       | 512x512 | 19.7         | 31.8        | 15.8          | 5.0           | -             | -             |
| Mask2Former-R50 | 512x512 | 44.6         | 57.1        | 847.5         | 14.0          | -             | -             |

Network on the CPU, ms per image:

| Model           | Input   | PyTorch FP32 | ORT FP32 | ORT FP16 | ORT INT8 |
| --------------- | ------- | ------------ | -------- | -------- | -------- |
| DeepLabV3+-R50  | dynamic | 1315.0       | 1029.7   | 1039.1   | 505.4    |
| OCRNet-HR18s    | dynamic | 483.7        | 370.2    | 404.7    | 272.1    |
| PSPNet-R50      | 512x512 | 811.2        | 632.8    | 647.7    | 338.7    |
| UPerNet-Swin-T  | 512x512 | 944.1        | 968.2    | 991.6    | 694.9    |
| SegFormer-B0    | 512x512 | 161.7        | 129.1    | 187.4    | 118.5    |
| SegNeXt-T       | 512x512 | 157.4        | 106.9    | -        | 135.6    |
| Mask2Former-R50 | 512x512 | 861.1        | 1424.7   | 1497.4   | 1395.0   |

End to end, ms per image:

| Model           | PyTorch FP32 (GPU) | TensorRT FP16, Python API | TensorRT FP16, SDK | PyTorch FP32 (CPU) | ORT FP32 (CPU), Python API | ORT FP32 (CPU), SDK |
| --------------- | ------------------ | ------------------------- | ------------------ | ------------------ | -------------------------- | ------------------- |
| DeepLabV3+-R50  | 29.5               | 9.1                       | 8.2                | 1431.3             | 1070.7                     | 1049.4              |
| OCRNet-HR18s    | 32.1               | 8.6                       | 8.2                | 562.0              | 389.0                      | 390.0               |
| PSPNet-R50      | 20.9               | 6.6                       | 5.6                | 896.7              | 658.8                      | 649.3               |
| UPerNet-Swin-T  | 36.6               | 8.9                       | 7.9                | 980.1              | 930.5                      | 939.3               |
| SegFormer-B0    | 15.0               | 4.8                       | 3.5                | 222.9              | 152.2                      | 130.3               |
| SegNeXt-T       | 23.6               | -                         | -                  | 249.5              | 123.2                      | 106.0               |
| Mask2Former-R50 | 50.9               | -                         | -                  | 979.6              | 1438.0                     | 1504.9              |

Accuracy, measured with MMDeploy's `tools/test.py` (PyTorch with
MMSegmentation's `tools/test.py`), each with the same resize as the
converted model. On ADE20K val (2000 images, GPU):

| Model           | Input   | PyTorch FP32 | ORT CUDA FP32 | TensorRT FP16 | TensorRT FP16, SDK | TensorRT INT8 |
| --------------- | ------- | ------------ | ------------- | ------------- | ------------------ | ------------- |
| DeepLabV3+-R50  | dynamic | 42.73        | 42.71         | 42.71         | 42.70              | 41.51         |
| OCRNet-HR18s    | dynamic | 35.06        | 35.07         | 35.07         | 35.07              | 5.01          |
| PSPNet-R50      | 512x512 | 40.74        | 40.17         | 40.17         | 40.16              | 39.60         |
| UPerNet-Swin-T  | 512x512 | 43.17        | 43.06         | 43.06         | 43.07              | 42.64         |
| SegFormer-B0    | 512x512 | 36.78        | 36.75         | 36.75         | 36.76              | 35.87         |
| SegNeXt-T       | 512x512 | 40.56        | 40.68         | fails         | fails              | fails         |
| Mask2Former-R50 | 512x512 | 46.40        | 46.25         | fails         | fails              | fails         |

On the first 200 images of ADE20K val (CPU models; PyTorch on the GPU for
reference):

| Model           | PyTorch FP32 | ORT FP32 (CPU) | ORT INT8 (CPU) |
| --------------- | ------------ | -------------- | -------------- |
| DeepLabV3+-R50  | 35.58        | 35.54          | 34.48          |
| OCRNet-HR18s    | 28.57        | 28.57          | 8.05           |
| PSPNet-R50      | 31.90        | 31.51          | 31.11          |
| UPerNet-Swin-T  | 34.98        | 34.81          | 34.32          |
| SegFormer-B0    | 28.25        | 28.04          | 27.76          |
| SegNeXt-T       | 32.20        | 32.77          | 0.24           |
| Mask2Former-R50 | 39.43        | 39.29          | 39.65          |

What the numbers show:

- **On the GPU, TensorRT FP16 runs the networks 3.6 to 4.9 times faster
  than PyTorch FP32** (DeepLabV3+-R50 7.2 instead of 25.9 ms, SegFormer-B0
  2.7 instead of 11.6 ms), with the mIoU of the FP32 model within 0.01.
  Where TensorRT FP16 does not convert (SegNeXt-T, Mask2Former-R50),
  TensorRT FP32 is 3.2 to 3.9 times faster than PyTorch. ONNX Runtime with
  the CUDA execution provider is about as fast as PyTorch, and for
  Mask2Former-R50 very slow (some of its operators run on the CPU).
- **The SDK gives the same mIoU as the Python API** (within 0.01) and is
  0.4 to 1.3 ms per image faster end to end.
- **FP32 and FP16 models give the mIoU of PyTorch within 0.15**, except
  PSPNet-R50 (0.6 lower, the pooling described above). They give the same
  class as PyTorch for 99.4 to 99.7 % of the pixels (PSPNet 96.6 %,
  UPerNet-Swin-T 98.3 %; SegNeXt-T about 96.5 %, because its head draws
  random numbers at every inference, also in PyTorch): MMDeploy resizes the predicted label map back to
  the image size, while PyTorch resizes the class scores before choosing
  the class, so pixels at the borders between classes can differ.
- **INT8 costs accuracy and gains little speed on the GPU.** TensorRT INT8
  is 0.4 to 1.2 mIoU below FP32 for DeepLabV3+, PSPNet, UPerNet and
  SegFormer, and at most 1.6 times faster than FP16 (SegFormer-B0 is slower
  in INT8). For OCRNet-HR18s and SegNeXt-T, INT8 does not work (mIoU 5 and
  0.2): their attention and matrix-decomposition heads cannot be quantized
  this way.
- **On the CPU, ONNX Runtime FP32 is 1.2 to 1.5 times faster than PyTorch**
  for the CNNs and SegFormer, the same for UPerNet-Swin-T, and slower for
  Mask2Former-R50. Static INT8 halves the time of DeepLabV3+ and PSPNet (2.4
  to 2.6 times faster than PyTorch) at a cost of 0.4 to 1.1 mIoU. FP16 is not
  faster on the CPU (most x86 CPUs have no FP16 arithmetic); it only halves
  the model file.
- PyTorch with automatic mixed precision (AMP) is faster than FP32 for
  DeepLabV3+ and PSPNet, slower for the others at batch 1.

Network on the GPU with CUDA graphs (`benchmark.py --cuda-graph`, MMDeploy
`optimize-2026`), ms per image:

| Model           | Input   | TensorRT FP16 | + CUDA graph | ORT CUDA FP32 | + CUDA graph |
| --------------- | ------- | ------------- | ------------ | ------------- | ------------ |
| DeepLabV3+-R50  | dynamic | 7.26          | 7.07         | 28.11         | 27.30        |
| OCRNet-HR18s    | dynamic | 5.95          | 4.34         | 22.94         | 11.83        |
| PSPNet-R50      | 512x512 | 4.92          | 4.73         | 17.96         | 17.43        |
| UPerNet-Swin-T  | 512x512 | 7.12          | 6.78         | 30.43         | 28.85        |
| SegFormer-B0    | 512x512 | 2.96          | 1.76         | 9.60          | 9.56         |
| SegNeXt-T       | 512x512 | 5.25 (FP32)   | 4.13 (FP32)  | 17.65         | 5.56         |
| Mask2Former-R50 | 512x512 | 15.09 (FP32)  | 12.48 (FP32) | 809.27        | 825.61       |

- **CUDA graphs help small models most**: SegFormer-B0 in TensorRT FP16
  1.7 times faster (1.8 instead of 3.0 ms), SegNeXt-T and OCRNet-HR18s in
  ONNX Runtime 1.9 to 3.2 times faster; the ResNet-50 models gain 2 to 5 %.
  The predictions are the same as without (except the case above).

## Which backend to use

| Your situation                                  | Use                                                                                            |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| NVIDIA GPU, lowest latency                      | TensorRT FP16 (`trt-fp16`) with the SDK; TensorRT FP32 where FP16 fails (SegNeXt, Mask2Former) |
| Predictions as close as possible to PyTorch     | `trt-fp32` or `ort-fp32`; a model that exports with dynamic sizes (table above)                |
| Images of very different sizes or aspect ratios | a model that exports with dynamic sizes (DeepLabV3+, OCRNet), so no image is stretched         |
| CPU, CNNs (DeepLabV3+, PSPNet)                  | `ort-int8` after checking the accuracy on your data, else `ort-fp32`                           |
| CPU, other models                               | `ort-fp32`; PyTorch for Mask2Former                                                            |
| Smaller model files                             | `ort-fp16` (half the size, the accuracy of FP32)                                               |
| OCRNet, SegNeXt                                 | not INT8                                                                                       |

Convert TensorRT engines on the machine that runs them, and check the
accuracy of the converted model on your validation data with MMDeploy's
`tools/test.py` before you deploy it.
