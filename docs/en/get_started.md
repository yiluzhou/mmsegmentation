# Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)

The `optimize-2026` branch trains and evaluates faster than
`modernize-2026`, with the same results; see
[Training and evaluation speed](./user_guides/4_train_test.md#training-and-evaluation-speed).
Like `modernize-2026` it runs on Python 3.13 and 3.14, PyTorch 2.10 to
2.15, CUDA 13, NumPy 2 and OpenCV 5. The released MMEngine and MMCV
packages do not support this stack, and MMCV publishes no wheels for it, so
both are built from their `optimize-2026` branches, as is MMPretrain
(needed by the configs that use its backbones); MMDetection (needed by
Mask2Former and MaskFormer) comes from its `modernize-2026` branch. The sections further down describe the
older stack and do not apply to this branch.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |
| 3.13   | 2.10.0  | 0.25.0      | CPU  |
| 3.14   | 2.15.0  | 0.29.2      | CPU  |

Checked against MMSegmentation 1.2.2 on Python 3.9 and PyTorch 2.0:

- The unit tests pass, except those that need optional packages (see below).
- All 844 configs load and build their models the same way.
- Seven released ADE20K models (PSPNet-R50, DeepLabV3+-R50, SegFormer-B0,
  UPerNet-Swin-T, Mask2Former-R50, SegNeXt-T, OCRNet-HR18s) give the same
  mIoU on ADE20K val within 0.04 points, and the same class for 99.94 to
  99.998 % of the pixels (SegNeXt: 95.8 %, because its decode head draws
  random numbers at every inference).
- Short trainings on ADE20K (4,000 iterations, two seeds each) reach the
  same mIoU within the seed-to-seed spread: SegFormer-B0 19.54 (1.2.2:
  19.52), PSPNet-R50 17.26 (17.56), PIDNet-S 16.51 (16.44), UPerNet-Swin-T
  12.32 (12.28).
- Interrupted training resumes exactly (see
  [Resume training](./user_guides/4_train_test.md#resume-training)).

There are three ways to set it up; pick one:

- [Conda](#conda): an environment managed by Conda, which can also provide
  the CUDA toolkit.
- [uv](#uv): a virtual environment in the MMSegmentation folder, managed by
  [uv](https://docs.astral.sh/uv/); needs a CUDA toolkit on the system.
- [Docker](#docker): an image with everything built in; only Docker and the
  NVIDIA driver are needed on the host.

### Before you start

- **Operating system:** Linux, or Windows through WSL2. The steps were tested
  on Ubuntu under WSL2.
- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and an NVIDIA driver for CUDA 13 (release 580 or newer). Check with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`. Under WSL2, install
  the driver on Windows only.
- **Tools (Conda and uv):** `git` and a C++ compiler (`sudo apt install build-essential` on
  Ubuntu), and a CUDA 13 toolkit for compiling MMCV's CUDA operators, which
  takes 10 to 30 minutes.

`TORCH_CUDA_ARCH_LIST` sets the GPU architectures MMCV compiles for. Use your
GPU's compute capability, for example `7.5` (RTX 20 series, T4), `8.0`
(A100), `8.6` (RTX 30 series), `8.9` (RTX 40 series, L4), `9.0` (H100) or
`12.0` (RTX 50 series); several values separated by spaces build for each.

### Conda

```shell
conda create --name mmseg python=3.13 -y
conda activate mmseg

# a CUDA 13 toolkit for compiling MMCV, from Conda or one on the system
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out
pip install -U pip setuptools wheel ninja numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
pip install --no-build-isolation \
    "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@optimize-2026"

git clone -b optimize-2026 https://github.com/yiluzhou/mmsegmentation.git
cd mmsegmentation
pip install --no-build-isolation -e .
```

The PyTorch check should print `2.15.0+cu134 13.4 True`. To use a CUDA
toolkit installed on the system instead of Conda's, skip the
`conda install` line and set `CUDA_HOME` to it (for example
`/usr/local/cuda-13.4`) and add `$CUDA_HOME/bin` to `PATH`. The toolkit's
major version must be 13; another minor version also works.

MMDetection and MMPretrain are optional: without them MMSegmentation works,
except for the models that use them (Mask2Former, MaskFormer, and configs
that import `mmpretrain.models`). They are installed from source because
`mim install` does not run on Python 3.12 and newer.

### uv

With a CUDA 13 toolkit installed on the system:

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH

git clone -b optimize-2026 https://github.com/yiluzhou/mmsegmentation.git
cd mmsegmentation
uv venv --python 3.13
source .venv/bin/activate

uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8
uv pip install setuptools wheel ninja numpy opencv-python-headless
uv pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 uv pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
uv pip install --no-build-isolation \
    "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@optimize-2026"
uv pip install --no-build-isolation -e .
```

### Docker

Only Docker and the NVIDIA driver are needed on the host; MMEngine, MMCV,
MMDetection, MMPretrain and MMSegmentation are built inside the image.

**1. Docker with GPU access.** Install Docker Engine
([guide](https://docs.docker.com/engine/install/)) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
On Ubuntu, including Docker Engine inside WSL2:

```shell
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Docker Desktop for Windows supports GPUs through WSL2 without the toolkit.
Check that containers see the GPU:

```shell
docker run --rm --gpus all ubuntu nvidia-smi -L
```

**2. Build the image.** The [Dockerfile](https://github.com/yiluzhou/mmsegmentation/blob/optimize-2026/docker/Dockerfile)
starts from the official PyTorch image (PyTorch 2.15.0, CUDA 13.4, cuDNN 9,
Python 3.12) and builds the branches from GitHub inside it:

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmsegmentation.git
cd mmsegmentation
docker build -t mmsegmentation --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
```

| Build argument         | Default                             | Meaning                                                                                            |
| ---------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `TORCH_CUDA_ARCH_LIST` | `7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX` | GPUs to compile MMCV for. One value builds much faster; the default runs on every CUDA 13 GPU.     |
| `PYTORCH`, `CUDA`      | `2.15.0`, `13.4`                    | Base image `pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn9-devel`, for example `2.10.0` and `13.0`. |
| `FORK`                 | `https://github.com/yiluzhou`       | Where the repositories are cloned from.                                                            |
| `MMSEG_BRANCH`         | `optimize-2026`                     | Branch of MMSegmentation.                                                                          |
| `BRANCH`               | `optimize-2026`                     | Branch of MMEngine, MMCV and MMPretrain.                                                           |
| `MMDET_BRANCH`         | `modernize-2026`                    | Branch of MMDetection.                                                                             |

The image is built from the branches on GitHub, not from your local files;
rebuild with `--no-cache` to pick up new commits.

**3. Run a container** with the GPU, your data and a folder for results:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/datasets:/mmsegmentation/data \
    -v $PWD/work_dirs:/mmsegmentation/work_dirs \
    -v $HOME/.cache/torch:/root/.cache/torch \
    mmsegmentation
```

- Your datasets appear under `data/` in the MMSegmentation folder, where the
  configs look for them (for example `data/ade/ADEChallengeData2016`), or
  point a config's `data_root` at `data/<your folder>`.
- `work_dirs` receives checkpoints and logs. Files written from the
  container belong to `root`; `sudo chown -R $USER work_dirs` takes them over.
- `--shm-size=8g` gives the data loader workers enough shared memory;
  without it, training with several workers can fail with a bus error.
- The `.cache/torch` mount keeps downloaded checkpoints between containers.

The container opens a shell in `/mmsegmentation`, where you run the
[check below](#check-the-installation) and the training tools, for example
`python tools/train.py configs/pspnet/pspnet_r50-d8_4xb4-80k_ade20k-512x512.py`.

### Optional extras

```shell
pip install cityscapesscripts    # CityscapesMetric
pip install albumentations       # the Albumentations transform
pip install timm                 # TIMMBackbone
pip install nibabel              # medical image datasets (projects)
```

Use `uv pip` instead of `pip` in a uv environment.

Not available on this stack:

- **VPD** (depth estimation with Stable Diffusion features) needs the
  original Stable Diffusion code (`ldm`) with PyTorch Lightning 1.4 and
  other pinned packages from `requirements/optional.txt`, which do not
  install on Python 3.13.
- **Remote sensing inference** (`RSInferencer`) needs GDAL's Python bindings
  (`osgeo`), which come from the system or Conda (`conda install -c conda-forge gdal`), not from pip; untested here.

### Check the installation

```shell
python demo/image_demo.py demo/demo.png \
    configs/pspnet/pspnet_r50-d8_4xb2-40k_cityscapes-512x1024.py \
    https://download.openmmlab.com/mmsegmentation/v0.5/pspnet/pspnet_r50-d8_512x1024_40k_cityscapes/pspnet_r50-d8_512x1024_40k_cityscapes_20200605_003338-2966598c.pth \
    --device cuda:0 --out-file result.jpg
```

writes `result.jpg`, the demo image with the predicted segmentation painted
on it. Model names from the model zoo also work, through the inferencer:

```python
from mmseg.apis import MMSegInferencer

inferencer = MMSegInferencer(model='segformer_mit-b0_8xb2-160k_ade20k-512x512')
result = inferencer('demo/demo.png')
print(result['predictions'].shape)   # (512, 1024): one class index per pixel
```

The checkpoint is downloaded on first use. Then train a model on your own
data as described in [Train and test](./user_guides/4_train_test.md), and
deploy it with ONNX Runtime or TensorRT as described in
[Deploy](./user_guides/deploy.md).

### Edit MMSegmentation and train from your own folder

The Conda and uv steps install MMSegmentation in editable mode (`-e`):
Python loads MMSegmentation from the cloned folder, so changes to its code
(a new data augmentation, a model, a loss) take effect the next time you
start training, without reinstalling. Only MMSegmentation needs to be
installed this way; MMEngine, MMCV, MMDetection and MMPretrain stay as
installed above. A typical layout keeps the clone in your project folder:

```text
my_project/
├── mmsegmentation/    # your clone of MMSegmentation, edited as you like
├── my_config.py       # your configs
└── data/              # your datasets (or a link to them)
```

**1. Install the clone in editable mode.** For a clone in another place
than the steps above, activate the environment and install it from there:

```shell
cd my_project
git clone -b optimize-2026 https://github.com/yiluzhou/mmsegmentation.git
pip install --no-build-isolation -e mmsegmentation
# in a uv environment:
# uv pip install --no-build-isolation -e mmsegmentation
```

This replaces any MMSegmentation installed in the environment before,
editable or not. An environment holds one MMSegmentation: to work on two
clones at the same time, use one environment for each. Check which copy
Python loads:

```shell
cd ~   # any folder except the clone itself
python -c "import mmseg; print(mmseg.__file__)"
# /home/me/my_project/mmsegmentation/mmseg/__init__.py
```

The Python package is called `mmseg`, so a clone named `mmsegmentation`
does not hide it. Do not start Python inside the clone itself
(`my_project/mmsegmentation`) for your own scripts if you installed another
copy: there the clone's `mmseg` folder is imported first.

**2. Change the code.** Edits to existing files take effect directly. A new
module has to be imported somewhere so that its classes are registered,
usually in the `__init__.py` of its folder. For example, a new transform in
`mmsegmentation/mmseg/datasets/transforms/my_transforms.py`:

```python
from mmcv.transforms import BaseTransform

from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MyTransform(BaseTransform):

    def transform(self, results):
        ...
        return results
```

and in `mmsegmentation/mmseg/datasets/transforms/__init__.py`, add
`from .my_transforms import MyTransform` and `'MyTransform'` to `__all__`.
Configs can then use `dict(type='MyTransform')`. Without the import,
training fails with a `KeyError` saying that `MyTransform` is not in the
transform registry.

**3. Train.** Run the clone's tools from your folder:

```shell
cd my_project
python mmsegmentation/tools/train.py my_config.py
# or with the full path, from any folder:
python /home/me/my_project/mmsegmentation/tools/train.py my_config.py
```

- `_base_` paths in a config are relative to the config file, so
  `my_project/my_config.py` can start from a config of the clone:
  `_base_ = ['mmsegmentation/configs/pspnet/pspnet_r50-d8_4xb4-80k_ade20k-512x512.py']`.
- Relative dataset paths such as `data_root='data/ade/ADEChallengeData2016'`,
  and the default output folder `work_dirs/<config name>`, are relative to
  the folder you run the command in (`my_project` above), not to the clone.
- Running `python /path/to/mmsegmentation/tools/train.py` does not by itself
  make Python use that clone: Python loads the MMSegmentation that is
  installed in the environment. If it was installed without `-e`, your
  changes are ignored until you install the clone as in step 1.

Reinstall (step 1 again) only after moving or renaming the clone's folder
or changing `setup.py` or the `requirements/` files; `git pull` and
switching branches need no reinstall.

**Docker.** The image installs MMSegmentation in editable mode from
`/mmsegmentation`. Mount your clone over it, and the container uses your
code:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/my_project/mmsegmentation:/mmsegmentation \
    -v /path/to/datasets:/mmsegmentation/data \
    -v /path/to/my_project:/project \
    mmsegmentation
# inside the container
python tools/train.py /project/my_config.py --work-dir /project/work_dirs/my_config
```

Training works with that alone. Model names (such as
`segformer_mit-b0_8xb2-160k_ade20k-512x512` in `MMSegInferencer`) also need
the links that the install creates in the clone; run
`pip install --no-deps --no-build-isolation -e .` once in the container to
make them. The links then belong to `root` on the host.

# Get started: Install and Run MMSeg

## Prerequisites

In this section we demonstrate how to prepare an environment with PyTorch.

MMSegmentation works on Linux, Windows and macOS. It requires Python 3.7+, CUDA 10.2+ and PyTorch 1.8+.

**Note:**
If you are experienced with PyTorch and have already installed it, just skip this part and jump to the [next section](##installation). Otherwise, you can follow these steps for the preparation.

**Step 0.** Download and install Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 1.** Create a conda environment and activate it.

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

**Step 2.** Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

On GPU platforms:

```shell
conda install pytorch torchvision -c pytorch
```

On CPU platforms:

```shell
conda install pytorch torchvision cpuonly -c pytorch
```

## Installation

We recommend that users follow our best practices to install MMSegmentation. However, the whole process is highly customizable. See [Customize Installation](#customize-installation) section for more information.

### Best Practices

**Step 0.** Install [MMCV](https://github.com/open-mmlab/mmcv) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
```

**Step 1.** Install MMSegmentation.

Case a: If you develop and run mmseg directly, install it from source:

```shell
git clone -b main https://github.com/open-mmlab/mmsegmentation.git
cd mmsegmentation
pip install -v -e .
# '-v' means verbose, or more output
# '-e' means installing a project in editable mode,
# thus any local modifications made to the code will take effect without reinstallation.
```

Case b: If you use mmsegmentation as a dependency or third-party package, install it with pip:

```shell
pip install "mmsegmentation>=1.0.0"
```

### Verify the installation

To verify whether MMSegmentation is installed correctly, we provide some sample codes to run an inference demo.

**Step 1.** We need to download config and checkpoint files.

```shell
mim download mmsegmentation --config pspnet_r50-d8_4xb2-40k_cityscapes-512x1024 --dest .
```

The downloading will take several seconds or more, depending on your network environment. When it is done, you will find two files `pspnet_r50-d8_4xb2-40k_cityscapes-512x1024.py` and `pspnet_r50-d8_512x1024_40k_cityscapes_20200605_003338-2966598c.pth` in your current folder.

**Step 2.** Verify the inference demo.

Option (a). If you install mmsegmentation from source, just run the following command.

```shell
python demo/image_demo.py demo/demo.png configs/pspnet/pspnet_r50-d8_4xb2-40k_cityscapes-512x1024.py pspnet_r50-d8_512x1024_40k_cityscapes_20200605_003338-2966598c.pth --device cuda:0 --out-file result.jpg
```

You will see a new image `result.jpg` on your current folder, where segmentation masks are covered on all objects.

Option (b). If you install mmsegmentation with pip, open you python interpreter and copy&paste the following codes.

```python
from mmseg.apis import inference_model, init_model, show_result_pyplot
import mmcv

config_file = 'pspnet_r50-d8_4xb2-40k_cityscapes-512x1024.py'
checkpoint_file = 'pspnet_r50-d8_512x1024_40k_cityscapes_20200605_003338-2966598c.pth'

# build the model from a config file and a checkpoint file
model = init_model(config_file, checkpoint_file, device='cuda:0')

# test a single image and show the results
img = 'demo/demo.png'  # or img = mmcv.imread(img), which will only load it once
result = inference_model(model, img)
# visualize the results in a new window
show_result_pyplot(model, img, result, show=True)
# or save the visualization results to image files
# you can change the opacity of the painted segmentation map in (0, 1].
show_result_pyplot(model, img, result, show=True, out_file='result.jpg', opacity=0.5)
# test a video and show the results
video = mmcv.VideoReader('video.mp4')
for frame in video:
   result = inference_model(model, frame)
   show_result_pyplot(model, frame, result, wait_time=1)
```

You can modify the code above to test a single image or a video, both of these options can verify that the installation was successful.

### Customize Installation

#### CUDA versions

When installing PyTorch, you need to specify the version of CUDA. If you are not clear on which to choose, follow our recommendations:

- For Ampere-based NVIDIA GPUs, such as GeForce 30 series and NVIDIA A100, CUDA 11 is a must.
- For older NVIDIA GPUs, CUDA 11 is backward compatible, but CUDA 10.2 offers better compatibility and is more lightweight.

Please make sure the GPU driver satisfies the minimum version requirements. See [this table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions) for more information.

**Note:**
Installing CUDA runtime libraries is enough if you follow our best practices, because no CUDA code will be compiled locally. However if you hope to compile MMCV from source or develop other CUDA operators, you need to install the complete CUDA toolkit from NVIDIA's [website](https://developer.nvidia.com/cuda-downloads), and its version should match the CUDA version of PyTorch. i.e., the specified version of cudatoolkit in `conda install` command.

#### Install MMCV without MIM

MMCV contains C++ and CUDA extensions, thus depending on PyTorch in a complex way. MIM solves such dependencies automatically and makes the installation easier. However, it is not a must.

To install MMCV with pip instead of MIM, please follow [MMCV installation guides](https://mmcv.readthedocs.io/en/latest/get_started/installation.html). This requires manually specifying a find-url based on PyTorch version and its CUDA version.

For example, the following command install mmcv==2.0.0 built for PyTorch 1.10.x and CUDA 11.3.

```shell
pip install mmcv==2.0.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
```

#### Install on CPU-only platforms

MMSegmentation can be built for CPU only environment. In CPU mode you can train (requires MMCV version >= 2.0.0), test or inference a model.

#### Install on Google Colab

[Google Colab](https://research.google.com/) usually has PyTorch installed,
thus we only need to install MMCV and MMSegmentation with the following commands.

**Step 1.** Install [MMCV](https://github.com/open-mmlab/mmcv) using [MIM](https://github.com/open-mmlab/mim).

```shell
!pip3 install openmim
!mim install mmengine
!mim install "mmcv>=2.0.0"
```

**Step 2.** Install MMSegmentation from the source.

```shell
!git clone https://github.com/open-mmlab/mmsegmentation.git
%cd mmsegmentation
!git checkout main
!pip install -e .
```

**Step 3.** Verification.

```python
import mmseg
print(mmseg.__version__)
# Example output: 1.0.0
```

**Note:**
Within Jupyter, the exclamation mark `!` is used to call external executables and `%cd` is a [magic command](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-cd) to change the current working directory of Python.

### Using MMSegmentation with Docker

We provide a [Dockerfile](https://github.com/open-mmlab/mmsegmentation/blob/main/docker/Dockerfile) to build an image. Ensure that your [docker version](https://docs.docker.com/engine/install/) >=19.03.

```shell
# build an image with PyTorch 1.11, CUDA 11.3
# If you prefer other versions, just modified the Dockerfile
docker build -t mmsegmentation docker/
```

Run it with

```shell
docker run --gpus all --shm-size=8g -it -v {DATA_DIR}:/mmsegmentation/data mmsegmentation
```

### Optional Dependencies

#### Install GDAL

[GDAL](https://gdal.org/) is a translator library for raster and vector geospatial data formats. Install GDAL to read complex formats and extremely large remote sensing images.

```shell
conda install GDAL
```

## Trouble shooting

If you have some issues during the installation, please first view the [FAQ](notes/faq.md) page.
You may [open an issue](https://github.com/open-mmlab/mmsegmentation/issues/new/choose) on GitHub if no solution is found.
