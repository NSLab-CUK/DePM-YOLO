# DePM-YOLO: Deformable Convolution and Region-Level Contrastive Learning for Object Detection in GPR Images

DePM-YOLO locates candidate gas, stormwater, sewage, and water-supply utilities in ground-penetrating radar (GPR) B-scans. It was developed at [Network Science Lab @ CUK](https://nslab-cuk.github.io/) and runs in PyTorch.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&amp;style=flat-square" alt="PyTorch 2.5.1">
  <img src="https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&amp;style=flat-square" alt="CUDA 12.4">
</p>

## 1. Overview

<p align="center">
  <img src="docs/architecture.png" width="900" alt="DePM-YOLO architecture showing deformable refinement at P3, P4, and P5 and the region-level contrastive training branch">
  <br>
  <em>DePM-YOLO inference path and region-level contrastive training.</em>
</p>

Reflections from buried utilities vary in shape and scale across GPR scans. DePM-YOLO uses a YOLO12m backbone and neck and applies **residual modulated deformable convolution (DCNv2)** to feature maps P3, P4, and P5. The detection heads predict boxes and class scores from the refined feature maps.

During training, RoIAlign, average pooling, and L2 normalization produce embeddings for an annotated anchor, a same-class positive, and a background region that does not overlap an annotated object. The triplet loss operates separately at each pyramid level. Gradient projection reduces conflicts with the detection loss, and norm limits control the size of the auxiliary gradient before it is added to the detection gradient.

The code in this repository runs the inference path shown above. It includes the checkpoint and browser interface used in the recorded demonstration.

## 2. Reproducibility

### Requirements and environment setup

The recorded run used Python 3.12, PyTorch 2.5.1, and torchvision 0.20.1 with CUDA 12.4 on Windows and an NVIDIA GeForce RTX 3090.

```bash
git clone https://github.com/NSLab-CUK/DePM-YOLO.git
cd DePM-YOLO
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

<details>
<summary>Windows PowerShell</summary>

Use `py -3.12 -m venv .venv` to create the environment and `.\.venv\Scripts\Activate.ps1` to activate it. Run the same two installation commands from the repository root.

</details>

### Run DePM-YOLO

Use a folder containing your GPR B-scans in PNG, JPEG, BMP, or TIFF format. The runtime check verifies that the installed torchvision build supports DCNv2 and non-maximum suppression (NMS) on the selected device.

```bash
python check_runtime.py --device 0
python gui.py --web --folder "/absolute/path/to/bscan-images" --device 0
```

Open the local URL printed in the terminal and start analysis in the browser. For CPU execution, install the same PyTorch and torchvision versions from the [CPU wheel index](https://download.pytorch.org/whl/cpu) and pass `--device cpu` to both commands.

The GUI displays original scans, predicted boxes, class labels, and confidence scores. Each row in `detections.csv` records one predicted box, including its coordinates in the original image. The run folder also includes `predictions.jsonl`, `run_manifest.json`, and `performance.json`. Use `--input-list` to restore a saved list of input scans or `--replay` to review saved predictions alongside their input images.

### Recorded demonstration

<p align="center">
  <a href="demo/demo.mp4"><img src="demo/poster.jpg" width="720" alt="DePM-YOLO browser interface displaying a GPR B-scan and predicted boxes during live inference"></a>
</p>

The 56-second video shows the model processing B-scans, an operator inspecting a water-supply candidate, and the corresponding row in the CSV exported from that run. [Watch the demo video](demo/demo.mp4) · [Hugging Face Space](https://huggingface.co/spaces/Junhechoo/DePM-YOLO) (sign-in required)

| Setting | Recorded value |
| --- | --- |
| Checkpoint | [`m3_lambda010.pt`](weights/m3_lambda010.pt) |
| Input size | 512 px |
| Confidence threshold | 0.25 |
| NMS IoU threshold | 0.50 |
| Device | NVIDIA GeForce RTX 3090 |
| Original B-scans processed | 795 |
| Predicted boxes recorded | 2,943 |

The checkpoint loader verifies the SHA-256 stored in [`weights/model.json`](weights/model.json). Confidence is reported per predicted box.

## 3. References

- [DePM-YOLO inference model and post-processing](movements_runtime/model.py)
- [GPR-YOLOv12 repository](https://github.com/NSLab-CUK/GPR-YOLOv12) for related work on GPR detection with denoising and attention

## 4. Citing DePM-YOLO

To cite the software, reference this repository and record the commit used in your experiments.

```bibtex
@misc{depmyolo_software,
  title        = {DePM-YOLO},
  author       = {{Network Science Lab @ CUK}},
  howpublished = {\url{https://github.com/NSLab-CUK/DePM-YOLO}}
}
```

## 5. Contributors

[Repository contributors](https://github.com/NSLab-CUK/DePM-YOLO/graphs/contributors) · [Network Science Lab @ CUK](https://nslab-cuk.github.io/)

<a href="https://nslab-cuk.github.io/">
  <img src="https://raw.githubusercontent.com/NSLab-CUK/NSLab-CUK/main/Logo_Dual_Wide.png" width="420" alt="Network Science Lab, The Catholic University of Korea">
</a>
