# DePM-YOLO: Deformable Convolution and Region-Level Contrastive Learning for Object Detection in GPR Images

DePM-YOLO, which is an extension of [GPR-YOLOv12](https://github.com/NSLab-CUK/GPR-YOLOv12), locates candidate gas, stormwater drainage, wastewater, and water-supply utilities in ground-penetrating radar (GPR) B-scans. It was developed at [Network Science Lab @ CUK](https://nslab-cuk.github.io/) and runs in PyTorch.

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

During training, RoIAlign with a 3 × 3 output, average pooling, and L2 normalization produce embeddings for two distinct objects of the same class and a background region from the same B-scan. The background region lies inside the valid image area and avoids all annotated objects. The triplet loss is evaluated on each refined pyramid level and combined with weights 0.60, 0.30, and 0.10 for P3, P4, and P5.

The training step computes the detection and triplet gradients separately at each level. When their inner product is negative, it projects the triplet gradient to reduce the opposing component. It then applies per-level and joint norm caps before adding the auxiliary gradient to the detection gradient. Inference uses the residual DCNv2 blocks and the detection heads.

## 2. Reproducibility

### Repository layout

| Directory | Contents |
| --- | --- |
| [`depm_yolo/`](depm_yolo) | Standalone detector, inference utilities, and browser interface |
| [`training/`](training) | Training, validation, prediction, and gradient checks |
| [`configs/`](configs) | Manuscript-based preset, batch-hard preset, and example dataset YAML |
| [`third_party/`](third_party) | Ultralytics framework fork used by the training pipeline |
| [`weights/`](weights) | Tensor checkpoint and model metadata used for the recorded demonstration |
| [`samples/`](samples) | 270 B-scans for trying inference |
| [`demo/`](demo) | Live inference and CSV inspection recording |

### Dataset and evaluation protocol

The manuscript assigns each survey segment to a single split and keeps adjacent B-scans together. It adds two Gaussian-noise copies per training scan with standard deviation 1.0 on the 0–255 pixel scale. Validation and the held-out test set use original scans.

| Split | Original B-scans | Augmented B-scans | Total |
| --- | ---: | ---: | ---: |
| Training | 1,861 | 3,722 | 5,583 |
| Validation | 270 | 0 | 270 |
| Test | 270 | 0 | 270 |

Training and benchmark evaluation require a local dataset. Prepare its configuration using [`configs/data.example.yaml`](configs/data.example.yaml) and supply the resulting file with `--data`. The class order is gas (0), stormwater drainage (1), wastewater (2), and water supply (3). Use the validation split for checkpoint selection and the test split for final evaluation.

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

### Train and evaluate

Install the training requirements after installing the CUDA-enabled PyTorch and torchvision pair above.

```bash
python -m pip install -r training/requirements.txt
python training/train.py train --config configs/paper.yaml --data /absolute/path/to/gpr.yaml --model /absolute/path/to/yolo12m.pt --device 0
python training/train.py val --config configs/paper.yaml --data /absolute/path/to/gpr.yaml --checkpoint outputs/training/depm_yolo/weights/best.pt --split test --device 0
python training/train.py predict --config configs/paper.yaml --checkpoint outputs/training/depm_yolo/weights/best.pt --source /absolute/path/to/bscan-images --device 0
```

Training uses one CUDA GPU per process. To select physical GPU 3, prefix the training command with `CUDA_VISIBLE_DEVICES=3` and keep `--device 0`. You can override the preset with `--epochs`, `--batch`, `--imgsz`, `--lr`, `--lambda`, and `--name`.

The validation summary includes overall and per-class AP and pooled precision, recall, and F1 at confidence 0.50 and matching IoU 0.50. Checkpoints, prediction overlays, and per-level triplet diagnostics are saved under `outputs/training/`. The `training/minimal_yolo12` module name is retained for checkpoint loading.

[`configs/paper.yaml`](configs/paper.yaml) implements the settings described in the manuscript using the recovered training code. It uses same-image triplets, per-level gradient projection, and auxiliary-gradient caps of 0.18, 0.12, and 0.08 times the joint detection-gradient norm, followed by a joint cap of 0.20 times that norm. The preset uses 100 epochs, batch size 8, FP32, 512 × 512 inputs, and Nesterov SGD at an initial learning rate of 0.01. The optimizer warms up over three epochs and the triplet weight reaches 0.10 over five epochs. [`configs/batch_hard.yaml`](configs/batch_hard.yaml) retains the earlier batch-hard experiment.

### Run the browser GUI

Start with the included [sample B-scans](samples), or pass your own folder containing PNG, JPEG, BMP, or TIFF images. The runtime check verifies that the installed torchvision build supports DCNv2 and non-maximum suppression (NMS) on the selected device.

```bash
python check_runtime.py --device 0
python gui.py --web --folder samples --device 0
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

## 3. Results reported in the manuscript

### Detection accuracy

Table 3 reports the mean and sample standard deviation across ten runs on the 270 original held-out B-scans. AP50 uses a matching IoU of 0.50. Mean AP50 averages AP50 across the four classes. The manuscript evaluates precision and recall at confidence 0.50 and matching IoU 0.50.

| Model | Precision (%) | Recall (%) | F1 (%) | mAP50 (%) |
| --- | ---: | ---: | ---: | ---: |
| GPR-YOLOv12 + AE/CBAM | 80.6 ± 2.3 | 75.4 ± 3.4 | 77.9 ± 2.5 | 71.56 ± 3.33 |
| Improved GPR-YOLOv8 | 78.2 ± 2.9 | 73.2 ± 2.9 | 75.6 ± 2.7 | 69.55 ± 3.60 |
| YOLOv8n-PCPG | 79.1 ± 1.4 | 71.1 ± 4.3 | 74.8 ± 2.7 | 68.05 ± 3.58 |
| YOLO12m | 79.4 ± 1.8 | 72.5 ± 2.6 | 75.8 ± 2.0 | 69.31 ± 2.23 |
| YOLOv8m | 77.8 ± 2.5 | 69.7 ± 4.8 | 73.4 ± 3.3 | 66.35 ± 3.70 |
| DePM-YOLOv8 | 80.9 ± 2.6 | 77.4 ± 2.5 | 79.1 ± 2.2 | 72.28 ± 2.94 |
| **DePM-YOLO** | **83.5 ± 1.6** | **76.8 ± 2.2** | **80.0 ± 1.5** | **74.50 ± 2.08** |

DePM-YOLO improves mean AP50 by 5.19 percentage points over YOLO12m. Its class AP50 values are 86.73% for gas, 77.53% for stormwater drainage, 72.27% for wastewater, and 61.47% for water supply.

### Inference efficiency

Table 4 reports batch-size-one latency over 20 repetitions on each device. The pipeline includes preprocessing, the forward pass, and NMS. Network transfer and service-request overhead are excluded.

| Model | Parameters (M) | GFLOPs | RTX A5000 (ms/image) | Jetson Orin (ms/image) |
| --- | ---: | ---: | ---: | ---: |
| GPR-YOLOv12 + AE/CBAM | 22.84 | 54.27 | 16.41 ± 0.32 | 35.23 ± 1.12 |
| YOLO12m | 20.14 | 44.53 | 12.15 ± 0.29 | 21.74 ± 0.83 |
| **DePM-YOLO** | **25.76** | **56.02** | **13.54 ± 0.25** | **28.32 ± 0.93** |

### Component ablation

Table 5(a) reports mAP50 of 69.31% for YOLO12m, 71.77% with deformable refinement, 73.29% with deformable refinement and triplet loss, and 74.50% after adding gradient projection and norm clipping.

## 4. References

- [DePM-YOLO inference model and post-processing](depm_yolo/model.py)
- [GPR-YOLOv12 repository](https://github.com/NSLab-CUK/GPR-YOLOv12) for related work on GPR detection with denoising and attention

## 5. Citing DePM-YOLO

The manuscript is *DePM-YOLO: Deformable Convolution and Region-Level Contrastive Learning for Object Detection in GPR Images*, by Jun-Hee Cho, Jung-Min Kim, Jin-Hyouk Park, Junho Jo, and O-Joun Lee. To cite the software, reference this repository and record the commit used in your experiments.

```bibtex
@misc{depmyolo_software,
  title        = {DePM-YOLO},
  author       = {{Network Science Lab @ CUK}},
  howpublished = {\url{https://github.com/NSLab-CUK/DePM-YOLO}}
}
```

## 6. Contributors

[Repository contributors](https://github.com/NSLab-CUK/DePM-YOLO/graphs/contributors) · [Network Science Lab @ CUK](https://nslab-cuk.github.io/)

<a href="https://nslab-cuk.github.io/">
  <img src="https://raw.githubusercontent.com/NSLab-CUK/NSLab-CUK/main/Logo_Dual_Wide.png" width="420" alt="Network Science Lab, The Catholic University of Korea">
</a>
