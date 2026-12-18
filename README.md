# DePM-YOLO

DePM-YOLO detects gas, stormwater, sewage, and water-supply utilities in ground-penetrating radar (GPR) B-scans. The inference graph uses a YOLO12m detector with residual modulated deformable convolution at three feature-pyramid levels.

This branch packages the inference runtime, checkpoint, and web GUI used to record the [56-second demonstration](demo/demo.mp4). The video shows image-by-image detection, review of a candidate, and the corresponding row in the exported CSV.

## Run inference

Use Python 3.12 and a compatible PyTorch/torchvision pair. The recorded RTX 3090 run used PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.4 on Windows.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux
# source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python check_runtime.py --device 0
python gui.py --web --folder "/path/to/bscan-images" --device 0
```

Open the URL printed in the terminal, then start analysis. Use an absolute input-folder path. For CPU execution, install the same PyTorch/torchvision versions from the CPU wheel index and use `--device cpu` in both commands. The runtime check verifies that DCNv2 and NMS are available on the selected device.

The GUI accepts PNG, JPEG, BMP, and TIFF files. Outputs include bounding boxes, class labels, confidence scores, and an exported `detections.csv`. Each row of the CSV describes one predicted box in original-image pixel coordinates. Use `--input-list` to restore a saved input list or `--replay` to open saved predictions with their input images. Keep the web GUI bound to localhost and use an SSH tunnel for remote access.

## Recorded run

| Setting | Value |
| --- | --- |
| Checkpoint | `weights/m3_lambda010.pt` |
| Input size | 512 pixels |
| Confidence threshold | 0.25 |
| NMS IoU threshold | 0.50 |
| Device | NVIDIA GeForce RTX 3090 |
| Original scans processed | 795 |
| Predicted boxes recorded | 2,943 |

The displayed confidence is the score of one prediction. The box total describes the recorded run. The release is an inference package and accepts user-supplied B-scans. The original survey imagery, annotations, and training pipeline remain in their research workspaces.

The checkpoint loader verifies the SHA-256 recorded in `weights/model.json` before loading the tensors.

Related work and code are available in [GPR-YOLOv12](https://github.com/NSLab-CUK/GPR-YOLOv12).
