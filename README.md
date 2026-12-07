# Thermal UAV Detection and Tracking

A deep learning-based thermal UAV detection and multi-object tracking system built using Ultralytics YOLO26n.

The model is trained on a combined dataset containing single-drone and multi-drone thermal imagery, with the objective of improving detection performance across different target sizes, backgrounds and drone densities.

## Features

- Thermal UAV detection using YOLO26n.
- Single-drone and multi-drone detection.
- Automatic CPU or NVIDIA GPU selection.
- Automatic Python virtual environment configuration.
- Automatic model weight downloading and SHA-256 integrity verification.
- Configurable detection confidence.
- Image inference with bounding boxes and confidence scores.
- Video tracking using the default Ultralytics BoT-SORT tracker.
- Video annotations with tracking IDs.
- Portable training and evaluation scripts.
- Historical experiment reports.

## Model Configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO26n |
| Input size | 960 |
| Number of classes | 1 |
| Fused parameters | 2,389,735 |
| Reported computational complexity | 5.4 GFLOPs |
| Image confidence threshold | 0.30 |
| Video confidence threshold | 0.30 |
| Tracker | BoT-SORT |
| Model weights | thermal_uav_26n.pt |

## Prerequisites

- Python 3.12
- Git
- Internet connection for initial setup and model downloading
- Compatible NVIDIA drivers for optional CUDA acceleration

A dedicated GPU is not required for inference.

The CPU implementation has been tested on Windows with Python 3.12.10.

## Installation

Clone the repository:

```powershell
git clone https://github.com/ShanmukhaBhargavBhamidipati/thermal-uav-detector-tracker.git
cd thermal-uav-detector-tracker
```

Run the application:

```powershell
py -3.12 run.py
```

The launcher automatically configures the environment, installs dependencies, verifies model weights and starts inference.

Automatic downloading requires the model release asset to be available.

## Usage

### Default Image Detection

```powershell
py -3.12 run.py
```

### Custom Image Detection

```powershell
py -3.12 run.py --source "path/to/image.jpg"
```

### Video Tracking

```powershell
py -3.12 run.py --source "path/to/video.mp4"
```

Video tracking uses the default BoT-SORT tracker provided by Ultralytics.

### Custom Confidence Threshold

The default confidence threshold is 0.30 for both image detection and video tracking. Use the `--conf` argument to override this value for either input type.

```powershell
py -3.12 run.py --source "path/to/image.jpg" --conf 0.4
```

### Force CPU Execution

```powershell
py -3.12 run.py --source "path/to/image.jpg" --device cpu
```

### Select an NVIDIA GPU

```powershell
py -3.12 run.py --source "path/to/image.jpg" --device 0
```

CUDA execution requires compatible hardware and drivers. Actual CUDA execution has not yet been independently verified for this repository.

### Output

Generated images and videos are saved under:

```text
outputs/
├── detection/
└── tracking/
```

Subsequent runs may create numbered output directories.

Image outputs include bounding boxes, class labels and confidence scores. Video outputs include bounding boxes and tracking IDs without confidence scores.

## Dataset

### Dataset Sources

| Dataset | Subset | License |
|---|---|---|
| [4th Anti-UAV Challenge](https://doi.org/10.5281/zenodo.15103888) | Train — Track 3 | MIT |
| [Thermal Drone Detection — Not Augmented](https://doi.org/10.5281/zenodo.15633051) | Version v1 | CC BY 4.0 |

The two dataset sources were combined into a unified YOLO-format dataset to improve detection performance across single-drone and multi-drone scenarios.

The datasets are not distributed with this repository.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete dataset attribution and licensing information.

The combined dataset contains 5,344 images.

| Split | Images |
|---|---:|
| Training | 3,744 |
| Validation | 909 |
| Testing | 691 |
| Total | 5,344 |

The dataset follows the YOLO annotation format:

```text
DatasetSplit/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```
### Dataset Preparation Methodology

The multi-drone dataset was constructed from thermal video sequences and corresponding annotation files obtained from the 4th Anti-UAV Challenge (Track 3).

The preparation pipeline consisted of:

1. Extracting individual frames from the original thermal videos.
2. Applying temporal subsampling by retaining one frame out of every five frames to reduce temporal redundancy.
3. Using DINOv3 visual feature representations to construct diverse training, validation and test splits.
4. Converting the corresponding annotations into YOLO-compatible format.
5. Combining the processed multi-drone dataset with the non-augmented single-drone thermal dataset.

The resulting combined dataset contains 5,344 images:

| Split | Images |
|---|---:|
| Training | 3,744 |
| Validation | 909 |
| Testing | 691 |
| Total | 5,344 |

#### Reproducibility Limitations

The original dataset preparation scripts are no longer available. Consequently, the exact frame selection and DINOv3-based splitting procedure cannot be reproduced directly from this repository.

Training, evaluation and model comparison scripts are provided for users who have access to the prepared dataset.

DINOv3 was used exclusively during dataset preparation and is not required for model inference or tracking.

Sequence-level independence between the dataset splits has not been verified.
The dataset is not distributed with this repository. Users must obtain the relevant datasets separately under their applicable licensing terms.

## Training

Prepare the dataset using the configuration template provided in `configs/data.yaml`.

Set the dataset root to the correct absolute path.

After initializing the CPU environment:

```powershell
.\.venv\Scripts\python.exe scripts\train.py --data DatasetSplit/data.yaml
```

Example with explicit training parameters:

```powershell
.\.venv\Scripts\python.exe scripts\train.py --data DatasetSplit/data.yaml --epochs 100 --imgsz 960 --batch 4 --device cpu --workers 0 --cache none
```

For a configured CUDA environment:

```powershell
.\.venv_cuda\Scripts\python.exe scripts\train.py --data DatasetSplit/data.yaml --device 0
```

The original training configuration is preserved in `configs/training_args.yaml`.

Training defaults include:

| Parameter | Value |
|---|---|
| Initial model | YOLO26n |
| Epochs | 100 |
| Input size | 960 |
| Optimizer | AdamW |
| Initial learning rate | 0.002 |
| Weight decay | 0.0005 |
| Patience | 25 |
| Random seed | 42 |

Training outputs are saved under `runs/training/`.

The portable training script has passed syntax and CLI verification. Full retraining using the new repository has not been performed.

## Evaluation

Evaluate the final trained model:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py
```

Evaluate a different model:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py --weights weights/multi_drone_best.pt --conf 0.3
```

The evaluation script uses confidence-ordered, one-to-one bounding-box matching at a default IoU threshold of 0.50.

It generates summary and per-image CSV reports under `outputs/evaluation/`.

## Model Comparison

Compare the final combined model with the previous multi-drone model:

```powershell
.\.venv\Scripts\python.exe scripts\compare_models.py
```

Both model weight files and the test dataset must be available locally.

The comparison script generates nine metrics covering detection performance and prediction speed.

Results are saved to:

```text
outputs/comparison/comparison_report.csv
```

## Experimental Results

### Historical Model Comparison

| Metric | Combined Model | Multi-Drone Model |
|---|---:|---:|
| Precision (%) | 92.2481 | 89.2007 |
| Recall (%) | 89.2586 | 86.4987 |
| mAP50 (%) | 90.9104 | 88.2085 |
| mAP50-95 (%) | 49.5998 | 47.5983 |
| True Positives | 9,282 | 8,995 |
| False Positives | 780 | 1,089 |
| False Negatives | 1,117 | 1,404 |
| Average Inference Time (ms) | 3.4863 | 3.5150 |
| Average Latency (ms) | 5.1389 | 5.1721 |

The combined model improved all seven detection metrics relative to the previous multi-drone model.

The historical timing results are retained for reference. They should not be interpreted as hardware-independent performance guarantees.

### Reproduced CPU Results

| Metric | Combined Model | Multi-Drone Model |
|---|---:|---:|
| Precision (%) | 92.2389 | 89.1919 |
| Recall (%) | 89.2586 | 86.4987 |
| mAP50 (%) | 90.9001 | 88.2088 |
| mAP50-95 (%) | 49.5987 | 47.5935 |
| True Positives | 9,282 | 8,995 |
| False Positives | 781 | 1,090 |
| False Negatives | 1,117 | 1,404 |
| Average Inference Time (ms) | 138.5040 | 127.7391 |
| Average Latency (ms) | 155.9991 | 141.3877 |

CPU benchmark environment:

- Intel Core i7-1355U
- Python 3.12.10
- PyTorch 2.15.0+cpu
- Ultralytics 8.4.229
- Input size: 960
- Test images: 691

The historical detection results were reproduced with identical true-positive and false-negative counts and one additional false positive per model.

### Final Model F1-Score

The reproduced final model achieved an F1-score of **90.7243%** at a confidence threshold of 0.30 and matching IoU threshold of 0.50.

## Evaluation Methodology

Standard mAP metrics are calculated using Ultralytics validation with a confidence threshold of 0.001.

Precision, recall, true positives, false positives and false negatives are calculated separately using a fixed confidence threshold of 0.30 and matching IoU threshold of 0.50.

Timing measurements use 20 warmup iterations before benchmarking.

Inference time measures the reported model inference duration. Prediction latency measures the complete prediction call, excluding image loading from disk.

These measurements do not represent complete video tracking throughput.

## Known Limitations

- The original test annotations contain 40 duplicate labels across two images.
- Ultralytics validation automatically removes these duplicates, resulting in 10,359 ground-truth instances.
- The custom fixed-confidence evaluation retains all 10,399 original annotations to preserve historical experiment consistency.
- Consequently, standard mAP and custom fixed-confidence metrics use slightly different ground-truth populations.
- CPU and GPU performance may differ.
- The default confidence threshold of 0.30 is used for both image detection and video tracking. It was selected through detection experiments; tracking-specific threshold optimization has not been formally evaluated.
- Tracking IDs may change following occlusion or missed detections.
- Formal tracking accuracy metrics have not been measured.
- Live camera inference, TensorRT deployment and embedded-device performance are outside the scope of this release.

## Repository Structure

```text
thermal-uav-detector-tracker/
├── assets/
├── configs/
│   ├── data.yaml
│   └── training_args.yaml
├── reports/
│   ├── comparison_report.csv
│   ├── confidence_results.csv
│   └── training_results.csv
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── compare_models.py
├── src/
│   ├── __init__.py
│   ├── cli.py
│   └── detector.py
├── .gitignore
├── requirements.txt
├── run.py
├── README.md
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

Model weights, datasets, virtual environments and generated outputs are maintained separately from the Git repository.

## Intended Use

This project is intended for civilian UAV detection,
academic research, computer vision experimentation,
and educational and portfolio demonstrations.

The system is not intended for military, warfare,
weapon targeting, or autonomous engagement applications.

Users are responsible for complying with applicable laws
and third-party licensing conditions.

## Acknowledgements

- Ultralytics YOLO26
- Ultralytics BoT-SORT implementation
- PyTorch
- OpenCV
- Original thermal UAV dataset authors and contributors

## License

The intended software license is GNU Affero General Public License v3.0, subject to confirmation of publication and redistribution rights.

Third-party datasets, assets and model components remain subject to their applicable licensing terms.

See THIRD_PARTY_NOTICES.md for additional information.
