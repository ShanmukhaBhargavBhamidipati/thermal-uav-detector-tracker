# Third-Party Notices

This project uses third-party software, pretrained models and datasets. Their respective intellectual property rights remain with their original owners.

## 1. Software Dependencies

| Component | License | Source |
|---|---|---|
| Ultralytics YOLO26 | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| Torchvision | BSD-3-Clause | https://github.com/pytorch/vision |
| OpenCV | Apache-2.0 | https://github.com/opencv/opencv |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| Pandas | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| LAP | BSD-2-Clause | https://github.com/gatagat/lap |

Additional dependencies remain subject to their respective licensing terms. The upstream license files and notices accompanying the installed packages govern each dependency, including bundled third-party components.

## 2. Object Detection

This project uses Ultralytics YOLO26n as the foundation for thermal UAV detection.

- Source: https://github.com/ultralytics/ultralytics
- Licensing information: https://www.ultralytics.com/license

The model has been fine-tuned on a combined thermal UAV detection dataset.

## 3. Object Tracking

Video tracking uses the default BoT-SORT implementation provided by Ultralytics.

Original work:

Aharon, N., Orfaig, R., and Bobrovsky, B. Z. (2022). BoT-SORT: Robust Associations Multi-Pedestrian Tracking.

- Repository: https://github.com/NirAharon/BoT-SORT
- Paper: https://arxiv.org/abs/2206.14651

## 4. Training Datasets

### 4.1 Official Dataset Release for the 4th Anti-UAV Challenge

- Creator: China Telecom
- Year: 2025
- Version: 1.0.0
- Subset used: Train — Track 3
- Published license: MIT
- DOI: 10.5281/zenodo.15103888
- Dataset: https://zenodo.org/records/15103888
- Official repository: https://github.com/ZhaoJ9014/Anti-UAV
- License reference: https://opensource.org/license/mit

Citation:

China Telecom. (2025). Official Dataset Release for the 4th Anti-UAV Challenge (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.15103888

The dataset was used as the multi-drone thermal imagery source. The original dataset consisted of thermal video sequences and corresponding annotation files for each video.

The Zenodo record identifies the MIT license but marks the hosted files as restricted. Any additional applicable access conditions must be respected.

Applicable copyright and permission notices must be retained when redistributing material covered by the MIT license.

### 4.2 Thermal Drone Detection Dataset — Not Augmented

- Authors: Mila Ivanković, Matko Stipičević, Sandra Stipetić, Nikolina Vuličević, Bruno Bilić and Tomislav Radišić
- Institution: University of Zagreb, Faculty of Transport and Traffic Sciences
- Year: 2025
- Version: v1
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- DOI: 10.5281/zenodo.15633051
- Dataset: https://zenodo.org/records/15633051
- Original Roboflow dataset: https://universe.roboflow.com/zin-n5u2l/termalni-dataset
- License: https://creativecommons.org/licenses/by/4.0/
- License legal code: https://creativecommons.org/licenses/by/4.0/legalcode

Citation:

Ivanković, M., Stipičević, M., Stipetić, S., Vuličević, N., Bilić, B., and Radišić, T. (2025). Thermal drone detection dataset - not augmented (Version v1). Zenodo. https://doi.org/10.5281/zenodo.15633051

The dataset was used as the single-drone thermal imagery source.

The original downloaded dataset archive contains the following documentation files:

- `README.dataset.txt`
- `README.roboflow.txt`

The archive documentation identifies the following dataset properties:

| Property | Description |
|---|---|
| Original dataset name | termalni dataset |
| Dataset version | v1 |
| Export date | June 2, 2025 |
| Number of images | 2,144 |
| Annotation format | YOLOv11 |
| Offline image augmentation | None |
| Export platform | Roboflow |
| License | CC BY 4.0 |

The downloaded dataset archive explicitly identifies the license as CC BY 4.0, consistent with the published dataset licensing information.

### 4.3 Dataset Preparation

The original dataset sources were processed and combined into a unified YOLO-format dataset for single-class thermal UAV detection.

The multi-drone dataset preparation pipeline consisted of the following stages:

1. **Frame extraction:** Individual thermal image frames were extracted from the original video sequences provided by the 4th Anti-UAV Challenge dataset.

2. **Temporal subsampling:** One frame out of every five frames was retained to reduce temporal redundancy between consecutive video frames.

3. **Visual feature extraction:** DINOv3 was used to obtain visual feature representations of the sampled thermal images.

4. **Diversity-based dataset splitting:** The extracted visual feature representations were used to construct diverse training, validation and testing splits.

5. **Annotation conversion:** The corresponding annotations were converted into YOLO-compatible object detection format.

6. **Dataset combination:** The processed multi-drone dataset was combined with the non-augmented single-drone thermal dataset.

The resulting combined dataset contains:

| Dataset split | Number of images |
|---|---:|
| Training | 3,744 |
| Validation | 909 |
| Testing | 691 |
| Total | 5,344 |

The original datasets and the complete combined dataset are not redistributed through this repository. The only included dataset image is the attributed sample image described in Section 6.

Dataset preprocessing, frame extraction, temporal subsampling, annotation conversion and dataset combination do not remove or supersede the applicable licensing conditions of the original datasets.

### 4.4 DINOv3

DINOv3, developed by Meta AI, was used during the multi-drone dataset preparation stage to extract visual feature representations for diversity-based dataset splitting.

The purpose of using DINOv3 was to represent visual similarities and differences between sampled thermal images and support the construction of diverse dataset splits.

- Developer: Meta AI
- Official repository: https://github.com/facebookresearch/dinov3
- Applicable license and usage terms: See the official DINOv3 repository and the terms accompanying the specific model checkpoint used.

DINOv3 was used exclusively during dataset preparation.

DINOv3 source code and pretrained model weights are not distributed with this repository.

DINOv3 is not required for:

- YOLO26n training on the prepared dataset.
- Model evaluation.
- Model comparison.
- Image inference.
- Video inference.
- BoT-SORT multi-object tracking.
- Automatic application environment setup.

### 4.5 Dataset Preparation Reproducibility

The original dataset preparation scripts used for video frame extraction, temporal subsampling and DINOv3-based dataset splitting are no longer available.

Consequently, the exact frame selection and diversity-based dataset splitting procedure cannot be reproduced directly from the contents of this repository.

The dataset preparation methodology is documented for transparency.

Training, evaluation and model comparison scripts are provided for users who have access to the prepared dataset.

Sequence-level independence between the training, validation and testing splits has not been verified. Diversity-based splitting alone does not establish the absence of data leakage between splits.

## 5. Trained Model Weights

The custom-trained model weights are derived from Ultralytics YOLO26n.

The model was trained using the combined thermal UAV detection dataset described in Section 4.

### 5.1 Model Information

| Property | Description |
|---|---|
| Model architecture | YOLO26n |
| Task | Single-class thermal UAV detection |
| Training input size | 960 |
| Model filename | thermal_uav_26n.pt |
| Intended distribution license | GNU AGPL-3.0 |

### 5.2 Model Distribution

The custom-trained model weights are not committed directly to the Git repository.

The intended distribution mechanism is through a GitHub release asset associated with this project.

The intended distribution license for the custom-trained model is GNU AGPL-3.0, subject to all applicable upstream licensing and dataset conditions.

The distribution of the trained model must comply with the applicable licensing obligations of the pretrained Ultralytics model and any additional applicable conditions governing the original training datasets.

### 5.3 Model Integrity

The SHA-256 checksum of the final trained model is:

`3BADDB30C3BD5DB60B8358A671202D7E1B7C9196207F58ED9CC201001EB621A7`

The application verifies the model checksum before using the downloaded model weights.

## 6. Sample Assets

The sample image included in `assets/sample.jpg` originates from the Thermal Drone Detection Dataset — Not Augmented.

- Original filename: `DJI_0025_T_JPG.rf.db3e14d34e62d7d24fa09ffa143f4d26.jpg`
- Source: https://doi.org/10.5281/zenodo.15633051
- Original Roboflow dataset: https://universe.roboflow.com/zin-n5u2l/termalni-dataset
- Dataset license: CC BY 4.0
- License reference: https://creativecommons.org/licenses/by/4.0/
- Creator attribution: See Section 4.2.
- Modifications: Filename changed to `sample.jpg`. Image content remains unchanged.
- SHA-256: `3646F775B2FD34ADDF4B62FB800DC6B0A99DBDE9C87DB9DC7B57374796F44297`

Image integrity was verified by comparing the SHA-256 hash against the original dataset image.

The original downloaded dataset archive explicitly identifies the dataset license as CC BY 4.0.

The sample image is included solely to demonstrate the functionality of the thermal UAV detection application.

The sample image remains subject to the Creative Commons Attribution 4.0 International license and is not relicensed under the project's AGPL-3.0 software license.

Applicable creator attribution, source information and license notices must be retained when redistributing the sample image.

The temporary video used for local tracking verification is not distributed with this repository.

## 7. Project License

The original software developed for this project is licensed under the GNU Affero General Public License v3.0.

See [LICENSE](LICENSE) for the complete license text.

The project license does not override the applicable terms of third-party software, datasets, pretrained models or assets.

Third-party components remain subject to their respective original licensing terms.