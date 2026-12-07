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

Additional dependencies remain subject to their respective licensing terms. The upstream license files govern each dependency.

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

The dataset was used as the multi-drone thermal imagery source.

The Zenodo record identifies the MIT license but marks the hosted files as restricted. Any additional applicable access conditions must be respected.

### 4.2 Thermal Drone Detection Dataset — Not Augmented

- Authors: Mila Ivanković, Matko Stipičević, Sandra Stipetić, Nikolina Vuličević, Bruno Bilić and Tomislav Radišić
- Institution: University of Zagreb, Faculty of Transport and Traffic Sciences
- Year: 2025
- Version: v1
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- DOI: 10.5281/zenodo.15633051
- Dataset: https://zenodo.org/records/15633051
- License: https://creativecommons.org/licenses/by/4.0/

Citation:

Ivanković, M., Stipičević, M., Stipetić, S., Vuličević, N., Bilić, B., and Radišić, T. (2025). Thermal drone detection dataset - not augmented (Version v1). Zenodo. https://doi.org/10.5281/zenodo.15633051

The dataset was used as the single-drone thermal imagery source.

### 4.3 Dataset Preparation

The original dataset sources were processed and combined into a unified YOLO-format dataset for single-class thermal UAV detection.

The resulting dataset contains training, validation and testing splits.

The original datasets and the combined dataset are not redistributed through this repository.

## 5. Trained Model Weights

The custom-trained model weights are derived from Ultralytics YOLO26n.

The intended distribution license for the custom-trained model is GNU AGPL-3.0, subject to all applicable upstream licensing and dataset conditions.

## 6. Sample Assets

The sample image included in `assets/sample.jpg` originates from the Thermal Drone Detection Dataset — Not Augmented.

- Original filename: `DJI_0025_T_JPG.rf.db3e14d34e62d7d24fa09ffa143f4d26.jpg`
- Source: https://doi.org/10.5281/zenodo.15633051
- Dataset license: CC BY 4.0
- License reference: https://creativecommons.org/licenses/by/4.0/
- Creator attribution: See Section 4.2.
- Modifications: Filename changed to `sample.jpg`. Image content remains unchanged.
- SHA-256: `3646F775B2FD34ADDF4B62FB800DC6B0A99DBDE9C87DB9DC7B57374796F44297`

Image integrity was verified by comparing the SHA-256 hash against the original dataset image.

The temporary video used for local tracking verification is not distributed with this repository.

## 7. Project License

The original software developed for this project is licensed under the GNU Affero General Public License v3.0.

See LICENSE for the complete license text.

The project license does not override the applicable terms of third-party software, datasets or assets.
