# 3D Object Classification with Maxout

This repository contains the implementation and experimental evaluation of modifications to 3D convolutional neural network architectures for object classification. The project was originally developed by Bordin Enrico and me as part of the Neural Networks and Deep Learning course at the University of Padova.

I revisited the project independently to improve its original implementation. This work included revisions to the ORION network architectures and dataset-handling code as well as improvements to the training notebook and checkpoint management. In particular, I revisited the ORION rotational-label assignment and the initialization of ORION models from pretrained VoxNet parameters and established a more controlled experimental setup.
 
The training experiments were mainly performed using Google Colab for the VoxNet architectures and the baseline ORION model on an NVIDIA Tesla T4 GPU.
I also implemented a local version of the training notebook for the Enhanced ORION V1 V2 and V3 models which used an AMD Radeon RX 7600 GPU.

The course exam included the preparation of a Machine Learning paper describing the project and its experimental results. The paper will be added at a later stage.

## Project Overview

3D object classification presents challenges related to the representation of geometric features and object orientation. This project investigates the use of Maxout activation units (introduced in [*Maxout Networks*](https://arxiv.org/abs/1302.4389) by Goodfellow et al. in 2013) as an alternative to ReLU in the [VoxNet](https://publications.ri.cmu.edu/voxnet-a-3d-convolutional-neural-network-for-real-time-object-recognition) architecture introduced by Maturana and Scherer in 2015 and the [ORION](https://arxiv.org/abs/1604.03351) architecture introduced by Sedaghat et al. in 2017 for voxel-based 3D object classification.

The models are trained and evaluated on voxel-grid representations of 3D objects obtained from the training and test splits of the ModelNet10 dataset.
The project considers baseline architectures and enhanced variants that implement Maxout units to investigate their effects on classification performance.

The experimental results indicate that the effects of Maxout depend on the architecture and model configuration. Improvements are more consistent in the larger network configurations. Comparisons between configurations with and without Maxout also suggest that this activation function can help exploit the benefits of larger models while mitigating their additional computational cost.

## Dataset

The project uses the ModelNet10 dataset, a collection of 3D CAD models belonging to ten object categories. The dataset includes predefined training and testing splits and the orientations of the models in this subset have been manually aligned.

The dataset, not included in the repository, can be downloaded from the [official ModelNet website](https://modelnet.cs.princeton.edu/download.html).

The training and evaluation notebooks use voxel-grid representations of the dataset. The original `.off` mesh files are converted into `.binvox` voxel grids using `Off_To_Binvox.py` which performs voxelization with the trimesh library.


## Repository Structure
```text
NeuralNetwork-DeepLearning/
│
├── legacy/
│   ├── Enhanced_OrionNet_class.py
│   ├── Enhanced_VoxNet_class.py
│   ├── MaxOut.py
│   ├── ModelNetDataset_class.py
│   └── ModelNet_train.ipynb
│
├── src/
│   ├── MaxOut.py
│   ├── Enhanced_VoxNet_class.py
│   ├── Enhanced_OrionNet_class.py
│   ├── ModelNetDataset_class.py
│   ├── Off_To_Binvox.py
│   └── Train_VoxNet_Orion.py
│
├── notebooks/
│   ├── ModelNet_train.ipynb
│   └── Evaluate_network.ipynb
│
├── notebooks_local/
│   ├── ModelNet_train_local.ipynb
│   └── Inference_Timing_local.ipynb
│
├── models/
│   ├── parameters/
│   └── losses_accuracies/
│
├── experiments/
│   └── [ORION experiment directories]
│
├── evaluations/
│   ├── [evaluation results and plots]
│   ├── evaluation_results.csv
│   └── inference_timing_results.csv
│
└── README.md
```
## Source Code

The `src/` directory contains the Python modules implementing model architectures, dataset handling and training-related utility functions.

- `Enhanced_VoxNet_class.py` — VoxNet architecture and its enhanced variants.
- `Enhanced_OrionNet_class.py` — ORION architecture and its enhanced variants.
- `ModelNetDataset_class.py` — Dataset class implementation.
- `Train_VoxNet_Orion.py` — Training functions and checkpoint-management utilities.
- `MaxOut.py` — Maxout implementation.
- `Off_To_Binvox.py` — Converts .off mesh files into .binvox voxel grids.

## Legacy Implementation

The VoxNet models were not retrained during the revision of the project. The `legacy/` directory preserves the original implementation used to train them during the initial project submission. It includes the original training notebook (`ModelNet_train.ipynb`) and the custom Python modules it used.

## Notebooks

The `notebooks/` directory contains the notebooks used with Google Colab:

- **`ModelNet_train.ipynb`** — Training notebook for the selected network architecture and variant.
- **`Evaluate_network.ipynb`** — Evaluation of trained models and analysis of their classification performance.

The Colab notebooks require the project files and dataset to be available in the corresponding Google Drive directories  accessed through Google Colab.

The `notebooks_local/` directory contains the corresponding local training notebook and a dedicated inference-time evaluation notebook:

- **`ModelNet_train_local.ipynb`** — Local training notebook.
- **`Inference_Timing_local.ipynb`** — Dedicated inference-time evaluation of the trained models.

The local notebooks were run using the locally synchronized copy of the project repository.

## Models and Experimental Results

The `models/` directory contains model checkpoints and training metrics from the original training runs.

- `parameters/` — Saved model parameters.
- `losses_accuracies/` — Saved training loss and accuracy data.

The `experiments/` directory contains the revised ORION training runs, including saved checkpoints, configuration files and training logs.

The `evaluations/` directory contains the results of model evaluations, including classification metrics, confusion matrices, weight-distribution plots and other generated visualizations.

The CSV files `evaluation_results.csv` and `inference_timing_results.csv` contain evaluation and inference-time results.

## Libraries used

The project uses the following Python libraries:

- [PyTorch](https://pytorch.org/) — Neural network implementation and training.
- [torchvision](https://docs.pytorch.org/vision/stable/index.html) — Image and tensor transformations and related utilities.
- [NumPy](https://numpy.org/) — Numerical operations.
- [Matplotlib](https://matplotlib.org/) — Plotting and visualizations.
- [Pandas](https://pandas.pydata.org/) — Data handling and CSV export.
- [scikit-learn](https://scikit-learn.org/) — Evaluation metrics and confusion matrices.
- [tqdm](https://tqdm.github.io/) — Progress bars.
- [trimesh](https://trimesh.org/) — 3D mesh processing and visualization.
- [torcheval](https://github.com/pytorch/torcheval) — Evaluation metrics (used in the legacy notebook).
