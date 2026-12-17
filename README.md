# CECS 456 Project 1: CIFAKE image detection

The completed experiment trains a custom CNN from scratch and evaluates it on clean, JPEG-compressed, and blurred CIFAKE test images. The ResNet-18 notebooks show the attempted transfer learning setup. The report does not use any unverified ResNet results.

## Reproduce the baseline

1. Download [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) and extract it into `archive/` in this folder. Check for `archive/train`, `archive/test`, and `REAL` and `FAKE` inside both.
2. Install Python, Jupyter or an `ipykernel`-enabled editor, [PyTorch and torchvision](https://pytorch.org/get-started/locally/), and the Python packages `numpy<2`, `pillow`, `scikit-learn`, and `matplotlib`. The saved local environment used Python 3.10, NumPy 1.26.4, Matplotlib 3.8.0, and scikit-learn 1.7.2. Install the CUDA build of PyTorch if you have a supported GPU.
3. Run `cifake_baseline_cnn.ipynb` from this folder to train. It uses a stratified 90/10 split with seed `0`, trains for five epochs, and saves the checkpoint with the highest validation F1 as `cifake_baseline_cnn.pt`. You can also use the included baseline checkpoint to skip training.
4. Run `python evaluate_cifake_baseline.py` in the same Python environment. It outputs `baseline_test_results.json`, including F1, ROC-AUC, confusion matrices, and examples of prediction changes. It uses all 20,000 test images under each condition, JPEG quality 50, and Gaussian blur radius 1.0 pixel. Setups that use different library versions or hardware may produce small numerical differences.

The course Demo CNN notebook served as a reference for the notebook structure and training workflow. CIFAKE was introduced by [Bird and Lotfi](https://arxiv.org/abs/2303.14126). The ResNet notebooks use [torchvision's pretrained ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
