# FashionMNIST Classification with PyTorch Lightning

Homework 2: image classification on the FashionMNIST dataset using PyTorch Lightning.

## Contents
- **`FashionMNISTDataModule`** — data loading, preprocessing (`ToTensor`, normalization with dataset mean/std), deterministic train/val/test split, dataloaders.
- **`FashionMNISTModel`** (LightningModule) — `training_step` / `validation_step` / `test_step`, metrics **F1 (macro)** and **ROC AUC** from TorchMetrics, per-epoch logging of losses and metrics.
- **Training** via `Trainer` with **EarlyStopping** (monitors `val_f1`) and **ModelCheckpoint**; logs are visualized with **TensorBoard**.

## How to run
1. Install dependencies: `pip install -r requirements.txt`
2. Run all cells of `fashion_mnist_lightning.ipynb` top to bottom.
3. (Optional) Open TensorBoard to inspect training curves: the notebook contains a `%tensorboard` cell with `--logdir tb_logs`.

## Reproducibility
- Global seed: `pl.seed_everything(42, workers=True)`
- Train/val split uses a fixed `torch.Generator().manual_seed(42)`
- `Trainer(deterministic=True)`

## Design decisions
- **Architecture:** a small CNN with 3 conv blocks (Conv → BatchNorm → ReLU → MaxPool) is sufficient for 28×28 images: convolutions capture local textures, the classifier head does the final separation. BatchNorm speeds up convergence, Dropout fights overfitting.
- **Transforms:** `ToTensor` + normalization by the FashionMNIST mean/std — inputs are centered around zero, which stabilizes training.
- **Split:** 55k train / 5k val taken from the train set; the test set stays untouched until the final evaluation.
- **Optimizer:** AdamW (adaptive step + weight decay) with CosineAnnealingLR — smooth learning-rate decay improves final quality.
- **Metrics:** F1 macro (all 10 classes are equally important; macro honestly reveals per-class failures), ROC AUC computed on softmax probabilities.
- **EarlyStopping** monitors `val_f1` (mode="max") — the target metric rather than the loss.

## Results (example)
- Test F1 Score: ~0.90–0.92
- Test ROC AUC: ~0.99

*(Insert your final metrics here after running the notebook.)*
