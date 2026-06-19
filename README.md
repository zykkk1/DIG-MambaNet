# DIG-MambaNet

Official code release for **DIG-MambaNet: A Dual-Path Interactive Guided Mamba Network for Medical Image Segmentation**.

DIG-MambaNet is an encoder-decoder segmentation network designed to combine local detail modeling and efficient long-range context modeling. It uses a dual-path complementary modeling block (DCM Block), cross-feature spatial interaction module (CSIM), source image guided module (SIGM), and inter-layer detail refinement fusion module (IDRFM).

## Highlights

- **DCM Block** combines CNN-based local texture extraction with Mamba-style global context modeling.
- **CSIM** adaptively fuses CNN and state-space features through spatial interaction.
- **SIGM** injects source-image high-frequency guidance to compensate for downsampling detail loss.
- **IDRFM** refines encoder-decoder fusion for better boundary recovery and feature alignment.

## Installation

Create a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The Mamba selective scan branch can use `mamba-ssm` when it is available in your environment. If it is not installed, the code falls back to a lightweight path in `model/blocks/dcm_block.py`, which is useful for smoke tests but not the recommended configuration for reproducing the paper experiments.

## Data

Datasets are not included in this repository. Download them from their official sources and arrange each dataset as follows:

```text
data/<dataset>/
  train/
    images/
    masks/
  test/
    images/
    masks/
```

The manuscript reports experiments on 2018DSB, ISIC2018, JSUAH-Cerebellum, and CVC-ClinicDB. Please follow each dataset's license and citation requirements.

## Training

Example command for 2018DSB:

```bash
python train.py --train_path ./data/2018DSB_prepared/train --test_path ./data/2018DSB_prepared/test --train_save DIGMamba
```

On some Windows Conda environments, PyTorch and image-processing packages may load duplicate OpenMP runtimes. If startup fails with `OMP: Error #15`, set `KMP_DUPLICATE_LIB_OK=TRUE` in your shell before running the command.

Training logs and best-checkpoint records are written to `./log/`, and checkpoints are written to `./snapshots/<train_save>/`.

## Inference

Place a trained checkpoint under `./snapshots/DIGMamba/DIGMamba.pth` or pass the checkpoint path explicitly:

```bash
python test.py --test_path ./data/2018DSB_prepared --pth_path ./snapshots/DIGMamba/DIGMamba.pth --save_dir ./results
```

Predictions are written to `./results/test/` by default.

## Evaluation

```bash
python eval.py --path ./data/2018DSB_prepared --testpath ./results
```

The evaluation script reports Dice, IoU, recall, precision, accuracy, and F1.

## Repository Notes

This repository is intended as a code-first public release. Training data, checkpoints, `wandb` runs, IDE settings, and local experiment outputs are excluded from git by `.gitignore`.

Some old helper scripts that depend on unavailable private modules, old model names, or optional image-conversion packages are kept under `tools/legacy/` for reference and are not part of the main reproduction workflow.

## Citation

If this code helps your research, please cite:

```bibtex
@article{zhu2026digmambanet,
  title   = {DIG-MambaNet: A Dual-Path Interactive Guided Mamba Network for Medical Image Segmentation},
  author  = {Zhu, Yongkang and Yu, Tianyue and Li, Hongmei and Shu, Xin},
  journal = {Journal of Imaging},
  year    = {2026}
}
```
