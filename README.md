# TE-STDF: Gradient-Guided Structural Pruning for Lightweight Video Enhancement

[![Conference](https://img.shields.io/badge/IEEE%20ICECS-2026-blue.svg)](https://github.com/Cmakii/TE-STDF)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](LICENSE)

Official PyTorch implementation of **"TE-STDF: Gradient-Guided Structural Pruning for Lightweight Video Enhancement"**, published at the **33rd IEEE International Conference on Electronics, Circuits and Systems (ICECS 2026)**.

> **Authors:** Luis Carlos Linares¹, Gilberto Kreisler¹², Daniel Palomino¹, Bruno Zatt¹, Attilio Fiandrotti², and Guilherme Corrêa¹  
> ¹ *Video Technology Research Group (ViTech), PPGC, CDTec – Federal University of Pelotas (UFPel), Brazil*  
> ² *EIDOS Lab – Computer Science Department – University of Turin (UniTo), Italy*  
> **Related Project:** See also [**L1-STDF**](https://github.com/Cmakii/L1-STDF) (SBCCI 2026), our $L_1$-norm structured filter pruning counterpart.

---

## 0. Background

Multi-Frame Video Quality Enhancement (MFVQE) networks such as **STDF** (*Spatio-Temporal Deformable Fusion*) effectively suppress HEVC compression artifacts by aligning neighboring frames with deformable convolutions, but their computational footprint remains prohibitive for lightweight and edge deployments.

**TE-STDF** introduces a **Taylor-Expansion gradient-guided structural pruning** pipeline tailored to STDF:

- **First-Order Taylor Importance ($|w \cdot \nabla_w \mathcal{L}|$):** Rather than relying purely on static weight magnitude, TE-STDF accumulates reconstruction-loss (MAE / $L_1$) gradients across the MFQEv2 training set (with no weight updates and zero test-set leakage) to rank filters by their direct impact on video enhancement loss.
- **Hardware-Friendly Structural Pruning:** Uses `Torch-Pruning` dependency graphs to remove entire convolutional channels symmetrically across the STDF U-Net skip connections and the Quality Enhancement CNN (`qenet`), while protecting `offset_mask` (deformable sampling geometry) and the final output layer.
- **Efficiency & Quality Gains (50% Pruning Ratio):** Achieves **68.27% fewer parameters** (`0.3645M → 0.1157M`), **66.4% fewer GFLOPs**, an average **+64.1% FPS speedup** (**+61.5%** at 1080p), and **39.0% lower energy consumption per frame** on an NVIDIA RTX A6000 GPU, while limiting the average ΔPSNR drop to only **-0.06 dB** (ΔSSIM loss of just **-0.0015**).

### Visual Quality Comparison (MFQEv2, HEVC QP37)

| Sequence | Ground Truth (RAW) | HEVC (QP37) | Original STDF | **TE-STDF (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **FourPeople** (720p) | ![FourPeople RAW](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/FourPeople_1280x720_600_RAW_crop.png) | ![FourPeople HEVC](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/FourPeople_1280x720_600_HEVC_crop.png) | ![FourPeople Original](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/FourPeople_1280x720_600_Original_crop.png) | ![FourPeople Pruned](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/FourPeople_1280x720_600_Pruned_crop.png) |
| **Johnny** (720p) | ![Johnny RAW](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/Johnny_1280x720_600_RAW_crop.png) | ![Johnny HEVC](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/Johnny_1280x720_600_HEVC_crop.png) | ![Johnny Original](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/Johnny_1280x720_600_Original_crop.png) | ![Johnny Pruned](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/Johnny_1280x720_600_Pruned_crop.png) |
| **KristenAndSara** (720p) | ![KristenAndSara RAW](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/KristenAndSara_1280x720_600_RAW_crop.png) | ![KristenAndSara HEVC](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/KristenAndSara_1280x720_600_HEVC_crop.png) | ![KristenAndSara Original](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/KristenAndSara_1280x720_600_Original_crop.png) | ![KristenAndSara Pruned](exp/Taylor_Ratio_0.5_finetuned/Crops_Paper/KristenAndSara_1280x720_600_Pruned_crop.png) |

---

## 1. Prerequisites

### 1.1. Environment

Create a Conda environment and install PyTorch (matching your CUDA version) and all required packages:

```bash
conda create -n te-stdf python=3.10 -y
conda activate te-stdf

git clone https://github.com/Cmakii/TE-STDF.git
cd TE-STDF

# Install PyTorch matching your CUDA version (see https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

### 1.2. Build DCNv2 (Deformable Convolution CUDA Extension)

Compile the Modulated Deformable Convolution CUDA extension (`ops/dcn/`) before running pruning, training, or evaluation:

```bash
cd ops/dcn
# Edit CUDA_HOME / CUDNN paths in build.sh if needed, or run setup.py directly:
python setup.py build_ext --inplace

# Verify the compiled extension
python simple_check.py
cd ../..
```

If `simple_check.py` finishes without errors, DCNv2 is properly compiled.

### 1.3. MFQEv2 Dataset

1. Download the **MFQEv2** dataset (108 training videos + 18 test videos compressed with HM 16.5 LDP at QP37). See the [original STDF repository](https://github.com/ryanxingql/stdf-pytorch) and [MFQEv2](https://github.com/ryanxingql/mfqev2.0) for dataset preparation instructions.
2. Update the dataset paths (`dataset.train.root`, `dataset.val`, and `dataset.test`) inside `option_R3_mfqev2_1G.yml`.
3. *(Required for gradient-guided pruning and fine-tuning)* Build the LMDB databases for the MFQEv2 training set:

```bash
python create_lmdb_mfqev2.py --opt_path option_R3_mfqev2_1G.yml
```

This creates the training LMDBs and links `./data/MFQEv2`.

---

## 2. Gradient-Guided Pruning & Fine-Tuning

Pre-trained checkpoints for both the **Original STDF** baseline and the fine-tuned **TE-STDF (50% pruning ratio)** model are included in `exp/`. To reproduce the full Taylor-expansion pruning and fine-tuning pipeline from scratch, follow the steps below.

### 2.1. Pre-trained STDF Baseline

The baseline STDF-R3 checkpoint (MFQEv2 HEVC QP37) is located at:

```text
exp/STDF_Original/ckp_290000.pt
```

### 2.2. Apply Taylor-Expansion Structural Pruning

Run `prune_stdf_taylor.py` to accumulate first-order Taylor gradients on the MFQEv2 training set and structurally prune the least important filters:

```bash
python prune_stdf_taylor.py \
    --opt_path option_R3_mfqev2_1G.yml \
    --checkpoint exp/STDF_Original/ckp_290000.pt \
    --ratio 0.5 \
    --output model_taylor_pruned_0.5.pth
```

> **Tip:** You can optionally pass `--num_batches N` to limit gradient accumulation to `N` training batches for faster experimentation (by default, gradients are accumulated over the full training loader).

### 2.3. Fine-Tune the Pruned Model

Fine-tune the pruned TE-STDF model on MFQEv2 using `TrainFineTuning.py`:

```bash
python TrainFineTuning.py \
    --opt_path option_R3_mfqev2_1G.yml \
    --pruned_model model_taylor_pruned_0.5.pth
```

Checkpoints are saved every `interval_val` iterations in `exp/<exp_name>_finetune/` in two formats:
- `ckp_<iter>.pt` — state dict, optimizer, and iteration metadata.
- `ckp_<iter>_full.pth` — full pruned PyTorch model (architecture + weights) ready for evaluation.

*(To train the unpruned STDF baseline from scratch instead, run `python train.py --opt_path option_R3_mfqev2_1G.yml`.)*

---

## 3. Evaluation & Benchmarks

All evaluation scripts default to the included pre-trained checkpoints:
- **Baseline:** `exp/STDF_Original/ckp_290000.pt`
- **TE-STDF (50% pruned & fine-tuned, 405k iterations):** `exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth`

### 3.1. Evaluate TE-STDF on MFQEv2 (PSNR, Detailed FLOPs, Parameters)

Evaluate the pruned model across the 18 MFQEv2 test sequences and compute detailed per-resolution GFLOPs (accounting for `Conv2d`, `ConvTranspose2d`, `ModulatedDeformConv` interpolation/masking ops, and activations):

```bash
python testPruned.py
```

### 3.2. GPU Throughput (FPS) & Energy Telemetry Benchmark

Compare the Original STDF baseline against TE-STDF for FPS, energy consumption per frame (Joules), GPU SM clock, power usage (via NVIDIA NVML), GFLOPs, and PSNR:

```bash
python testPruned_Energy_Consumption.py
```

### 3.3. Extract Visual Comparison Frames

Generate frame-by-frame visual comparisons (`RAW`, `HEVC`, `Original`, `Pruned`):

```bash
python test_save_frames.py
```

### 3.4. Test on a Single Video & Measure Per-Video FPS

Update `raw_yuv_path`, `lq_yuv_path`, and resolution parameters in the script, then run:

```bash
# Single-video PSNR evaluation
python test_one_video.py

# Single-video latency, FPS, and peak GPU memory comparison (Original vs. TE-STDF)
python test_one_video_fps.py
```

---

## 4. Results

All results below match the published IEEE ICECS 2026 paper, evaluating **Original STDF-R3** (`exp/STDF_Original/ckp_290000.pt`) against **TE-STDF** (`exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth`, 50% pruning ratio) on the **MFQEv2** dataset (HEVC HM 16.5 LDP, QP37), with hardware telemetry measured on an **NVIDIA RTX A6000 GPU**.

### Pruning Ratio Sweep (Table I — 200k Fine-Tuning Iterations)

| Pruning Ratio | 0.2 | 0.3 | 0.4 | **0.5 (Selected)** | 0.6 | 0.7 | 0.8 | 0.9 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSNR (dB)** | 32.46 | 32.43 | 32.38 | **32.31** | 32.21 | 32.08 | 31.98 | 31.88 |
| **Param. Reduction (%)** | 33.9% | 47.1% | 58.8% | **68.3%** | 78.7% | 86.0% | 91.8% | 96.1% |

### Model Size & Computational Cost (Table II)

| Metric / Resolution | Original STDF | **TE-STDF (Ours)** | Reduction |
| :--- | :---: | :---: | :---: |
| **Parameters (M)** | `0.3645` | **`0.1157`** | **-68.27%** |
| **GFLOPs @ 416×240** | `50.40` | **`16.94`** | **-66.4%** |
| **GFLOPs @ 832×480** | `201.61` | **`67.75`** | **-66.4%** |
| **GFLOPs @ 1280×720** | `465.24` | **`156.34`** | **-66.4%** |
| **GFLOPs @ 1920×1080** | `1046.80` | **`351.77`** | **-66.4%** |
| **GFLOPs @ 2560×1600** | `2067.76` | **`694.86`** | **-66.4%** |

### Quality Enhancement Performance — MFQEv2, HEVC QP37 (Table III)

| Resolution | STDF ΔPSNR (dB) | **TE-STDF ΔPSNR (dB)** | Diff | STDF ΔSSIM (×10⁻²) | **TE-STDF ΔSSIM (×10⁻²)** | Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2560×1600** | +0.930 | **+0.840** | -0.090 | +1.55 | **+1.42** | -0.13 |
| **1920×1080** | +0.675 | **+0.625** | -0.050 | +1.31 | **+1.21** | -0.10 |
| **1280×720** | +0.927 | **+0.871** | -0.055 | +1.02 | **+0.96** | -0.06 |
| **832×480** | +0.673 | **+0.613** | -0.060 | +1.58 | **+1.39** | -0.19 |
| **416×240** | +0.816 | **+0.752** | -0.064 | +1.76 | **+1.53** | -0.23 |
| **Average** | **+0.776** | **+0.716** | **-0.060** | **+1.45** | **+1.30** | **-0.15** |

### Hardware-Level Inference Speed & Energy Savings — NVIDIA RTX A6000 (Table IV)

| Resolution | STDF FPS | **TE-STDF FPS** | FPS Gain | STDF Energy (J/frame) | **TE-STDF Energy (J/frame)** | Energy Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **416×240** | 213.87 | **356.06** | **+66.5%** | 1.39 | **0.83** | **-40.1%** |
| **832×480** | 57.49 | **95.93** | **+66.9%** | 5.36 | **3.25** | **-39.3%** |
| **1280×720** | 25.41 | **41.62** | **+63.8%** | 11.61 | **7.14** | **-38.5%** |
| **1920×1080** | 11.23 | **18.13** | **+61.5%** | 26.82 | **16.39** | **-38.9%** |
| **2560×1600** | 5.63 | **9.10** | **+61.7%** | 52.92 | **32.72** | **-38.2%** |
| **Average** | — | — | **+64.1%** | — | — | **-39.0%** |

### Included Pre-trained Checkpoints

| Model | Pruning Method | Channel Pruning Ratio | Fine-Tuning Iters | Checkpoint Path |
| :--- | :---: | :---: | :---: | :--- |
| **Original STDF-R3** | None (Baseline) | 0% | 290,000 | `exp/STDF_Original/ckp_290000.pt` |
| **TE-STDF (Ours)** | Taylor-Expansion (Gradient-Guided) | 50% | 405,000 | `exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth` |

---

## 5. Repository Structure

```text
TE-STDF/
├── dataset/                             # MFQEv2 & Vimeo-90K data loaders
├── exp/
│   ├── STDF_Original/
│   │   └── ckp_290000.pt                # Pre-trained baseline STDF-R3 checkpoint
│   └── Taylor_Ratio_0.5_finetuned/
│       ├── ckp_405000.pt                # Fine-tuned TE-STDF state dict
│       ├── ckp_405000_full.pth          # Fine-tuned TE-STDF full pruned model
│       └── Crops_Paper/                 # Visual comparison crops from the paper
├── ops/dcn/                             # Modulated Deformable Convolution (DCNv2) CUDA ops
├── utils/                               # Metrics (PSNR), YUV/LMDB I/O, schedulers, helpers
├── net_stdf.py                          # STDF + PlainCNN (MFVQE) architecture
├── option_R3_mfqev2_1G.yml              # Training/testing YAML configuration
├── create_lmdb_mfqev2.py                # LMDB builder for MFQEv2 training set
├── prune_stdf_taylor.py                 # Gradient-guided Taylor-expansion pruning script
├── TrainFineTuning.py                   # Fine-tuning script for pruned models
├── train.py                             # Original STDF training script
├── test.py                              # Original STDF evaluation script
├── testPruned.py                        # Pruned model evaluation (PSNR, detailed FLOPs, Params)
├── testPruned_Energy_Consumption.py     # NVML energy, FPS, FLOPs, and PSNR benchmark
├── test_save_frames.py                  # Evaluation with visual comparison frame export
├── test_one_video.py                    # Single-video enhancement evaluation
├── test_one_video_fps.py                # Single-video FPS & memory benchmark
├── requirements.txt
└── LICENSE
```

---

## 6. Citation

If you find this work or code useful in your research, please cite our paper:

```bibtex
@inproceedings{linares2026testdf,
  title     = {{TE-STDF}: Gradient-Guided Structural Pruning for Lightweight Video Enhancement},
  author    = {Linares, Luis Carlos and Kreisler, Gilberto and Palomino, Daniel and Zatt, Bruno and Fiandrotti, Attilio and Corr{\^e}a, Guilherme},
  booktitle = {2026 IEEE 33rd International Conference on Electronics, Circuits and Systems (ICECS)},
  year      = {2026}
}
```

Please also consider citing our companion paper ([L1-STDF](https://github.com/Cmakii/L1-STDF)) and the original STDF paper:

```bibtex
@inproceedings{deng2020stdf,
  title     = {Spatio-Temporal Deformable Convolution for Compressed Video Quality Enhancement},
  author    = {Deng, Jianing and Wang, Li and Pu, Shiliang and Zhuo, Cheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2020}
}
```

---

## 7. Acknowledgements & License

This work was developed by the **Video Technology Research Group (ViTech, UFPel)** in collaboration with **EIDOS Lab (University of Turin)**.

This repository builds upon the PyTorch implementation of STDF ([ryanxingql/stdf-pytorch](https://github.com/ryanxingql/stdf-pytorch)) and uses [Torch-Pruning](https://github.com/VainF/Torch-Pruning) for dependency-aware structural pruning. Original STDF components also derive from [BasicSR](https://github.com/xinntao/BasicSR) and [DCNv2](https://github.com/CharlesShang/DCNv2).

This project is released under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
