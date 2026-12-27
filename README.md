# 3D-AE & 3D-Fold: Asymmetric 3D Weight Autoencoders for Low-Compute LLM Compression

Official implementation of **3D-AE** (cross-layer projection pairing) and **3D-Fold** (intra-layer paired row/column self-folding with 1-bit per-layer routing) for calibration-free, rotation-free 4-bit LLM weight compression with a transcendental-free **5.0 MACs/weight** SIMD/SIMT decoder.

## Key Results
- **Calibration-free & rotation-free:** Trains a tiny shared codec (`1,304` params for `3D-AE`, `2,608` params for `3D-Fold`) directly on weights via variance-normalized MSE—no calibration corpora, no online Hadamard activation transforms, and no per-layer lookup tables.
- **Emergent micro-incoherence & super-linear companding:** From unconstrained random initialization, the `4x4` decoder spontaneously converges across all seven LLMs to a near-orthogonal $\pm 0.5$ Walsh–Hadamard micro-rotation ($\|W_{\mathrm{dec}}-\mathrm{diag}(W_{\mathrm{dec}})\|_F/\|W_{\mathrm{dec}}\|_F \in [0.846, 0.878] \approx \sqrt{3/4} = 0.866$, $\kappa \in [1.02, 1.27]$) paired with strictly positive odd quadratic de-companding ($c_k > 0$ on `100%` of channels, approximating NF4 tail expansion in 1 FMA).
- **Seven open-weight LLMs (`0.5B–7.24B`, including `Mistral-7B-v0.1`):**
  - `+1.09–1.76 dB` weight SNR over `MXFP4` (`19.66–20.47 dB` vs. `18.57–18.76 dB`) and `+0.50–1.36 dB` over `GroupRTN`/`Hadamard` at `4.25 BPW` (`g=64`).
  - Best `C4` perplexity (`8.844`), best SNR (`20.07 dB`), and best Top-1 agreement (`89.94%`) on `Mistral-7B-v0.1` (`224` layers).
  - Retains `97.62%` of `FP16` accuracy across six zero-shot reasoning benchmarks (`ARC-Easy`, `ARC-Challenge`, `PIQA`, `WinoGrande`, `BoolQ`, `HellaSwag`), reaching `71.00%` on `Qwen2.5-3B` and recovering `+5.25%` (`-2.62` PPL) on fused-projection `Phi-3.5-mini-instruct`.
  - Tight 3-seed stability on `Qwen2.5-0.5B`: `19.69 ± 0.02 dB` SNR, `14.99 ± 0.14` WikiText-2 PPL (`3D-AE`); `19.74 ± 0.02 dB`, `14.94 ± 0.16` PPL (`3D-Fold-d4`).
- **Zero-shot cross-model transfer:** A frozen 1,304-param codec trained once on `Qwen2.5-0.5B` transfers zero-shot (`0` training steps) to unseen `1.1B–7.24B` architectures (`Qwen2.5-1.5B/3B`, `TinyLlama-1.1B`, `Phi-3.5-mini`, `Mistral-7B-v0.1`), beating `MXFP4` and `Hadamard` on `Mistral-7B-v0.1` (`5.217` Wiki2, `8.893` C4, `19.99 dB`).
- **Native SIMD/GPU decode kernels:** Byte-aligned `INT4`/`INT8` ARM NEON C++ and Apple Metal GPU kernels (`kernels/`) achieve `6.18x–8.03x` (NEON) and `10.99x–13.75x` (Metal) decode speedups over eager PyTorch within `<= 9.31e-10` max numerical error.

## Repository Structure
- `autoencoder_3d.py` — `WeightAutoencoder3D` (`3D-AE`), `PairedFoldAutoencoder3D` (`3D-Fold`), and 3D cube/self-folding utilities.
- `autoencoder.py`, `autoencoder_2d.py` — 1D block and 2D tile baseline autoencoders.
- `train.py` — Scale-normalized weight-only training and 1-bit/layer row-vs-column fold selection.
- `compress.py` — Offline encoding with 3-point clipping grid (`{1.0, 0.92, 0.84}`), byte-aligned nibble packing, and in-place verification.
- `infer.py` — Decoded weight placement and generation runner.
- `baselines.py` — `GroupRTN`, `MXFP8/6/4`, `Hadamard-INT4`, `AWQStyle`, `GPTQStyle`, and `ResidualVQ` baselines.
- `evaluate.py` — Strided `WikiText-2`/`C4` perplexity, forward logit KL, Top-1 agreement, and plotting utilities.
- `kernels/` — Native ARM NEON C++ (`decode_3d_cpu_neon.cpp`), Apple Metal (`decode_3d_metal.metal`), and CUDA (`decode_3d_cuda.cu`) decode kernels plus `benchmark_kernels.py`.
- `scripts/` — End-to-end reproduction drivers:
  - `scripts/run_arxiv_suite.py` — Multi-model `3D-AE` & `3D-Fold` perplexity/SNR benchmark suite.
  - `scripts/run_zeroshot_and_ppl_study.py` — Six-task `lm-eval`-style zero-shot reasoning & Gold-PPL study.
  - `scripts/run_tmlr_upgrade_study.py` — Six-model `GroupRTN`/`Hadamard` baselines, zero-shot cross-model codec transfer, and 3-seed stability.
  - `scripts/run_mistral7b_study.py` — Memory-safe `Mistral-7B-v0.1` (`7.24B`) benchmark and zero-shot transfer study.
  - `scripts/analyze_weight_structure.py` — Layer-wise kurtosis, channel-variance anisotropy, and routing-flip diagnosis across all 7 models.
  - `scripts/dump_qkvo_heatmaps.py` — Full-depth Q/K/V/O weight texture heatmap generator.
  - `scripts/make_submission_figures.py`, `scripts/make_bitpack_diagram.py` — Publication figure generators.
- `configs/` — JSON experiment specifications (`0.5B–7.24B`).
- `tests/` — Unit tests for the compression pipeline (`test_pipeline.py`) and native decode kernels (`test_kernels.py`).

## Quickstart & Reproduction

### 1. Environment Setup
```bash
pip install -r requirements.txt
# Optional: build native ARM NEON / Metal decode extensions on Apple Silicon
python3 setup_kernels.py build_ext --inplace
pytest -q
```

### 2. Offline Smoke Test (No Model Downloads)
```bash
python3 main.py --mode eval --dummy
```

### 3. Reproducing Paper Benchmarks
```bash
# Single-model full baseline & ablation comparison (Qwen2.5-0.5B)
python3 main.py --mode eval --config configs/reviewer_qwen0.5b.json

# Six-model 3D-AE and 3D-Fold suites (0.5B–3.8B)
python3 scripts/run_arxiv_suite.py --suite mac24
python3 scripts/run_arxiv_suite.py --suite self_fold

# Six-task zero-shot reasoning & perplexity impact study
python3 scripts/run_zeroshot_and_ppl_study.py --suite both --device mps

# Six-model GroupRTN/Hadamard baselines, zero-shot codec transfer, and 3-seed stability
python3 scripts/run_tmlr_upgrade_study.py --part all --device mps

# 7B-scale study on Mistral-7B-v0.1 (memory-safe for 24 GB unified RAM)
python3 scripts/run_mistral7b_study.py --device mps --epochs 12 --max-batches 16

# Weight-matrix kurtosis / anisotropy & Q/K/V/O texture heatmaps
python3 scripts/analyze_weight_structure.py
python3 scripts/dump_qkvo_heatmaps.py --suite mac24 --no-zoom

# Native ARM NEON & Apple Metal decode kernel microbenchmarks
python3 kernels/benchmark_kernels.py
```

## Author
Harsh Kumar

## License
Released under the [MIT License](LICENSE). All evaluated pretrained models and datasets remain subject to their respective open-source licenses.
