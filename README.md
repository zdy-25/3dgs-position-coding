# How Spatial Partitioning Changes the Value of Bit Allocation in 3D Gaussian Splatting

[Paper with supplementary results](paper/main.pdf) · [Main paper](paper/main-only.pdf) · [Measurements](results/) · [Experiment tracker](refine-logs/EXPERIMENT_TRACKER.md)

How much can a 3D Gaussian splatting codec gain by sharing position bits across blocks? This study fixes the number of Gaussians, their decoded appearance and the complete stream length for each input at a given rate. The encoder and decoder infer integer widths from the same stored bounding boxes.

![From a 3D Gaussian model to packed position planes and decoded attributes](assets/pipeline.png)

## Key result

The table compares pooled allocation to within-block allocation on ten synthetic objects. Values are mean changes in source-render PSNR across 12 views per object.

| Position bits | Morton | KD | Morton gain minus KD gain |
| ---: | ---: | ---: | ---: |
| 18 | +1.339 dB | +0.133 dB | +1.206 dB |
| 24 | +0.960 dB | +0.155 dB | +0.805 dB |
| 30 | +0.366 dB | −0.040 dB | +0.406 dB |

The difference in gains is positive on all ten main objects at each of these rates. Only six show a positive difference at 32 bits. In a separate re-quantization test on three captured models, pooling hurts both partitions on the outdoor Plaza scene. All image comparisons use checkpoint renders as references. There is no evaluation against photographs.

This project used the [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) Codex workflow for planning, writing and review. The [experiment plan](refine-logs/EXPERIMENT_PLAN.md) and tracker distinguish the primary comparison from follow-up experiments. The paper and its supplement can be read and compiled offline.

## Set up

Tested on Windows, Python 3.12.10, an AMD Radeon RX 9070 XT (OpenCL gfx1201) and TeX Live 2026. Use a Python environment with OpenCL drivers for rendering. The codec itself only requires NumPy and plyfile. Primary measurements used single-threaded OpenBLAS per worker, and three worker processes. Use a fresh directory if preserving the distributed results.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS="1"
python fetch.py
```

The [DX.GL collection](https://huggingface.co/datasets/dxgl/multiview-datasets) provides ten public CC0 degree-three splats originally fit with Splatfacto. The included manifest comes from its dataset repository. The script downloads only PLYs (about 100 MB total) to models/ and checks results/sources.json. No token is required. No model training is needed. Hardware and math-library differences can change floating-point results. The renderer prefers gfx1201 when present and otherwise selects the OpenCL device with most compute units.

## Encode and decode a model

```powershell
python splat.py encode models/drill.ply drill.gb --partition kd --mode pooled --bits 24
python splat.py decode drill.gb restored.ply
```

The expected compressed length is 2,243,498 bytes. The decoder restores a standard degree-three PLY in block order with zero normals. The input must have the 3DGS fields in codec.py. The encoder keeps all 48 SH channels. Bit widths are computed from serialized bounds. Use the reference arithmetic when porting to other languages. GB01 is a research format and is not a PlayCanvas file.

## Reproduce measurements and figures

```powershell
python experiment.py
python resolution.py
python diagnose.py
python blocks.py
python hilbert_test.py
npm ci --prefix baselines --ignore-scripts --no-audit --no-fund
python formats.py
python transfer.py
python timing.py
python analyze.py
python evidence.py
python mechanism.py
python checks.py
python verify_blocks.py
python figures.py
```

Recreating all results uses Git, Node.js (tested with 24.16), npm and the OpenCL setup above. The external conversion uses [Splat Transform](https://github.com/playcanvas/splat-transform) 3.13.1 and its locked dependencies. The [three SPZ samples](https://github.com/adityagit94/3D-Gaussian-Splat-Renderer-and-Viewer/tree/da667d5d033966a554b1f62e029354ba305aad4b/public/models) are from Aditya Prakash Singh's viewer. transfer.py checks out that revision in a new tmp/real-source directory and records the input digests. Horse and Plaza depict the same statue. Regenerating measurements replaces the corresponding result files. No pretrained models or dependency trees ship in this archive.

For an offline build, use the included figures, LaTeX tables and bibliography directly. After the PLY and capture inputs are available, regenerate the extended tables with `python evidence.py`, `python mechanism.py` and `python -c "import timing; timing.table()"`. The last command reads recorded CPU timings. Running timing.py directly generates new timings.

For a smoke test run `python experiment.py drill`. The figure scripts render the visual examples independently and cache intermediate arrays in tmp/. The published figure PDFs already accompany the TeX files. No GPU or downloads are needed to recompute per-object PSNR with `python analyze.py` or the main comparison with `python -c "import evidence; evidence.contrasts()"` using the included CSVs. checks.py additionally requires the source models. It tests round trips, sizes, quantization bounds, degenerate axes and the resolution rerun.

[Project index](MANIFEST.md) describes the output files, all nine figures and the byte layout of each stream.

## Build the manuscript

```powershell
Set-Location paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

For the nine-page version with references and no supplement, repeat the above with main-only in place of main. The style and bibliography files are from the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/tree/CVPR2026-v1%28latex%29). The [ARIS project](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) supplied the Codex planning and writing workflows. See the [experiment tracker](refine-logs/EXPERIMENT_TRACKER.md) for the scope of each test.
