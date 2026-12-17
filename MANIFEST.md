# Project index
- README.md gives reproducible commands for the paper and codec.
- refine-logs/ documents the ARIS experiment plan and tracker.
- manifest.json and results/sources.json identify the ten source models.
- fetch.py, codec.py, splat.py and render.py implement data access, compression, conversion and rendering.
- experiment.py, resolution.py and diagnose.py generate raw results.
- analyze.py, checks.py and figures.py regenerate tables, validation summaries and graphics.
- results/ includes ten primary CSVs, per-view diagnostics, format comparisons, capture tests, CPU timings, logs and measured summaries.
- paper/ contains the manuscript, figures, bibliography, CVPR template files and compiled PDF.


## Measurements and implementation

- experiment.py generates 10 CSV files, each with 19 conditions times 12 views. Each row records the object, Gaussian count, PLY bytes, partition, mode, nominal position bits, encoded bytes, secondary Zstd bytes, normalized position RMSE, block width standard deviation, zero-based view, PSNR, SSIM and masked PSNR. The attr control uses original positions. Zero byte fields on control rows mean no stream was produced.
- resolution.py writes 360 rows for views 2 and 7 at three resolutions. The 512 square entries repeat a subset of the primary experiment.
- diagnose.py writes 720 rows with source depth ordering, which needs the original model. Columns top10, median and p95 are geometry summaries repeated across views. This is a diagnostic, never a deployable decoding mode.
- analyze.py generates per-object PSNR and summary tables. checks.py prints the diagnostic means in the order PSNR, SSIM, ordinary PSNR at 512, worst-block error share, median diameter, 95th-percentile diameter. Geometry fields in the resolution summary are unused zeros.
- blocks.py writes 2,640 rows. Capacities 64, 128, 256, 512 and 1024 each have both partitions and uniform and pooled coding. The 480 records at 256 repeat primary settings. A separate 240 records marked matched use pooled 64-center blocks with a reduced offset budget and exactly the same bytes as the 256-center streams. verify_blocks.py re-encodes all 220 capacity-study streams and tests pairing and size. Table 3 and the gain plot can be regenerated from the TSV with `python -c "from plots import sweep; sweep()"`.
- formats.py writes 960 rows from two external formats and six 32-bit custom streams. baselines/package-lock.json specifies the Node dependencies.
- transfer.py writes 216 rows for three pre-compressed capture files. Reads are at full SH degree, with a finite mapping of infinite logits for the common input. Timing is excluded.
- hilbert_test.py checks small-grid Hilbert traversal, runs 360 equal-size evaluations at 24 bits and creates the first table of Supplement E. With results present, `python -c "import hilbert_test; hilbert_test.table()"` recreates this table without rendering.
- timing.py writes seven shuffled timed trials per method and object after a warm-up, for 420 rows. The study uses the ten DX.GL objects only.
- evidence.py generates the layout of the main table, supplementary metrics, contrasts, byte accounting, format and captured-content tables. mechanism.py recomputes squared step reductions and order interventions. The full-precision raw measurements are authoritative.
- figures.py runs render_figures.py, panels.py, plots.py, plaza_plot.py and angles.py. art.py defines shared vector drawing helpers. The three synthetic illustrations use fresh 1024-square renders of view 2. The errors are absolute per-channel differences averaged across RGB and clipped for display only. The Chair pipeline uses actual box members and four packed planes of block 25. Synthetic partition displays replace SH colors with repeated labels. Metrics use the decoded model attributes.
- GB07 reserves 32 bits per padded center for fixed 11/10/11, local, or pooled allocation in the custom format. The study uses codec.encode directly. This tag is separate from the CLI's 18, 24 and 30 bit experiments.
- GB01 is the default stream. GB02, GB03, GB04 and GB05 denote 64, 128, 512 and 1024 centers respectively. GB06 identifies the equal-byte 64-center variant. To test it run `python splat.py encode models/drill.ply equal.gb --capacity 64 --match-256`. Each header contains the four-byte tag, a little-endian uint32 count, the base precision byte and the allocation mode byte. Mode IDs are 0, 1, 2 for uniform, local and pooled. Binary32 minima then maxima for 56 attributes precede interleaved per-block low and high XYZ triplets. Position planes are MSB-first within each byte. Unpadded feature records follow the planes.
- The archived logs omit local compiler cache paths. Views use a fixed analytic orbit. The evaluation uses no training images.
