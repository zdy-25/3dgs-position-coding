# Experiment Plan | 2026-12-15
ARIS experiment-plan. Can a decoder recover a more useful position bit allocation from already transmitted bounding boxes? Primary claim C1 requires a positive mean paired PSNR change over uniform on the ten DX.GL objects at 24 bits with Morton order. C2 asks if redistributing across blocks matters beyond local axis allocation, and if partitioning changes that answer. Negative outcomes stay in the tables.
## Blocks
- B1. Equal bytes including padding, headers and nonposition channels. Measure PSNR and RGB SSIM relative to source splat renders, plus position RMSE, 12 deterministic orbit cameras per model at 512 square. No camera fit or stochastic training. Disclose that views are repeated measurements.
- B2. Cross Morton and longest-axis median grouping with uniform, local and pooled allocation at 18,24,30 nominal bits. Pair by model. The local variant isolates within-block allocation. A reversal under a strong grouping limits generality.
- B3. Attribute-only control with float positions. A high rate plateau can reflect a shared attribute floor. Inspect fixed-view error maps. Optional secondary compressed sizes and resolution check.
## Run order
Sanity first (decoding, actual sizes, scalar render check), then B1 and B2 streamed per object, then diagnostic figures. Budget under two GPU hours. Reject unequal bytes or corrupt streams. No foundation models, human ratings, or benchmark reconstruction claims.
