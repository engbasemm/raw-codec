# Paper 2: predeclared gate thresholds

Fixed on 5 December 2026, before any PASCAL RAW or NOD detection run (validation or test) of paper 2. Supervisor review of v1.2, N5:
"Fix the G1a and G1b thresholds in a dated commit before any PASCAL RAW validation detection run". This file changes only by a new
dated entry below; earlier entries are never edited.

## G1a (detection, primary) - fixed 5 Dec 2026 (author decision)

- **Claim tested:** the detector at the receiver, reading the decoded L1 (path R), keeps the accuracy of the same detector on
  uncompressed RAW.
- **Pass if:** mAP@0.5 (VOC, 11-point, as paper 1) of the path-R detector is **at most 1.0 point below** that of the
  uncompressed-RAW baseline, at the L1 rate that the path-R model itself reaches (its mean real-bitstream L1 bpp is reported beside
  the result; no rate cap is set in advance).
- **Models:** path R = `configs/rawjointgad_retinanet_pascal_charm.py` (charm entropy model, the author's choice); baseline =
  `configs/rawdet_baseline_retinanet_pascal.py` (same detector, no codec). Same data, crops, schedule, optimizer, seed 0. The
  checkerboard path-R model (`configs/rawjointgad_retinanet_pascal.py`) is reported too, as a secondary result; the gate is decided on
  the charm model.
- **Protocol:** last epoch (12), no checkpoint selection. Validation split (10 % of the official train list) for monitoring only;
  the gate is read once on the test split (PASCAL RAW official val list), then on the NOD Nikon D750 test split with the same rule.
  Paired bootstrap 95 % interval over test images reported beside the point difference; the gate uses the point difference.
- **Datasets:** PASCAL RAW (original NEFs), NOD (Nikon D750). Both must pass.

## G1b (rate) - NOT yet fixed

Depends on the noise limit, which the supervisor asked to re-check (review v1.2, N1; SIDD rerun in progress). It is fixed in a new
dated entry here before the reported (test-split) rate evaluation. G1b uses no detection run.
