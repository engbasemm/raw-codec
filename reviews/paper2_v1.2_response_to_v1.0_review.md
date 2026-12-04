# Paper 2 — response to the review of draft v1.0

**Draft reviewed:** v1.0 (4 December 2026, 5 pages). **This response comes with:** draft v1.2 (4 December 2026, 12 pages),
package `paper2_supervisor_package_v1.2.zip`. **Code and evidence:** private repository
https://github.com/engbasemm/raw-codec (tag `v1.2`; access on request).

Thank you for the review. It was written on draft v1.0. Draft v1.2, which comes with this note, already
handles some of the points. Each point below says what was done, what is running, and what is still open.
Status: **done**, **running** (queued on the machine), **planned**, or **decision** (needs the authors).

## Main issues

**1. L1 does not yet show that it helps L2.** Agreed. This is the decisive question.
- **Running:** row G, the same spatial L2 (same network, 20k steps, seed 0) with no L1 input. It is queued after the current
  GPU jobs and finishes in the night of 4–5 December. An earlier attempt diverged at step 8,200 because a scale overflowed
  before its clamp; this is fixed and tested.
- **Done:** every learned row is now reported against the floor *and* against simulcast (the same L1 beside the floor), with
  paired bootstrap 95 % intervals over files and per-file win counts (new Table 2). Row D against simulcast: +6.7 % at
  k = 0.25 [+5.5, +7.9], 46/46 files; +5.1 % at k = 0.5 [+3.4, +6.8], 37/46; −3.4 % at k = 0 and −3.6 % at k = 1.
  Your arithmetic from Table 1 agrees.
- **Planned (if row G matches row D):** condition L2 on L1's decoder features; train L1 for the residual rate (DLPR style).
  If L1 still does not help, we publish the honest version that you describe.

**2. G1 is infeasible.** Agreed.
- **Done:** the per-file bound is computed from each file's real bins and noise fit (Section 7, Table 3). At k ≤ 0.5 the
  largest possible saving is below 15 %. G1 was restated before any test run, and the change is disclosed in Section 5.
- **Running:** a check against clean references (SIDD-CC, about 150-frame means). On the first capture the fitted σ is within
  1 % of the true σ, but the noise is heavy-tailed (kurtosis 6.5). For a given variance the Gaussian has the largest entropy,
  so the Gaussian bound, ours and the estimate in the review alike, may be too high. The SIDD-CC download finishes tonight;
  then the limit is recomputed with the measured noise law.
- **Done (decided by the authors):** both forms. G1a, the primary gate, is detection on PASCAL RAW and NOD. G1b, the rate
  gate, is the fraction of the floor's excess over the noise limit that is closed, reported also against simulcast. The
  thresholds are still to be fixed, before any test run.

**3. Novelty over-stated, prior art missing.** Agreed.
- **Done:** contribution 1 now credits noise equalisation (Jähne & Schwarzbauer 2016) and noise-scaled quantisation in
  astronomy (Pence et al. 2009, 2010; Bernstein et al. 2010). It claims only the per-capture fit and the exact integer
  guarantee. The related work adds these, DLPR (CVPR 2021 and TPAMI), FLLIC, JPEG XS and CfL-STT, Choi & Bajić, feature
  coding (FCTM), AODRaw and RAWDet-7. The VCM/JPEG AI TODO is replaced. Every entry was checked against Crossref or the arXiv
  record, except two still marked "verify": Ballé et al. 2019 and the JPEG XS edition.

**4. The system model is inconsistent (path S versus path R).** Agreed.
- **Decided: path R.** The receiver runs detector stages 1–4 on the decoded F̂0, as in feature-coding split inference. The
  detection loss reaches the codec through it, and we report rate–accuracy curves over λ. Path S stays as the on-board use.
  Implemented and tested on CPU: in training the rounding passes the gradient straight through, so the detection loss
  trains the quantisation step, the stem and μZone; at inference the detector reads exactly the bitstream decoder's output.

**5. The guarantee is weaker than stated.**
- **Done (text):** the limitations section now says that a one-code difference in the decoder's L1 can break the bound
  silently, and that until L1 runs as an integer network the guarantee holds only on the same kind of device.
- **Planned:** integer networks for the L1 synthesis and all entropy parameters, and a cross-device decoding test (GPU encode,
  CPU decode) on every file, reported as part of the guarantee. The fit keeps a ≥ 0 (to be asserted in code). We will also
  look at the drop in noise near saturation.
- **Running:** an independent check of σ against SIDD-CC clean references.
- **Planned:** G4 as a quantitative test (bias and photon-transfer curves, post-ISP error and shadow lift, banding, train on
  decoded RAW), with subtractive dithering if bias appears.

**6. The development protocol is too thin.**
- **Done:** intervals and per-file wins (Table 2); the subset without camera-side quantisation reported separately in the
  text (34 files, nearly the same savings); the JPEG XL settings stated (lossless, effort 7, four planes tiled into one image,
  64 bytes of side information); the two floor sets explained (57 full files in the floor check against 46 validation crops).
- **Planned:** many crops or full frames per file, 3 seeds, a held-out split by maker, ISO strata.

**7. The detection data are too weak.**
- **Decided:** NOD, Nikon D750 set (Morawski et al. 2021; RAW-NOD annotations), is the second labelled dataset (mandatory
  gate G3), with three seeds. It has real 14-bit Bayer NEFs at night and three classes. We use all 400 test and 400 validation
  images and 1,888 of the 3,206 training images (fixed random subset, seed 0; 38 GB; download running). AODRaw was our first
  choice, but its RAW is only on Baidu/TeraBox (435 GB) and cannot be fetched by script; it stays an option.
- **Open:** whether the PASCAL RAW NEFs (Nikon D3200) use lossy compression will be checked as soon as the full archive is
  in (download running, about 110 GB left).

**8. Minor points.**
- The plane order: will be justified by an ablation (order G1, G2, R, B against R, G1, G2, B).
- A fixed-weight ablation of the uncertainty weights: planned.
- Title: kept for now. With path R the "for machines" claim is backed by rate–accuracy curves.

## Suggestions S1–S7

| | Status |
|---|---|
| S1 reframe against floor, simulcast and bound | done in the draft; final framing after row G |
| S2 make L1 earn its place | row G running; the two follow-ups planned |
| S3 baselines | first one done: JPEG-LS near-lossless after a variance-stabilising transform costs 20–24 % more than our floor at k = 0.25–1 (same crops, bound checked on every pixel); DLPR, JPEG XS, RAWIC planned |
| S4 deterministic decoding | planned |
| S5 G4 quantitative | planned |
| S6 data and statistics | intervals done; seeds, maker split, second detection set planned |
| S7 complexity | planned |

## Publication hygiene

The thesis will be cited, and the cover letter will say that the work extends it. The JointGAD description will be rewritten,
not reused. An ablation without μZone is planned. G2 will be written down before results. Valeo approval is noted.
