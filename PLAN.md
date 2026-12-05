# Paper 2 · task-aware RAW compression with a recoverable RAW (plan, draft 1, 3 Dec 2026)

Status: design draft. Nothing here is a result. The run plan (`PREDECLARED.md`) is written only after the author has agreed to
this design, and before any run.

## 1. The author's condition (3 Dec 2026)

> The RAW must stay near lossless, or in a way that an ISP can easily recover any error.

The condition is made testable as a **per-pixel error bound tied to the sensor noise**:

    |x̂ - x| <= δ(x) = k · σ(x)      for every pixel, with σ(x) the measured noise standard deviation at level x

- `k = 0` is lossless.
- `k < 1` means every coding error is below the noise already in the capture, so an ISP denoiser that handles the sensor noise
  also absorbs the coding error. This is "an ISP can easily recover any error", stated as a bound that is checked on every pixel.
- A plain L∞ bound in DN (`δ` constant, as in JPEG-LS near-lossless) is reported as well, because that is the standard form.

The bound is enforced by construction (§2), not hoped for: the decoder output is checked per pixel and the fraction outside the
bound must be exactly 0.

## 2. Design: a two-layer bitstream

| Layer | What it carries | Who uses it |
|---|---|---|
| L1, task layer | A learned latent at a low rate (CompressAI hyperprior / Cheng2020-attention family) on the μ-companded RAW | The detector reads L1 directly (or its decoded image); trained with rate + detection loss |
| L2, residual layer | The residual `x - decode(L1)`, quantised with a step that guarantees the bound `δ(x)`, entropy-coded losslessly with a learned context model | The ISP / storage: L1 + L2 reconstructs the RAW within the bound |

- **Where μZone enters.** Uniform quantisation in the μ-companded domain gives an error that grows with the signal level, roughly
  like shot noise. So the compander sets the residual quantiser's step so that it follows `σ(x)`. This is the link to paper 1
  and the reason a 7-parameter compander matters here: it decides how many bits the bound costs.
- **Bounded by construction.** Quantising the residual with step `2δ+1` in DN (or the level-dependent step) bounds the L∞ error;
  this is the lossy-plus-residual scheme of near-lossless learned coding (e.g. DLPR), applied to RAW with a noise-shaped bound.
- **The question the paper answers.** At a fixed bound (`k` = 0, 0.25, 0.5, 1), how many bits does the full RAW cost, and how many
  bits does the machine need (L1 only) to detect as well as from the full RAW?

## 2a. Agreed design: RAW-JointGAD (author, 4 Dec 2026)

JointGAD's concept (thesis Ch. 4: the codec compresses the stem output F0 of the perception encoder, heads read the encoder
features on board, losses balanced by learned uncertainties) carried to sensor RAW with the near-lossless condition:

- Input: Bayer RAW unified to canonical RGGB, 4 planes. Front end: muZone (paper 1).
- Shared encoder: ResNet-50; **the stem output F0 is the L1 latent** (no separate analysis transform).
- **Rate gradient reaches the stem and muZone only**; stages 1-4 are task-only (as JointGAD, plus muZone).
- Entropy model for L1: hyperprior + **checkerboard context** (two-pass, parallel decoding); real rANS bitstreams (author's port).
- Receiver: attention synthesis g_s -> 4-plane RAW x_hat (not RGB); distortion in noise units.
- L2: learned residual coder for d = q(x) - q(x_hat) under the noise-shaped quantiser, planes in CFA order G1 -> G2 -> R, B, each
  conditioned on x_hat, sigma(x_hat) and the planes already decoded; bound |x - x_rec| <= k sigma(x) by construction (k = 0 lossless).
- Detector: **RetinaNet-R50 in mmdet** (paper 1's stack), path S (on board, from the encoder of x) and path R (from x_hat).
- Loss: uncertainty-weighted {L_det, R_L1 + lambda D_noise, R_L2}.
- Data: codec pre-training on raw.pixls.us CC0 (no labels); joint training and test on the **full PASCAL RAW NEF set**
  (~4,259 files, ~90 GB; needs ~50 GB freed on the SSD under the data-map tiering).
- Baselines: decoupled codec (the L1-only run) + detector; floor; JPEG-LS / JPEG XL; without muZone; L2 without CFA ordering;
  RGB route (ISP + HEVC).
- New against JointGAD: RAW in and out; the guaranteed L2 layer; muZone sets the quantisation domain; CFA-ordered L2; real bitstreams.
- JointGAD is under a Valeo filing and under review (NCAA-D-25-00269R3): P2 cites it; Valeo is informed before P2 is submitted.

## 2a-1. Order of work and the NOD decision (author, 4 Dec 2026)

PASCAL RAW first; NOD (~150-250 GB, form-gated) only if PASCAL shows the idea works. Decision rule, fixed now:
- **Stop / rethink** if G1 fails: learned L1+L2 is not at least 15 % below the floor (noise-bounded indices + JPEG XL) at every k
  on the held-out cameras (raw.pixls.us test split) and on PASCAL.
- **Download NOD** if G1 passes AND on PASCAL the joint model keeps detection (path S) at parity with the uncompressed-RAW detector
  at an L1 rate below the floor's rate at k = 1. NOD then gives the second camera pair and the low-light case (G3).
- **Decide after** the first complete PASCAL run (L1 + L2 + detection, one seed); no extra runs to rescue a failed gate.

## 2b. Implementation (4 Dec 2026, development; no result yet)

| Piece | File | Env |
|---|---|---|
| Pack RAW to canonical RGGB planes + noise fit + split (seed 0, by file 80/10/10; crops for train/val, full planes for test) | `tools/pack_raw.py` | paper2 venv |
| L1 model: the port's MeanScaleHyperprior, 4-plane in/out (`RawMSH`); fixed mu-law compander (mu = 0 linear) | `rawcodec/model.py`, `port.py` | openmmlab |
| Data: Bayer-correct flips (mirror the mosaic, shift one pixel, re-pack) | `rawcodec/data.py` | openmmlab |
| Training: bpp + lambda * mean(((x_hat - x) / sigma(x))^2) (distortion in noise units); last checkpoint used | `rawcodec/train.py` | openmmlab |
| Launcher: paper 1's machine lock and thermal watchdog (imported from protocol.py) | `tools/run_job.py` | openmmlab |
| L1 eval: real rANS bitstreams, tiled 512, decoded RAW saved | `rawcodec/eval_l1.py` | openmmlab |
| L2 eval: index residual d = q(x) - q(x_L1) under the floor's quantiser (bound by construction, asserted per pixel), vs the floor on the same files | `tools/eval_l2.py` | paper2 venv |

| Checkerboard context (two rANS streams, anchors / non-anchors; decoder bit-exact, tested) | `rawcodec/ckbd.py` (`--model ckbd`) | openmmlab |
| Noise-shaped quantiser shared by L2 (identical to floor_check.bins in 480 tested cases) | `rawcodec/bounds.py`, `tools/test_bounds.py` | both |
| Learned L2: discretised Laplacian per pixel, planes G1 -> G2 -> R -> B, conditioned on decoded L1, bin width, k, earlier planes; rANS with bypass for out-of-table values (exact in tests, real bits within ~1 % of the estimate) | `rawcodec/l2.py` | openmmlab |
| L2 training on a frozen L1 (k drawn from {0, .25, .5, 1}) / real-bitstream eval vs the floor on the same files | `rawcodec/train_l2.py`, `rawcodec/eval_l2_learned.py` | openmmlab |

Night of 4 Dec (queued, machine lock, validation split only): `l1_lin_l0.05_s0` (MSH, lambda 0.05: L1 at ~0.1 bpp with errors
~7 sigma, too coarse a predictor for L2) -> `ckbd_l2.0_s0` (checkerboard, lambda 2.0, 100k) -> eval_l1 + eval_l2 (JPEG XL L2) for both
-> `l2_on_ckbd_l2.0_s0_s0` (learned L2, 20k) -> eval_l2_learned. Logs: `logs/overnight_4dec*.log`, `runs/jobs.log`.

Smoke test (300 iterations, 2 files; pipeline check, not a result): the chain runs end to end and the bound holds; with a generic
coder (JPEG XL) on the residual, L1 + L2 is above the floor. Next piece: a learned conditional coder for L2 (per-pixel discrete
distribution of d with mean / scale predicted from the decoded L1 and the noise level; DLPR-style), coded with the port's rANS.

Night of 4 Dec, outcome (validation: one 256x256 packed crop per file, 46 files; real bitstreams, bound asserted; bpp per sensor
pixel; sources `runs/*/eval_val/l2_summary.txt`, `runs/l2_on_ckbd_l2.0_s0_s0/eval_val/l2_learned.txt`). G1 FAILS for every variant:

| k | floor | L1 lin 0.05 + JPEG XL | ckbd 2.0 + JPEG XL | ckbd 2.0 + learned L2 (no spatial context) |
|---|---|---|---|---|
| 0 | 6.519 | 7.100 | 7.605 | 7.456 |
| 0.25 | 3.340 | 3.397 | 3.892 | 3.760 |
| 0.5 | 2.393 | 2.473 | 2.983 | 2.910 |
| 1 | 1.553 | 1.672 | 2.226 | 2.245 |

Reading: the ckbd L1 costs 0.79 bpp and its L2 still needs 6.66 bpp at k = 0, more than JPEG XL on the indices alone: the
first learned L2 saw no decoded neighbours in its own plane. Fix (4 Dec morning, `l2.L2Spatial`, `--arch spatial`): each plane in
4 passes over its 2x2 phases, later passes see decoded neighbours; tested exact (odd sizes, bypass, empty phases). Control
`--no-l1` (no L1: d = plain bin index) measures what L1 adds. Queued (author approved): `tools/queue_l2_spatial_4dec.sh` ->
`l2sp_on_l1_lin_l0.05_s0_s0` then `l2sp_nol1_s0`, 20k each (~55 min each) + eval. Log `logs/queue_l2_spatial_4dec.log`.
Also 4 Dec: PASCAL part aa overshot by 1.8 MB and the downloader looped 03:07-09:04; the first 10 GiB matched the purl md5, the tail
was cut; the downloader now checks every part's md5 (purl) and backs off.

## 3a. Correction (3 Dec, evening): no true Bayer data on disk

- PASCAL RAW `png/` is NOT a mosaic: the four 2x2 phases have the same mean (e.g. 481.7 / 481.3 / 482.3 / 481.7), so it is a
  binned single-channel image of the 12-bit data. `original/demosaic*` are 8-bit RGB(A).
- LOD `RAW_dark` is demosaiced, resized 16-bit RGB; paper 1's noise fit gives sigma ~0.04-0.05 of full scale in green (sigma / x
  0.2-0.5), so a k·sigma bound on these files would be loose and the floor check would mislead.
- The dataset zips on the SSD (`06_Datasets/`) hold the same PNGs. `00Train-raws.zip` (16,089 `.raw`, 3840x2088x16 bit, 2023)
  has unknown provenance: not used unless the author confirms it is public / not employer data.
- So the floor check waits for real sensor RAW with a known CFA (candidates: PASCAL RAW original NEF, NOD (two cameras), RAOD
  (automotive Sony IMX490, HDR), RAWDet-7). SSD free space is ~48 GB: download a subset first.

## 3b. Development sample (3 Dec, night): raw.pixls.us, CC0
- `/media/PortableHDD/06_Datasets/rawpixls_cc0_sample/`: 510 files, one per camera model (9.5 GB cap), CC0 only, sha256-checked,
  `MANIFEST.json` (`tools/fetch_rawpixls.py`, seed 0). Real Bayer mosaics from DSLRs, mirrorless, phones, action cameras, drones,
  Raspberry Pi: the four CFA layouts and 10-16 bit. Single test shots (no labels): for the codec, the noise model and the CFA study,
  not for detection.
- Some files are already camera-quantised (lossy NEF / ARW); `cfa_survey.py` flags them (code density < 0.5). They are reported
  apart, because a "near-lossless" bound on them is measured against already-quantised data.
- After the download, `tools/after_rawpixls.sh` writes `evidence/cfa_survey_rawpixls.*` and `evidence/floor_check_rawpixls.*` (60 files).
- MIT-Adobe FiveK DNG (research licence) is the scene-level alternative; it downloads at ~30 KB/s from here, so it is not used now.

## 3. Data (checked on disk, 3 Dec)

| Dataset | As stored here | Note |
|---|---|---|
| LOD | 2,229 three-channel 16-bit PNG, 800×1200, full 16-bit granularity | Demosaiced and resized linear RAW, not the sensor mosaic; the paper says so |
| PASCAL RAW | 4,259 single-channel PNG, 400×600, values up to ~4,000 (12-bit) | A Bayer mosaic: the true coding case. Also demosaiced folders (normal, low, over-exposed) |

The noise model `σ(x)` per channel comes from the measurement already made for paper 1 (`evidence/` noise analysis, 200 LOD training
frames), re-measured on training frames only.

## 4. Comparisons (all with real bitstreams, written and decoded; no entropy estimates)

- Lossless: PNG, JPEG XL lossless, FFV1 (ffmpeg), and the learned codec at `k = 0`.
- Near-lossless: JPEG-LS (CharLS) with `δ` in DN; JPEG XL at the bound-meeting quality (checked per pixel).
- Same codec without the compander (linear input), to isolate μZone.
- Image-quality-only learned codec (rate + distortion, no detection loss), to isolate the task term.
- RGB route: a fixed ISP then JPEG / HEVC at the same total rate, for the machine-rate question.
- Prior RAW-domain work: ρ-Vision (TPAMI 2024) as the closest RAW-codec-plus-detector method.

Metrics: bpp (total and L1), L∞ error in DN and in noise units, fraction of pixels outside the bound (must be 0), PSNR on RAW,
PSNR / SSIM after a fixed ISP, detection mAP@0.5 from L1 and from L1+L2, BD-rate (machine rate at equal mAP), encode and decode
time.

## 5. Protocol (paper 1's, unchanged)

Seeds set explicitly (3 at least, 5 for the main contrasts); last epoch reported; design choices on a fold of the training set,
never the test set; one recipe for every method except the part under test; families and Holm correction declared in
`PREDECLARED.md` before the runs; every number written into `evidence/` by a script. Training through `paper_tools/protocol.py`,
one job at a time.

## 6. Constraints

- Codec (author's decision, 3 Dec 2026): the author's own ported CompressAI 1.1.5 in `WoodScapeGit/omnidet/models/compressAI`,
  loaded read-only by `rawcodec/port.py` (openmmlab env, Python 3.8: the compiled rANS coder matches; IPython stubbed; nothing
  installed or copied). The RAW models subclass its classes (4-plane input/output) in this folder.
  At publication: the released code must not include the JointGAD / FPDA parts (e.g. `ImprovedFPDA`; Valeo filings on JointGAD,
  FPDA and "Content-Aware Dynamic Compression", 2025ID02084) unless Valeo clears them; the CompressAI-derived parts are Apache-2.0.
- Nothing from VxLab. Public datasets only.
- CompressAI is not installed in the `openmmlab` env: installing it needs the author's approval (CLAUDE.md rule 4). JPEG-LS (CharLS)
  and JPEG XL tools are not installed either; ffmpeg is.

## 6b. Related work found (search of 3 Dec 2026; to be read in full before PREDECLARED.md)

| Line of work | Closest papers | What they lack for our question |
|---|---|---|
| Learned near-lossless coding, L∞ bound | DLPR (Bai et al., CVPR 2021 / TPAMI, arXiv 2209.04847): lossy layer + residual quantised with bin 2τ+1 | sRGB images; constant τ, not tied to sensor noise; no task layer |
| Learned RAW coding | ρ-Vision RIC (Li et al., TPAMI 2024); RawNIND (arXiv 2501.08924); Raw-JPEG Adapter (arXiv 2509.19624); RealCamNet (ACM MM 2024) | Lossy or lossless, no per-pixel bound; ρ-Vision's detector is not on a scalable layer |
| Scalable coding for machines and humans | Choi & Bajić (TIP 2022); base-layer efficiency (arXiv 2307.02430); VVC+M (arXiv 2305.10453) | sRGB; the human layer is lossy, not bounded; not RAW |
| Noise-level quantisation of RAW | IEEE TIP 2022 quadratic steps vs shot noise (~50 % saving vs lossless; citation to confirm); astronomy CCD work (astro-ph/0208386) | Hand-designed, no learning, no machine task |
| Industrial RAW codec | JPEG XS 2nd edition, CFA/Bayer mode (ISO/IEC 21122), automotive, visually lossless up to ~10:1 | Visually lossless, not bounded per pixel; no task layer. Must be a baseline |

No paper found combining all three: a per-pixel error bound in noise units on RAW, a learned codec, and a machine layer.
Baselines added: JPEG XS (CFA mode) and DLPR on RAW. Floor to measure first: noise-bounded uniform quantisation + a standard
lossless coder (no learning); the learned layers must beat it.

## 7. Open decisions for the author

1. `k` values for the bound (proposed 0, 0.25, 0.5, 1) and whether a fixed L∞ in DN is reported beside them.
2. Whether L1 detection is read from the latent (no decoding on the receiver) or from the decoded L1 image. Proposed: both, the
   decoded image as the main row (a standard detector, comparable with paper 1).
3. Settled 3 Dec: the author's own CompressAI port (no install); imagecodecs (JPEG-LS, JPEG XL) installed in ~/venvs/paper2.

4 Dec, 10:15: PASCAL download bug. fetch_pascal_window.sh streamed each part into tar while downloading; the feeder's log lines
went into the archive pipe, tar exited at once ("not in gzip format"), and the feeder deleted the md5-verified part aa (10 GB).
No NEF was extracted. Replaced by `tools/fetch_pascal_full.sh`: download + md5 all 14 parts (~146 GB on the SSD, 458 GB free),
then one extraction pass with logs to files; parts are deleted only after tar exits 0 and >= 4,259 NEFs exist (else FAILED, parts
kept). Part aa is being fetched again (~2.3 h); total ~1.5 days at ~1.2 MB/s. Log: logs/fetch_pascal_full.log. The annotations
(4,259 XML) are already on disk: PASCAL_RAW_NEF_part_aa/PASCALRAW/annotations (3 Dec partial extraction; keep that folder).

4 Dec, 10:20: RAW-JointGAD v0 code (development, no result): `rawcodec/jointgad.py` (MuZone4 = paper 1's 7-scalar core on the 4
planes; LatentCodec = F0 / learned step, hyperprior + checkerboard, attention synthesis with the port's Cheng-2020 blocks -> 4
planes; sigma_map; rate_bpp), `rawdet/models.py` (mmdet: RawJointGADResNet, 4-plane stem from ImageNet as (R, G/2, G/2, B), must
use frozen_stages=-1; RawJointGADRetinaNet: uncertainty-weighted det + (R + lambda D_noise) + aux). `tools/test_jointgad.py`: 8/8
pass on CPU (per-plane MuZone4; deterministic latent bitstreams, |y_hat - y| <= 0.5; finite loss; codec loss reaches codec + stem +
MuZone4 and not stages 1-4; detection loss reaches stem + stages and not the codec). Not yet: path R (detection on x_hat), the
PASCAL NEF dataset class (packed crops + boxes / 2 + noise metadata; crop, never resize), the codec pre-training stage on
raw.pixls.us (stem + MuZone4 + codec, rate-distortion only), lambda choice.

4 Dec, 11:45: PASCAL RAW NEF loader (development, no result). `rawdet/pascal.py`: read_planes (rawpy, no demosaic, canonical RGGB
with the offset kept), parse_voc, map_boxes (600x400 annotation frame -> packed planes through a MEASURED mapping), Bayer-correct
flip and crop with boxes, mmdet PascalRawNEF dataset + LoadNEFPlanes + RawRandomCropFlip (never resizes). Splits: paper 1's
official train.txt (2,129: 90 % train / 10 % val, seed 0) and val.txt (2,130) as test. Classes car, person, bicycle.
`tools/index_pascal.py` (index with noise fits), `tools/calib_pascal_boxes.py` (registration of the downscaled NEF against the
600x400 JPEG; self-test recovers a known mapping within 0.01 px). Geometry: D3200 visible 6034 x 4012, camera JPEG 6016 x 4000,
annotations 600 x 400. `tools/test_pascal_loader.py`: 9/9 pass on the raw.pixls.us D3200 NEF. `tools/after_pascal_download.sh`
waits for the download's DONE, then runs the index and the calibration (log: logs/after_pascal_download.log).
Run A (spatial L2 on the cheap L1, 20k): real bitstreams on 46 val crops: k 0 -4.8 %, k 0.25 +4.2 %, k 0.5 +1.7 %, k 1 -9.4 % vs
the floor (first learned version below the floor anywhere; G1 needs >= +15 % at every k). Run B (no L1) running.

4 Dec, 12:10: run B (l2sp_nol1_s0) diverged at step 8200 (NaN: exp(log_s) overflowed before the clamp; fixed in l2.Head, clamp
before exp); stopped. Before that, at step 5000, its val estimate was far above run A's (k0 9.74 vs ~6.99): L1 carries the
information the first pass of each plane lacks (indication only, unfinished run). rawcodec/train_jointgad_codec.py: stage-1 RD
pre-training of MuZone4 + stem + latent codec (smoke 300 steps OK). Queued (author approved): tools/queue_4dec_afternoon.sh:
l2sp_on_l1_lin_l0.05_50k_s0 (50k) + eval, then jgcodec_l0.05_s0 (50k). Log: logs/queue_4dec_afternoon.log.

4 Dec, 13:10: stage 2 prepared (no run): configs/rawjointgad_retinanet_pascal.py (RetinaNet-R50 + RawJointGADResNet + codec loss
with uncertainties; PascalRawNEF train/val/test; crops 512 packed for training, full frame for test, never resized; VOC mAP@0.5
11-point; 12 epochs, decay 8 and 11, AdamW 1e-4 = design choice to check on val), tools/convert_stage1.py (stage-1 codec ->
load_from; coder tables dropped, rebuilt by update()), tools/test_joint_config.py: 5/5 pass on CPU (config builds; 159 stage-1
tensors load with no mismatch; one train step on the real NEF pipeline; inference). LoadNEFPlanes now sets scale_factor (1, 1).

4 Dec, 13:40: rawcodec/l1_any.py: one L1 loader for msh / ckbd / JointGAD codec (CodecPath); eval_l1 and train_l2 use it, so the
stage-1 JointGAD codec goes through the same real-bitstream L1 + L2 + floor comparison as the other L1s. Checked on CPU: old
and new code paths give identical bytes (1112 = 1112); the JointGAD smoke checkpoint codes and decodes real bitstreams.
Constraint for the paper: GPU and CPU runs of the same L1 give slightly different rANS byte counts (up to 8 bytes per file on
the val crops), i.e. the entropy parameters are not bit-identical across devices; encoder and decoder must run on the same
device type (known issue of learned entropy coders; integer-arithmetic inference would remove it). State it; do not mix devices.

4 Dec, 15:10: two diagnostics on the validation crops (development only).
- tools/l2_breakdown.py (row D, CPU, real rANS bytes per plane x pass; runs/l2sp_on_l1_lin_l0.05_s0_s0/breakdown_val.json): even
  pass 4 (all 4-neighbours decoded) costs close to the order-0 entropy of d (k0 G1 7.05 vs 7.32; k1 1.62 vs 1.67). The residual
  is mostly sensor noise; context can predict little of it.
- tools/noise_bound.py (evidence/noise_bound_val.json): entropy of the noise-shaped index of round(mu + N(0, sigma^2)) with the
  clean value known (mu ~ x proxy, the capture's own noise fit). On the 34 files with code density >= 0.5, the largest saving any
  coder could make against the JPEG XL floor is about +4.7 % (k0), +7.7 % (k0.25), +10.9 % (k0.5), +17.0 % (k1). Row D already
  reaches +4.2 % / +1.7 % at k0.25 / k0.5. Caveat: the fit over-estimates sigma on some files (floor below the "bound" on 5/34
  dense files at k0, row D on 7/34), so the bound is approximate.
- Consequence: gate G1 (>= 15 % below the floor at every k) is not reachable under the noise model for k <= 0.5 by any coder.
  Decision needed from the author/supervisors (gates are theirs): restate G1 relative to the noise headroom, move the claim to
  the task layer + guarantee, or change the operating points. Until then: no new L2 capacity runs.
4 Dec 15:40: author chose framing (b). Draft updated: noise-limit section (Table, Fig. noise_limit), G1 revised to a detection gate on PASCAL RAW (margin/rate TODO for supervisors), L2 frozen (no more capacity runs).

4 Dec 16:18: SIDD-CC RAW subset download started (author approved): tools/fetch_sidd_cc.py -> /media/PortableHDD/06_Datasets/SIDD_CC_raw_subset (115 instances x 1 noisy/clean pair + metadata, 12.05 GB, sha256-verified per file; log logs/fetch_sidd_cc.log). Use: true noise vs clean reference (mean of ~150 frames) to tighten the noise limit. No detection labels; not for training.
4 Dec 16:31: second PASCAL stream (tools/fetch_pascal_reverse.sh, parts from an backwards) running: Stanford limits ~1.2 MB/s per connection; two streams ~2.2 MB/s. SIDD (Hugging Face) slow on the server side (~85 KB/s at 16:28), independent of our streams. tools/noise_sidd.py ready (Gaussian and measured-noise limits vs the floor); first instance: sigma fit within 1 % of the true sigma, noise kurtosis 6.5, neighbour corr 0.06; the Gaussian 'limit' over-estimates the limit (max saving +7..10 % with the measured noise law vs ~+1 % Gaussian, 1 file only).

4 Dec, 19:30: supervisor review of draft 1 (5-page version, 16:17) received: reviews/supervisor_review_2026-12-04_on_draft1.pdf.
Key asks: L2-without-L1 ablation (decisive), report against simulcast (L1 + floor), per-file bound (done: Table 2), deterministic
decoding (integer L1 synthesis/entropy params) or "same device" guarantee, cite Jähne / Pence / Bernstein / Choi & Bajić / FCM,
GAT+JPEG-LS/JPEG XL baselines, second detection set mandatory, 3 seeds + bootstrap, G4 quantitative. Triage pending author.
PASCAL curls hung 19:10-19:20 (no --speed-limit); killed by PID, both resumed.
4 Dec, 19:40: queued tools/queue_nol1_control.sh (author approved): l2sp_nol1_r2_s0, the L2-without-L1 control, after queue_after_jgcodec. Log: logs/queue_nol1_control.log.
4 Dec, 20:15: review response: reviews/response_to_review_2026-12-04.md. Draft: simulcast + bootstrap table (tab:devstats), prior art
(Jähne, Pence, Bernstein, Choi & Bajić, FCTM, DLPR CVPR, FLLIC, JPEG XS, AODRaw, RAWDet-7; metadata checked), contribution 1 narrowed,
determinism limitation, next steps per review. tools/gat_baseline.py -> evidence/gat_baseline_val.json: VST + JPEG-LS NEAR is
20-24 % above the floor at k>0 (floor is strong). Package rebuilt.
4 Dec, 20:25: AUTHOR DECISIONS on the review: (1) path R: receiver-side detector (stages 1-4 on the decoded F0_hat), detection
loss reaches the codec through it, rate-accuracy curves; path S stays as the on-board use. (2) Second labelled dataset: AODRaw.
(3) Gates: both, detection gate primary (G1a) + rate gate = fraction of the floor's excess over the noise limit closed (G1b).
(4) Draft goes to the supervisors only after row G (L2 without L1) and the full SIDD run.
4 Dec, 20:45: versioning (author): reviewed draft = v1.0; current = v1.1. Package manuscript/paper2_supervisor_package_v1.1.zip
(draft PDF, response .md + .pdf, sources); response reviews/paper2_v1.1_response_to_v1.0_review.md (PDF via
reviews/make_response_pdf.py); review stored as reviews/paper2_v1.0_review.pdf. Copies on SSD 02_Academic/PHDWork. Not sent yet
(waits for row G + SIDD).
4 Dec, 21:00: git repo created locally (branch main, tags v1.1, v1.2), remote to be git@github.com:engbasemm/raw-codec.git (private). Draft and response -> v1.2 with the repo link; package manuscript/paper2_supervisor_package_v1.2.zip (v1.1 package removed; v1.1 stays as git tag).
4 Dec, 21:40: path R implemented (rawcodec/jointgad.py f0_hat; rawdet/models.py path='R' default; config path='R'); tools/test_jointgad.py 13/13 PASS incl. gradient routing for both paths and decoder equality; tools/test_joint_config.py ALL PASS. Fig. 3 redrawn for path R. LOD checked: its RAW PNGs are demosaiced 3-channel 1200x800, not sensor data -> unusable for the codec.
4 Dec, 20:05: NOD (author's link): RAW/Nikon.zip 59.6 GB, Sony.zip 86 GB. Subset by rule under 40 GB via HTTP Range (tools/remote_zip.py, CRC-checked): Nikon D750, all test (400) + val (400) + 1,888 of 3,206 train (random.Random(0)), 38.0 GB -> /media/PortableHDD/06_Datasets/NOD_Nikon_subset (SUBSET.json, names.txt, annotations from github RAW-NOD). First NEF: 14-bit RGGB, black 600, white 16383. Log logs/fetch_nod_nikon.log, ~1 MB/s.
4 Dec, 20:20: AUTHOR DECISION: G3 = NOD Nikon D750 set (replaces AODRaw; AODRaw kept as option). Draft + response updated.
4 Dec, 20:20: tools/sidd_morning.sh scheduled (author approved): runs noise_sidd.py at 08:00 on 5 Dec on the complete SIDD-CC scenes by then -> evidence/noise_sidd.json; log logs/sidd_morning.log.
4 Dec, 22:58: row F evaluated (runs/l2sp_on_jgcodec_l0.05_s0_s0/eval_val): learned L2 on the JointGAD codec L1, real bitstreams
-21.6 / -21.9 / -32.5 / -56.9 % vs the floor (k = 0 / 0.25 / 0.5 / 1). Its real bits are 10-34 % above its training estimate (rows
D/E: within ~3 %); forward and decoded L1 are identical (checked), suspect: large L1 outliers coded in rANS's escape path. Open.
4 Dec, 23:00: NOD code: rawdet/nod.py, tools/index_nod.py, tools/calib_nod_boxes.py (box mapping measured against the NEF's
embedded 3936x2624 JPEG; val images only), tools/test_nod_loader.py. floor_check: imagecodecs optional (the PASCAL waiter's index
step runs in the openmmlab env and would have failed).
4 Dec, 23:20: AUTHOR APPROVED: row H = rawcodec/l2f.py (fractional mean, Gaussian/Laplace mixture, the known noise as an input;
tools/test_l2f.py ALL PASS; smoke train + real-bitstream eval pass) queued after row G (tools/queue_l2f_after_g.sh). Mode switch
(per file: learned L2 / JPEG XL residual / simulcast) from row E's measured bitstreams: +2.1 / +4.8 / +2.5 / -2.3 % vs the floor,
+3.4 / +7.2 / +5.9 / +3.1 % vs simulcast. AUTHOR REQUEST: evaluate autoregressive + JointGAD + self-attention -> notes/
architecture_options.md (use cases U1-U4, methods M0-M9, decision rules fixed before results) and an entropy-model screening on
the frozen JointGAD front (rawcodec/screen_entropy.py; hyper, ckbd, charm, charm_attn, ar; causality tested), queued after row H
(tools/queue_screen_entropy.sh).
4 Dec, 23:55: NOD box frame (val images only; evidence/nod/). Facts: NOD boxes are clipped to 3936x2624 (= the camera JPEG size);
the NEF and NOD's own rawpy JPEGs (Nikon_rawpy.zip, 30 fetched) are 3968x2640; raw_new and rawpy_new boxes are identical.
(1) registration against the embedded camera JPEG: scale 0.97-0.99, offsets ~(58, 32) varying per image (lens correction), spread
26x65 px -> refused by the 2 px rule (calib_val30.json). (2) box-edge score on rawpy JPEGs: too weak (2 % contrast;
calib_edges_val30.json). (3) COCO Faster R-CNN on rawpy JPEGs, 95 matched boxes in 25 images (calib_detector_val30.json): centre
shift (+20.2, +6.9) px, CI [13.7, 26.3] x [2.6, 17.4]; centred crop (16, 8) inside, (0, 0) outside; the x shift falls with x
(-13 px per 1000 px, CI [-20, -6]), i.e. a scale ~0.987 as the camera-JPEG mapping, not a pure crop. Median |residual| ~28-30 px
under both models (detector/annotation noise): not decisive. OPEN, author's call: camera-JPEG mapping (per image or median) vs
centred crop; or ask the NOD authors.

### 5 Dec 2026, 01:30 · row G in; NOD per-image box mapping started
- Row G (no L1): −18.0 / −18.2 / −23.4 / −38.3 % vs the floor. Row D better on 46/46 files at every k, gap 13–29 points (CIs exclude 0).
  Decision rule 3: L1 helps L2 → layered design kept, M9 a candidate. Macros `gapDG*` in make_numbers.py.
- NOD box frame, author's decision: per-image camera-JPEG mapping. `tools/calib_nod_perimage.py` (one start from the val30 median,
  D = 8 then D = 4, ~7 s/image; matches the 9-start fits within 0.3 px on 4 of 5 checks and beats it on DSC_0586). Images with
  score < 0.5 or > 60 px from the median are flagged and use the median. Loader (`rawdet/pascal.py`) uses `images[stem]` when `use`.
  `tools/queue_nod_calib.sh` follows the download (reindex + calibrate every 30 min, final pass after the download exits);
  output `evidence/nod/calib_perimage.json`, log `logs/queue_nod_calib.log`.
- NOD noise fit (5 Dec 01:50): black + 1 block rule gave degenerate fits on 231/1098 night frames (ISO 12800; D750 not clipped at
  black, min 284). NOD index now selects blocks above sensor min + 1 (`noise_lo`); agrees with the old rule where it was healthy
  (~10 % in sigma). Degenerate left: 23/1116; open. Matters for the noise-normalised distortion in joint training on NOD.
- NOD read noise (5 Dec 02:20): the last 23 degenerate images (63 planes) had a plausible slope but the intercept at the clamp.
  `index_nod.fill_read_noise`: b = median healthy b at the same ISO and plane (nearest ISO otherwise), a refit with b fixed;
  ISO read from the embedded EXIF. 0 planes unmeasured on 1188 images. a scales with ISO (1.3 @ 360, 11.6 @ 6400, 22.7 @ 12800).

### 5 Dec 2026, 02:40 · row H adopted (decision rule 2), M0 scripted
- Row H real bitstreams vs floor: −3.5 / +6.2 / +6.3 / +3.3 % (k = 0 / 0.25 / 0.5 / 1); beats row D at every k (CIs exclude 0).
- Row H + M0 switch: +2.5 / +6.2 / +6.3 / +3.7 % vs floor; +3.7 / +8.5 / +9.6 / +8.8 % vs simulcast. Macros swMH*, gapHD*.
- The M0 numbers for row E were ad hoc before; now produced by make_numbers.py (same values).
- Next: entropy-model screening (running), then a longer row H (50k, like E) as a candidate only after the screening; ask first.
- 5 Dec 03:00 (author approved): row I = row H at 50k (row E's settings), `tools/queue_l2f_50k.sh`, after the screening.
  Macros devI*, stI*, swMI*, gapIE* (I vs E) are \TODO until it finishes.
- 5 Dec 03:20 (author approved): stage-2 joint training on PASCAL RAW, `tools/queue_stage2_pascal.sh` → runs/stage2_pascal_R_l0.05_s0.
  Waits for row I and PASCAL's DONE; then index, box calibration (train split vs data/PASCAL_RAW/png, `--ext .png`; stops if the
  spread > 2 px), stage-1 conversion (done: 159 tensors), 12 epochs, val every epoch, seed 0, via run_job. Test split untouched.
  Not yet queued: the matching baseline (same config without the codec loss), needed for gate G1a; ask the author.
  GPU order: screening → row I → stage 2. PASCAL download: 14 parts, two streams, ~6 parts left at 01:40.
- 5 Dec 02:10 screening (10k): ckbd 0.313, charm 0.318, charm_attn 0.348, hyper 0.505, ar 0.250 bpp (val estimates). Rule 1 → ckbd,
  but not converged (charm falling fastest). `tools/queue_screen_60k.sh`: ckbd, charm, ar at 60k (~50 min) after row I.

### 5 Dec 2026, 05:30 · row I and the 60k screening in; recommendation written (notes/architecture_options.md §6)
- Row I + M0: +3.0 / +7.0 / +7.6 / +6.5 % vs floor; +4.2 / +9.4 / +10.8 / +11.4 % vs simulcast; 90 / 88 / 66 / 33 % of the noise limit.
- Screening at 60k: charm 0.204 < ckbd 0.221 (−7.4 %) > ar 0.196. Reverses the 10k ranking. Rule 1 → charm.
- Open for the author: (1) stage 1 again with charm before stage 2, or stage 2 with the current checkerboard codec as queued;
  (2) the detector baseline for G1a.
- 5 Dec 05:20: NOD download stalled at 1641/2688 since 03:35 (one throttled Drive connection, ~2.5 KB/s); restarted under tools/fetch_watchdog.sh (restarts after 20 min without progress; resumable via CRC skip).
- 5 Dec 05:45: restart did not help (new connection also ~3 KB/s: Drive throttles the file). Watchdog now restarts only on exit (STALL off). NOD val/test complete (400/400); train ~840 of 1888 on disk.

### 5 Dec 2026, 06:15 · SIDD noise check done (115 captures, 5 cameras; started early at 05:40, CPU only)
- First run crashed on a dark capture (no 8x8 block above black + 1; SIDD records values below black). noise_sidd.py: same
  fallback as NOD when the codec's fit finds no block (2 captures), per-capture failures recorded (0).
- sigma_fit / sigma_true median 0.98 (p10 0.68, p90 1.12).
- Max saving vs floor, measured noise law: +5.3 / +10.6 / +13.5 / +17.0 %. The Table tab:limit method: +6.2 / +11.6 / +15.2 / +20.6 %
  → overstates the room by 0.8–3.6 points (our capture shares are conservative). Gaussian with true sigma: about half.
- Draft: the one-capture sentence and its TODO replaced by macros sidd* (make_numbers.py). Builds (13 pages).
- 5 Dec 06:15: the whole internet line is at ~15 KB/s (eno1 rx; ping fine, no local consumer): PASCAL streams 1–2 KB/s, NOD 3 KB/s.
  Likely the provider's throttle (quota?). Left: PASCAL ~56 GB (af rest, ag–aj, ak), NOD train ~15 GB. Stage 2 waits for PASCAL.
  Needs the author: line speed / quota, or download elsewhere and copy to /media/PortableHDD/06_Datasets.

5 Dec 2026, 08:53: author: "yes, retrain stage 1 with charm now". rawcodec/jointgad.py LatentCodec gains context='charm' (channel
groups 8/8/16/32, checkerboard inside each, group g reads the decoded groups < g; same layers as screen_entropy's charm), with real
compress/decompress (2 streams per group + z). Old checkerboard checkpoints load unchanged. Tests: tools/test_charm_codec.py
(causality, decode = forward F0_hat, bytes track the estimate as for ckbd, old checkpoint loads) and tools/test_jointgad.py charm
(gradient routing, path R) all pass. Stage 2 config: configs/rawjointgad_retinanet_pascal_charm.py (smoke checkpoint: all 204
tensors load). tools/queue_stage2_pascal.sh stopped (it was waiting for PASCAL) and replaced by tools/queue_charm_stage1_stage2.sh:
runs/jgcodec_charm_l0.05_s0 (50k steps, same settings as jgcodec_l0.05_s0 except --context; ~3 h) -> eval_l1 on val -> wait for
PASCAL -> index, calibration -> stage2_pascal_R_charm_l0.05_s0. Log: logs/queue_charm_stage1_stage2.log.

5 Dec 2026, 09:55: author: "yes, queue the G1a baseline after stage 2". rawdet/models.py: backbone use_codec=False = the same
detector on uncompressed RAW (MuZone4 + 4-plane stem, stages on F0, path S, loss = detection only). configs/rawdet_baseline_retinanet_pascal.py:
identical data/schedule/seed/ImageNet init, no codec, no uncertainty weighting (one term), no stage-1 checkpoint. tools/test_jointgad.py
section 6 (both contexts): PASS. tools/queue_g1a_baseline.sh (log logs/queue_g1a_baseline.log) waits for queue_charm_stage1_stage2,
then trains runs/baseline_pascal_raw_s0 (12 epochs, val every epoch). Test split not evaluated.

5 Dec 2026, 12:25: charm stage 1 done (runs/jgcodec_charm_l0.05_s0, 11:45) + eval_l1 on val (real bitstreams). Against the checkerboard
stage 1 (jgcodec_l0.05_s0), same settings: L1 bytes +3.3 % in total (229,900 -> 237,412 B; per-file geometric mean +10.3 %, bootstrap
CI +3.5 to +19.5 %; charm smaller on 19/46 files), val D_noise (estimate, last step) 28.9 -> 25.7. Joint R-D training lands on a different
operating point, so this is not the screening's equal-distortion comparison (frozen front, rate only: charm -7.4 %). Not a rate win
at stage 1; the deciding comparison is rate at equal detection accuracy after stage 2. Stage 2 stays queued with charm (author decision).

5 Dec 2026, 12:26: author: "yes, run stage 2 with checkerboard too". tools/queue_stage2_ckbd.sh (log logs/queue_stage2_ckbd.log):
after the G1a baseline, stage2_pascal_R_l0.05_s0 from the checkerboard stage 1, same config as the charm stage 2 except the entropy
model. GPU order: charm stage 2 -> G1a baseline -> checkerboard stage 2.
Author: supervisor reviewed v1.2 (reviews/paper2_v1.2_review.pdf, not yet in the repo): direction right; the next package goes to the
supervisor only when the paper reaches the tier-1 state.

5 Dec 2026, 13:05: supervisor review of v1.2 received (reviews/paper2_v1.2_review.pdf): right direction, not yet tier-1; next
package only at tier-1 (author). Action list: reviews/paper2_v1.2_actions.md. Done today on it: N4 rule (evidence/n4_rowg_rule.json:
layering holds for the hyperprior L1, NOT for the stem L1 of row F), cross-device test (evidence/cross_device*.json: fails, silent;
float64 partly fixes), SIDD checks added and rerunning. Detection jobs held by runs/HOLD (tools/run_job.py) until the G1a/G1b
thresholds are committed (N5).
5 Dec 2026, 13:10: PREDECLARED.md committed (7d21455): G1a = path-R mAP@0.5 within 1.0 point of the uncompressed-RAW baseline, at the path-R model's own L1 rate; charm model decides; last epoch; read once on test (PASCAL, then NOD). G1b not yet fixed (waits for N1). runs/HOLD removed. Row J (row H's coder on the stem L1, runs/l2spf_on_jgcodec_l0.05_s0_s0, 20k) running since 13:07.
5 Dec 2026, 13:15: SIDD rerun with the N1 checks (115 captures, 5 cameras, 0 failed): var(z) median 0.94 (p10 0.58, p90 1.04;
camera S6 alone 0.63), kurtosis median 3.28 -> 3.05 with the top 0.1 % trimmed (near-Gaussian; heavy tails only on a few captures,
mostly S6), spatial correlation ~0.02. Level-stratified measured limit: +6.0 / +11.6 / +14.9 / +18.9 % vs the floor, slightly MORE
room than the pooled law (+5.3 / +10.6 / +13.5 / +17.0): pooling does not create room. The proxy (Table tab:limit method) is within
0.2-1.7 points of the stratified limit. The floor beats the measured limit on 12/115 captures at k = 0 (3-4 at k > 0): the limit is
an estimate, not a bound. The "several times" one-capture result was an S6 capture. Wording to change per N1.
5 Dec 2026, 13:40: draft wording per review v1.2 (author approved): limit = Gaussian-model estimate, not a bound ('any coder' removed: abstract, contribution 3, Sec. limit, Table 3, Fig. caption); RAWIC explanation dropped; abstract ISP sentence deferred to G4; N3 passage rephrased as an L2 diagnostic (oracle order-0 stated); SIDD paragraph rewritten from macros (var z, trimmed kurtosis, stratified limit, floor below estimate); N4 fair simulcast + rules + row F caveat in the results; limitations: cross-device result from macros; next steps updated (row J, histogram packing, integer networks); Fig. 1 redrawn for path R (S dashed). make_numbers: macros sidd*Strat, siddVarZ*, siddKurt*, xd*, nf*. 14 pages, clean build, 14 TODOs.
5 Dec 2026, 13:55: N8 (tools/gat_baseline.py): JPEG-LS on the floor's indices -7.8/-11.1/-16.6 % vs the floor (coder share), JPEG XL after the VST -13.8/-9.2/-4.7 % (quantiser share), k = 0.25/0.5/1, 46 files. Draft: sentence + floor = classical noise-equalising coder.
5 Dec 2026, 14:05: N3: tools/order0_adaptive.py (KT adaptive order-0, pays for its histogram): 7.21/3.43/2.49/1.69 bpp; learned L2 below it by 6.4/9.2/8.8/4.5 % (row D), more for row I; G1 pass 1 (L1 only context) row D 8.04 vs 7.53 at k = 0: still worse calibrated. Draft updated from macros.
5 Dec 2026, 14:40: integer L2 (rawcodec/intnet.py, post-training conversion of row I's coder: integer activations FA = 12, integer weights < 2^14, float64 conv with cuDNN off, frexp + stored log table, stored asinh table, integer thresholds for scale and mixture-weight indexes). tools/test_intnet.py on 2 files x 4 k: cross-device decoding exact in all four directions, inputs identical, bytes = float coder within 16 B per tile, largest sum 6.9e12 < 2^53. Next: 6 files, then the L1 decoder (h_s, stored CDFs, g_s with IGDN in float64).
5 Dec 2026, 15:00: integer L1 decoder (rawcodec/intnet.py IntMSH: integer h_s and g_s incl. inverse GDN in IEEE float64 (sqrt and product correctly rounded), entropy tables built once on the CPU and copied). tools/test_intnet_chain.py (sender GPU -> receiver CPU and reverse, L1 + L2 + bound check): 1 file x 4 k PASS. FA 12 cost +1-3 % L2 bytes on the integer L1 recon; FA 16 (now default) +0.15/+0.27/+0.38/+0.50 % at k = 0/0.25/0.5/1; L1 bytes -0.2 %. Layers record their largest sum (acc_ok) to prove float64 exactness. 6-file run in progress.
5 Dec 2026, 15:30: tools/test_intnet_chain.py 6 files: PASS (12 sender/receiver pairs x 4 k, L1 identical, 0 wrong symbols, 0 bound violations), largest sum 1.36e12, integer L1 bytes -0.04 %. evidence/intnet_chain_test.json.
5 Dec 2026, 15:45: rawcodec/eval_int.py (integer L1 + integer row-I L2, full val crops, real bitstreams, bound asserted, JPEG XL residual on the integer L1 for M0; saves runs/<run>/int_codec.pth with every table, load_codec for another machine). 1-file smoke: within 0.15-0.5 % of float row I. Full run queued after row J (tools/queue_eval_int.sh).
5 Dec 2026, 15:55: row J (row H's coder on the stem L1, 20k) evaluated: L1 0.153 bpp, L1 + L2 -22.2/-21.3/-30.3/-48.5 % vs the floor; N4 rule (i) -1.6/+1.2/-0.5/-0.3 % (CIs include 0, ~27/46 wins), fair simulcast -16 to -35 %. The stem L1 does not help L2; layering holds only with the reconstruction-trained hyperprior L1. Draft updated from macros; framing decision with the author.
