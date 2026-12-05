# Architecture options for paper 2: autoregressive context, JointGAD, self-attention (4 Dec 2026)

Author request: "autoregressive (Ballé) + GAD + self-attention ... make use cases, evaluate each method, then the best approach".
This note was written **before** the screening results. Its decision rules are fixed now so that the results cannot steer them.
Numbers are from runs; where a run is pending, the slot says so.

## 1. Where the bits are, and what bounds each layer

Row E, validation, k = 0.25: L1 is 0.087 bpp (2.7 % of 3.18) and L2 is 3.09 bpp (97 %).

**L1 (task layer).** A better L1 entropy model changes the total rate by at most L1's share. A 20 % better L1 is about 0.5 % of
the total. L1 matters for the task stream's rate at a given detection accuracy (gate G1a), not for the total rate.

**L2 (residual).** The noise limit bounds every L2 change, whatever its context or attention. Room left against row E:

| k | Most any coder can save vs the floor | Row E | Room left |
|---|---|---|---|
| 0 | +4.7 % | −4.0 % | ~9 points |
| 0.25 | +7.7 % | +4.8 % | ~3 points |
| 0.5 | +10.9 % | +1.9 % | ~9 points |
| 1 | +17.0 % | −9.4 % | ~26 points |

The limit figures are on the 34 dense files; row E is on all 46.

**Evidence against more L2 context:**
- 50k steps instead of 20k gave +0.6 points.
- Context buys at most about 11 % over the order-0 entropy of the residual, which is mostly white sensor noise.

**Evidence for the L2 distribution.** Row E's −9.4 % at k = 1 matches a known limitation: the coder's means are integers, and at
k = 1 most residuals are −1, 0 or +1. On synthetic k = 1 data (`tools/test_l2f.py`), the fractional mean cuts the bits from 1.55 to
1.17 per value, at the entropy. This illustrates the mechanism only; row H measures the real effect.

## 2. Use cases

| | Use case | Encoder | Decoder | Typical k | Constraint that decides |
|---|---|---|---|---|---|
| U1 | Fleet data logging (vehicle records near-lossless RAW for later training and validation) | camera ECU, real time | cloud, offline | 0.25–0.5 | cheap, parallel encoder |
| U2 | Split inference, teleoperation, V2X (only L1 sent live; detector at the receiver, path R) | real time | real time | — (L1 only) | few sequential decoding passes, low latency |
| U3 | RAW dataset archive | offline | offline | 0 or 0.25 | rate only; complexity tolerated |
| U4 | On-demand retrieval (L1 for every frame as in U2; L2 for selected frames later as in U1) | real time | L1 live, L2 offline | 0.25–0.5 | U2 for L1, U1 for L2 |

## 3. Methods and how each is evaluated

Sequential passes are counted for one 24 MP frame (packed 3000 × 2000; latent 750 × 500).

**M0: per-file mode switch.**
- Layer: L2.
- Adds: the encoder picks learned L2, the JPEG XL residual or simulcast (1 byte).
- Sequential passes: no change. Use cases: all.
- Evidence (done; measured bitstreams of row E):

  | k | 0 | 0.25 | 0.5 | 1 |
  |---|---|---|---|---|
  | vs the floor | +2.1 % | +4.8 % | +2.5 % | −2.3 % |
  | vs simulcast | +3.4 % | +7.2 % | +5.9 % | +3.1 % |

**M1: L2 distribution (row H, `rawcodec/l2f.py`).**
- Layer: L2.
- Adds: fractional mean, Gaussian–Laplace mixture, the known noise σ as an input.
- Sequential passes: 16, the same as now. Use cases: all.
- Evidence: row H, 20k steps; real bitstreams on the same 46 files.

**M2: hyperprior only.**
- Layer: L1. Adds nothing; this is the reference.
- Sequential passes: 2. Use cases: all.
- Evidence: screen `hyper`.

**M3: checkerboard context.**
- Layer: L1. Adds: 2-pass spatial context. This is the current JointGAD codec.
- Sequential passes: 3. Use cases: all.
- Evidence: screen `ckbd`.

**M4: serial autoregressive context (Minnen 2018).**
- Layer: L1. Adds: a masked 5 × 5 context over all earlier latents.
- Sequential passes: about 375,000. Use cases: U3 only. Encoding stays parallel; decoding takes minutes per frame.
- Evidence: screen `ar`. It is reported as an upper bound for serial context.

**M5: channel groups plus checkerboard (ELIC-style).**
- Layer: L1. Adds: 4 channel groups (8, 8, 16, 32), each with a checkerboard.
- Sequential passes: 9. Use cases: all.
- Evidence: screen `charm`.

**M6: M5 plus windowed self-attention.**
- Layer: L1. Adds: 8 × 8 window attention, 4 heads, 2 blocks in each group's parameter network.
- Sequential passes: 9 (more compute per pass). Use cases: all if it is fast enough.
- Evidence: screen `charm_attn`.

**M7: JointGAD front (task-aware L1, path R).**
- Layer: L1. Adds: μZone, the ResNet stem as the latent, and the detection loss.
- It is orthogonal to M2–M6. Under path R the detection gradient does not reach the entropy model, so M2–M6 change the
  task-stream rate at identical detection accuracy.
- Evidence: PASCAL RAW and NOD, after the downloads (gate G1a).

**M8: autoregressive context or self-attention in L2.**
- Layer: L2. Adds: wider context for the residual.
- Sequential passes: from 16 up to the number of pixels. Use cases: U3.
- **Not run:** it is capped by the noise limit and by M1's remaining gap. Revisit only if row H leaves a large gap at k ≤ 0.25.

**M9: self-attention in the synthesis.**
- Layer: L1 → L2. Adds: a better L1 reconstruction, which is a better predictor for L2.
- **Only if row G shows that L1 helps L2.** The JointGAD synthesis already contains Cheng-2020 attention blocks.

**Screening protocol** (`rawcodec/screen_entropy.py`, `tools/queue_screen_entropy.sh`):
- The trained JointGAD front is frozen, and every variant codes the same integer latent round(F0 / step). The decoded F̂0, and
  therefore path-R detection, are identical across variants; only the bits differ.
- Each variant trains its own entropy model from scratch: 10k steps, seed 0, validation split. Rates are estimates, used for
  ranking only.
- Causality of every context model is tested (`tools/test_screen_entropy.py`, all pass): no likelihood depends on a symbol that
  is not yet decoded.

## 4. Decision rules (fixed before the results)

1. **Task-layer entropy model.**
   - Choose the lowest validation bpp among the variants with at most 9 sequential passes.
   - If it gains less than 2 % over `ckbd`, keep `ckbd` because it is simpler.
   - `ar` is reported as the serial bound, for U3 only.
   - The choice is then trained jointly in stage 2 (path R) and measured on PASCAL RAW and NOD with real bitstreams.
2. **L2.**
   - Adopt row H if its real bitstreams beat row D at 3 or more of the 4 values of k, with paired bootstrap intervals that
     exclude 0.
   - Then add M0 on top, so the result is never worse than simulcast on any file.
3. **Row G (no L1).**
   - If row G is about equal to row D, L1 does not help L2. The paper becomes "noise-bounded learned RAW coder plus a separate
     task stream", and M9 is dropped.
   - If row D is clearly better, L1's reconstruction matters, and M9 becomes a candidate.

## 5. Results (filled in from the runs)

| Run | Status | Result |
|---|---|---|
| Row G (`runs/l2sp_nol1_r2_s0`) | done 5 Dec 00:41 | Learned L2 alone loses to the floor by 18.0 / 18.2 / 23.4 / 38.3 % (k = 0 / 0.25 / 0.5 / 1). Row D beats it on 46/46 files at every k, by 13.2 / 22.4 / 25.1 / 28.9 points of the floor (bootstrap CIs 11–36, all exclude 0; macros `gapDG*`). **Rule 3: L1 helps L2; the layered design stands and M9 stays a candidate.** |
| Row H (`runs/l2spf_on_l1_lin_l0.05_s0_s0`) | done 5 Dec 01:40 | Real bitstreams vs the floor: −3.5 / +6.2 / +6.3 / **+3.3 %** (row D: −4.8 / +4.2 / +1.7 / −9.4). Beats row D at all 4 k: +1.3 / +1.9 / +4.6 / +12.7 points, 43–46/46 files, bootstrap CIs exclude 0 (`gapHD*`). **Rule 2: adopt row H.** With M0 on top (`swMH*`, scripted in make_numbers.py; reproduces the row E figures): +2.5 / +6.2 / +6.3 / +3.7 % vs the floor, +3.7 / +8.5 / +9.6 / +8.8 % vs simulcast. Learned L2 chosen in 33 / 46 / 46 / 42 of 46 files. First configuration above the floor at every k. |
| Screen at 10k (`runs/screen_*_s0`) | done 5 Dec 02:10 | Val bpp of the task stream (estimates): hyper 0.505 (2 passes), **ckbd 0.313** (3), charm 0.318 (9), charm_attn 0.348 (9), ar 0.250 (375,001; serial bound, −20 % vs ckbd). Rule 1 at 10k: keep ckbd. Caveat: all still falling; charm fastest (−16 % over the last 2.5k steps vs −9 % for ckbd). Self-attention did not help at this budget. ar barely uses the hyperprior (z 0.003 vs 0.02–0.05 bpp). |
| Screen at 60k: ckbd, charm, ar (`runs/screen_*_60k_s0`) | done 5 Dec 05:11 | ckbd 0.221, **charm 0.204**, ar 0.196 bpp. charm is 7.4 % below ckbd and 4.5 % above the serial bound; curves flat at the end (< 1 % per 10k). **The 10k ranking reversed.** Rule 1: charm (9 passes, gain ≥ 2 %). Macros `scr*`. |
| Row I = row H at 50k (`runs/l2spf_on_l1_lin_l0.05_s0_50k_s0`) | done 5 Dec 04:22 | vs the floor: −2.8 / +7.0 / +7.6 / +6.1 %; beats row E at every k by 1.2 / 2.2 / 5.7 / 15.5 points (44–46/46 files, CIs exclude 0; `gapIE*`). With M0: **+3.0 / +7.0 / +7.6 / +6.5 %** vs the floor, +4.2 / +9.4 / +10.8 / +11.4 % vs simulcast, all CIs exclude 0 (`swMI*`). Share of the noise limit captured (34 dense files): 90 / 88 / 66 / 33 % (row D: 51 / 52 / 14 / 0; `nb*CaptureI`). |

## 6. Recommendation (5 Dec 2026, from the results above and the rules of section 4)

**Residual layer (L2): row H's coder, 50k steps (row I), with the per-file mode switch M0.**
- Rule 2 met twice: H beats D (20k) and I beats E (50k) at every k, intervals excluding 0.
- With M0 it is above the floor at every k (+3.0 to +7.6 %) and above simulcast by +4.2 to +11.4 %.
- It captures 88–90 % of the noise limit at k ≤ 0.25. More L2 context (M8) is not worth it there.
- What is left is at k = 0.5 (66 %) and k = 1 (33 %). This is the only place where a further L2 change could pay. A candidate is a
  wider spatial context at k = 1 only, but it is not proposed until the paper's main results are in.

**Task layer (L1) entropy model: channel groups + checkerboard (M5, "charm"), 9 sequential passes.**
- At 60k steps it is 7.4 % below the checkerboard and within 4.5 % of the serial autoregressive bound.
- Self-attention (M6) was worse at 10k (+9 % vs charm) and slower per pass; dropped.
- The serial autoregressive model (M4) is reported as the bound only. It suits the archive use case (U3), at minutes per frame.
- L1 is about 3 % of the total rate, so this choice is about the task stream's rate at equal detection accuracy (G1a, use cases
  U2 and U4), not the total.
- Next step for L1: train charm jointly in stage 2 (path R) instead of the checkerboard. The queued stage-2 run uses the stage-1
  codec as trained (checkerboard). Swapping the entropy model means a new stage-1 run first. **Author's decision.**

**Design kept:** L1 + L2 layers (rule 3, row G: L1 is what makes L2 work); simulcast and the floor remain the comparisons.

**Lesson for the protocol:** a 10k-step screening ranked by speed of convergence, not by final rate. Screenings are run to a
flat curve from now on.
