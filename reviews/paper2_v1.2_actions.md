# Actions on the supervisor review of v1.2 (5 Dec 2026)

Review: `reviews/paper2_v1.2_review.pdf`. Verdict: right direction, not yet tier-1; the next package goes to the supervisor only at
the tier-1 state (author, 5 Dec 2026). Status as of 5 Dec 2026, 13:05. Every number below comes from the named evidence file.

## Reviewer's order of work

| # | Item | Status | Evidence / next step |
|---|---|---|---|
| 1a | Row G read with the N4 rule | **Done** | `evidence/n4_rowg_rule.json` (`tools/n4_rowg_rule.py`). See N4 below. Disclosure: the rule was applied after row G had been read (row G finished 5 Dec 00:41; the review arrived later). |
| 1b | Cross-device test (N6) | **Done: fails** | `evidence/cross_device.json`, `evidence/cross_device_fp64.json`. See N6. |
| 2 | Noise limit checks (N1) | Running | `tools/noise_sidd.py` now reports var(z), trimmed kurtosis and a level-stratified measured limit; full rerun on 115 captures -> `evidence/noise_sidd.json`. |
| 3 | Improve L2 at k >= 0.5 (N2) | Partly done | Fractional means done (row H / I: k = 1 from -9.4 % to +6.1 % vs the floor). Histogram packing for camera-quantised files: not done. |
| 4 | Path R in code, figures, dated G1a/G1b thresholds (N5) | Code done; thresholds **wait for the author** | Detection jobs held (`runs/HOLD`) until `PREDECLARED.md` with the thresholds is committed. Fig. 1 / Fig. 3: check and redraw. |
| 5 | Fix the framing | After 1–4 | |

## N-points

**N1 noise limit.** Run in progress. Two-capture smoke test: var(z) in the centre crop 0.64 (should be 1), kurtosis 6.6 -> 3.4
with the top 0.1 % of |z| trimmed, stratified measured limit equal to the pooled one (+8.0 vs +7.9 % at k = 0). Wording: call the
limit a Gaussian-model estimate, remove "any coder" (abstract l. 51, contribution l. 86, Table 3 row label l. 328, l. 315, l. 341),
drop the RAWIC sentence (l. 101-102). Generate the SIDD numbers as macros (done for the 115-capture run, 5 Dec).

**N2 do not freeze L2.** Row H's fractional mean addressed the rounded-mean cause. Still to do: histogram packing (dense index of the
codes that occur) before L2 on camera-quantised files. Remove "freeze L2" from next steps.

**N3 circular argument.** Rephrase l. 323-326 as a diagnostic of L2; add an adaptive order-0 coder that pays for its model (cheap,
CPU). Fig. 8(b) caption: say "oracle order-0 entropy".

**N4 simulcast and row G.** Result (val, 46 files, bootstrap 95 % CIs, gap in % of G):
- Hyperprior L1 (rows D, E, H, I): rule (i) L2|L1 < G and rule (ii) L1 + L2|L1 <= G hold on 46/46 files at every k, CIs exclude 0.
  Row I + M0 against the fair simulcast L1 + min(floor, G): +4.2 / +9.3 / +10.7 / +11.4 %. G is above the floor on 43-46 of 46
  files, so the fair simulcast is nearly the old one.
- RAW-JointGAD stem L1 (row F, the paper's task layer; L2 = the older row-D coder): rule (i) **not met** (-1.0 / +0.7 / -2.2 / -6.4 %,
  CIs include 0); rule (ii) not met; against the fair simulcast -17 to -43 %. **With the stem codec as L1, layering does not help.**
- Next: row H's coder (fractional mean) on the stem L1, 50k steps, so that F is compared like for like (GPU, ~1-2 h; ask first). If
  it still fails, the paper's claim becomes "task stream + noise-bounded coder" with the hyperprior L1 as the layering result, or the
  stem codec's synthesis must be improved for L2 (M9).

**N5 path R.** Code done 4 Dec (tests pass for both entropy models). Figures: verify Fig. 1 and Fig. 3 show path R. G1a comparative:
add the decoupled codec + detector and a feature-coding baseline at matched rate. Thresholds: author to fix, dated commit before any
PASCAL validation run (jobs held).

**N6 cross-device.** Same machine, same libraries (torch 2.4.1, CUDA, cuDNN recorded). GPU-written streams decoded on the CPU:
L1 91-97 % of pixels differ; L2 61-99 % of symbols wrong; no error is raised (silent garbage). Each device decodes its own streams.
float64 entropy-parameter network for L2: 9 of 12 file/k cases decode exactly on 3 files, 3 still fail (rare boundary flips).
Consequence: decoding is guaranteed only on the encoding device; integer (fixed-point) entropy-parameter networks are needed for a
real guarantee. Limitations section and the claim at l. 197 to be rewritten.

**N7 evidence in the package.** Include the evidence JSON behind Tables 1-3, the SIDD summary, n4, cross-device.

**N8 VST baseline.** Add JPEG-LS on the noise-shaped indices and JPEG XL after the VST; state that the floor is the classical
noise-equalising coder (Jähne quantisation + JPEG XL).

**Minor.** Cite muZone (submitted) and the thesis; add JPEG AI and rho-Vision (titles checked, not invented); resolve the
li2024rawsnapshots TODO; verify balle2019integer, jpegxs2022; JointGAD title; contribution 3 marked as a development figure; title
claim only once path R is in results.
