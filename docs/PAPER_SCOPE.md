# Does this project have a research paper in it? A blunt review

Written as a strict reviewer would read `paper/main.tex` and `docs/RESULTS.md` (19 Dec 2026). Our numbers come from
`docs/RESULTS.md`. Other papers' numbers are quoted from their abstracts (arXiv IDs given) and were not checked
against the full texts.

## Verdict

**Yes, but not as a "new method" paper.** At a top venue (CVPR, NeurIPS, ICCV, IEEE TGRS main track) the paper
would most likely be rejected as it stands. The central idea, distilling an optical teacher into a SAR-only student,
has been published before. With the original schedule the headline gain was small and not significant; a follow-up
budget study (D36) made it significant but it is still about half of Garg et al.'s gain. The test sets are small.

It is **publishable as an honest empirical study with a deployment angle**, at venues such as an IGARSS / InGARSS
paper, a CVPR-W / ECCV-W EarthVision-type workshop, an IEEE GRSL letter (borderline), or a student or regional
conference. The parts a reviewer will value are these:

1. **When distillation helps.** It helps when labels are scarce and the flood event is unseen (+9.7 IoU on Bolivia
   at 25 % of the labels, p = 0.011). With all labels it helps only when the student trains long enough to use the
   teacher labels (D36: +1.9 to +2.5 test points, p ≤ 0.0015; longer training without the teacher gains nothing).
2. **Calibration.** Distilled students are calibrated before any post-hoc scaling (temperature 1.04, against 1.71
   without distillation).
3. **Reliability weighting.** The confidence and cloud weighting that seems like a natural idea has no measurable
   effect.
4. **Look-alike tests and a shortcut.** Desert and snow stress tests showed that negative mining teaches a shortcut
   (Valencia IoU fell to 0.061).
5. **Real CPU deployment:** INT8, an uncertainty map, and a working app.

| Criterion | Rating | Why |
|---|---|---|
| Novelty of the method | ★☆☆☆☆ | Optical→SAR distillation on Sen1Floods11 already exists (Garg et al. 2023). Prithvi-EO-2.0-300M distilled into compact INT8 students on the same 252 chips also exists, with an optical student (Schmalstieg et al. 2026). |
| Novelty of the findings | ★★★☆☆ | Label-efficiency regime, calibration from KD, weighting does not help, look-alike shortcut. Useful, modest. |
| Strength of the evidence | ★★★☆☆ | 3 seeds; 90 test / 15 Bolivia chips; KD gain significant only at the longer budget (D36, a follow-up after test was seen); external reference only approximate. |
| Reproducibility and engineering | ★★★★★ | Every number logged, deviations recorded, notebook, app, tests. Clearly above typical. |
| Practical value | ★★★★☆ | A 6.9 MB CPU model with honest uncertainty that works through cloud. Desert and snow failures are documented, not hidden. |

## Closest prior work (what a reviewer will cite against us)

| Work | What it did | Overlap with ours |
|---|---|---|
| Garg et al., *Cross Modal Distillation for Flood Extent Mapping*, arXiv 2302.08180 (2023) | Multispectral teacher → SAR student, small hand set + large unlabelled set, tested on Sen1Floods11: **0.719 test IoU** (0.727 at 10 m) | **Our core idea, and a better test score than ours** (0.679). See the head-to-head below. |
| Schmalstieg, Müller, Samek, *Distilling a Geospatial Foundation Model into Compact Surface-Water Segmenters*, arXiv 2609.20441 (2026) | Distils **the same teacher** (Prithvi-EO-2.0-300M fine-tuned on the same 252 Sen1Floods11 chips) into tiny students; INT8 on Jetson; **dry-scene false-alarm sets**; 4 test sets from 3 datasets | Overlaps our compression, INT8 and look-alike angles. The difference: their student is **optical** (no cloud robustness); ours is SAR. Their evaluation is wider than ours. |
| Talreja et al., *FLoRA*, arXiv 2605.02137 (2026) | Optical teacher guides SAR features (feature distillation) plus SAR-to-optical reconstruction, on Sen1Floods11 | Cross-modal S2→S1 distillation again, with a more complex method. |
| DeepAqua, arXiv 2305.01698 (2023) | Optical water index (NDWI) as teacher for a SAR student, no manual labels | The same as our `WEAK_INDEX` ablation, which we show is worse on Bolivia (−2.0, p = 0.039). |
| Yadav et al., *Deep attentive fusion network*, Frontiers in RS (2022) | S1-only Attentive U-Net **≈ 0.67 IoU** on Sen1Floods11; DEM and permanent-water fusion about 4.5 % better | Our student (0.679 test, 3 seeds) is **level with this, not ahead of it**. |
| *Accuracy and efficiency of compact foundation models…*, arXiv 2610.34904 (2026) | On Sen1Floods11 Sentinel-2, a plain **U-Net reaches 0.856** test IoU vs 0.833 for fine-tuned Prithvi-Tiny | Our Prithvi-300M **teacher is 0.813**, so it is **weaker than a plain optical U-Net**. A reviewer will ask why a 300 M foundation model is the teacher at all. |
| Tulbure et al., arXiv 2512.02055 (2025); arXiv 2511.01990 (2025) | Foundation models for flood mapping (TerraMind, Prithvi, Clay, DOFA) on S1 and S2 | Foundation models give only 2–5 % gains over U-Nets; on S1 the scores are low (Prithvi 0.57 mIoU on their data). This supports our framing that small models are competitive. |

## Head-to-head with the two closest papers (numbers read from their full texts)

All three papers use the same Sen1Floods11 hand-labelled split: 252 train, 89 validation, 90 test chips. All three
score the water class with IoU = TP / (TP + FP + FN).

| | **Ours** | **Garg et al. 2023** | **Schmalstieg et al. 2026** |
|---|---|---|---|
| Student sees | **Radar (S1: VV, VH)** | **Radar (S1: VV, VH)** | Optical (S2, 6 bands): blind under cloud |
| Teacher | Prithvi-EO-2.0-300M on S2 (official Sen1Floods11 checkpoint) | DeepLab v3+ / Xception-65 on S1 + S2 (4 bands) | Same Prithvi checkpoint as ours |
| Teacher test IoU (pooled) | **0.813** | 0.793 | 0.817 (0.791 per event) |
| Unlabelled data the teacher labels | **1,000** Sen1Floods11 weak chips (3,993 in D36) | **≈ 27,600** tiles: 4,385 Sen1Floods11 weak + 23,260 own "Floods208" | 2,500 new GDACS flood images |
| Student network | MobileNetV3 U-Net, **6.7 M**, INT8 on CPU | DeepLab v3+ / Xception-65 (parameter count not given in the paper), full precision | 0.7 M EfficientViT-B0 (and 1.3 K–32.5 M variants), INT8 / FP16 on Jetson |
| Resolution | 10 m, 512 × 512 chips | Trained at **16 m** (320 × 320); also scored at 10 m | 10 m |
| Seeds | 3 | 5 | 4 |
| Supervised student, no teacher | 0.668 | 0.676 | (optical) 0.748 per event |
| **Distilled student, test IoU** | **0.679 ± 0.013** (shipped INT8 model, D37: 0.706); D36 follow-up, 3,993 chips, 4× steps: **0.701 ± 0.006** | **0.719 ± 0.009** (0.727 at 10 m) | (optical) 0.785 pooled, 0.761 per event |
| Gain from distillation | **+1.0** (D36 at 4× steps: +2.0 pooled, +2.5 per chip, p = 0.0002) | **+4.2** | (optical) +1.3 on S11 test (0.748 → 0.761 per event); +5.7 on 97 held-back events |
| Bolivia (unseen event) | 0.681 (shipped INT8, D37: 0.688) | not reported | kept apart; not in the main table |
| Other test sets | 4 new floods (optical reference), 5 no-flood stress sites | none | WorldFloods, STURM-Flood, 97 held-back events, 2 dry-scene sets |
| Calibration / uncertainty | Yes: ECE, temperature, MC-dropout map | No | Entropy reported |

**What this means.**

- **Garg et al. beat our original recipe on the test split by about 4 IoU points** (0.719 vs 0.679) with the same
  radar-only input. After the D36 budget study the gap is **1.8 points** (0.719 vs 0.701).
  - Their supervised baseline is the same as ours (0.676 vs 0.668), so both start from the same point.
  - The gap comes from distillation: +4.2 for them, +1.0 for our original recipe, +2.0 at the 4× budget. Our teacher
    is in fact stronger (0.813 vs 0.793).
  - We first suspected data volume (their teacher labels about 27,600 tiles, ours 1,000). D36 showed the bigger cause
    was **training budget**: our schedule gave about 2,300 steps of 16, so teacher labels were seen only a few times.
    At 4× steps the KD gain becomes significant; going from 1,000 to 3,993 teacher-labelled chips then adds only +1.6
    pooled points (not significant per chip). 8× steps add nothing.
  - Their student is also a much larger network, and we still use about 7× fewer teacher-labelled tiles.
  - **Our foundation-model teacher has not yet been shown to buy accuracy.** Only a teacher ablation can say.
- **Schmalstieg et al. are not a fair accuracy comparison.** Their student sees optical images, so its 0.785 vs our
  0.679 is the usual optical-vs-radar gap, not a better method. Their teacher evaluation (0.817 pooled) matches ours
  (0.813), which independently confirms our teacher numbers. They overlap with us on deployment (tiny INT8 student,
  dry-scene false alarms). Their evaluation is wider: 4 test sets and Holm-corrected statistics.
- **What only we have:**
  - a radar student that is small enough for a CPU (6.7 M, INT8, about 150 ms per chip);
  - calibrated probabilities and an uncertainty map;
  - a Bolivia score;
  - the label-budget study;
  - radar look-alike stress tests and the shortcut finding.
- **To be competitive with Garg et al.:**
  - done (D36): all 3,993 leak-free weak chips labelled and trained with 4× / 8× steps → 0.701;
  - remaining: more Sentinel-1/Sentinel-2 pairs (10 K+ chips; needs care with the RTC radar source, see D32), a
    larger student, and a 16 m result next to theirs.

## Brutal weaknesses, in the order a reviewer would raise them

1. **The headline effect is small, and significant only after a follow-up change.** With the original schedule KD
   adds +1.0 test IoU (p = 0.74) and +2.4 on Bolivia (p = 0.10). With 4× training steps (D36) it adds +1.9 to +2.5
   per-chip test points (p ≤ 0.0015), but that study was run after test had been seen, so a reviewer can call it
   test-informed. A clean confirmation would need a fresh split or a second benchmark. Uniform KD is as good as weighted KD. The method's own contribution (reliability weighting)
   is a negative result.
2. **No state-of-the-art accuracy.**
   - Our student is at 0.679 test IoU (0.706 for the shipped INT8 model, D37), level with Yadav et al. (≈ 0.67).
   - A supervised U-Net-R34 also reaches 0.681.
   - Our ResNet-34 student (0.691) is the best SAR number we have, but it is a 24 M model.
   - Nothing reaches 0.75.
3. **The teacher choice is not justified.** A plain optical U-Net reportedly beats our 300 M teacher on the same data
   (0.856 vs 0.813). The key missing ablation: **CNN optical teacher (as in Garg 2023) vs. foundation-model teacher**.
   Without it, "distilling a foundation model" is a label, not a finding.
4. **Multiple comparisons.**
   - About 20 Wilcoxon tests are reported with no correction.
   - The one result we lean on (p = 0.011) does not survive Bonferroni (0.05 / 20 = 0.0025).
   - Several test-split differences are significant in the opposite direction to validation (NO_F2, NO_F4).
     A reviewer will read that as noise or overfitting to validation.
5. **Small evaluation sets.** There are 90 test chips and 15 Bolivia chips, all from one dataset (Sen1Floods11,
   2016–2019 events). Test and Bolivia were looked at many times during follow-ups (D22–D33). We disclose this, but it
   still weakens every later claim.
6. **The external validation is soft.**
   - 16 scored events (D41), against an MNDWI optical reference rather than expert labels.
   - The radar is RTC γ⁰ converted with one fixed cos 37° factor, while training used GRD σ⁰.
   - IoU against this reference is not comparable with benchmark IoU; two of the references are visibly weak (Tejo, Bentiu).
   - On 4 events student and teacher looked level (0.827 vs 0.821). On 16 the teacher wins 14 (0.758 vs 0.621), and the
     model chosen on validation is 5.7 points worse than the simpler recipe.
   - On 18 further floods scored once (D46) that advantage vanished (0.467 vs 0.490), and radar alone is weak. A second small
     network on Sentinel-2 lifts the app to 0.788, but the reference comes from the same photo. Expert labels (0.828 test, 0.768
     Bolivia) are the number to quote. Switching between two sensors by cloud mask is standard practice, not a contribution.
7. **The TerraMind comparison is suspect.** TerraMind-tiny's 0.445 on Bolivia (vs 0.672 on test) looks like a
   fine-tuning or normalisation problem on our side. A reviewer will not accept "+23.5 over TerraMind" without
   TerraMind-base / large and the official fine-tuning recipe.
8. **The engineering pieces are known techniques.**
   - INT8 percentile calibration and temperature scaling are standard.
   - "Exact single-pass MC dropout" follows directly from placing dropout before a linear head (last-layer dropout).
     That is a good implementation detail, not a contribution.
9. **The deployment failure is serious.** The shipped model maps entire dune fields as water with *low* uncertainty.
   The variant that fixes this costs 1–8 IoU on real floods. This is honest and useful, but it undercuts "calibrated
   uncertainty" as a selling point: the uncertainty is calibrated only in-distribution.
10. **Author line filled in** on 26 Dec 2026 (Adithya S Nair, Athul Gireesh). The training-length study, unseen floods, stress
    tests, look-alike fix and the comparison with prior work were added to `paper/main.tex` on 26 Dec 2026 (D40).

## What is genuinely ours (keep these as the contributions)

- **A regime map for cross-modal distillation:** KD gain vs. label budget (25 / 50 / 100 %) vs. seen / unseen event.
  It is clearly positive only when labels are scarce and the event is unseen. Practitioners can use this.
- **Training budget unmasks the distillation effect:** with a schedule tied to the small hand-labelled set, KD looks
  useless; with 4× steps it is significant, while the supervised model gains nothing from the same extra steps
  (D36). A simple, checkable warning for anyone running mixed hand/teacher-label training.
- **KD as free calibration for SAR segmenters:** raw ECE 1.8 % vs 3.7 %, temperature 1.04 vs 1.71, and the
  uncertainty separates errors from correct pixels with AUROC 0.87–0.91.
- **Two negative results, each with a cause:**
  - confidence / cloud weighting does not matter;
  - teacher soft labels beat index weak labels on the unseen event (−2.0, p = 0.039).
- **Look-alike stress tests on SAR, with the shortcut failure mode:**
  - negative mining from a new radar source teaches "dark area from this source = land", and Valencia drops to
    0.061;
  - same-source water chips fix it.

  A short, self-contained story that most flood papers do not test.
- **A full, reproducible CPU pipeline:** INT8 at 6.9 MB, ≈ 150 ms per chip on one core, uncertainty, and the app.

## What would make it a solid paper (ranked by value per effort)

| # | Experiment | Why | Effort (this GPU) |
|---|---|---|---|
| 1 | **Teacher ablation**: U-Net-R34 trained on S2 as the teacher vs. Prithvi-300M, same student and protocol | Answers weakness 3. Either result is publishable: "a foundation model is not needed" is also a finding. | ~1 day (train S2 U-Net, relabel the 1,000 weak chips, 3 seeds × 2) |
| 2 | **Label-efficiency curve with 5 seeds** at 10 / 25 / 50 / 100 %, plus Holm or Bonferroni correction | Turns the one real finding into a robust one (weakness 4). | ~1–1.5 days |
| 3 | **A second benchmark** without retraining: Kuro Siwo, S1S2-Water (Wieland et al. 2023) or UrbanSARFloods | Answers weakness 5; shows generalisation beyond Sen1Floods11. | ~1 day (download + eval scripts) |
| 4 | Report **mIoU and water IoU** side by side; compare directly with Yadav 2022 and Garg 2023 under their protocols | Reviewers compare tables; many papers report mIoU. | hours |
| 5 | Fair foundation-model baseline: TerraMind-base with the official TerraTorch Sen1Floods11 config | Answers weakness 7. | ~0.5 day |
| 6 | Calibration on stress scenes: ECE and AUROC out of distribution (deserts / snow) | Makes the uncertainty claim honest. | hours (data exists) |

Items 1 + 2 + 4 alone (about 3 days of compute) move the paper from "weak workshop" to "solid workshop / letter".

## Suggested framing for the paper

> **"When does cross-modal distillation from an optical foundation model help SAR flood mapping? Label budget,
> calibration and radar look-alikes."**

- Lead with the regime finding, calibration and the look-alike shortcut. Present the INT8 app as the practical
  outcome, not as the novelty.
- Remove or soften these claims:
  - "outperforms TerraMind by 24 points" (until item 5 is done);
  - "student beats teacher on new floods" (4 events, approximate reference);
  - any "first" or "novel distillation" wording.
- Credit Garg et al. 2023 and Schmalstieg et al. 2026 in the introduction as the closest work, and say exactly what
  differs:
  - a SAR student from a foundation-model teacher;
  - the label-budget study;
  - calibration;
  - look-alike stress tests.

## Bottom line for the M.Tech submission

As a course project, this is far above the bar: complete pipeline, honest ablations, logged deviations, working
hosted app. As a paper, it is publishable at workshop or letter level once the teacher ablation and a properly
powered label-efficiency study are added. Without them, expect reviewers to say "incremental over Garg et al. 2023";
the D36 budget result answers "effect not significant" only partly, because it came after test had been seen.
