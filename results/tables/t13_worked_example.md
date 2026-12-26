Worked example: shipped run, `FULL_WEAK4K_S8_seed0` (PyTorch FP32 checkpoint), Sen1Floods11 **test** split, all 90 chips pooled (pixels with label −1 or no radar are excluded).

| | label water | label land |
|---|---|---|
| **predicted water** | TP = 2,020,056 | FP = 364,007 |
| **predicted land** | FN = 494,952 | TN = 17,564,944 |

N = TP + FP + FN + TN = 20,443,959 labelled pixels

- Water IoU = TP / (TP + FP + FN) = 2,020,056 / 2,879,015 = **0.7016**
- Land IoU = TN / (TN + FP + FN) = 17,564,944 / 18,423,903 = 0.9534
- mIoU = (water IoU + land IoU) / 2 = 0.8275
- Precision = TP / (TP + FP) = 0.8473  (of the pixels called water, this share is water)
- Recall = TP / (TP + FN) = 0.8032  (of the real water, this share was found)
- F1 (= Dice) = 2·P·R / (P + R) = 0.8247  (also = 2·IoU / (1 + IoU) = 0.8247)
- Overall accuracy = (TP + TN) / N = 0.9580
- Chance agreement p_e = [(TP+FP)(TP+FN) + (FN+TN)(FP+TN)] / N² = 0.7891
- Cohen's κ = (OA − p_e) / (1 − p_e) = 0.8008
