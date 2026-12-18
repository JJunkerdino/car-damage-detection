# Experiment log: CarDD damage detection (YOLO26)

All scores are on the **validation set** (810 photos, 1,744 boxes) using `best.pt`. The test set is not used until Step 9.

## Summary

| Exp | Model | imgsz | Epochs run | What I changed, and why | val mAP50 | val mAP50-95 | Weakest class | Time per epoch | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 01 | yolo26s | 640 | 100 | Baseline | 0.740 | 0.594 | crack (mAP50-95 0.257) | ~1.5 min (T4) | mAP50 flat from ~epoch 60; val cls_loss rises after ~50 (mild overfit); misses small damage |
| 02 | yolo26s | 1024 (batch 8) | 100 | Bigger photos, to help small damage | 0.745 | 0.596 | scratch (0.331); crack up to 0.302 | ~2.5 min (T4) | Overall same as exp01; crack +0.045; lamp -0.033; inference 8.9 ms vs 6.5 ms |
| 03 | yolo26m | 640 | 95 (early stop, best epoch 75) | Bigger model, to help dent and scratch | 0.750 | 0.601 | crack (0.295) | ~1.9 min (T4) | Dent and scratch did not improve; crack +0.038; inference 9.0 ms vs 6.5 ms |

## Per-class scores (mAP50-95)

| Exp | dent | scratch | crack | glass shatter | lamp broken | tire flat |
|---|---|---|---|---|---|---|
| 01 | 0.338 | 0.333 | 0.257 | 0.955 | 0.785 | 0.897 |
| 02 | 0.343 | 0.331 | **0.302** | 0.949 | 0.752 | 0.899 |
| 02 − 01 | +0.005 | −0.002 | **+0.045** | −0.006 | **−0.033** | +0.002 |
| 03 | 0.335 | 0.321 | **0.295** | 0.960 | 0.790 | 0.907 |
| 03 − 01 | −0.003 | −0.012 | **+0.038** | +0.005 | +0.005 | +0.010 |

## Exp 01 details

- Settings: `yolo26s.pt`, imgsz 640, batch 16, epochs 100, patience 20, seed 0, Colab Tesla T4.
- Full val: P 0.791, R 0.712, mAP50 0.740, mAP50-95 0.594.
- Per-class mAP50: dent 0.594, scratch 0.565, crack 0.449, glass 0.990, lamp 0.887, tire 0.956.
- Speed: 6.5 ms inference per image (T4).

## Reference: CarDD paper (Wang, Li & Wu 2023), box AP on the TEST set

Source: the CarDD paper (Wang, Li & Wu 2023), page 8, Tables IV and V; checked against the PDF. Their "AP" = our mAP50-95; their "AP50" = our mAP50. Their numbers are on the **test** set (374 photos); ours above are on **val**, so compare properly only after Step 9.

| Model (paper) | Backbone | box AP | box AP50 |
|---|---|---|---|
| Mask R-CNN | ResNet-50 | 49.2 | 66.3 |
| HTC | ResNet-101 | 53.4 | 68.4 |
| DCN | ResNet-101 | 54.3 | 69.8 |
| DCN+ (their best) | ResNet-101 | 60.6 | 78.8 |

Per-class box AP, DCN+ ResNet-101: dent 42.2, scratch 42.3, crack 29.6, glass shatter 90.1, lamp broken 69.5, tire flat 90.2.
Same pattern as ours: crack is the hardest class, and glass and tire are the easiest.
Paper training: MMDetection, 24 epochs, batch 8; DCN+ resizes training images to a height of 640–1200 with width 1333 (much larger than our 640).

## Exp 02 plan (written before training)

- Change: `imgsz` 640 → 1024. `batch` 16 → 8 as well, because a T4 may run out of memory at 1024 with batch 16 (a forced second change, noted here on purpose).
- Everything else is the same as exp01: `yolo26s.pt`, epochs 100, patience 20, seed 0.
- Hypothesis: small damage classes improve the most, especially crack (exp01 mAP50-95 0.257), then scratch and dent. Glass, tire and lamp change little. Reason: at 640 the photos (at most 1000 px wide) are shrunk, so a median crack box is only ~64 px; at 1024 it is ~102 px, close to the original resolution, so thin cracks keep more pixels.
- Expected cost: ~2.5x longer per epoch, smaller batch, slower inference per image.
- Result: trained 100 epochs (Colab disconnected at epoch 80 and ran out of GPU quota; resumed the next day from last.pt). Full val: P 0.771, R 0.734, mAP50 0.745, mAP50-95 0.596. Per-class mAP50: dent 0.612, scratch 0.561, crack 0.497, glass 0.990, lamp 0.870, tire 0.941. Speed: 8.9 ms inference per image.
- Hypothesis check: crack improved the most (+0.045 mAP50-95, recall 0.407 to 0.520): supported. Dent and scratch barely changed: not supported. Glass and tire changed little: supported. Lamp dropped 0.033: not expected.
- Caution: one run per setting, so differences of about 0.01 may be random noise. Crack has only 177 val boxes.
- Overall mAP is almost the same as exp01, while inference is about 37% slower.

## Exp 03 plan (written before training)

- Change: `yolo26s.pt` → `yolo26m.pt` (bigger model). Everything else is the same as exp01: imgsz 640, batch 16, epochs 100, patience 20, seed 0. So only one thing changes compared with exp01.
- Why 640, not 1024: in exp02, 1024 did not raise the overall score (0.596 vs 0.594) but made each epoch ~1.7x slower and used up the free Colab GPU quota. A bigger model is slower already, so 640 keeps the run short enough to see results and form the next idea.
- Hypothesis: dent and scratch improve, because their problem is not size (1024 did not help them) but telling them apart and finding their unclear edges, and a bigger model can learn more complex patterns. Expected cost: slower training and slower inference per image.
- Result: early stopping at epoch 95 (no improvement for 20 epochs); best epoch 75. Colab disconnected once; resumed from last.pt at epoch 41. Model: 20.35M parameters, 68.1 GFLOPs. Full val: P 0.788, R 0.719, mAP50 0.750, mAP50-95 0.601. Per-class mAP50: dent 0.588, scratch 0.550, crack 0.524, glass 0.998, lamp 0.890, tire 0.948. Speed: 9.0 ms inference per image.
- Hypothesis check: dent (−0.003) and scratch (−0.012) did not improve: not supported. Crack improved instead (+0.038, recall 0.504), similar to the gain from 1024 in exp02. Glass, lamp and tire rose slightly (+0.005 to +0.010), so the lamp drop seen in exp02 did not happen here.
- Caution: overall +0.007 mAP50-95 over exp01 is small and could be noise (one run per setting).
- Learning (exp03): neither bigger photos nor a bigger model helped dent and scratch. Their low score may come from the labels themselves (unclear edges, where one dent or scratch ends), not from the model. To check in Step 8 error analysis.

## Final model choice: exp02 (yolo26s, imgsz 1024)

- exp02 and exp03 are almost tied overall (val mAP50-95 0.596 vs 0.601, a gap that could be noise from one run each).
- I chose exp02 because crack, the smallest and hardest damage type, scored highest (0.302, up 0.045 from exp01). A crack can be anywhere on the car body, so it is easy for a claim handler to miss and the model helps most there. A broken lamp is always at a lamp, so a person can find it quickly even if the model is less sure.
- exp02 also uses the smaller model (yolo26s, 9.5M parameters vs 20.4M for yolo26m), so it needs less memory to run.
- Trade-off I accept: lamp broken dropped from 0.785 to 0.752 (still the 3rd best class). Inference speed is about the same as exp03 (8.9 vs 9.0 ms per image on a T4).
- Future work, if more GPU time is available: yolo26m at 1024, or the YOLO26 P2 head for small objects.

## Step 8 error analysis (exp02, in progress)

30 random val photos (`random.seed(0)`), conf 0.25. Counts are by eye.

- Glass, tire and lamp (11 photos) were almost all found correctly with confidence 0.90 or higher, even in a black-and-white photo.
- Missed damage (~12): mostly shallow dents on dark or reflective paint (e.g. a dent clearly visible by eye was missed), and very small scratches and cracks.
- False alarms (~7): mostly low confidence (0.28–0.47), e.g. reflections on black paint. One unclear case: "lamp broken" 0.92 with no label. The lamp has a mark that looks like tape, which could cover a crack, so I could not tell whether the model or the label is wrong.
- Dent and scratch are often labelled as overlapping boxes on the same spot, so the right answer is unclear for both classes.
- Box size often disagrees for long scratches and large dents.
- At least one "false alarm" was real damage with no label (a scratch on a fender), so measured precision is slightly too low.

Follow-up: 10 dent photos and 10 scratch photos from val (`random.seed(1)`).

- Dent on light paint (silver, white) was found with confidence 0.74–0.93 in 5 photos. Dent on black glossy paint was missed once and found with only 0.51 and 0.68 in two others. This supports "dents on dark, reflective paint are hard" (small sample).
- Dent and scratch boxes overlap on the same area in about 5 of the 20 photos. In one photo the model drew a dent box and a scratch box over the same whole area. This supports "the label boundary between dent and scratch is unclear".
- Small scratches at the edge of a larger dent were often missed (about 6 boxes).
- One crack was also predicted as scratch on the same spot (crack vs scratch confusion).
- One broken lamp (a missing piece, not a shattered pattern) was missed.

### Confidence threshold choice

- F1-confidence curve (exp02, val): best F1 0.75 at confidence 0.283. The curve is almost flat from about 0.15 to 0.55, so the threshold mostly changes the balance between precision and recall, not F1.
- Box count on all 810 val photos (true labels: 1,744 boxes, 2.15 per photo):

| Class | true | model at 0.25 | model at 0.5 | **chosen (0.35 / 0.6)** |
|---|---|---|---|---|
| dent | 501 | 439 | 331 | 391 (0.35) |
| scratch | 728 | 699 | 532 | 625 (0.35) |
| crack | 177 | 159 | 107 | 141 (0.35) |
| glass shatter | 135 | 133 | 132 | 131 (0.6) |
| lamp broken | 141 | 135 | 127 | 123 (0.6) |
| tire flat | 62 | 67 | 58 | 56 (0.6) |
| **all** | **1,744** | **1,632 (2.01 per photo)** | **1,287 (1.59 per photo)** | **1,467 (1.81 per photo)** |

- Choice: **0.6 for glass shatter, lamp broken and tire flat; 0.35 for dent, scratch and crack.**
- Reason: the model should help a claim handler, so the confidence cut-off stays in the middle range: it still helps the person, without many false alarms. Dent, scratch and crack get a lower cut-off because they are really hard to see, and a person may not be able to tell them apart. With a lower cut-off the model points out more of them, so the person and the model check these photos together.
- Evidence for the choice:
  - On the F1 curve, glass, lamp and tire stay near their best F1 until about 0.8–0.9, so 0.6 costs them almost nothing.
  - For dent, scratch and crack, F1 is almost flat from about 0.2 to 0.55, so 0.35 is inside that range.
  - In the photos I checked, correct cracks had confidence 0.37–0.50, which stay. The lowest false alarms (0.26, 0.28) are removed.
- What I checked: I first assumed 0.25 would fill the photos with boxes. The count showed the opposite: at 0.25 the model still draws fewer boxes than the true labels (2.01 vs 2.15 per photo).
- Ultralytics has one `conf` for all classes, so the demo will predict at 0.35 and then remove glass, lamp and tire boxes below 0.6.

## Step 9 final test (exp02, test set, run once)

- Prediction written before running: a little lower than the paper's DCN+ (box AP 60.6, AP50 78.8), because I trained on free Colab with limited GPU time.
- Second thought before running: lower mainly because of a smaller backbone and smaller images, but not by much because I trained 100 epochs.
- Result (374 photos, 785 boxes): P 0.821, R 0.758, **mAP50 0.787, mAP50-95 0.608**.

| Class | test mAP50 | test mAP50-95 | Paper DCN+ box AP | Ours − paper |
|---|---|---|---|---|
| dent | 0.648 | 0.360 | 42.2 | −6.2 |
| scratch | 0.642 | 0.361 | 42.3 | −6.2 |
| crack | 0.607 | 0.356 | 29.6 | **+6.0** |
| glass shatter | 0.991 | 0.909 | 90.1 | +0.8 |
| lamp broken | 0.900 | 0.758 | 69.5 | **+6.3** |
| tire flat | 0.930 | 0.902 | 90.2 | 0.0 |
| **all** | **0.787** | **0.608** | **60.6 (AP50 78.8)** | **+0.2 (AP50 −0.1)** |

- Prediction check: wrong. Overall the score is about the same as the paper's best model, not lower.
- The per-class pattern is different: my model is better on crack and lamp broken, and worse on dent and scratch. This matches Step 8: dent and scratch suffer from unclear, overlapping labels.
- Test (0.608) is a little higher than val (0.596). That is normal variation: test is smaller (374 vs 810 photos).
- Cautions: (1) a gap of about 1 point could come from different evaluation code (Ultralytics vs the paper's MMDetection/COCO tools), so I call it "on par", not "better". (2) The paper's DCN+ also predicts masks; I only compare boxes.
- Speed: this test ran on a CPU runtime (1,056 ms per photo), so that number is not used. On the T4 GPU, inference was 8.9 ms per photo (exp02 val).
- The test set was used once. The model was not changed after this.

## Step 10 demo test (Gradio in Colab, share=False, photos not from CarDD)

- Works: thresholds 0.35 (dent, scratch, crack) and 0.6 (glass, lamp, tire); quality warnings for blur and darkness both appear.
- Fix needed in Colab: the output image did not show with `gr.Image`, so the app now shrinks the photo to 1280 px and embeds it as base64 HTML (`gr.HTML`).
- Front crash photo (silver car): lamp broken 0.89, crack 0.85, dent 0.71, crack 0.54. Looks correct.
- White car with scratches: one scratch box 0.61 over the fender; scratches on the lower bumper corner were not marked.
  - Blurred copy: sharpness 3, warning shown; still one scratch box but confidence dropped to 0.53 and the box got smaller.
  - Darkened copy (35% brightness): brightness 54, warning shown; still scratch 0.61. The sharpness score also fell from 499 to 63, so a dark photo also triggers the blur warning. Reason: Laplacian variance grows with contrast squared (499 x 0.35^2 = 61). Idea: normalize contrast before the sharpness check.
- Green car (strong film-style colours, peeled paint, flat-looking tire): "No damage found". A clear miss, possibly because the colours look unlike the CarDD photos (domain shift). To check with a lower confidence.
- Grey car with cracked paint: predicted scratch 0.66, which could also be called crack (same crack vs scratch confusion as in Step 8).
- Green car at conf 0.05: still no boxes at all, so the model does not see any damage in this photo, not even with low confidence.
- Green car in grayscale (colour removed), conf 0.05: 5 boxes (scratch 0.29, 0.16, 0.10, 0.06; lamp broken 0.13). Removing colour lets the model see some damage, so colour is part of the problem, but all scores are still below the 0.35 threshold, so colour is not the whole reason. One photo only. Idea for future work: stronger hue/colour augmentation in training (Ultralytics hsv_h), or more photos of unusual car colours.
