# Car Damage Detection for Insurance Claims

## Problem
Claim handlers look at photos to see what is damaged on a car. This project trains a model that finds and labels 6 types of car damage (dent, scratch, crack, glass shatter, lamp broken, tire flat) automatically, as a first check before a person reviews the claim.

## Why I built this
A self-learning project: I wanted to go through a full computer vision workflow myself, from checking raw data to a working demo. I kept notes of the questions I asked along the way and my own answers, in Thai with English translations: [learning_notes.md](learning_notes.md).

> ไม่อยากได้รูปเดียวกันคนละ split ไม่อยากให้จำคำตอบ
>
> *"I don't want the same photo in different splits. I don't want the model to memorize the answer."* (why I removed duplicate photos)

## Data
CarDD dataset (Wang et al., 2023): 4,000 car photos with 6 damage types. Used under the CarDD research license. **The photos, labels and trained models are not included in this repository.**

I converted the COCO labels to YOLO format and ran these checks before training:

| Check | Found | What I did |
|---|---|---|
| Corrupt photos | 0 | — |
| Photos without label files | 0 | — |
| Invalid label lines | 0 | — |
| Tiny boxes (< 0.01% of photo) | 0 | Smallest box is a crack at 0.0175% of the photo |
| Near-duplicate pairs inside one split | 4 | Kept (not leakage) |
| Near-duplicate pairs across splits | 8 flagged by image hashing | Checked each by eye: 4 were the same photo (1 train–test, 3 train–val). Removed the train copy. |
| Blurriest photos | 8 checked | Damage visible in all, so I kept them |
| **Final dataset** | **3,996 photos, 8,732 boxes** | train 2,812 / val 810 / test 374 photos |

Damage size varies a lot: the median crack box covers about 1% of the photo, while the median glass shatter box covers about 68%.

## Approach
- Model: YOLO26 (Ultralytics, PyTorch), fine-tuned from COCO-pretrained weights
- Training: Google Colab, Tesla T4 GPU
- Method: one change per experiment, with a hypothesis written before each run; all experiments are compared on the validation set. Full log: [experiments.md](experiments.md)

| Exp | Model | Image size | val mAP50 | val mAP50-95 | Main finding |
|---|---|---|---|---|---|
| 01 | yolo26s | 640 | 0.740 | 0.594 | Baseline. Large damage is easy (glass 0.955); small damage is hard (crack 0.257). |
| 02 | yolo26s | 1024 | 0.745 | 0.596 | Bigger photos helped crack (+0.045) but not dent or scratch, and inference was 37% slower. |
| 03 | yolo26m | 640 | 0.750 | 0.601 | Bigger model did not help dent or scratch either, but helped crack (+0.038); inference 38% slower. |

**Chosen model: exp02.** exp02 and exp03 were almost tied overall, so I chose the one with the best crack score (the hardest, smallest damage, which can appear anywhere on the car) and the smaller model. Trade-off: lamp broken dropped 0.033.

> lamp เราก็รู้อยู่ว่ามันคือตรงไฟ ถ้าคิดว่ามีรอยมันก็ตรงไฟ แต่ crack มันคือทั้งคันเลย
>
> *"With lamp we already know where to look: if there is damage, it is at the lamp. But a crack can be anywhere on the whole car."*

**Confidence threshold: 0.6 for glass, lamp and tire; 0.35 for dent, scratch and crack.** The model is a helper for a claim handler. Large damage is easy for both the model and a person, so a higher cut-off keeps the photo clean at almost no cost. Dent, scratch and crack are hard to see, even for people, so a lower cut-off lets the model point out more of them and the person checks them.

> 3 อันมองยากจริง คนอาจจะแยกไม่ออกด้วยซ้ำ จะได้ช่วยกันดูทั้งคนทั้งโมเดล
>
> *"These 3 are really hard to see; a person may not even be able to tell them apart. This way the person and the model check together."*

My first choice was 0.5 for everything, because I worried that a lower cut-off would fill the photo with boxes. I checked this with a count before deciding: even at 0.25 the model drew fewer boxes than the true labels (2.01 vs 2.15 per photo on val), so I changed my choice.

## Results (test set, used once)
exp02 on the 374 test photos (785 boxes): **mAP50 0.787, mAP50-95 0.608** (precision 0.821, recall 0.758). Inference: 8.9 ms per photo on a Tesla T4 (measured on val).

## Comparison with the CarDD paper
The paper's best detector is DCN+ with a ResNet-101 backbone (Tables IV and V, test set, box results). My YOLO26s model scores about the same overall, with a different pattern per class:

| | dent | scratch | crack | glass shatter | lamp broken | tire flat | **AP (mAP50-95)** | **AP50** |
|---|---|---|---|---|---|---|---|---|
| CarDD paper, DCN+ | 42.2 | 42.3 | 29.6 | 90.1 | 69.5 | 90.2 | **60.6** | **78.8** |
| This project, YOLO26s | 36.0 | 36.1 | **35.6** | 90.9 | **75.8** | 90.2 | **60.8** | **78.7** |

- Better on crack (+6.0) and lamp broken (+6.3). In my experiments, crack gained the most from training at 1024 px (exp02). I have not tested why my model does better than the paper on these classes.
- Worse on dent and scratch (−6.2 each): my error analysis found that dent and scratch labels often overlap on the same area, and shallow dents on dark, reflective paint are often missed.
- A gap of about 1 point may come from different evaluation code (Ultralytics vs MMDetection), so I call the overall result "on par", not "better". The paper's model also predicts masks; I compare boxes only.

## What the model gets wrong (error analysis on val)
I checked 30 random validation photos, then 10 dent and 10 scratch photos, comparing true boxes with the model's boxes.
1. Large damage (glass shatter, flat tire, broken lamp) is almost always found, with confidence 0.90 or higher.
2. Shallow dents on dark, glossy paint are often missed or found with low confidence (0.51–0.68, vs 0.74–0.93 on light paint). On dark paint a dent shows only as a bent reflection.
3. Dent and scratch are often labelled as overlapping boxes on the same area, so the "right answer" is unclear. Neither bigger photos (exp02) nor a bigger model (exp03) improved these two classes, which fits this explanation.
4. Small scratches at the edge of a large dent, and very small cracks, are often missed.
5. Some "false alarms" are real damage with no label, and some cases cannot be decided even by a person.

## Demo
A private Gradio app in Colab (`app/app.py`, run with `share=False`). It first checks photo quality with OpenCV, then shows the damage boxes with the thresholds above.

![Demo: a front-crash photo with lamp broken, crack and dent found](results/demo/demo_front_crash.png)
*Test photo from Unsplash, not from CarDD. License plates blurred.*
- **Quality check:** warns (but does not reject) when sharpness (Laplacian variance) is below 85 or brightness is below 78. Both limits are the 5th percentile of the CarDD photos.
- **Test on photos from outside CarDD (Unsplash):**
  - A front-crash photo: lamp broken 0.89, crack 0.85, dent 0.71.
  - A blurred copy of a scratch photo: blur warning shown, and scratch confidence dropped from 0.61 to 0.53.
  - A darkened copy: dark warning shown. It also triggered the blur warning, because the Laplacian variance grows with contrast squared (499 × 0.35² ≈ 61).
  - **A green car with film-style colours: no damage found, even at confidence 0.05.** In grayscale the model found some scratches (up to 0.29), so unusual colours are part of the cause.

## Limitations
- CarDD photos are not Thai claim photos. Results may differ on Thai cars and on photos taken by customers with their phones (see the green car above).
- The model finds and names damage, but does not measure its size or estimate repair cost.
- Dent and scratch scores are limited by unclear, overlapping labels.
- Each experiment was run once (free Colab GPU), so differences of about 0.01 may be noise.

## How to run
Open the notebooks in Google Colab in this order: `01_data.ipynb` → `02_train.ipynb` → `03_evaluate.ipynb`. You need your own copy of CarDD from the authors. The trained model is not shared, so train your own before running `app/app.py`.

## Citation
Wang, X., Li, W., & Wu, Z. (2023). CarDD: A New Dataset for Vision-Based Car Damage Detection. IEEE Transactions on Intelligent Transportation Systems, 24(7), 7202–7214. https://doi.org/10.1109/TITS.2023.3258480
