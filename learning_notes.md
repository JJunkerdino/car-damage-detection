# Learning notes, in my own words

I built this project to teach myself computer vision, from raw data to a working demo. While I worked, I kept asking questions and tried to answer them myself before I checked. These notes are my own words from my working notes, in Thai, with an English translation under each one. I only fixed small typos.

When my first answer was wrong or only half right, I wrote down what I learned after checking.

---

## 1. Data

**Why remove near-duplicate photos that are in different splits?**

> หมายถึงว่าการที่มี data leakage คืออาจจะมีรูปคล้ายกันอยู่ใน train และ test ซึ่งจะทำให้ accuracy model สูง เพราะโมเดลเคยเทรนรูปคล้ายๆ แบบนี้มาก่อน ซึ่งไม่ดี เพราะมันใช้ข้อมูลเก่า แต่ไม่ได้ทำการ test จริงๆ

*Data leakage means a similar photo may be in both train and test. The model's score looks high because it has already trained on a photo like this. That is bad, because it uses old data and is not a real test.*

> ไม่อยากได้รูปเดียวกันคนละ split ไม่อยากให้จำคำตอบ

*I don't want the same photo in different splits. I don't want the model to memorize the answer.*

---

## 2. Metrics

**What do precision, recall, mAP50 and mAP50-95 mean?** (my first try, written in English)

> So precision is how correctly the model are to guess the Positive label? Recall mean, out of all the positive label exist out there, how many does the model found right? mAP50 is score from precision recall curve by viewing how much does the test box overlap with the real box right? mAP50-95 is like mAP50 right? but just using many Average point to make it more precise?

**What does mAP50 = 0.74 mean?**

> mAP50 คือ Mean average precision และ 0.74 คือประสิทธิภาพของโมเดลว่ามีความแม่นยำและความครบถ้วนอยู่ที่ 0.74 หรือ 74% เลขนี้มาจากค่า AP ของทุก PR Curve มาคำนวณ mean

*mAP50 is mean average precision. 0.74 shows how precise and how complete the model is: 0.74, or 74%. The number is the mean of the AP from every PR curve.*

What I learned: the "mean of the AP of each class" part was right. But 0.74 is not "74% correct". It is the average area under the precision-recall curves of the 6 classes.

---

## 3. Reading the training results

**What is `best.pt`?**

> สรุป best.pt คือการเซฟค่าที่ดีที่สุดของ epoch นั้นไว้ ถ้าอันต่อไปได้น้อยก็ใช้อันดีที่สุด อิงจาก mAP score

*best.pt saves the best epoch. If a later epoch scores lower, we keep the best one. "Best" is based on the mAP score.*

**Which damage type is easiest and hardest?**

> best = glass shatter having 0.955 mAP50-95 and worst is crack having 0.257 mAP50-95, because crack have small little damage and hard to see compare to glass shatter

**Is the model overfitting?**

> โมเดล overfit เล็กหน่อย เพราะ val/cls loss เพิ่มขึ้นหลังจากผ่าน epoch 50 ไป แต่ train ยังลดลง แปลว่ามีการจำรูปแบบได้ แต่ไม่เป็นปัญหาเพราะ mAP ไม่ได้ลดลง แค่เอนอยู่กับที่

*The model overfits a little. After epoch 50, val cls_loss goes up while train loss still goes down, so it is memorizing patterns. It is not a problem, because mAP does not drop; it just stays flat.*

**Why does val cls_loss go up?** (my first idea)

> คือรู้ว่าผิดแต่ก็ยังตอบผิด เพราะจำได้ว่าข้อนี้ตอบแบบนั้นหรอ เลยทำให้ Classification loss สูงขึ้นเพราะ Classification ผิด

*So it knows it's wrong but still answers wrong, because it remembers answering that way? So the classification loss goes up because the classification is wrong?*

What I learned: the model does not "know" it is wrong. It learns cues that only exist in the training photos, becomes over-confident, and is confidently wrong on new photos. The loss punishes confident mistakes heavily, so the average val loss rises, even though mAP stays flat.

**What happens in each epoch?**

> epoch 100 อัน เทรนรูปเซ็ตเดิม 100 ครั้งใช่มั้ย แต่เอาไปเช็คใน val เป็นรูปใหม่ๆ หรอ

*100 epochs means training on the same photos 100 times, and then checking on val, which are new photos?*

What I learned: yes. The val photos are the same 810 photos every epoch, but the model never learns from them. My own choices still use val, so the test set is used only once at the end.

---

## 4. Experiments

**exp02 hypothesis, written before training**

> ผมคิดว่า imgsz=1024 จะทำให้ crack ดีขึ้น เพราะขนาดภาพ แต่ต้องแลกกับเวลา train

*I think imgsz=1024 will make crack better, because of the image size, but it costs training time.*

Result: correct. Crack improved the most (+0.045 mAP50-95).

**Why exp03 uses 640, not 1024**

> ที่เลือก 640 เพราะจาก exp02 ลองใช้ 1024 แล้วใช้เวลานานและหมดโควตา GPU อีกด้วย และการที่เราขยับจาก yolo26s เป็น yolo26m มันคงจะหนักขึ้นแน่นอน เพราะงั้นการเริ่มจากน้อยเพื่อให้เห็นการทำงาน โดยแลกกับเวลาไม่นานนักน่าจะดีกว่า เผื่อดูผลลัพธ์และตั้งข้อสันนิษฐาน

*I chose 640 because in exp02, 1024 took a long time and used up the GPU quota. Moving from yolo26s to yolo26m will surely be heavier. So it is better to start small, see how it works without spending too much time, then look at the results and form a hypothesis.*

**Choosing the final model**

> ถ้าจาก 3 train ที่เรารันมา ผมคิดว่าผมจะเลือก exp02 ถามว่าทำไมไม่เลือก 03 ทั้งที่โมเดลใหญ่ขึ้นและละเอียดขึ้น เพราะผมคิดว่า 03 mAP50-95 เพิ่มจาก 01 แค่เล็กน้อย 02 ก็เหมือนกัน เพิ่มบ้างไม่เพิ่มบ้าง แต่ว่า crack เพิ่มมาตั้ง 0.045 ... แต่ผมก็เชื่อว่ามันจะมีอันที่ดีกว่านี้ ถ้ามีเวลารันหรือ GPU โควตาเหลือเฟือ

*From the 3 runs, I would pick exp02. Why not exp03, even though it is a bigger model? Because exp03's mAP50-95 rose only a little over exp01. exp02 is similar, some classes up and some not, but crack rose by 0.045. I still believe a better model is possible with more time or GPU quota.*

What I learned: I first said exp02 was faster than exp03, but the numbers did not show that (8.9 vs 9.0 ms per photo). The real reasons are the crack score and the smaller model.

**Why a better crack score matters more than a lower lamp score**

> crack กับ lamp ผมว่า crack หายากกว่า lamp ยังไงการที่ crack สูงน่าจะดีกว่า เพราะ lamp เราก็รู้อยู่ว่ามันคือตรงไฟ ถ้าคิดว่ามีรอยมันก็ตรงไฟ แต่ crack มันคือทั้งคันเลย

*I think crack is harder to find than lamp, so a higher crack score is better. With lamp we already know where to look: if there is damage, it is at the lamp. But a crack can be anywhere on the whole car.*

---

## 5. Error analysis

**A "lamp broken" box with no label**

> มันเหมือนมีรอยเฉยๆ แต่มันก็เหมือน scotch tape เลยเดาไม่ได้

*It looks like just a mark, but it also looks like scotch tape, so I can't tell.*

What I learned: some cases cannot be decided even by a person. I wrote this one down as "unclear", not as a model mistake.

---

## 6. Confidence threshold

**My first choice: 0.5**

> ถ้าเกิดผมปล่อยให้ confidence น้อยกว่านี้ มันคงจะมีกล่องเต็มไปหมด แล้วยิ่งคะแนนน้อยอาจจะเป็น FP ด้วยซ้ำ ถ้างานนี้ต้องมีคนมาดูต่อก็ช่วยเขาครึ่งนึงก็ยังดี ... ถ้าให้ลดไปเรื่อยๆ มันก็จะทำให้โมเดลนี้ไม่ได้ช่วยอะไรเลย กล่องเยอะจนมองไม่เห็น ต้องมาดูอีกว่าอันไหน TP หรือ FP หรือ FN

*If I let the confidence go lower, the photo would be full of boxes, and low-score boxes are more likely to be false positives. If a person checks the result anyway, helping them with half the work is still good. If I keep lowering it, the model stops being useful: too many boxes to see, and the person has to check which are TP, FP or FN.*

Then I checked this with a count on all 810 val photos. Even at 0.25, the model drew fewer boxes than the true labels (2.01 vs 2.15 per photo), so "full of boxes" did not happen. That changed my choice.

**My final choice: 0.6, but 0.35 for dent, scratch and crack**

> ให้ทั้งหมดเป็น 0.6 แต่ 3 อันเป็น 0.35 เพราะอยากให้ confidence score ยังอยู่กลางๆ จะได้ช่วย human ได้ระดับนึงโดยไม่ FP เยอะ แต่ของ crack dent scratch ลดลงมา เพราะอยากให้โมเดลช่วยดู เพราะ 3 อันมองยากจริง คนอาจจะแยกไม่ออกด้วยซ้ำ จะได้ช่วยกันดูทั้งคนทั้งโมเดล

*All classes use 0.6, but these 3 use 0.35. I want the confidence to stay in the middle, so it helps the person without many false positives. Crack, dent and scratch get a lower cut-off because I want the model to help look for them. These 3 are really hard to see; a person may not even be able to tell them apart. This way the person and the model check together.*

---

## 7. Final test

**My prediction, before running the test set**

> ต่ำกว่าแน่นอน เพราะเรายังไม่ได้รันแบบเต็มที่เลย เราแค่ใช้ฟรี ติดโควตา แต่คงต่ำกว่าเล็กน้อย

*Surely lower than the paper, because we never trained at full power; we only used free Colab with a quota. But probably only a little lower.*

> งั้นผมคิดว่าต่ำกว่า ด้วย Backbone และ imgsize แต่คงต่ำกว่าไม่มาก เพราะเราเทรน 100 epoch

*Then I think it will be lower because of the backbone and image size, but not by much, because we trained for 100 epochs.*

Result: my prediction was wrong. The test score (mAP50-95 0.608) was on par with the paper's best model (0.606).
