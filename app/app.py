"""Private demo: upload a car photo, check its quality, and show the damage the model finds.

Run in Google Colab after training your own model (the trained model is not shared, because of the CarDD license).
Always keep share=False: this demo must not make a public link.
"""
import base64

import cv2
import gradio as gr
from ultralytics import YOLO

MODEL_PATH = "best.pt"    # change to your own trained model, e.g. f"{RUNS}/exp02_26s_1024/weights/best.pt"
IMGSZ = 1024              # exp02 was trained at 1024
SHARPNESS_MIN = 85        # 5% of CarDD photos are blurrier than this (Step 4)
BRIGHTNESS_MIN = 78       # 5% of CarDD photos are darker than this (Step 4)
THRESHOLD = {"dent": 0.35, "scratch": 0.35, "crack": 0.35,                    # hard to see: show more
             "glass shatter": 0.6, "lamp broken": 0.6, "tire flat": 0.6}     # easy to see: keep it clean
RED = (0, 0, 255)         # OpenCV colors are (Blue, Green, Red)

model = YOLO(MODEL_PATH)


def photo_quality(img_bgr):
    """Image processing with OpenCV: warn if the photo may be too blurry or too dark."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA)
    sharp, bright = cv2.Laplacian(gray, cv2.CV_64F).var(), gray.mean()
    notes = [f"Sharpness {sharp:.0f} (limit {SHARPNESS_MIN}), brightness {bright:.0f} (limit {BRIGHTNESS_MIN})"]
    if sharp < SHARPNESS_MIN:
        notes.append("Warning: the photo looks blurry, so the result may be less accurate.")
    if bright < BRIGHTNESS_MIN:
        notes.append("Warning: the photo is dark, so the result may be less accurate.")
    if len(notes) == 1:
        notes.append("Photo quality OK")
    return "\n".join(notes)


def to_html(img_bgr, max_side=1280):
    """Shrink the photo and put it inside the page as text (base64), so no file has to be served (needed in Colab)."""
    h, w = img_bgr.shape[:2]
    s = min(1, max_side / max(h, w))
    small = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}" style="max-width:100%">'


def detect(image_rgb):
    if image_rgb is None:
        return "", [["Please upload a photo", "-"]], ""
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)     # Gradio gives RGB; OpenCV and YOLO expect BGR
    result = model.predict(img_bgr, imgsz=IMGSZ, conf=min(THRESHOLD.values()), verbose=False)[0]
    drawn = img_bgr.copy()
    scale = max(drawn.shape[:2]) / 1000                     # bigger photo -> bigger text and lines
    rows = []
    for box, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        name = model.names[int(c)]
        if p < THRESHOLD[name]:                             # per-class threshold
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(drawn, (x1, y1), (x2, y2), RED, max(2, int(3 * scale)))
        cv2.putText(drawn, f"{name} {p:.2f}", (x1, max(y1 - 10, int(30 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, RED, max(2, int(2 * scale)))
        rows.append([name, round(p, 2)])
    return to_html(drawn), rows or [["No damage found", "-"]], photo_quality(img_bgr)


demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="numpy", label="Photo of the car"),
    outputs=[
        gr.HTML(label="Damage found"),
        gr.Dataframe(headers=["Damage type", "Confidence"], label="Details"),
        gr.Textbox(label="Photo quality check"),
    ],
    title="Car Damage Detection",
    description="Upload a photo of a damaged car. The model marks dents, scratches, cracks, broken glass, broken lamps and flat tires.",
)

if __name__ == "__main__":
    demo.launch(share=False)     # private: this must not make a public link
