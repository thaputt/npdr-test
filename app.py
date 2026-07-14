# -*- coding: utf-8 -*-
"""
NPDR Workshop Demo - Render deployment (Ignite by OnDemand)

Same app as the Hugging Face version (Grad-CAM + gallery + auto-crop), but
configured to run on Render's free tier:
  - binds to the PORT env var Render provides
  - server_name 0.0.0.0 so Render can route to it

Deploy: push this folder to a GitHub repo, then create a Render "Web Service"
from that repo. Render gives you a PERMANENT URL - make your QR from it ONCE.

Files needed in the repo:
  app.py                    (this file)
  requirements.txt
  NPDR_Workshop_2026.h5     (your model)
  classes.json              (your 4 class names, alphabetical order)
  game_images/              (5-6 neutrally-named images)

PREPROCESSING: feed RGB straight into preprocess_input (ResNet50 flips to BGR
internally). Do NOT manually convert to BGR first. Matches training.

FOR EDUCATION ONLY - NOT A MEDICAL DIAGNOSTIC TOOL.
"""

import os
# --- Render free-tier memory tuning (must be set before TF import) ---
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import json
import glob
import numpy as np
import cv2
import tensorflow as tf
import gradio as gr
from tensorflow.keras.applications.resnet50 import preprocess_input

MODEL_PATH = "NPDR_Workshop_2026.h5"
GAME_DIR = "game_images"
INPUT_SIZE = (224, 224)
LAST_CONV = "conv5_block3_out"

model = tf.keras.models.load_model(MODEL_PATH)

try:
    with open("classes.json") as f:
        CLASS_LABELS = json.load(f)
except FileNotFoundError:
    CLASS_LABELS = ["Mild", "Moderate", "No_DR", "Severe"]

DISCLAIMER = "For education only - NOT a medical diagnosis."


def autocrop_framed_region(rgb, min_area_frac=0.10):
    img = rgb.copy()
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area_frac * w * h:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and area > best_area:
            best = approx.reshape(4, 2).astype("float32")
            best_area = area
    if best is None:
        return img, False
    s = best.sum(1); d = np.diff(best, axis=1).ravel()
    tl = best[np.argmin(s)]; br = best[np.argmax(s)]
    tr = best[np.argmin(d)]; bl = best[np.argmax(d)]
    src = np.array([tl, tr, br, bl], dtype="float32")
    W = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    H = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if W < 40 or H < 40:
        return img, False
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (W, H)), True


def predict_and_gradcam(image, use_autocrop, show_gradcam):
    if image is None:
        return None, {"choose or upload an image": 1.0}, ""
    rgb = np.array(image)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, -1)
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]

    cropped = False
    if use_autocrop:
        rgb, cropped = autocrop_framed_region(rgb)

    disp = cv2.resize(rgb, INPUT_SIZE)
    x = preprocess_input(np.expand_dims(disp.astype("float32"), 0))

    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    label = CLASS_LABELS[idx]
    conf = float(preds[idx])
    label_probs = {CLASS_LABELS[i]: float(preds[i]) for i in range(len(CLASS_LABELS))}

    out_img = disp
    if show_gradcam:
        grad_model = tf.keras.models.Model(
            [model.inputs], [model.get_layer(LAST_CONV).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, predictions = grad_model(x)
            loss = predictions[:, idx]
        grads = tape.gradient(loss, conv_out)[0]
        pooled = tf.reduce_mean(grads, axis=(0, 1))
        conv_out = conv_out[0]
        heat = tf.reduce_sum(tf.multiply(pooled, conv_out), axis=-1).numpy()
        heat = np.maximum(heat, 0)
        if heat.max() != 0:
            heat /= heat.max()
        heat = cv2.resize(heat, INPUT_SIZE)
        heat = np.uint8(255 * heat)
        heat_color = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        out_img = cv2.addWeighted(disp, 0.6, heat_color, 0.4, 0)

    note = "auto-cropped to framed image" if cropped else "used full image"
    verdict = f"### AI: **{label}** ({conf:.0%})\n{note}\n\n{DISCLAIMER}"
    return out_img, label_probs, verdict


def load_gallery():
    if not os.path.isdir(GAME_DIR):
        return []
    return sorted(glob.glob(f"{GAME_DIR}/*.jpg") +
                  glob.glob(f"{GAME_DIR}/*.jpeg") +
                  glob.glob(f"{GAME_DIR}/*.png"))


GALLERY_FILES = load_gallery()

with gr.Blocks(title="NPDR Challenge - Human vs Machine") as demo:
    gr.Markdown(
        "## NPDR Challenge - Human vs Machine\n"
        "Pick from the gallery or upload/take a photo, then Submit. "
        "The AI predicts the grade and shows a Grad-CAM heatmap of where it looked.\n\n"
        + DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(sources=["upload", "webcam"], type="numpy", label="Image")
            with gr.Row():
                autocrop = gr.Checkbox(value=True, label="Auto-crop slide photo")
                gradcam = gr.Checkbox(value=True, label="Show Grad-CAM")
            submit = gr.Button("Submit", variant="primary")
            if GALLERY_FILES:
                gr.Markdown("#### Tap to load an image")
                gallery = gr.Gallery(value=GALLERY_FILES, columns=3, height="auto",
                                     show_label=False, allow_preview=False, object_fit="cover")
            else:
                gr.Markdown("_(put images in the game_images/ folder)_")
                gallery = None
        with gr.Column():
            out_img = gr.Image(label="What the AI saw (+ Grad-CAM)")
            out_lbl = gr.Label(num_top_classes=4, label="Confidence")
            out_txt = gr.Markdown()

    if gallery is not None:
        def pick(evt: gr.SelectData):
            return cv2.cvtColor(cv2.imread(GALLERY_FILES[evt.index]), cv2.COLOR_BGR2RGB)
        gallery.select(pick, outputs=inp)

    submit.click(predict_and_gradcam, [inp, autocrop, gradcam],
                 [out_img, out_lbl, out_txt])

if __name__ == "__main__":
    # Render provides the port via the PORT env var; bind to 0.0.0.0
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
