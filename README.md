# NPDR Workshop Demo — Deploy on Render (no card, no Hugging Face)

Permanent URL for your Gradio app, free tier, deployed from a GitHub repo.
Make your QR code from the Render URL ONCE — it never changes.

## Files in this repo
- `app.py` — the Gradio app (Grad-CAM + gallery + auto-crop)
- `requirements.txt` — Python packages
- `packages.txt` — system libs OpenCV needs
- `render.yaml` — Render service config (auto-detected)
- `NPDR_Workshop_2026.h5` — YOUR MODEL (add this yourself, see below)
- `classes.json` — YOUR class names (add this, see below)
- `game_images/` — 5–6 game images, neutral names like image_01.jpg

## Before you upload: add your 2 missing files
1. **Model:** put `NPDR_Workshop_2026.h5` (downloaded from Google Drive) in this folder.
2. **classes.json:** in Colab run `print(train_data.class_indices)`, then create
   `classes.json` listing the names in that index order, e.g.:
   `["Mild", "Moderate", "No_DR", "Severe"]`
3. Put your game images in `game_images/` (image_01.jpg … image_06.jpg).

## Step-by-step deploy

### A. Put files on GitHub (no card)
1. Make a free account at github.com.
2. Click **+** (top right) → **New repository** → name it `npdr-workshop` → **Public** → Create.
3. On the repo page → **Add file** → **Upload files**.
4. Drag in ALL files: app.py, requirements.txt, packages.txt, render.yaml,
   NPDR_Workshop_2026.h5, classes.json, and the game_images folder.
   - If the .h5 model is over 25MB, GitHub's web upload may reject it. If so, either:
     use GitHub Desktop app (handles big files), OR keep the model under 25MB, OR
     tell me and I'll give you the Git LFS steps.
5. Click **Commit changes**.

### B. Deploy on Render (no card)
1. Make a free account at render.com (sign up **with your GitHub account** — easiest).
2. Dashboard → **New +** → **Web Service**.
3. Connect your `npdr-workshop` GitHub repo.
4. Render auto-reads `render.yaml`. Confirm:
   - Runtime: Python 3
   - Plan: **Free**
   - Build: `pip install -r requirements.txt`
   - Start: `python app.py`
5. Click **Create Web Service**. First build takes ~5–10 min (installing TensorFlow).
6. When it says **Live**, your permanent URL appears at the top:
   `https://npdr-workshop.onrender.com` (or similar). Make your QR from THIS.

## Two things to know about Render free tier
- **Sleeps after 15 min idle**, wakes in ~50 sec. Open your URL ~2 min before the
  workshop so it's awake when the audience scans.
- **512 MB RAM.** TensorFlow is heavy. If the app crashes on load with an out-of-memory
  error, check the Render **Logs** tab and tell me — we have fallback options.

## Checklist
- [ ] classes.json order matches train_data.class_indices
- [ ] model + images uploaded to the repo
- [ ] Render shows "Live"
- [ ] tested all game images through the URL
- [ ] QR points to the .onrender.com URL

FOR EDUCATION ONLY — keep the disclaimer visible.
