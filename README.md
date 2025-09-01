# Plastic vs Can — On‑Device (Web)

A single‑page web app that runs **entirely in the browser** to classify camera frames as **plastic** or **can** using **TensorFlow.js**.

## How to use
1. Open `index.html` on your phone (Chrome/Safari) or Chromebook.
2. Tap **Start Camera** (allow camera access).
3. Collect samples:
   - Tap **+ plastic** many times while showing plastic items.
   - Tap **+ can** many times while showing cans.
   - Do it under your real lighting/angles. Aim for 20–100 taps per class to start.
4. Watch **Prediction**; once confident (≥0.7), it stabilizes.
5. Use **Wake Lock** to keep the screen on.
6. Optional: **Connect Serial** (Chrome) to send `P` / `C` over USB to a microcontroller for actuators.

## Save / Load
- **Save samples** → downloads `samples.json` (your trained classifier).
- **Load samples** → re‑load `samples.json` later.
- You can also **Export/Import classifier** (same format).

## PWA / Offline
- Click **Install** to add to Home Screen. It caches files for offline use.
- First load requires internet (to fetch TF.js from a CDN). After that, it should work offline if the CDN responses are cached by the browser; for fully offline bundles, download TF.js locally and reference the files instead of the CDN.

## Notes
- Model: MobileNet (feature extractor) + KNN classifier (fast, on‑device training).
- If you want a fixed model (no button‑training), you can pre‑collect a dataset and train a small TF.js Dense head. This sample focuses on quick on‑device training.
- Web Serial only works on Chromium‑based browsers.
