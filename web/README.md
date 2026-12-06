---
title: NeuroSense-Check
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

# NeuroSense-Check (browser version)

The same app as `demo/`, rebuilt to run entirely in the visitor's browser with Gradio-Lite, so it can be hosted for
free as a static page. The model is stored as plain coefficients in `model.json` (exported from
`demo/neurosense_check_v2.joblib`; predictions are identical to the original to within 1e-15), so scikit-learn is not
needed. Nothing a user enters leaves their device.

Files: `index.html`, `app.py`, `neurosense_features.py`, `model.json`, and this README.

Research prototype. Not a medical device and not a diagnosis.
