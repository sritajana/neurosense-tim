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

The same app as `demo/`, rebuilt as a plain web page that runs the Python model in the visitor's browser with Pyodide, so it
can be hosted for free as a static page. The model is stored as plain coefficients in `model.json` (exported from
`demo/neurosense_check_v2.joblib`; predictions are identical to the original to within 1e-15), so scikit-learn is not
needed. Nothing a user enters leaves their device.

Files: `index.html` (page), `core.py` (scoring logic, same as `demo/app.py` without the Gradio interface), `neurosense_features.py`, `model.json`, and this README.

Research prototype. Not a medical device and not a diagnosis.
