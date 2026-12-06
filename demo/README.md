---
title: NeuroSense-Check
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# NeuroSense-Check demo

A small web app: 30 yes/no non-motor questions, plus optional 20-second smartwatch accelerometer recordings of
still-hand tests. It returns a research score, not a diagnosis.

## Files

| File | Where it comes from |
| --- | --- |
| `app.py` | in this folder |
| `neurosense_features.py` | in this folder |
| `requirements.txt` | in this folder |
| `neurosense_check_v2.joblib` | in this folder (the one-wrist model from run `24_CheckV2_20261204_144927`; re-create it with `pipeline/09_app_model_and_demo.py`) |

## Option 1: permanent public link (Hugging Face Spaces, free)

1. Make a free account at huggingface.co.
2. New Space → SDK **Gradio** → name it `neurosense-check` → Public.
3. Upload the five files in this folder (including this README, which tells Spaces how to start the app) (Files → Add file → Upload files).
4. Wait about two minutes for it to build. Your link is `https://huggingface.co/spaces/<your-username>/neurosense-check`.

## Option 2: quick link from Colab (lasts while the tab is open)

Run `pipeline/09_app_model_and_demo.py` in Colab. It prints a `…gradio.live` link at the end.

## Option 3: on your laptop

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860.

The model was trained on PADS (PhysioNet). Credit the PADS dataset wherever the demo is shown.
