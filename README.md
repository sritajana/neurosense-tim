# NeuroSense: task-intensity matching for cross-device smartwatch screening of Parkinson's disease

Code for the BITS Pilani Dubai Campus design project (BIOT F376, 2026) and the accompanying manuscript
*"Task-intensity matching for cross-device smartwatch screening of Parkinson's disease"*.

> **Research prototype. Not a medical device and not a diagnosis.**
>
> **Live demo:** https://huggingface.co/spaces/sritsss/neurosense-check (runs in your browser; nothing you enter leaves your device)

## What this project found

A Parkinson's model trained on one smartwatch dataset (PADS) did well inside that dataset but reversed on another
smartwatch (AUC 0.331). The cause was physiological. People with Parkinson's move **more** than controls in still
tasks (rest tremor) and **less** in vigorous tasks (slowness). Averaging all tasks mixes these opposite effects, and
the mix differs between studies.

**Task-intensity matching (TIM)** ranks each dataset's tasks by how much people move (no labels needed), then
compares the stillest tasks with the stillest and the most vigorous with the most vigorous.

![TIM](figures/fig1_tim_schematic.png)

| Test | All tasks pooled (AUC) | TIM (AUC) | Status |
| --- | --- | --- | --- |
| BIOCLITE (24 PD / 16 controls) | 0.479 | 0.719 | Exploratory: TIM was designed after this failure |
| Monipar (21 / 7) | 0.769 | 0.918 (95% CI 0.80–1.00), DeLong p = 0.042 | Pre-specified: **passed** |
| PD-BioStampRC21 (17 / 17) | 0.713 | 0.720, p = 0.46 | Pre-specified: **not passed** |

Inside PADS (nested cross-validation), watch + 30-item non-motor questionnaire reached 89.9% (85.4–94.4) and
92.0% (88.3–95.8) balanced accuracy over two runs, matching the published 91.16%. A one-wrist model reached
89.8% (85.8–93.8).

## Repository layout

```
pipeline/            one script per analysis, each written to run as a single Google Colab cell
  01_pads_nested_cv_benchmark.py   watch, questionnaire, stacked; PD vs other disorders; age check
  02_pads_stacking.py              stacking run with out-of-fold predictions saved
  03_pads_holdout_80_20.py         single 80:20 train/test split (seed 42)
  04_task_direction_flip.py        PD effect by task, ordered by intensity
  05_bioclite_tim_transfer.py      PADS -> BIOCLITE, pooled vs TIM
  06_external_monipar_biostamp.py  the two pre-specified external tests (writes the hashed plan first)
  07_confidence_intervals.py       Nadeau-Bengio corrected intervals from saved fold results
  08_block_sensitivity_posthoc.py  post-hoc: 2, 3, 4 or 5 intensity blocks
  09_app_model_and_demo.py         trains the one-wrist app model and launches the demo
  10_extra_figures.py              questionnaire and task-direction figures
demo/                Gradio app (NeuroSense-Check), runs on a server or laptop
web/                 the same app running fully in the browser (Gradio-Lite), free static hosting
analysis_plans/      SHA-256-hashed analysis plans for the external tests
figures/             figures used in the manuscript
```

## Data (not included)

No participant data are stored in this repository. Download each dataset from its source and accept its terms:

| Dataset | Source |
| --- | --- |
| PADS | PhysioNet, doi:10.13026/m0w9-zx22 |
| Monipar | Zenodo, record 8104853 (downloaded automatically by script 06) |
| PD-BioStampRC21 | IEEE DataPort, doi:10.21227/g2g8-1503 (save the clinical table as `biostamp_clinic.csv`) |
| BIOCLITE | from the BioClite study team (Polvorinos-Fernández et al., JMIR Res Protoc 2025) |

The scripts expect the folder layout used in the project's Google Drive (`MyDrive/NeuroSense/raw_data/...` and
`MyDrive/NeuroSense_BIOCLITE_Validation/`). Change the paths at the top of each script if yours differ.

## How to run

1. Open Google Colab, mount Drive, and paste one script from `pipeline/` into a cell.
2. Run them in number order. Every script writes to a new time-stamped folder and never overwrites earlier output.
3. Seeds are fixed (42). All splits are by participant; model selection, scaling and thresholds are fitted inside
   training folds only.

Local runs: `pip install -r requirements.txt`, then set `NS_DRIVE` to the folder holding the data.

## Demo

See [`web/README.md`](web/README.md) for the free browser version and [`demo/README.md`](demo/README.md) for the server version. The demo asks the 30 non-motor questions and optionally takes 20-second
accelerometer recordings from a smartwatch.

## Limitations

The external cohorts are small, one of the two pre-specified tests failed, the analysis plans were hashed but not
publicly registered, all participants were already diagnosed, and the questionnaire was answered by people who knew
their diagnosis. See the manuscript for details.

## Citation

If you use this code, please cite the manuscript (details will be added on publication) and the four datasets above.

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences.
