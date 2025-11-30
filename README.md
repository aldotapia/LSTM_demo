# LSTM_demo

![](./assets/logo_mfl.png)

*Description*: Playground for streamflow prediction using an LSTM, a Shiny Express front-end to configure runs, and Quarto documents for reporting.

This is a **toy example** and the objective is to give a first approach to LSTM without coding, and to showcase Quarto and Shiny as great tools for building hands-on tools.

## Setup
- Create env and install deps:
  ```bash
  conda create -n lstm python=3.12.12
  conda activate lstm
  pip install -r requeriments.txt
  ```
- Install [Quarto](https://quarto.org/docs/get-started/) and TinyTeX (for PDF output):
  ```bash
  quarto install tinytex
  ```
- Register the kernel for notebooks/Quarto:
  ```bash
  conda activate lstm && python -m ipykernel install --user --name lstm --display-name "Python (lstm)"
  ```

## Shiny app (parameter builder)
- File: `app.py`
- Run: `shiny run --reload app.py`
- What it does:
  - Choose experiment name, seed, base feature columns, PET/RH toggles, normalization, train/val split, model hyperparameters (LSTM units/dropout, dense layers), loss/metrics, regularization, and output PDF name.
  - Builds and runs `quarto render document.qmd` with `--execute-param ...` so the report uses your selections.
  - Shows command preview, status, and logs after running Quarto.

## Reports and documents
- Main report: `document.qmd` (PDF via Quarto).
  - Uses selected features from the app (CSV/list/mask) and seed for reproducibility (`numpy`, `random`, `tensorflow`).
  - Produces histograms for selected inputs, target distribution, training curves, observed vs simulated plot, scatter/Q-Q diagnostics, and NSE/KGE metrics.
  - Render manually with, e.g.:
    ```
    quarto render document.qmd \
      --execute-param exp_name=demo \
      --execute-param base_features_csv="prcp(mm/day)" \
      --execute-param seed=42
    ```
    (Combine params as needed; PET/RH toggles come from the app unless overridden similarly.)
- Other docs:
  - `presentation.qmd`: slides (revealjs).

## Data and outputs
- Input data under `data/` (forcing and streamflow). If you want to change the input data, modify these files or the paths in `document.qmd`. This repo provides 3 example catchments (chosen randomly from the CAMELS dataset), you can add any others by following the same format.
- Generated artifacts go to `out/` (train/test splits, scaler, models, rendered PDFs).

## Notes
- Keep feature names exactly as listed in the checkboxes: `dayl(s)`, `prcp(mm/day)`, `srad(W/m2)`, `swe(mm)`, `tmax(C)`, `tmin(C)`, `vp(Pa)`.
- Seed controls randomness for `numpy`, `random`, and `tensorflow`.
- Quarto renders require `quarto` on PATH; TinyTeX is needed for PDF output.
- If rendering via the app fails with module errors, ensure you’ve activated `conda activate lstm` and installed all deps (including `nbformat`).
