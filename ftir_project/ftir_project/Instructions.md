# FTIR calibration project — local reproduction

## What this project does

- Reads the seven scanner CSV files and `Reference values.xlsx` from your computer.
- Recreates the shared 257-point wavenumber grid and averages the three repeat spectra for model fitting.
- Evaluates the frozen MSC + Savitzky–Golay + PLS method using the notebook's physical-sample split.
- Refits the final models on the 24 labeled samples from scanners 3, 4, 11, 22 and 52.
- Calculates transfer offsets for scanners 41 and 74 from the six paired standards only. TLC/SUM remains uncorrected; Starch/SUM receives the bias correction.
- Scores the six blind samples on all seven scanners, producing 42 rows in `predictions.csv`.
- Builds an HTML report with embedded charts. It can be opened offline after generation.

## 1. Folder setup

Keep the source data in the same folder structure used in the notebook. The data folder must contain:

- The seven scanner CSV files (their filenames must end with scanner IDs 3, 4, 11, 22, 41, 52 and 74).
- `Reference values.xlsx` with `sample_id`, `TLC/SUM` and `Starch/SUM` columns (or the sample ID in the first column).

Do not place unrelated CSV files in that folder.

## 2. Create the environment (Windows PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.11 is recommended. If PowerShell blocks activation, run the commands using `.venv\Scripts\python.exe` instead.

## 3. Run the complete analysis and inference

Replace the path below with the location of your existing `data` folder:

```powershell
python -m pip install -e .
python -m ftir_project.cli --data-dir "D:\iti Task\data-20261229T065914Z-1-001\data" --output-dir outputs
```

If editable installation is not desired, run with `PYTHONPATH=src`:

```powershell
$env:PYTHONPATH="src"
python -m ftir_project.cli --data-dir "D:\path\to\data" --output-dir outputs
```

## 4. Output files

- `outputs/predictions.csv`: exactly 42 rows and the requested columns, in this order: `scanner_id,sample_id,TLC/SUM,Starch/SUM,review`.
- `outputs/models.joblib`: fitted final models, transfer offsets, thresholds and grid. The CLI currently trains and saves these models as part of the reproducible run.
- `outputs/validation_metrics.csv`: metrics on the five held-out physical samples, by scanner and target.
- `outputs/validation_predictions.csv`: actual, predicted and residual values used in the report.
- `outputs/run_metadata.json`: split IDs, standards, offsets, thresholds and observed reference bounds.
- `outputs/report.html`: interactive report. Open it in Chrome/Edge; chart data is embedded and does not require internet access.

## 5. Run inference later from saved models

The first run creates `outputs/models.joblib`. To avoid retraining, run the following from the project root:

```powershell
$env:PYTHONPATH="src"
python -c "from pathlib import Path; from ftir_project.inference import predict_from_saved; predict_from_saved(Path(r'D:\path\to\data'), Path('outputs/models.joblib'), Path('outputs/predictions.csv'))"
```

This reloads the saved model bundle, reads and aligns current scanner files, and writes the blind predictions.

## 6. Tests

```powershell
$env:PYTHONPATH="src"
pytest -q
```

## 7. Important interpretation notes

- The split is by physical sample ID, not by individual repeat or scanner row, to avoid repeat leakage.
- Validation has only five held-out physical samples. Treat the reported metrics as preliminary.
- The six paired standards are selected from the training IDs. The remaining labeled Scanner 74 spectra are not used for fitting or transfer correction.
- `review=1` is a screening flag if either target exceeds its 95th-percentile source repeat-range threshold or falls outside the observed labeled-reference range. It is not a validated prediction interval or a chemical acceptance criterion.
- Negative or unusual estimates should be reviewed; do not silently clip predictions because clipping changes model output.
