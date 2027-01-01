# FTIR Calibration & Multi-Scanner Prediction

## Project Overview

A Python-based machine learning project for FTIR spectral analysis and quantitative prediction of:

- **TLC/SUM**
- **Starch/SUM**

The project develops a calibration pipeline using Partial Least Squares Regression (PLSR) to predict chemical measurements from FTIR spectra across multiple scanners.

It also investigates scanner-to-scanner variation and applies bias correction to improve prediction transfer.

## Key Features

- FTIR spectral preprocessing using Multiplicative Scatter Correction (MSC) and Savitzky–Golay smoothing.
- Spectral alignment across multiple scanners using interpolation.
- PLS Regression models for quantitative prediction.
- Validation using held-out physical samples.
- Scanner bias estimation using paired reference standards.
- Blind sample prediction across multiple scanners.
- Automated review flags for potentially unreliable predictions.
- Interactive HTML report with visualizations and performance metrics.
- Saved models for inference without retraining.

## Project Workflow

1. Load FTIR spectra and reference measurements.
2. Align spectra to a common wavenumber grid.
3. Average repeated measurements for each sample.
4. Apply spectral preprocessing.
5. Train and validate PLSR models.
6. Estimate scanner-specific bias corrections.
7. Generate predictions for blind samples.
8. Evaluate results and generate an interactive report.

## Project Structure

```text
FTIR-Calibration/
│
├── ftir_project/
│   ├── src/
│   │   └── ftir_project/
│   │       ├── pipeline.py
│   │       ├── inference.py
│   │       ├── cli.py
│   │       └── report.py
│   │
│   ├── tests/
│   │   └── test_pipeline.py
│   │
│   ├── outputs/
│   │   ├── models.joblib
│   │   ├── predictions.csv
│   │   ├── validation_metrics.csv
│   │   ├── validation_predictions.csv
│   │   ├── run_metadata.json
│   │   └── report.html
│   │
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── Instructions.md
│   └── README.md
│
└── .gitignore
```

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Joblib
- Plotly
- Pytest

## Installation

**Requirements:** Python 3.11 recommended.

Clone the repository:

```bash
git clone https://github.com/nada1267/FTIR-Calibration.git
cd FTIR-Calibration
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

## Dataset

The original FTIR dataset and reference measurements are not included in this repository.

To run the complete pipeline, provide the required scanner CSV files and reference Excel file in the expected data directory.

Refer to `Instructions.md` for the required file structure and execution details.

## Running the Project

Run the complete analysis pipeline:

```bash
python -m ftir_project.cli --data-dir "path/to/data" --output-dir outputs
```

## Inference Using Saved Models

Predictions can also be generated using previously saved models without retraining.

Refer to `Instructions.md` for the inference command and required input structure.

## Testing

Run the project tests:

```bash
pytest -q
```

## Generated Outputs

| File | Description |
|---|---|
| `models.joblib` | Saved trained models and calibration settings |
| `predictions.csv` | Blind sample predictions |
| `validation_metrics.csv` | Validation performance metrics |
| `validation_predictions.csv` | Actual and predicted validation values |
| `run_metadata.json` | Run configuration and calibration metadata |
| `report.html` | Interactive HTML analysis report |

## Notes and Limitations

- Validation uses held-out physical samples to reduce data leakage between repeated measurements.
- Scanner bias correction is estimated using selected paired reference standards.
- Review flags are screening indicators, not validated chemical acceptance criteria or prediction intervals.
- Performance on unseen scanners or samples may differ from the reported validation results.

---

**Project:** FTIR Calibration & Multi-Scanner Prediction  
**Author:** Nada Ayman  
**GitHub:** [nada1267](https://github.com/nada1267)
