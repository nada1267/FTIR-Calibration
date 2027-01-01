from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

N_WN = 257
SPEC = [f"wn_{i}" for i in range(1, N_WN + 1)]
TARGETS = ["TLC/SUM", "Starch/SUM"]
SOURCE_SCANNERS = [3, 4, 11, 22, 52]
ALL_SCANNERS = [3, 4, 11, 22, 41, 52, 74]
TRAIN_IDS = [3, 5, 6, 7, 8, 9, 10, 12, 14, 16, 17, 19, 20, 23, 25, 26, 28, 29, 30]
VAL_IDS = [1, 11, 15, 22, 24]
STANDARD_IDS = [28, 14, 12, 6, 16, 10]

class MSC_SG(BaseEstimator, TransformerMixin):
    """MSC followed by Savitzky-Golay smoothing, matching the notebook."""
    def fit(self, X, y=None):
        self.reference_ = np.mean(np.asarray(X, dtype=float), axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        corrected = np.zeros_like(X, dtype=float)
        for i, spectrum in enumerate(X):
            slope, intercept = np.polyfit(self.reference_, spectrum, 1)
            corrected[i] = spectrum - intercept if abs(slope) < 1e-10 else (spectrum - intercept) / slope
        return savgol_filter(corrected, window_length=11, polyorder=2, axis=1)


def load_scanner(path: Path):
    raw = pd.read_csv(path, header=None, dtype=str)
    is_header = raw[0].str.upper().str.contains("CM-1", na=False)
    if is_header.sum() != 1:
        raise ValueError(f"{path.name}: expected exactly one CM-1 header row")
    header, body = raw.loc[is_header].copy(), raw.loc[~is_header].copy()
    header = header.replace(r"^\s*$", np.nan, regex=True)
    body = body.replace(r"^\s*$", np.nan, regex=True)
    valid_cols = [0] + [c for c in raw.columns[1:] if body[c].notna().any()]
    body, header = body[valid_cols], header[valid_cols]
    if body.shape[1] != N_WN + 1:
        raise ValueError(f"{path.name}: expected 257 spectral columns, found {body.shape[1]-1}")
    axis = pd.to_numeric(header.iloc[0, 1:], errors="coerce").to_numpy(float)
    if len(axis) != N_WN or not np.isfinite(axis).all():
        raise ValueError(f"{path.name}: invalid wavenumber axis")
    reading_id = body.iloc[:, 0].str.strip()
    ids = reading_id.str.extract(r"^(\d+)(\d)$")
    if ids.isna().any().any():
        raise ValueError(f"{path.name}: invalid reading IDs")
    values = body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    values.columns = SPEC
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"Cannot infer scanner ID from {path.name}")
    meta = pd.DataFrame({"scanner": int(match.group(1)), "sample_id": ids[0].astype(int).to_numpy(), "repeat": ids[1].astype(int).to_numpy()})
    return pd.concat([meta, values.reset_index(drop=True)], axis=1), axis


def load_data(data_dir: Path):
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No scanner CSV files found in {data_dir}")
    frames, axes = [], {}
    for path in files:
        frame, axis = load_scanner(path)
        sid = int(frame.scanner.iloc[0])
        if sid in axes:
            raise ValueError(f"Duplicate scanner ID {sid}")
        frames.append(frame); axes[sid] = axis
    spectra = pd.concat(frames, ignore_index=True)
    ref_path = data_dir / "Reference values.xlsx"
    if not ref_path.exists():
        raise FileNotFoundError(f"Expected reference workbook: {ref_path}")
    ref = pd.read_excel(ref_path)
    id_col = "sample_id" if "sample_id" in ref.columns else ref.columns[0]
    ref = ref.rename(columns={id_col: "sample_id"})
    ref["sample_id"] = pd.to_numeric(ref["sample_id"], errors="coerce")
    ref = ref.dropna(subset=["sample_id"]).copy()
    ref["sample_id"] = ref.sample_id.astype(int)
    missing = [c for c in TARGETS if c not in ref.columns]
    if missing: raise ValueError(f"Reference workbook missing columns: {missing}")
    ref = ref[["sample_id"] + TARGETS].drop_duplicates()
    if ref.sample_id.duplicated().any(): raise ValueError("Conflicting duplicate reference rows")
    return spectra, axes, ref


def align_spectra(spectra, axes):
    if set(axes) != set(ALL_SCANNERS):
        raise ValueError(f"Expected scanner IDs {ALL_SCANNERS}; found {sorted(axes)}")
    low = max(float(np.min(a)) for a in axes.values())
    high = min(float(np.max(a)) for a in axes.values())
    grid = np.linspace(low, high, N_WN)
    out = spectra.copy()
    for scanner, group in spectra.groupby("scanner"):
        axis = np.asarray(axes[int(scanner)])
        order = np.argsort(axis)
        X = group[SPEC].to_numpy(float)[:, order]
        aligned = np.array([np.interp(grid, axis[order], row) for row in X])
        out.loc[group.index, SPEC] = aligned
    if not np.isfinite(out[SPEC].to_numpy(float)).all():
        raise ValueError("Spectra contain NaN or infinite values after alignment")
    return out, grid


def aggregate_samples(aligned, ref):
    means = aligned.groupby(["scanner", "sample_id"], as_index=False)[SPEC].mean()
    merged = means.merge(ref, on="sample_id", how="left", validate="many_to_one")
    labeled = merged.dropna(subset=TARGETS).copy()
    blind = merged[merged[TARGETS].isna().all(axis=1)].copy()
    return labeled, blind


def make_model(n_components):
    return Pipeline([("preprocessing", MSC_SG()), ("pls", PLSRegression(n_components=n_components, scale=True))])


def train_and_predict(data_dir: Path, output_dir: Path):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    spectra, axes, ref = load_data(data_dir)
    aligned, grid = align_spectra(spectra, axes)
    labeled, blind = aggregate_samples(aligned, ref)
    if sorted(labeled.sample_id.unique().tolist()) != sorted(TRAIN_IDS + VAL_IDS):
        raise ValueError("Labeled sample IDs differ from the frozen notebook split. Check the reference workbook.")
    if sorted(blind.sample_id.unique().tolist()) != [2, 4, 13, 18, 21, 27]:
        raise ValueError("Blind sample IDs differ from the expected six samples. Check input files.")
    # Reproduce the notebook's grouped holdout evaluation using the fixed 19/5 sample split.
    source = labeled[labeled.scanner.isin(SOURCE_SCANNERS)].copy()
    train = source[source.sample_id.isin(TRAIN_IDS)]
    val = labeled[(labeled.sample_id.isin(VAL_IDS)) & (labeled.scanner.isin(SOURCE_SCANNERS + [41]))].copy()
    metrics, val_rows = [], []
    evaluation_models = {}
    validation_biases = {}
    for target, ncomp in zip(TARGETS, [7, 12]):
        model = make_model(ncomp)
        model.fit(train[SPEC].to_numpy(float), train[target].to_numpy(float))
        evaluation_models[target] = model
        std = labeled[(labeled.scanner == 41) & labeled.sample_id.isin(STANDARD_IDS)]
        if std.sample_id.nunique() != 6: raise ValueError("Scanner 41: expected six paired standards for validation transfer comparison")
        raw_std = model.predict(std[SPEC].to_numpy(float)).ravel()
        validation_biases[target] = float(np.mean(std[target].to_numpy(float) - raw_std))
        for scanner, group in val.groupby("scanner"):
            pred = model.predict(group[SPEC].to_numpy(float)).ravel()
            y = group[target].to_numpy(float)
            metrics.append({"scanner": int(scanner), "target": target, "RMSE": mean_squared_error(y,pred)**0.5, "MAE": mean_absolute_error(y,pred), "R2": r2_score(y,pred) if len(y)>1 else np.nan})
            for sid, actual, estimate in zip(group.sample_id, y, pred):
                val_rows.append({"scanner":int(scanner),"sample_id":int(sid),"target":target,"actual":float(actual),"prediction":float(estimate),"residual":float(estimate-actual)})
    # Refit final models on all labeled source-scanner samples (24 x 5).
    final_models = {}
    for target, ncomp in zip(TARGETS, [7, 12]):
        final_models[target] = make_model(ncomp).fit(source[SPEC].to_numpy(float), source[target].to_numpy(float))
    # Scanner transfer offsets from the six paired standards. TLC remains uncorrected; Starch is corrected.
    biases = {}
    for scanner in [41, 74]:
        biases[scanner] = {}
        standards = labeled[(labeled.scanner == scanner) & labeled.sample_id.isin(STANDARD_IDS)]
        if standards.sample_id.nunique() != 6: raise ValueError(f"Scanner {scanner}: expected all six paired standards")
        for target in TARGETS:
            pred = final_models[target].predict(standards[SPEC].to_numpy(float)).ravel()
            bias = float(np.mean(standards[target].to_numpy(float) - pred))
            biases[scanner][target] = 0.0 if target == "TLC/SUM" else bias
    # Repeat-range thresholds from source scanner repeats, exactly as the notebook's 95th percentile approach.
    thresholds = {}
    for target in TARGETS:
        ranges=[]
        for (scanner,sid), group in aligned[aligned.scanner.isin(SOURCE_SCANNERS)].groupby(["scanner","sample_id"]):
            p=final_models[target].predict(group[SPEC].to_numpy(float)).ravel()
            ranges.append(float(p.max()-p.min()))
        thresholds[target]=float(np.percentile(ranges,95))
    # Inference: every blind sample on all seven scanners, preserving one row per scanner/sample.
    ref_bounds={t:(float(ref[t].min()),float(ref[t].max())) for t in TARGETS}
    rows=[]
    for (scanner,sid), group in aligned[aligned.sample_id.isin(blind.sample_id.unique())].groupby(["scanner","sample_id"]):
        if len(group)!=3: raise ValueError(f"Scanner {scanner}, sample {sid}: expected 3 repeats, found {len(group)}")
        out={"scanner_id":int(scanner),"sample_id":int(sid)}
        flags=[]
        for target in TARGETS:
            p=final_models[target].predict(group[SPEC].to_numpy(float)).ravel()
            mean=float(p.mean()); prange=float(p.max()-p.min())
            corrected=mean + (biases[int(scanner)][target] if int(scanner) in [41,74] else 0.0)
            out[target]=corrected
            outside=corrected < ref_bounds[target][0] or corrected > ref_bounds[target][1]
            flags.append(prange > thresholds[target] or outside)
        out["review"]=int(any(flags)); rows.append(out)
    predictions=pd.DataFrame(rows,columns=["scanner_id","sample_id","TLC/SUM","Starch/SUM","review"]).sort_values(["scanner_id","sample_id"])
    if len(predictions)!=42: raise ValueError(f"Expected 42 blind predictions, got {len(predictions)}")
    predictions.to_csv(output_dir/"predictions.csv",index=False,float_format="%.6f")
    joblib.dump({"models":final_models,"biases":biases,"thresholds":thresholds,"grid":grid,"spec":SPEC,"reference_bounds":ref_bounds},output_dir/"models.joblib")
    pd.DataFrame(metrics).to_csv(output_dir/"validation_metrics.csv",index=False)
    pd.DataFrame(val_rows).to_csv(output_dir/"validation_predictions.csv",index=False)
    with open(output_dir/"run_metadata.json","w",encoding="utf-8") as f:
        json.dump({"train_ids":TRAIN_IDS,"validation_ids":VAL_IDS,"standard_ids":STANDARD_IDS,"source_scanners":SOURCE_SCANNERS,"biases":biases,"validation_biases":validation_biases,"thresholds":thresholds,"reference_bounds":ref_bounds},f,indent=2)
    return predictions, pd.DataFrame(metrics), pd.DataFrame(val_rows), biases, thresholds
