"""Data loading and preprocessing for the TabAttackBench reproduction.

The pipeline follows the original TabAttackBench code (``data/get_datasets.py``),
including several details that are NOT described in the paper. They are marked
with "NOTE" below so that every deviation between the paper and the code is visible.

Final layout of every feature matrix:
    [numerical features (scaled to [0, 1])] + [one-hot columns of categorical features]
so the first ``n_numerical`` columns are always the numerical ones.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SPLIT_SEED = 42       # random_state used by the authors for both splits
TEST_FRACTION = 0.2   # 20% of all rows -> test set
VAL_FRACTION = 0.125  # 12.5% of the remaining 80% -> 10% of all rows

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

# Registry of the datasets used in this reproduction.
#   file        - file name inside data/raw/
#   target      - name of the label column
#   positive    - function deciding whether a raw label value becomes class 1
#   drop        - columns that are removed before anything else (identifiers)
#   categorical - names of categorical feature columns (everything else is numerical)
#   rows        - optional slice of rows to keep (used to split the wine data)
DATASETS = {
    "BreastCancer": dict(
        file="BreastCancer.csv", target="diagnosis",
        positive=lambda v: v == "M", drop=["id"], categorical=[], rows=None),
    # NOTE: the authors use ONE wine file and cut it by row index: the first 1599 rows
    # are the red wines and the remaining 4898 rows are the white wines.
    "WineQuality-Red": dict(
        file="WineQuality.arff", target="quality",
        positive=lambda v: float(v) >= 6, drop=[], categorical=[], rows=slice(0, 1599)),
    "WineQuality-White": dict(
        file="WineQuality.arff", target="quality",
        positive=lambda v: float(v) >= 6, drop=[], categorical=[], rows=slice(1599, None)),
    # NOTE: phoneme is missing from the authors' data_config.py, so the label orientation
    # (class "2" -> 1) is our own choice. It does not change accuracy or attack success rate.
    "phoneme": dict(
        file="phoneme.arff", target="Class",
        positive=lambda v: v == "2", drop=[], categorical=[], rows=None),
    "Adult": dict(
        file="Adult.data", target="income",
        positive=lambda v: v == ">50K", drop=[], rows=None,
        categorical=["workclass", "education", "marital_status", "occupation",
                     "relationship", "race", "sex", "native_country"]),
    "jm1": dict(
        file="jm1.arff", target="defects",
        positive=lambda v: v == "true", drop=[], categorical=[], rows=None),
    "house_16H": dict(
        file="house_16H.arff", target="binaryClass",
        positive=lambda v: v == "P", drop=[], categorical=[], rows=None),
}

AVAILABLE = list(DATASETS)


@dataclass
class TabularDataset:
    """One fully preprocessed dataset, split into train / validation / test."""
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    n_numerical: int            # number of numerical features (always the first columns)
    n_categorical: int          # number of ORIGINAL categorical features (before one-hot)
    n_total_rows: int           # number of rows before splitting
    categorical_sizes: List[int]  # one-hot columns per original categorical feature, in column order

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_encoded(self) -> int:
        """Number of one-hot columns that come from categorical features."""
        return self.n_features - self.n_numerical


def _read_raw(spec: dict, data_dir: Path) -> pd.DataFrame:
    """Reads one raw file and returns a DataFrame with plain Python strings / floats."""
    path = Path(data_dir) / spec["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run download_data.py first.")
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".arff":
        records, _meta = arff.loadarff(str(path))
        df = pd.DataFrame(records)
        # ARFF nominal values arrive as bytes (b'true'), so decode them to str.
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
    else:  # Adult.data: no header row, values separated by a comma plus optional spaces
        df = pd.read_csv(path, header=None, names=ADULT_COLUMNS, sep=r",\s*", engine="python")
    return df


def _impute_most_frequent(df: pd.DataFrame) -> pd.DataFrame:
    """Replaces '?' and missing values by the most frequent value of each column (as the authors do)."""
    df = df.copy()
    # Drop columns that are more than 50% empty (never happens for our datasets, kept for fidelity).
    df = df.dropna(axis=1, thresh=int(0.5 * len(df)))
    for col in df.columns:
        most_common = df[col].value_counts().index[0]  # value_counts ignores NaN
        df[col] = df[col].replace("?", most_common)
        df[col] = df[col].fillna(most_common)
    return df


def load_dataset(name: str, data_dir: Path = RAW_DIR) -> TabularDataset:
    """Loads, preprocesses and splits one dataset exactly as the TabAttackBench authors do."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {AVAILABLE}")
    spec = DATASETS[name]

    df = _read_raw(spec, data_dir)
    if spec["rows"] is not None:
        df = df.iloc[spec["rows"]]
    df = _impute_most_frequent(df)

    # Binary label: 1 for the "positive" raw value, 0 otherwise.
    y = df[spec["target"]].map(spec["positive"]).astype(np.int64).to_numpy()
    features = df.drop(columns=[spec["target"]] + spec["drop"])

    # Remove constant columns (a single unique value carries no information).
    features = features.loc[:, features.nunique() > 1]

    categorical_cols = [c for c in spec["categorical"] if c in features.columns]
    numerical_cols = [c for c in features.columns if c not in categorical_cols]

    # NOTE: min-max scaling is fitted on the WHOLE dataset before splitting (a mild data
    # leak), exactly as in the authors' code. It keeps every feature inside [0, 1].
    numerical = features[numerical_cols].astype(np.float64)
    scaled = MinMaxScaler().fit_transform(numerical)
    scaled = pd.DataFrame(np.clip(scaled, 0.0, 1.0), columns=numerical_cols, index=features.index)

    # One-hot encoding of categorical features, appended after the numerical columns.
    if categorical_cols:
        one_hot = pd.get_dummies(features[categorical_cols], columns=categorical_cols, dtype=float)
        encoded = pd.concat([scaled, one_hot], axis=1)
    else:
        encoded = scaled

    X = encoded.to_numpy(dtype=np.float32)

    # NOTE: the paper says "stratified sampling", but the authors' code uses a plain
    # random split. We follow the code.
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=TEST_FRACTION, random_state=SPLIT_SEED, shuffle=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=VAL_FRACTION, random_state=SPLIT_SEED, shuffle=True)

    return TabularDataset(
        name=name,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        feature_names=list(encoded.columns),
        n_numerical=len(numerical_cols),
        n_categorical=len(categorical_cols),
        n_total_rows=len(df),
        categorical_sizes=[int(features[c].nunique()) for c in categorical_cols],
    )
