from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class MetadataProcessor:
    numeric_cols: List[str]
    categorical_cols: List[str]
    numeric_means: Dict[str, float] = None
    numeric_stds: Dict[str, float] = None
    category_maps: Dict[str, Dict[str, int]] = None

    def fit(self, df: pd.DataFrame) -> None:
        self.numeric_means = {}
        self.numeric_stds = {}
        self.category_maps = {}
        for col in self.numeric_cols:
            vals = pd.to_numeric(df[col], errors="coerce")
            self.numeric_means[col] = float(vals.mean()) if not vals.dropna().empty else 0.0
            std = float(vals.std()) if not vals.dropna().empty else 1.0
            self.numeric_stds[col] = std if std > 1e-8 else 1.0
        for col in self.categorical_cols:
            series = df[col].fillna("unknown").astype(str)
            categories = sorted(series.unique().tolist())
            self.category_maps[col] = {cat: idx for idx, cat in enumerate(categories)}

    def transform_row(self, row: pd.Series) -> np.ndarray:
        features = []
        for col in self.numeric_cols:
            value = pd.to_numeric(row.get(col, np.nan), errors="coerce")
            if pd.isna(value):
                value = self.numeric_means[col]
            value = (float(value) - self.numeric_means[col]) / self.numeric_stds[col]
            features.append(value)
        for col in self.categorical_cols:
            mapping = self.category_maps[col]
            series_val = str(row.get(col, "unknown")) if pd.notna(row.get(col, np.nan)) else "unknown"
            if series_val not in mapping:
                series_val = "unknown" if "unknown" in mapping else list(mapping.keys())[0]
            one_hot = np.zeros(len(mapping), dtype=np.float32)
            one_hot[mapping[series_val]] = 1.0
            features.extend(one_hot.tolist())
        return np.asarray(features, dtype=np.float32)

    @property
    def output_dim(self) -> int:
        cat_dim = sum(len(v) for v in self.category_maps.values()) if self.category_maps else 0
        return len(self.numeric_cols) + cat_dim
