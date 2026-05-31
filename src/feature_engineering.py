from src.config import FEATURES
import numpy as np

def extract_features(df):
    features = {}

    for col in FEATURES:
        if col not in df.columns:
            continue

        # 🔥 Handle missing values
        values = df[col].ffill().bfill()

        if values.isnull().all():
            values = np.zeros(len(values))

        # BASIC FEATURES
        features[f"{col}_mean"] = values.mean()
        features[f"{col}_max"] = values.max()
        features[f"{col}_min"] = values.min()
        features[f"{col}_last"] = values.iloc[-1]
        features[f"{col}_std"] = values.std()

        # 🔥 TEMPORAL FEATURES (NEW)
        first = values.iloc[0]
        last = values.iloc[-1]

        features[f"{col}_trend"] = last - first
        features[f"{col}_first"] = first
        features[f"{col}_range"] = values.max() - values.min()

        # Early-stage signal
        if len(values) >= 5:
            features[f"{col}_early_mean"] = values.iloc[:5].mean()
        else:
            features[f"{col}_early_mean"] = values.mean()

    # LABEL
    label = df["SepsisLabel"].max()

    return features, label