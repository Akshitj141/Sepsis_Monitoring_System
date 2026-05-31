import os
import pandas as pd
from src.config import DATA_PATH
from src.preprocess import clean_data
from src.feature_engineering import extract_features

def load_dataset():
    X, y = [], []

    files = os.listdir(DATA_PATH)
    print(f"📂 Found {len(files)} files")

    for i, file in enumerate(files):
        if not file.endswith(".psv"):
            continue

        path = os.path.join(DATA_PATH, file)
        print(f"📄 Processing ({i+1}/{len(files)}): {file}")

        try:
            # 🔥 Safe file reading
            df = pd.read_csv(path, sep="|", encoding="latin1")

            # Skip empty files
            if df.empty:
                print(f"⚠️ Skipping empty file: {file}")
                continue

            df = clean_data(df)

            feat, label = extract_features(df)

            X.append(feat)
            y.append(label)

        except Exception as e:
            print(f"❌ Error in {file}: {e}")
            continue

    # Convert to DataFrame
    X = pd.DataFrame(X)
    y = pd.Series(y)

    print("\n✅ Dataset Loaded Successfully!")
    print("Shape:", X.shape)
    print("Sepsis cases:", y.sum())

    return X, y