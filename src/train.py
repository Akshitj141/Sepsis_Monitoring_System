import pickle
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from src.config import TEST_SIZE, RANDOM_STATE, MODEL_PATH
from src.data_loader import load_dataset

def train():
    print("Loading data...")
    X, y = load_dataset()

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("Training model...")
    model = RandomForestClassifier(
    n_estimators=300,              
    max_depth=14,                  
    min_samples_split=4,         
    class_weight={0:1, 1:3},      
    random_state=RANDOM_STATE,
    n_jobs=-1                      
)

    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"✅ Model trained in {train_time:.2f}s and saved!")

if __name__ == "__main__":
    train()