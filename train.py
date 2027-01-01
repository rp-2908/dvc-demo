import json
from pathlib import Path

import pickle
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    random_state = params["base"]["random_state"]
    target_col = params["base"]["target_col"]
    raw_path = params["data"]["raw_path"]
    test_size = params["data"]["test_size"]

    train_cfg = params["train"]
    model_type = train_cfg["model_type"]
    if model_type != "RandomForestClassifier":
        raise ValueError(f"Unsupported model_type: {model_type}")

    metrics_file = params["evaluate"]["metrics_file"]

    df = pd.read_csv(raw_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=train_cfg["n_estimators"],
        max_depth=train_cfg["max_depth"],
        min_samples_split=train_cfg["min_samples_split"],
        criterion=train_cfg["criterion"],
        random_state=random_state,
    )


    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1_weighted": float(f1_score(y_test, preds, average="weighted")),
    }

    model_path = Path("models/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)


    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved {model_path} and {metrics_file}: {metrics}")


if __name__ == "__main__":
    main()