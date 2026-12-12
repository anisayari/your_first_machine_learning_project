"""Train a small Titanic classifier and write a Kaggle-compatible submission."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
OUTPUT = ROOT / "outputs" / "submission.csv"
REQUIRED = {
    "PassengerId",
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Sex",
    "Cabin",
    "Embarked",
}


def features_engineering(df):
    """Build the same predictors for both files without learning from other rows."""
    missing = REQUIRED.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    ids = df["PassengerId"].copy()
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("PassengerId must be present and unique")

    # Pick columns explicitly so labels, names and identifiers never reach the model.
    features = df[["Pclass", "Age", "SibSp", "Parch"]].copy()
    features["FamilySize"] = 1 + features["Parch"] + features["SibSp"]
    features["Alone"] = features["FamilySize"].eq(1).astype(int)

    # log1p(0) is finite. Leave absent fares and ages for fold-specific imputation.
    features["LogFare"] = np.log1p(df["Fare"].where(df["Fare"] >= 0))
    features["HasCabin"] = df["Cabin"].fillna("").str.strip().ne("").astype(int)
    features["Female"] = df["Sex"].map({"female": 1, "male": 0})
    for port in ("S", "C", "Q"):
        features[f"Embarked_{port}"] = df["Embarked"].eq(port).fillna(False).astype(int)
    return features, ids


def build_model(seed=42):
    """Cross-validation fits a separate imputer on each training fold."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            min_child_weight=2,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=1,
            random_state=seed,
        ),
    )


def evaluate(features, labels, seed=42):
    """Compare two models on identical held-out passengers."""
    if labels.isna().any() or set(labels) != {0, 1} or labels.value_counts().min() < 5:
        raise ValueError("Survived must contain at least five examples of both 0 and 1")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    models = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "XGBoost": build_model(seed),
    }
    return pd.DataFrame(
        {
            name: cross_val_score(
                model,
                features,
                labels,
                cv=folds,
                scoring="accuracy",
                error_score="raise",
            )
            for name, model in models.items()
        },
        index=pd.RangeIndex(1, 6, name="Fold"),
    )


def fit_and_predict(train, test, seed=42):
    """Refit on every labeled passenger after evaluation and keep test row order."""
    features, _ = features_engineering(train)
    test_features, ids = features_engineering(test)
    model = build_model(seed).fit(features, train["Survived"])
    predictions = model.predict(test_features).astype(int)
    return model, pd.DataFrame({"PassengerId": ids, "Survived": predictions})


def run(input_dir=INPUT, output=OUTPUT, seed=42):
    input_dir, output = Path(input_dir), Path(output)
    if output.resolve() in {file.resolve() for file in input_dir.glob("*.csv")}:
        raise ValueError("Choose an output path outside the input CSV files")
    train = pd.read_csv(input_dir / "train.csv")
    test = pd.read_csv(input_dir / "test.csv")
    features, _ = features_engineering(train)
    scores = evaluate(features, train["Survived"], seed)
    _, submission = fit_and_predict(train, test, seed)
    output.parent.mkdir(exist_ok=True, parents=True)
    submission.to_csv(output, index=False)
    return scores, submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT,
        help="Directory with train.csv and test.csv",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        scores, submission = run(args.input_dir, args.output, args.seed)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print("Five-fold validation accuracy")
    print(scores.round(3))
    print("Mean accuracy")
    print(scores.mean().round(3))
    print(f"Wrote {len(submission)} predictions to {args.output}")


if __name__ == "__main__":
    main()
