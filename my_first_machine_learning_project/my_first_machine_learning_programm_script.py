"""Train a small Titanic classifier and write a Kaggle-compatible submission."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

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


def _passenger_keys(ids):
    # CSV readers can infer 1 and 1.0 differently in the two files.
    keys = (
        ids.astype("string")
        .str.strip()
        .str.replace(r"^\+?0*([0-9]+)(?:\.0+)?$", r"\1", regex=True)
    )
    if keys.isna().any() or keys.eq("").any() or not keys.is_unique:
        raise ValueError("PassengerId must be present and unique")
    return keys


def features_engineering(df):
    """Build the same predictors for both files without learning from other rows."""
    missing = REQUIRED.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    ids = df["PassengerId"].copy()
    _passenger_keys(ids)

    # Pick columns explicitly so labels, names and identifiers never reach the model.
    features = df[["Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
    for name in features:
        try:
            values = pd.to_numeric(features[name], errors="raise")
        except (ValueError, TypeError):
            raise ValueError(f"{name} must contain numbers or missing values") from None
        if np.isinf(values).any():
            raise ValueError(f"{name} must contain finite values")
        features[name] = values
    fares = features.pop("Fare")
    features["FamilySize"] = 1 + features["Parch"] + features["SibSp"]
    features["Alone"] = features["FamilySize"].eq(1).astype(int)

    # log1p(0) is finite. Leave absent fares and ages for fold-specific imputation.
    features["LogFare"] = np.log1p(fares.where(fares >= 0))
    features["HasCabin"] = (
        df["Cabin"].astype("string").fillna("").str.strip().ne("").astype(int)
    )
    features["Female"] = df["Sex"].map({"female": 1, "male": 0})
    for port in ("S", "C", "Q"):
        features[f"Embarked_{port}"] = df["Embarked"].eq(port).fillna(False).astype(int)
    return features, ids


def prepare_split(train, test):
    """Check both inputs before spending time on the validation folds."""
    if train.empty or test.empty:
        raise ValueError("Both input files must contain passengers")
    if "Survived" not in train or "Survived" in test:
        raise ValueError("Only train.csv must contain Survived")
    features, train_ids = features_engineering(train)
    test_features, test_ids = features_engineering(test)
    if _passenger_keys(train_ids).isin(_passenger_keys(test_ids)).any():
        raise ValueError("PassengerId must be disjoint across train.csv and test.csv")
    return (features, train_ids), (test_features, test_ids)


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


def _refit(features, labels, test_features, ids, seed):
    model = build_model(seed).fit(features, labels)
    predictions = model.predict(test_features).astype(int)
    return model, pd.DataFrame({"PassengerId": ids, "Survived": predictions})


def fit_and_predict(train, test, seed=42):
    """Refit on every labeled passenger after evaluation and keep test row order."""
    (features, _), (test_features, ids) = prepare_split(train, test)
    return _refit(features, train["Survived"], test_features, ids, seed)


def _output_path(output, input_dir):
    path = Path(output)
    sources = {file.resolve() for file in Path(input_dir).glob("*.csv")}
    if path.resolve() in sources:
        raise ValueError("Choose an output path separate from the input CSV files")
    if path.is_symlink() or (
        path.exists() and (not path.is_file() or path.stat().st_nlink > 1)
    ):
        raise ValueError("Choose a regular output path without links")
    return path


def write_submission(submission, output=OUTPUT, input_dir=INPUT):
    """Replace only a complete submission. Retain suffix-based CSV compression."""
    path = _output_path(output, input_dir)
    if submission.empty or list(submission) != ["PassengerId", "Survived"]:
        raise ValueError("Expected predictions with PassengerId and Survived")
    _passenger_keys(submission["PassengerId"])
    if not submission["Survived"].isin([0, 1]).all():
        raise ValueError("Predictions must be either 0 or 1")
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".submission-", dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        submission.to_csv(temporary, index=False)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)


def run(input_dir=INPUT, output=OUTPUT, seed=42):
    input_dir = Path(input_dir)
    output = _output_path(output, input_dir)
    train = pd.read_csv(input_dir / "train.csv")
    test = pd.read_csv(input_dir / "test.csv")
    (features, _), (test_features, ids) = prepare_split(train, test)
    scores = evaluate(features, train["Survived"], seed)
    _, submission = _refit(features, train["Survived"], test_features, ids, seed)
    write_submission(submission, output, input_dir)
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
