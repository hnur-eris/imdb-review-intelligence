
from pathlib import Path
import pandas as pd


DATA_DIR = Path("data/processed")


def load_splits():
    """Load the prepared IMDb train, validation and test sets."""

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    return train, validation, test


def validate_splits(train, validation, test):
    """Validate dataset structure and prevent split leakage."""

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    for name, df in splits.items():

        if not {"text", "label"}.issubset(df.columns):
            raise ValueError(f"Invalid columns in {name}.")

        if df["text"].isna().any():
            raise ValueError(f"Missing text in {name}.")

        if df["label"].isna().any():
            raise ValueError(f"Missing labels in {name}.")

        if not set(df["label"].unique()).issubset({0, 1}):
            raise ValueError(f"Invalid labels in {name}.")

        if (df["text"].str.strip() == "").any():
            raise ValueError(f"Empty reviews in {name}.")

    # Check exact review overlap
    train_texts = set(train["text"])
    validation_texts = set(validation["text"])
    test_texts = set(test["text"])

    if train_texts & validation_texts:
        raise ValueError("Train-validation leakage detected.")

    if train_texts & test_texts:
        raise ValueError("Train-test leakage detected.")

    if validation_texts & test_texts:
        raise ValueError("Validation-test leakage detected.")

    return True


if __name__ == "__main__":

    train, validation, test = load_splits()

    validate_splits(train, validation, test)

    print("All datasets loaded successfully.")
    print("All dataset validation checks passed.")
