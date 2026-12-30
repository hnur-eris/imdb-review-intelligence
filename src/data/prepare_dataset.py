
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.data.preprocessing import clean_text
from src.utils.seed import set_seed


SEED = 42
VALIDATION_SIZE = 0.20

OUTPUT_DIR = Path("data/processed")


def prepare_dataset():

    set_seed(SEED)

    print("Loading IMDb dataset...")

    dataset = load_dataset("stanfordnlp/imdb")

    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    print("Cleaning reviews...")

    for df in (train_df, test_df):
        df["text"] = df["text"].apply(clean_text)
        df["label"] = df["label"].astype(int)

    # Remove empty reviews
    train_df = train_df[train_df["text"].str.len() > 0].copy()
    test_df = test_df[test_df["text"].str.len() > 0].copy()

    train_texts = set(train_df["text"])
    test_texts = set(test_df["text"])

    overlap = train_texts.intersection(test_texts)

    print("\nDuplicate review analysis")
    print("-------------------------")
    print("Overlapping reviews:", len(overlap))

    if overlap:
        print("Removing overlapping reviews from training data...")

        train_df = train_df[
            ~train_df["text"].isin(test_texts)
        ].copy()

        print("Remaining training records:", len(train_df))

    # Verify no overlap remains
    remaining_overlap = (
        set(train_df["text"]) &
        set(test_df["text"])
    )

    if remaining_overlap:
        raise ValueError("Duplicate reviews still exist between train and test.")
    
    # Check for conflicting labels in duplicate reviews
    label_counts = train_df.groupby("text")["label"].nunique()

    conflicting_reviews = label_counts[label_counts > 1]

    if len(conflicting_reviews) > 0:
        raise ValueError(
            f"Found {len(conflicting_reviews)} duplicate reviews with conflicting labels."
        )

    # Remove duplicate reviews from training data
    before_deduplication = len(train_df)

    train_df = train_df.drop_duplicates(
        subset=["text"],
        keep="first"
    ).copy()

    removed_duplicates = before_deduplication - len(train_df)

    print("\nTraining duplicate analysis")
    print("---------------------------")
    print("Duplicates removed:", removed_duplicates)
    print("Remaining training records:", len(train_df))
        
    
    
    
    
    # # Check for overlap between official train and test
    # train_texts = set(train_df["text"])
    # test_texts = set(test_df["text"])

    # overlap = train_texts.intersection(test_texts)

    # if overlap:
    #     raise ValueError(
    #         f"Data leakage detected: {len(overlap)} "
    #         "reviews appear in both official splits."
    #     )


    # Split original training data
    train_df, val_df = train_test_split(
        train_df,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=train_df["label"]
    )

    # Reset indexes
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save processed datasets
    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    val_df.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    # Save dataset metadata
    metadata = {
        "dataset": "stanfordnlp/imdb",
        "seed": SEED,
        "validation_fraction": VALIDATION_SIZE,
        "train_count": len(train_df),
        "validation_count": len(val_df),
        "test_count": len(test_df),
        "label_mapping": {
            "0": "negative",
            "1": "positive"
        }
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nDataset preparation completed.")

    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    print("\nLabel distributions:")
    print("Train:\n", train_df["label"].value_counts())
    print("Validation:\n", val_df["label"].value_counts())
    print("Test:\n", test_df["label"].value_counts())


if __name__ == "__main__":
    prepare_dataset()
