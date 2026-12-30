
from transformers import AutoTokenizer


MODEL_NAME = "distilbert/distilbert-base-uncased"


def load_distilbert_tokenizer():
    """Load the pretrained DistilBERT tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    return tokenizer


def tokenize_reviews(
    texts,
    tokenizer,
    max_length=256
):
    """
    Tokenize IMDb reviews for DistilBERT.

    Returns:
        input_ids
        attention_mask
    """

    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
        return_tensors="pt"
    )
