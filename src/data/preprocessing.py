
import re
import unicodedata
from bs4 import BeautifulSoup


def clean_text(text: str) -> str:
    """
    IMDb review text normalization.

    - Removes HTML tags
    - Normalizes Unicode
    - Removes unnecessary whitespace
    - Preserves punctuation and negation words
    """

    if not isinstance(text, str):
        raise TypeError("Review text must be a string.")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text(
        separator=" "
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_dataset_texts(texts):
    """Clean a collection of IMDb reviews."""
    return [clean_text(text) for text in texts]
