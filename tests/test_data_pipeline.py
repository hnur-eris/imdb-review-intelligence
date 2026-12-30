
import unittest

from src.data.preprocessing import clean_text
from src.data.dataset import load_splits, validate_splits


class TestPreprocessing(unittest.TestCase):

    def test_html_removal(self):
        result = clean_text("<p>Great movie!</p>")
        self.assertEqual(result, "Great movie!")

    def test_whitespace_normalization(self):
        result = clean_text("Great   movie\n today")
        self.assertEqual(result, "Great movie today")

    def test_negation_preserved(self):
        result = clean_text("I do not like this movie.")
        self.assertIn("not", result)

    def test_punctuation_preserved(self):
        result = clean_text("Amazing!")
        self.assertIn("!", result)


class TestDataset(unittest.TestCase):

    def test_dataset_splits(self):
      train, validation, test = load_splits()

      # Verify expected dataset sizes
      self.assertGreater(len(train), 19000)
      self.assertLess(len(train), 20000)

      self.assertGreater(len(validation), 4500)
      self.assertLess(len(validation), 5000)

      self.assertEqual(len(test), 25000)

      # Verify dataset integrity
      self.assertTrue(validate_splits(train, validation, test))


if __name__ == "__main__":
    unittest.main()
