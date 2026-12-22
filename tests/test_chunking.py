"""python -m unittest tests.test_chunking (from the project folder)."""
import unittest

from backend import chunking, config


class Chunks(unittest.TestCase):
    def test_title_pages_are_skipped_but_short_text_is_kept(self):
        got = chunking.make_chunks([(1, "His Last Bow"), (2, "For my grandchildren"), (3, ""), (4, "Hi")],
                                   ["His Last Bow", "Dedication", "", ""])
        self.assertEqual([c["text"] for c in got], ["For my grandchildren", "Hi"])

    def test_nothing_is_lost_and_chunks_fit_the_search_model(self):
        words = [f"word{i}" for i in range(2000)]
        got = chunking.make_chunks([(1, " ".join(words[:1000])), (2, " ".join(words[1000:]))], ["A", "A"])
        text = " ".join(c["text"] for c in got)
        self.assertTrue(all(w in text for w in words))
        self.assertTrue(all(len(chunking._enc.encode(c["text"])) <= config.CHUNK_TOKENS + 2 for c in got))
        self.assertLess(config.CHUNK_TOKENS, 512)


if __name__ == "__main__":
    unittest.main()
