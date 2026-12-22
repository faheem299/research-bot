"""Author search without the network: python -m unittest tests.test_authors (from the project folder)."""
import unittest
from unittest.mock import patch

from backend import apis, config, papers


class MatchAuthor(unittest.TestCase):
    def test_same_person(self):
        for wanted, name in (("Yann LeCun", "Y. LeCun"), ("y lecun", "Yann LeCun"), ("LeCun", "Yann LeCun"),
                             ("LeCun, Yann", "Yann LeCun"), ("Clement Farabet", "Clément Farabet"),
                             ("Fei-Fei Li", "Li Fei-Fei"), ("Geoffrey Hinton", "Geoffrey E. Hinton")):
            self.assertEqual(papers.match_author(wanted, ["Someone Else", name]), name, wanted)

    def test_other_people(self):
        for wanted, name in (("Yoshua Bengio", "Samy Bengio"), ("Yann LeCun", "Yann Dubois"),
                             ("Y", "Yann LeCun"), ("Yann LeCun", "")):
            self.assertIsNone(papers.match_author(wanted, [name]), wanted)

    def test_words_from_two_different_authors_dont_match(self):
        self.assertIsNone(papers.match_author("Yann LeCun", ["Yann Dubois", "Bob LeCun"]))


class Search(unittest.TestCase):
    def test_author_only_filters_and_sorts_by_citations(self):
        found = [papers.new_paper(title=t, authors=[a], citations=c, sources=["openalex"])
                 for t, a, c in (("Low", "Y. LeCun", 1), ("Other", "A. Ng", 99), ("High", "Yann LeCun", 5))]
        with patch.object(papers, "search_source", return_value=found) as src:
            got, errors = papers.search("", ["openalex"], author="Yann LeCun")
        self.assertEqual(([p["title"] for p in got], errors), (["High", "Low"], {}))
        self.assertEqual(src.call_args.args[-1], "Yann LeCun")

    def test_topic_and_author_scores_only_that_author(self):
        found = [papers.new_paper(title="Speech nets", authors=[a], sources=["arxiv"]) for a in ("A. Ng",)] + \
                [papers.new_paper(title="Vision nets", authors=["Yann LeCun"], sources=["arxiv"])]
        with patch.object(papers, "search_source", return_value=found), patch.object(config, "MODELS_ON_HOLD", True):
            got, _ = papers.search("vision", ["arxiv"], author="LeCun")
        self.assertEqual([p["title"] for p in got], ["Vision nets"])
        self.assertIn("score", got[0])

    def test_name_cant_inject_query_syntax(self):
        with patch.object(apis, "_get") as get:
            get.return_value.json.return_value = {}
            apis.fetch_openalex("", 5, 'A, B|C"')
        self.assertEqual(get.call_args.args[1]["filter"], "raw_author_name.search:A B C")


if __name__ == "__main__":
    unittest.main()
