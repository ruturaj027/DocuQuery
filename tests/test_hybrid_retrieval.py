import unittest
from types import SimpleNamespace

from retrievers.hybrid import BM25Index


class BM25IndexTests(unittest.TestCase):
    def test_keyword_search_ranks_matching_chunk_and_honors_document_scope(self):
        matching = SimpleNamespace(
            metadata={"document_id": 11},
            page_content=(
                "Transformer attention connects tokens and improves "
                "language model representations."
            ),
        )
        unrelated = SimpleNamespace(
            metadata={"document_id": 12},
            page_content="The invoice lists a payment due date and total.",
        )
        index = BM25Index([matching, unrelated])

        results = index.search("transformer attention", k=2)
        scoped_results = index.search(
            "transformer attention", document_ids=[12], k=2
        )

        self.assertIs(results[0][0], matching)
        self.assertGreater(results[0][1], 0)
        self.assertEqual(scoped_results, [])

    def test_search_rejects_non_positive_result_count(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            BM25Index([]).search("query", k=0)


if __name__ == "__main__":
    unittest.main()
