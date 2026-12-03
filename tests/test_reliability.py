import unittest
from types import SimpleNamespace

from reliability import estimate_reliability


class ReliabilityEstimateTests(unittest.TestCase):
    def test_strong_overlap_and_complete_citation_coverage_is_high(self):
        sources = [
            SimpleNamespace(
                reference="S1",
                document_name="guide.txt",
                document_id=5,
                snippet="Attention mechanism aligns token representations.",
            )
        ]

        estimate = estimate_reliability(
            "Attention mechanism?",
            "Attention mechanism aligns token representations [S1].",
            sources,
            {"S1"},
        )

        self.assertEqual(estimate.score, 100)
        self.assertEqual(estimate.label, "High")
        self.assertEqual(estimate.retrieval_relevance, 1.0)
        self.assertEqual(estimate.source_coverage, 1.0)
        self.assertEqual(estimate.answer_grounding, 1.0)

    def test_partial_evidence_alignment_is_medium(self):
        sources = [
            SimpleNamespace(
                reference="S1",
                document_name="notes.txt",
                document_id=8,
                snippet="Retrieval results are ranked by similarity.",
            )
        ]

        estimate = estimate_reliability(
            "How does retrieval ranking work?",
            "Retrieval helps [S1].",
            sources,
            {"S1"},
        )

        self.assertEqual(estimate.score, 64)
        self.assertEqual(estimate.label, "Medium")
        self.assertAlmostEqual(estimate.retrieval_relevance, 1 / 3)

    def test_missing_query_and_answer_overlap_is_low_even_if_source_is_cited(self):
        sources = [
            SimpleNamespace(
                reference="S1",
                document_name="notes.txt",
                document_id=8,
                snippet="Planets orbit stars.",
            )
        ]

        estimate = estimate_reliability(
            "Explain database encryption.",
            "Encryption protects information [S1].",
            sources,
            {"S1"},
        )

        self.assertEqual(estimate.score, 40)
        self.assertEqual(estimate.label, "Low")
        self.assertEqual(estimate.retrieval_relevance, 0.0)
        self.assertEqual(estimate.answer_grounding, 0.0)

    def test_numeric_claims_must_match_cited_evidence(self):
        source = SimpleNamespace(
            reference="S1",
            document_name="report.txt",
            document_id=10,
            snippet="The report records a 12% increase.",
        )

        supported = estimate_reliability(
            "What increase does the report record?",
            "The report records a 12% increase [S1].",
            [source],
            {"S1"},
        )
        unsupported = estimate_reliability(
            "What increase does the report record?",
            "The report records a 19% increase [S1].",
            [source],
            {"S1"},
        )

        self.assertEqual(supported.evidence_consistency, 1.0)
        self.assertEqual(supported.supporting_chunk_count, 1)
        self.assertEqual(supported.supporting_document_count, 1)
        self.assertEqual(unsupported.evidence_consistency, 0.0)

    def test_full_evidence_can_support_details_beyond_display_snippet(self):
        source = SimpleNamespace(
            reference="S1",
            document_name="report.txt",
            document_id=10,
            snippet="Summary excerpt.",
        )
        full_text = "Summary excerpt. " + ("Additional context. " * 40)
        full_text += "The measured value was 42.5%."

        estimate = estimate_reliability(
            "What was the measured value?",
            "The measured value was 42.5% [S1].",
            [source],
            {"S1"},
            {"S1": full_text},
        )

        self.assertEqual(estimate.evidence_consistency, 1.0)
        self.assertEqual(estimate.answer_grounding, 1.0)

    def test_same_document_chunks_count_as_one_covered_source(self):
        sources = [
            SimpleNamespace(
                reference="S1",
                document_name="guide.txt",
                document_id=5,
                snippet="Attention uses tokens.",
            ),
            SimpleNamespace(
                reference="S2",
                document_name="guide.txt",
                document_id=5,
                snippet="Mechanism combines the tokens.",
            ),
            SimpleNamespace(
                reference="S3",
                document_name="appendix.txt",
                document_id=6,
                snippet="Other useful notes.",
            ),
        ]

        estimate = estimate_reliability(
            "How does attention work?",
            "Attention uses tokens [S1].",
            sources,
            {"S1"},
        )

        self.assertEqual(estimate.source_coverage, 0.5)


if __name__ == "__main__":
    unittest.main()
