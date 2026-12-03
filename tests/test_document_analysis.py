import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from document_analysis import (
    DocumentAnalysisError,
    _create_llm,
    generate_pdf_insights,
)


def _valid_response():
    return {
        "summary": "The text describes a document-specific research method.",
        "main_topic": "Research methods",
        "key_topics": ["Research", "Methods", "Evaluation"],
        "keywords": ["research", "method", "evaluation"],
        "suggested_questions": [
            "What method does the text describe?",
            "How does the text evaluate the method?",
            "Which evidence supports the findings?",
            "What limitations are mentioned?",
            "How are the results interpreted?",
        ],
        "recommended_actions": [
            "Review the evaluation criteria described in the text.",
            "Ask how the method relates to another source.",
        ],
    }


class DocumentAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="docuquery-analysis-")
        self.pdf_path = Path(self.temp_dir.name) / "research.pdf"
        self.pdf_path.write_bytes(b"%PDF-1.4")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_analysis_uses_largest_configured_output_budget_up_to_cap(self):
        with patch("document_analysis.GROQ_OUTPUT_TOKEN_OPTIONS", (128, 512, 2048)), patch(
            "llms.groq_llama.GroqLLM"
        ) as groq_llm:
            _create_llm()

        groq_llm.assert_called_once_with(max_output_tokens=2048, json_mode=True)

    def test_analysis_output_budget_is_capped(self):
        with patch("document_analysis.GROQ_OUTPUT_TOKEN_OPTIONS", (128, 4096, 8192)), patch(
            "llms.groq_llama.GroqLLM"
        ) as groq_llm:
            _create_llm()

        groq_llm.assert_called_once_with(max_output_tokens=2048, json_mode=True)

    @staticmethod
    def _reader(pages, metadata=None):
        reader = Mock()
        reader.is_encrypted = False
        reader.pages = [
            SimpleNamespace(extract_text=Mock(return_value=text))
            for text in pages
        ]
        reader.metadata = metadata or {}
        return reader

    def test_analysis_uses_extracted_text_and_real_pdf_metadata(self):
        reader = self._reader(
            ["Evidence from the uploaded study describes its evaluation method."],
            {
                "/Title": "Measured Research",
                "/Author": "A. Researcher",
                "/Subject": "Evaluation",
            },
        )
        response = SimpleNamespace(content=json.dumps(_valid_response()))
        with patch("document_analysis.PdfReader", return_value=reader), patch(
            "document_analysis._create_llm"
        ) as llm:
            llm.return_value.invoke.return_value = response
            insights = generate_pdf_insights(self.pdf_path, "upload-name.pdf")

        prompt = llm.return_value.invoke.call_args.args[0]
        self.assertIn("Evidence from the uploaded study", prompt)
        self.assertIn("Analysis scope: full_document", prompt)
        self.assertEqual(insights["title"], "Measured Research")
        self.assertEqual(insights["title_source"], "pdf_metadata")
        self.assertEqual(insights["page_count"], 1)
        self.assertEqual(insights["metadata"]["author"], "A. Researcher")
        self.assertEqual(len(insights["suggested_questions"]), 5)

    def test_long_pdf_analysis_samples_pages_across_the_document(self):
        reader = self._reader(
            [
                "Page content {} ".format(index) + ("method evidence " * 120)
                for index in range(1, 51)
            ],
            {"/Title": "Long Research"},
        )
        with patch("document_analysis.PdfReader", return_value=reader), patch(
            "document_analysis._create_llm"
        ) as llm:
            llm.return_value.invoke.return_value = json.dumps(_valid_response())
            insights = generate_pdf_insights(self.pdf_path, "long.pdf")

        prompt = llm.return_value.invoke.call_args.args[0]
        self.assertIn("Analysis scope: representative_page_excerpts", prompt)
        self.assertIn("Page 1:", prompt)
        self.assertIn("Page 50:", prompt)
        self.assertEqual(insights["page_count"], 50)
        self.assertEqual(insights["analysis_scope"], "representative_page_excerpts")

    def test_invalid_or_incomplete_model_response_is_reported(self):
        reader = self._reader(["Actual extracted document text."])
        with patch("document_analysis.PdfReader", return_value=reader), patch(
            "document_analysis._create_llm"
        ) as llm:
            llm.return_value.invoke.return_value = "Not JSON"
            with self.assertRaisesRegex(DocumentAnalysisError, "valid JSON"):
                generate_pdf_insights(self.pdf_path, "research.pdf")

            llm.return_value.invoke.return_value = json.dumps(
                {**_valid_response(), "suggested_questions": ["A generic question?"]}
            )
            with self.assertRaisesRegex(DocumentAnalysisError, "suggested_questions"):
                generate_pdf_insights(self.pdf_path, "research.pdf")

    def test_pdf_without_selectable_text_does_not_call_the_model(self):
        reader = self._reader(["", "  "])
        with patch("document_analysis.PdfReader", return_value=reader), patch(
            "document_analysis._create_llm"
        ) as llm:
            with self.assertRaisesRegex(DocumentAnalysisError, "No selectable text"):
                generate_pdf_insights(self.pdf_path, "scanned.pdf")
        llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
