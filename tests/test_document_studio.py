import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from document_studio import (
    COMPARISON_SECTIONS,
    RESEARCH_SECTIONS,
    DocumentStudioError,
    generate_document_report,
    generate_study_material,
)


def _summary_response(source_reference="S1"):
    return {
        "title": "Evidence summary",
        "overview": {
            "text": "The excerpt describes a measured research method.",
            "source_refs": [source_reference],
        },
        "sections": [
            {
                "heading": "Key points",
                "items": [
                    {
                        "text": "The method is evaluated against reported evidence.",
                        "source_refs": [source_reference],
                    }
                ],
            }
        ],
        "comparison_table": [],
    }


class DocumentStudioTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            prefix="docuquery-studio-"
        )
        self.first_path = Path(self.temp_dir.name) / "first.pdf"
        self.second_path = Path(self.temp_dir.name) / "second.pdf"
        self.first_path.write_bytes(b"%PDF-1.4")
        self.second_path.write_bytes(b"%PDF-1.4")

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _reader(*page_texts):
        reader = Mock()
        reader.is_encrypted = False
        reader.pages = [
            SimpleNamespace(extract_text=Mock(return_value=text))
            for text in page_texts
        ]
        return reader

    def _document(self, document_id, name, path):
        return {
            "id": document_id,
            "original_name": name,
            "path": path,
        }

    def test_summary_uses_real_pdf_text_and_resolves_citations_to_pages(self):
        reader = self._reader(
            "The measured research method is evaluated against evidence."
        )
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(
                _summary_response()
            )
            report = generate_document_report(
                [self._document(12, "first.pdf", self.first_path)],
                "summary",
                "short",
            )

        prompt = create_llm.return_value.invoke.call_args.args[0]
        self.assertIn("The measured research method", prompt)
        self.assertIn("[S1 | D1: first.pdf | page 1]", prompt)
        self.assertEqual(report["analysis_scope"], "full_document")
        self.assertEqual(
            report["overview"]["citations"][0]["document_id"], 12
        )
        self.assertEqual(report["overview"]["citations"][0]["page_number"], 1)
        self.assertEqual(
            report["sections"][0]["items"][0]["citations"][0]["reference"],
            "S1",
        )

    def test_comparison_requires_actual_sources_for_all_selected_documents(self):
        first_reader = self._reader("Study A uses a longitudinal method.")
        second_reader = self._reader("Study B uses a randomized method.")
        report_data = {
            "title": "Study comparison",
            "overview": {
                "text": "The studies use different research methods.",
                "source_refs": ["S1", "S2"],
            },
            "sections": [
                {
                    "heading": heading,
                    "items": [
                        {
                            "text": "{} is described in the supplied excerpts.".format(
                                heading
                            ),
                            "source_refs": ["S1", "S2"],
                        }
                    ],
                }
                for heading in COMPARISON_SECTIONS
            ],
            "comparison_table": [
                {
                    "topic": "Methodology",
                    "observations": [
                        {
                            "document_ref": "D1",
                            "text": "Longitudinal method.",
                            "source_refs": ["S1"],
                        },
                        {
                            "document_ref": "D2",
                            "text": "Randomized method.",
                            "source_refs": ["S2"],
                        },
                    ],
                }
            ],
        }

        with patch(
            "document_studio.PdfReader",
            side_effect=[first_reader, second_reader],
        ), patch("document_studio._create_llm") as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(report_data)
            report = generate_document_report(
                [
                    self._document(12, "first.pdf", self.first_path),
                    self._document(18, "second.pdf", self.second_path),
                ],
                "compare",
            )

        prompt = create_llm.return_value.invoke.call_args.args[0]
        self.assertIn("D1 = first.pdf", prompt)
        self.assertIn("D2 = second.pdf", prompt)
        self.assertEqual(report["comparison_table"][0]["topic"], "Methodology")
        observations = report["comparison_table"][0]["observations"]
        self.assertEqual(
            [item["document_name"] for item in observations],
            ["first.pdf", "second.pdf"],
        )
        self.assertEqual(observations[0]["citations"][0]["page_number"], 1)
        self.assertEqual(observations[1]["citations"][0]["page_number"], 1)

    def test_unprovided_source_reference_is_rejected(self):
        reader = self._reader("Actual text from the uploaded PDF.")
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(
                _summary_response("S99")
            )
            with self.assertRaisesRegex(
                DocumentStudioError, "source that was not supplied"
            ):
                generate_document_report(
                    [self._document(12, "first.pdf", self.first_path)],
                    "summary",
                    "short",
                )

    def test_missing_pdf_text_is_reported_without_calling_the_model(self):
        reader = self._reader("", "  ")
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            with self.assertRaisesRegex(
                DocumentStudioError, "No selectable text"
            ):
                generate_document_report(
                    [self._document(12, "first.pdf", self.first_path)],
                    "summary",
                    "short",
                )
        create_llm.assert_not_called()

    def test_summary_requires_exactly_one_pdf_before_extraction(self):
        with patch("document_studio.PdfReader") as pdf_reader:
            with self.assertRaisesRegex(
                DocumentStudioError, "exactly one PDF"
            ):
                generate_document_report(
                    [
                        self._document(12, "first.pdf", self.first_path),
                        self._document(18, "second.pdf", self.second_path),
                    ],
                    "summary",
                    "short",
                )
        pdf_reader.assert_not_called()

    def test_chapter_summary_requires_chapters_and_key_points(self):
        reader = self._reader(
            "Chapter One. The study describes a measured method.",
            "Chapter Two. The study reports its findings.",
        )
        response = {
            "title": "Chapter summary",
            "overview": {
                "text": "The chapters describe a study and its findings.",
                "source_refs": ["S1", "S2"],
            },
            "sections": [
                {
                    "heading": "Chapter summaries",
                    "items": [
                        {
                            "text": "Chapter One describes the measured method.",
                            "source_refs": ["S1"],
                        },
                        {
                            "text": "Chapter Two reports the findings.",
                            "source_refs": ["S2"],
                        },
                    ],
                },
                {
                    "heading": "Key points",
                    "items": [
                        {
                            "text": "The study reports findings after its method.",
                            "source_refs": ["S1", "S2"],
                        }
                    ],
                },
            ],
            "comparison_table": [],
        }
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(response)
            report = generate_document_report(
                [self._document(12, "first.pdf", self.first_path)],
                "summary",
                "chapter-wise",
            )

        prompt = create_llm.return_value.invoke.call_args.args[0]
        self.assertIn("do not invent chapter names", prompt)
        self.assertEqual(report["summary_type"], "chapter-wise")
        self.assertEqual(len(report["sections"][0]["items"]), 2)

    def test_research_report_requires_source_cited_required_sections(self):
        reader = self._reader("The study describes a research method and result.")
        response = {
            "title": "Research overview",
            "overview": {
                "text": "The excerpt describes a method and a result.",
                "source_refs": ["S1"],
            },
            "sections": [
                {
                    "heading": heading,
                    "items": [
                        {
                            "text": "{} is limited to the supplied excerpt.".format(
                                heading
                            ),
                            "source_refs": ["S1"],
                        }
                    ],
                }
                for heading in RESEARCH_SECTIONS
            ],
            "comparison_table": [],
        }
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(response)
            report = generate_document_report(
                [self._document(12, "first.pdf", self.first_path)],
                "research",
            )

        self.assertEqual(report["mode"], "research")
        self.assertEqual(len(report["sections"]), len(RESEARCH_SECTIONS))

    def test_study_quiz_uses_pdf_text_and_maps_real_source_pages(self):
        reader = self._reader(
            "The field study compared two methods and reported a 12 percent increase."
        )
        response = {
            "title": "Methods quiz",
            "items": [
                {
                    "front": "Which increase did the field study report?",
                    "options": ["8 percent", "12 percent", "15 percent", "20 percent"],
                    "correct_index": 1,
                    "back": "12 percent",
                    "explanation": "The excerpt states a 12 percent increase.",
                    "source_refs": ["S1"],
                }
            ],
        }
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(response)
            material = generate_study_material(
                [self._document(12, "first.pdf", self.first_path)],
                "quiz",
                "hard",
                1,
            )

        prompt = create_llm.return_value.invoke.call_args.args[0]
        self.assertIn("The field study compared two methods", prompt)
        self.assertIn("Difficulty: hard", prompt)
        self.assertEqual(material["items"][0]["back"], "12 percent")
        self.assertEqual(material["items"][0]["citations"][0]["page_number"], 1)
        self.assertEqual(material["items"][0]["citations"][0]["document_id"], 12)

    def test_study_material_rejects_unprovided_citations_and_wrong_item_count(self):
        reader = self._reader("A page containing actual study evidence.")
        response = {
            "title": "Grounded flashcards",
            "items": [
                {
                    "front": "What does the excerpt discuss?",
                    "back": "The study evidence.",
                    "explanation": "This is stated in the supplied text.",
                    "source_refs": ["S99"],
                }
            ],
        }
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(response)
            with self.assertRaisesRegex(
                DocumentStudioError, "source that was not supplied"
            ):
                generate_study_material(
                    [self._document(12, "first.pdf", self.first_path)],
                    "flashcards",
                    "easy",
                    1,
                )

            response["items"][0]["source_refs"] = ["S1"]
            response["items"].append(dict(response["items"][0]))
            create_llm.return_value.invoke.return_value = json.dumps(response)
            with self.assertRaisesRegex(DocumentStudioError, "different number"):
                generate_study_material(
                    [self._document(12, "first.pdf", self.first_path)],
                    "flashcards",
                    "easy",
                    1,
                )

    def test_long_pdf_uses_bounded_page_samples_with_real_page_labels(self):
        reader = self._reader(
            *[
                "Page {} discusses measurable research findings.".format(index)
                for index in range(1, 41)
            ]
        )
        with patch("document_studio.PdfReader", return_value=reader), patch(
            "document_studio._create_llm"
        ) as create_llm:
            create_llm.return_value.invoke.return_value = json.dumps(
                _summary_response()
            )
            report = generate_document_report(
                [self._document(12, "long.pdf", self.first_path)],
                "summary",
                "short",
            )

        prompt = create_llm.return_value.invoke.call_args.args[0]
        self.assertIn("Analysis scope: representative_excerpts", prompt)
        self.assertIn("page 1", prompt)
        self.assertIn("page 40", prompt)
        self.assertLessEqual(len(prompt), 24000 + 2000)
        self.assertEqual(len(report["sources"]), 32)
        self.assertEqual(report["sources"][-1]["page_number"], 40)


if __name__ == "__main__":
    unittest.main()
