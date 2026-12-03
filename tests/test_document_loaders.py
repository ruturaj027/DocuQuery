import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from docx import Document

from documents import process_document
from loaders.document_loader import load_document


class DocumentLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="docuquery-loaders-")
        self.folder = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_utf8_text_and_csv_rows(self):
        text_path = self.folder / "notes.txt"
        text_path.write_text("\ufeffLine one\nLine two", encoding="utf-8")
        self.assertEqual(
            load_document(text_path, "txt"),
            [("Line one\nLine two", {})],
        )

        csv_path = self.folder / "table.csv"
        csv_path.write_text('name,value\n"Alpha, beta",42\n', encoding="utf-8")
        self.assertEqual(
            load_document(csv_path, "csv"),
            [("name | value\nAlpha, beta | 42", {})],
        )

    def test_loads_docx_paragraphs_and_tables(self):
        docx_path = self.folder / "report.docx"
        word_document = Document()
        word_document.add_paragraph("Executive summary")
        table = word_document.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Metric"
        table.rows[0].cells[1].text = "Value"
        word_document.save(docx_path)

        loaded = load_document(docx_path, "docx")

        self.assertEqual(len(loaded), 1)
        self.assertIn("Executive summary", loaded[0][0])
        self.assertIn("Metric | Value", loaded[0][0])

    def test_rejects_unknown_file_type(self):
        with self.assertRaisesRegex(ValueError, "Unsupported document type"):
            load_document(self.folder / "ignored.bin", "bin")

    def test_processing_splits_text_and_adds_user_document_metadata(self):
        text_path = self.folder / "notes.txt"
        text_path.write_text("A useful sentence. " * 100, encoding="utf-8")
        vectorstore = Mock()

        chunk_count = process_document(
            text_path,
            "txt",
            "notes.txt",
            user_id=23,
            document_id=41,
            vectorstore=vectorstore,
        )

        self.assertGreater(chunk_count, 1)
        vectorstore.add_documents.assert_called_once()
        chunks = vectorstore.add_documents.call_args.args[0]
        self.assertTrue(
            all(
                chunk.metadata["user_id"] == 23
                and chunk.metadata["document_id"] == 41
                and chunk.metadata["source"] == "notes.txt"
                and chunk.metadata["chunk_reference"].startswith("doc-41-chunk-")
                for chunk in chunks
            )
        )


if __name__ == "__main__":
    unittest.main()
