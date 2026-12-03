import csv
from pathlib import Path


def load_document(path, file_type):
    """Return extracted text and source metadata for a supported file."""
    file_path = Path(path)

    if file_type == "pdf":
        from loaders.pdf_loader import PDFLoader

        pages = PDFLoader().load(str(file_path))
        return [(page.page_content, page.metadata) for page in pages]

    if file_type == "docx":
        from docx import Document as WordDocument

        word_document = WordDocument(str(file_path))
        blocks = [paragraph.text for paragraph in word_document.paragraphs]
        blocks.extend(
            " | ".join(cell.text for cell in row.cells)
            for table in word_document.tables
            for row in table.rows
        )
        return [("\n".join(blocks), {})]

    if file_type == "txt":
        return [(file_path.read_text(encoding="utf-8-sig"), {})]

    if file_type == "csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [" | ".join(row) for row in csv.reader(stream)]
        return [("\n".join(rows), {})]

    raise ValueError("Unsupported document type")
