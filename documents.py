import hashlib
import uuid
from pathlib import Path

from werkzeug.utils import secure_filename

import config
from auth import ensure_user_storage
from loaders.document_loader import load_document


ALLOWED_EXTENSIONS = {"pdf", "docx", "txt", "csv"}
READ_CHUNK_SIZE = 64 * 1024


class UploadValidationError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def _validate_pdf(path):
    with path.open("rb") as source:
        if b"%PDF-" not in source.read(1024):
            raise UploadValidationError("The selected file is not a valid PDF.")
        source.seek(0)
        try:
            from pypdf import PdfReader

            reader = PdfReader(source)
            if reader.is_encrypted:
                raise UploadValidationError(
                    "Password-protected PDFs cannot be processed."
                )
            if not reader.pages:
                raise UploadValidationError("The PDF does not contain any pages.")
        except UploadValidationError:
            raise
        except Exception as error:
            raise UploadValidationError(
                "The PDF is damaged or could not be read."
            ) from error


def _file_size_message():
    maximum_megabytes = config.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
    return "Each file must be {} MB or smaller.".format(
        int(maximum_megabytes) if maximum_megabytes.is_integer() else maximum_megabytes
    )


def save_uploaded_file(upload, user_id):
    submitted_name = (upload.filename or "").strip()
    original_name = submitted_name.replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = secure_filename(original_name)
    if (
        not original_name
        or len(original_name) > 255
        or any(ord(character) < 32 for character in original_name)
        or not safe_name
    ):
        raise UploadValidationError("Enter a valid file name.")

    extension = Path(safe_name).suffix.lower().lstrip(".")
    if extension not in ALLOWED_EXTENSIONS:
        raise UploadValidationError("Only PDF, DOCX, TXT, and CSV files are supported.")

    folder = ensure_user_storage(user_id)
    stored_name = "{}.{}".format(uuid.uuid4().hex, extension)
    destination = folder / stored_name
    digest = hashlib.sha256()
    size_bytes = 0
    created = False

    try:
        with destination.open("xb") as output:
            created = True
            while True:
                chunk = upload.stream.read(READ_CHUNK_SIZE)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > config.MAX_UPLOAD_SIZE_BYTES:
                    raise UploadValidationError(
                        _file_size_message(), status_code=413
                    )
                digest.update(chunk)
                output.write(chunk)
    except Exception:
        if created and destination.exists():
            destination.unlink()
        raise

    if size_bytes == 0:
        destination.unlink()
        raise UploadValidationError("The uploaded file is empty.")

    if extension == "pdf":
        try:
            _validate_pdf(destination)
        except UploadValidationError:
            destination.unlink()
            raise

    return {
        "original_name": original_name,
        "stored_name": stored_name,
        "file_type": extension,
        "size_bytes": size_bytes,
        "content_hash": digest.hexdigest(),
        "path": destination,
    }


def prepare_document_chunks(path, file_type, original_name, user_id, document_id):
    from langchain_core.documents import Document

    from splitters.text_splitter import TextSplitter

    loaded = load_document(path, file_type)
    documents = []
    for text, source_metadata in loaded:
        if text and text.strip():
            metadata = dict(source_metadata)
            metadata.update(
                {
                    "source": original_name,
                    "document_id": document_id,
                    "user_id": user_id,
                }
            )
            documents.append(Document(page_content=text, metadata=metadata))

    if not documents:
        raise ValueError("No readable text was found in the document.")

    chunks = TextSplitter(config.CHUNK_SIZE, config.CHUNK_OVERLAP).split(documents)
    if not chunks:
        raise ValueError("No searchable text chunks were created.")

    for index, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_reference"] = "doc-{}-chunk-{:04d}".format(
            document_id, index
        )

    return chunks


def process_document(path, file_type, original_name, user_id, document_id, vectorstore):
    chunks = prepare_document_chunks(
        path, file_type, original_name, user_id, document_id
    )
    vectorstore.add_documents(chunks)
    return len(chunks)
