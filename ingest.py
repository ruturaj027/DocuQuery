
import glob
import os

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    PINECONE_INDEX_NAME,
)

from embeddings.sentence_transformer import SentenceEmbedding
from loaders.pdf_loader import PDFLoader
from splitters.text_splitter import TextSplitter
from vectorstores.pinecone_store import PineconeStore


NAMESPACE = "user-2"


def main():
    pdf_paths = sorted(
        glob.glob(os.path.join("data", "raw", "*.pdf"))
    )

    if not pdf_paths:
        raise SystemExit("No PDF files found in data/raw.")

    documents = []

    pdf_loader = PDFLoader()
    text_splitter = TextSplitter(
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    for pdf_path in pdf_paths:
        print(f"Processing: {pdf_path}")

        loaded_documents = pdf_loader.load(pdf_path)

        if not loaded_documents:
            print(f"No text extracted from {pdf_path}")
            continue

        chunks = text_splitter.split(loaded_documents)
        print(f"Generated {len(chunks)} chunks")

        documents.extend(chunks)

    if not documents:
        raise SystemExit("No document chunks generated.")

    embedding = SentenceEmbedding(
        EMBEDDING_MODEL
    ).get_model()

    vectorstore = PineconeStore(
        PINECONE_INDEX_NAME,
        embedding
    )

    vectorstore.connect(namespace=NAMESPACE)
    vectorstore.create_store(documents)

    print(
        f"Successfully ingested {len(documents)} chunks "
        f"from {len(pdf_paths)} PDF files."
    )


if __name__ == "__main__":
    main()
