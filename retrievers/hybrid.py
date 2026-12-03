import math
import re
from collections import Counter


_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def _tokenize(text):
    return _TOKEN_PATTERN.findall(text.casefold())


class BM25Index:
    """A small in-process BM25 index over the application's existing chunks."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = tuple(documents)
        self.k1 = k1
        self.b = b
        self.term_frequencies = []
        self.document_frequencies = Counter()
        self.document_lengths = []

        for document in self.documents:
            frequencies = Counter(_tokenize(document.page_content))
            self.term_frequencies.append(frequencies)
            self.document_frequencies.update(frequencies.keys())
            self.document_lengths.append(sum(frequencies.values()))

        self.average_document_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0
        )

    def search(self, query, document_ids=None, k=5):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("BM25 result count must be a positive integer.")

        query_terms = set(_tokenize(query))
        if not query_terms or not self.documents:
            return []

        allowed_document_ids = (
            set(document_ids) if document_ids is not None else None
        )
        scored_documents = []
        document_count = len(self.documents)

        for index, document in enumerate(self.documents):
            metadata = getattr(document, "metadata", {})
            document_id = metadata.get("document_id")
            if (
                allowed_document_ids is not None
                and document_id not in allowed_document_ids
            ):
                continue

            frequencies = self.term_frequencies[index]
            length = self.document_lengths[index]
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self.document_frequencies[term]
                inverse_document_frequency = math.log(
                    1
                    + (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = (
                    1 - self.b
                    + self.b * length / self.average_document_length
                )
                score += (
                    inverse_document_frequency
                    * frequency
                    * (self.k1 + 1)
                    / (frequency + self.k1 * length_normalization)
                )

            if score > 0:
                scored_documents.append((document, score))

        scored_documents.sort(key=lambda result: result[1], reverse=True)
        return scored_documents[:k]
