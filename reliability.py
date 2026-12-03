from dataclasses import dataclass
import re


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_NUMBER_PATTERN = re.compile(r"(?<![a-z])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", re.I)
_STOP_WORDS = {
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be",
    "by", "could", "did", "do", "does", "for", "from", "how", "i", "in",
    "is", "it", "me", "my", "of", "on", "or", "our", "please", "say",
    "says", "should", "that", "the", "their", "these", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "would", "you",
    "your",
}


@dataclass(frozen=True)
class ReliabilityAssessment:
    score: int
    label: str
    retrieval_relevance: float
    source_coverage: float
    answer_grounding: float
    evidence_consistency: float = 1.0
    supporting_chunk_count: int = 0
    supporting_document_count: int = 0


def _terms(text):
    return {
        token
        for token in _TOKEN_PATTERN.findall(text.lower())
        if len(token) > 1 and token not in _STOP_WORDS
    }


def _numbers(text):
    text_without_references = re.sub(r"\[S\d+\]", " ", text, flags=re.I)
    return {
        number.replace(",", "").casefold()
        for number in _NUMBER_PATTERN.findall(text_without_references)
    }


def estimate_reliability(
    question, answer, sources, cited_references, evidence_by_reference=None
):
    """Estimate reliability from lexical alignment, citations, and numeric support."""
    evidence_by_reference = evidence_by_reference or {}

    def evidence_text(source):
        return evidence_by_reference.get(source.reference, source.snippet)

    retrieved_terms = set()
    for source in sources:
        retrieved_terms.update(_terms(evidence_text(source)))

    question_terms = _terms(question)
    retrieval_relevance = (
        len(question_terms & retrieved_terms) / len(question_terms)
        if question_terms
        else 0.0
    )

    def source_identity(source):
        if source.document_id is not None:
            return ("id", source.document_id)
        return ("name", source.document_name.casefold())

    retrieved_documents = {source_identity(source) for source in sources}
    cited_documents = {
        source_identity(source)
        for source in sources
        if source.reference in cited_references
    }
    source_coverage = (
        len(cited_documents) / len(retrieved_documents)
        if retrieved_documents
        else 0.0
    )

    cited_terms = set()
    cited_numbers = set()
    cited_sources = []
    for source in sources:
        if source.reference in cited_references:
            cited_sources.append(source)
            source_text = evidence_text(source)
            cited_terms.update(_terms(source_text))
            cited_numbers.update(_numbers(source_text))

    answer_terms = _terms(re.sub(r"\[S\d+\]", " ", answer))
    answer_grounding = (
        len(answer_terms & cited_terms) / len(answer_terms)
        if answer_terms
        else 0.0
    )
    answer_numbers = _numbers(answer)
    if answer_numbers:
        evidence_consistency = (
            len(answer_numbers & cited_numbers) / len(answer_numbers)
        )
    else:
        evidence_consistency = 1.0 if cited_sources else 0.0
    supporting_documents = {
        source_identity(source) for source in cited_sources
    }

    score = round(
        100
        * (
            0.35 * retrieval_relevance
            + 0.2 * source_coverage
            + 0.25 * answer_grounding
            + 0.2 * evidence_consistency
        )
    )
    if score >= 75:
        label = "High"
    elif score >= 45:
        label = "Medium"
    else:
        label = "Low"

    return ReliabilityAssessment(
        score=score,
        label=label,
        retrieval_relevance=retrieval_relevance,
        source_coverage=source_coverage,
        answer_grounding=answer_grounding,
        evidence_consistency=evidence_consistency,
        supporting_chunk_count=len(
            {source.reference for source in cited_sources}
        ),
        supporting_document_count=len(supporting_documents),
    )
