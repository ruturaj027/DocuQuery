from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import List, Optional

from prompts.rag_prompt import INSUFFICIENT_INFORMATION, PROMPT
from reliability import ReliabilityAssessment, estimate_reliability
from retrievers.retriever import RetrievalMatch


def _remove_invented_references(answer, valid_references):
    """Strip any [S#] references the model invented so only real sources remain."""
    return re.sub(
        r"\s*\[(S\d+)\]",
        lambda match: match.group(0) if match.group(1) in valid_references else "",
        answer,
    ).strip()


def _token_count(*values):
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


@dataclass(frozen=True)
class SourceCitation:
    reference: str
    document_name: str
    document_id: Optional[int]
    page_number: Optional[int]
    snippet: str
    chunk_reference: str
    retrieval_score: Optional[float]


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    sources: List[SourceCitation]
    reliability: ReliabilityAssessment
    retrieved_chunk_count: int
    retrieval_trace: Optional[dict] = None
    generation_metadata: Optional[dict] = None

    @property
    def content(self):
        return self.answer

    def __str__(self):
        output = [self.answer]
        if self.sources:
            references = "; ".join(
                "[{}] {}".format(
                    source.reference,
                    source.document_name
                    + (
                        ", page {}".format(source.page_number)
                        if source.page_number is not None
                        else ""
                    ),
                )
                for source in self.sources
            )
            output.append("Sources: {}".format(references))
        output.append(
            "Reliability estimate: {}/100 ({}); heuristic, not a calibrated probability. "
            "Retrieval relevance: {:.0%}; source coverage: {:.0%}; "
            "answer grounding: {:.0%}; evidence consistency: {:.0%}; "
            "supporting chunks: {}; supporting documents: {}; "
            "chunks retrieved: {}.".format(
                self.reliability.score,
                self.reliability.label,
                self.reliability.retrieval_relevance,
                self.reliability.source_coverage,
                self.reliability.answer_grounding,
                self.reliability.evidence_consistency,
                self.reliability.supporting_chunk_count,
                self.reliability.supporting_document_count,
                self.retrieved_chunk_count,
            )
        )
        output.append(
            "Evidence consistency checks whether cited excerpts contain the "
            "answer's numeric details; it does not detect general semantic "
            "contradictions."
        )
        return "\n\n".join(output)


class RAGPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def ask(self, question, conversation_history=None, document_ids=None):
        history_items = []
        history_lines = []
        for item in (conversation_history or [])[-8:]:
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                history_items.append((role, content))
                history_lines.append("{}: {}".format(role, content[:1200]))
        retrieval_context = [
            content[-500:]
            for role, content in history_items
            if role == "user"
        ][-4:]
        retrieval_query = "\n".join(retrieval_context + [question])
        assessment_query = "\n".join(
            [
                content
                for role, content in history_items[-4:]
                if role == "user"
            ]
            + [question]
        )
        matches = (
            self.retriever.retrieve(retrieval_query, document_ids=document_ids)
            if document_ids is not None
            else self.retriever.retrieve(retrieval_query)
        )
        retrieval_metrics = getattr(matches, "trace", {})
        matches = list(matches)
        retrieval_trace = {
            "original_query": question,
            "rewritten_query": retrieval_query,
            "method": retrieval_metrics.get("method", "semantic"),
            "rerank_method": retrieval_metrics.get("rerank_method"),
            "candidate_k": retrieval_metrics.get("candidate_k"),
            "candidate_count": retrieval_metrics.get(
                "candidate_count", len(matches)
            ),
            "semantic_candidate_count": retrieval_metrics.get(
                "semantic_candidate_count", len(matches)
            ),
            "keyword_candidate_count": retrieval_metrics.get(
                "keyword_candidate_count", 0
            ),
            "reranked_results": [],
            "final_context": "",
        }
        if not matches:
            reliability = estimate_reliability(
                assessment_query, INSUFFICIENT_INFORMATION, [], set()
            )
            return RAGResponse(
                INSUFFICIENT_INFORMATION,
                [],
                reliability,
                retrieved_chunk_count=0,
                retrieval_trace=retrieval_trace,
            )

        context_sections = []
        citations = []
        trace_results = []
        evidence_by_reference = {}
        for index, match in enumerate(matches, start=1):
            if isinstance(match, RetrievalMatch):
                document = match.document
                score = match.score
                keyword_score = match.keyword_score
                rerank_score = match.rerank_score
                semantic_rank = match.semantic_rank
                keyword_rank = match.keyword_rank
            else:
                document = match
                score = None
                keyword_score = None
                rerank_score = None
                semantic_rank = None
                keyword_rank = None

            metadata = document.metadata
            document_name = Path(
                str(metadata.get("source", "unknown document"))
            ).name
            page = metadata.get("page")
            page_number = page + 1 if isinstance(page, int) else None
            chunk_reference = metadata.get(
                "chunk_reference", "retrieved-chunk-{}".format(index)
            )
            reference = "S{}".format(index)
            snippet = " ".join(document.page_content.split())
            if len(snippet) > 400:
                snippet = snippet[:397].rstrip() + "..."
            citations.append(
                SourceCitation(
                    reference=reference,
                    document_name=document_name,
                    document_id=metadata.get("document_id"),
                    page_number=page_number,
                    snippet=snippet,
                    chunk_reference=str(chunk_reference),
                    retrieval_score=score,
                )
            )
            trace_results.append(
                {
                    "reference": reference,
                    "document_name": document_name,
                    "document_id": metadata.get("document_id"),
                    "page_number": page_number,
                    "chunk_reference": str(chunk_reference),
                    "semantic_score": score,
                    "keyword_score": keyword_score,
                    "rerank_score": rerank_score,
                    "semantic_rank": semantic_rank,
                    "keyword_rank": keyword_rank,
                    "snippet": document.page_content,
                }
            )
            evidence_by_reference[reference] = document.page_content

            page_label = (
                ", page {}".format(page_number)
                if page_number is not None
                else ""
            )
            context_sections.append(
                "[{}: {}{}; chunk {}]\n{}".format(
                    reference,
                    document_name,
                    page_label,
                    chunk_reference,
                    document.page_content,
                )
            )

        final_context = "\n\n".join(context_sections)
        retrieval_trace["reranked_results"] = trace_results
        retrieval_trace["final_context"] = final_context
        prompt = PROMPT.format(
            context=final_context,
            conversation_history="\n".join(history_lines) or "(none)",
            question=question,
        )
        generation_started = time.perf_counter()
        response = self.llm.invoke(prompt)
        response_time_ms = (time.perf_counter() - generation_started) * 1000
        generation_metadata = self._generation_metadata(
            response, response_time_ms
        )
        answer = response if isinstance(response, str) else response.content
        answer = answer.strip() if isinstance(answer, str) else ""
        valid_references = {source.reference for source in citations}
        found_references = set(re.findall(r"\[(S\d+)\]", answer))
        cited_references = found_references & valid_references

        # The model may decline when the excerpts genuinely do not help.
        model_declined = not answer or answer == INSUFFICIENT_INFORMATION
        # If every citation the model produced is invented, the answer is not
        # grounded in the retrieved excerpts.
        only_invented_references = (
            bool(found_references) and not cited_references
        )
        if model_declined or only_invented_references:
            answer = INSUFFICIENT_INFORMATION
            citations = []
            reliability = estimate_reliability(
                assessment_query, answer, [], set()
            )
        else:
            if found_references - valid_references:
                answer = _remove_invented_references(
                    answer, valid_references
                )
            reliability = estimate_reliability(
                assessment_query,
                answer,
                citations,
                cited_references,
                evidence_by_reference,
            )
        return RAGResponse(
            answer,
            citations,
            reliability,
            retrieved_chunk_count=len(matches),
            retrieval_trace=retrieval_trace,
            generation_metadata=generation_metadata,
        )

    def _generation_metadata(self, response, response_time_ms):
        response_metadata = getattr(response, "response_metadata", {})
        if not isinstance(response_metadata, dict):
            response_metadata = {}
        usage_metadata = getattr(response, "usage_metadata", {})
        if not isinstance(usage_metadata, dict):
            usage_metadata = {}
        provider_usage = response_metadata.get("token_usage", {})
        if not isinstance(provider_usage, dict):
            provider_usage = {}

        input_tokens = _token_count(
            usage_metadata.get("input_tokens"),
            provider_usage.get("prompt_tokens"),
        )
        output_tokens = _token_count(
            usage_metadata.get("output_tokens"),
            provider_usage.get("completion_tokens"),
        )
        total_tokens = _token_count(
            usage_metadata.get("total_tokens"),
            provider_usage.get("total_tokens"),
        )
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        model_name = getattr(self.llm, "model_name", None)
        provider = getattr(self.llm, "provider", None)
        temperature = getattr(self.llm, "temperature", None)
        max_output_tokens = getattr(self.llm, "max_output_tokens", None)
        streaming = getattr(self.llm, "streaming", None)
        if not isinstance(model_name, str):
            model_name = None
        if not isinstance(provider, str):
            provider = None
        if isinstance(temperature, bool) or not isinstance(
            temperature, (int, float)
        ):
            temperature = None
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
        ):
            max_output_tokens = None
        if not isinstance(streaming, bool):
            streaming = None

        tokens_per_second = (
            round(output_tokens / (response_time_ms / 1000), 2)
            if output_tokens is not None and response_time_ms > 0
            else None
        )
        return {
            "provider": provider,
            "model": model_name,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "streaming": streaming,
            "response_time_ms": round(response_time_ms, 1),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "tokens_per_second": tokens_per_second,
        }
