from dataclasses import dataclass
from typing import Optional

from config import TOP_K


@dataclass(frozen=True)
class RetrievalMatch:
    document: object
    score: Optional[float]
    keyword_score: Optional[float] = None
    rerank_score: Optional[float] = None
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


class RetrievalMatches(list):
    def __init__(self, matches, trace):
        super().__init__(matches)
        self.trace = trace


class Retriever:
    def __init__(
        self, vectorstore, shared_vectorstore=None, keyword_search=None
    ):
        self.vectorstore = vectorstore
        self.retriever = vectorstore.as_retriever(
            search_kwargs={"k": TOP_K}
        )
        self.shared_vectorstore = shared_vectorstore
        self.keyword_search = keyword_search
        self.shared_retriever = (
            shared_vectorstore.as_retriever(search_kwargs={"k": TOP_K})
            if shared_vectorstore is not None
            else None
        )

    @staticmethod
    def _search(vectorstore, retriever, question, document_ids=None, k=TOP_K):
        search_filter = (
            {"document_id": {"$in": document_ids}}
            if document_ids is not None
            else None
        )
        if hasattr(vectorstore, "similarity_search_with_score"):
            search_options = {"k": k}
            if search_filter is not None:
                search_options["filter"] = search_filter
            return [
                RetrievalMatch(document, float(score), semantic_rank=rank)
                for rank, (document, score) in enumerate(
                    vectorstore.similarity_search_with_score(
                        question, **search_options
                    ),
                    start=1,
                )
            ]
        if search_filter is not None or k != TOP_K:
            search_kwargs = {"k": k}
            if search_filter is not None:
                search_kwargs["filter"] = search_filter
            retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
        return [
            RetrievalMatch(document, None, semantic_rank=rank)
            for rank, document in enumerate(retriever.invoke(question), start=1)
        ]

    @staticmethod
    def _match_key(document):
        metadata = getattr(document, "metadata", {})
        chunk_reference = metadata.get("chunk_reference")
        if chunk_reference:
            return ("chunk", metadata.get("document_id"), chunk_reference)
        return (
            metadata.get("document_id"),
            metadata.get("source"),
            metadata.get("page"),
            document.page_content,
        )

    def _hybrid_matches(self, question, document_ids):
        candidate_k = max(TOP_K * 4, TOP_K)
        semantic_matches = self._search(
            self.vectorstore,
            self.retriever,
            question,
            document_ids,
            candidate_k,
        )
        keyword_matches = self.keyword_search(
            question, document_ids, candidate_k
        )
        entries = {}

        for rank, match in enumerate(semantic_matches, start=1):
            key = self._match_key(match.document)
            entries[key] = {
                "document": match.document,
                "score": match.score,
                "keyword_score": None,
                "semantic_rank": rank,
                "keyword_rank": None,
            }

        for rank, result in enumerate(keyword_matches, start=1):
            if isinstance(result, RetrievalMatch):
                document = result.document
                keyword_score = result.keyword_score
                if keyword_score is None:
                    keyword_score = result.score
            else:
                document, keyword_score = result
            key = self._match_key(document)
            entry = entries.setdefault(
                key,
                {
                    "document": document,
                    "score": None,
                    "keyword_score": None,
                    "semantic_rank": None,
                    "keyword_rank": None,
                },
            )
            entry["keyword_score"] = float(keyword_score)
            entry["keyword_rank"] = rank

        ranked = []
        for entry in entries.values():
            rerank_score = 0.0
            if entry["semantic_rank"] is not None:
                rerank_score += 1 / (60 + entry["semantic_rank"])
            if entry["keyword_rank"] is not None:
                rerank_score += 1 / (60 + entry["keyword_rank"])
            ranked.append(
                RetrievalMatch(
                    entry["document"],
                    entry["score"],
                    keyword_score=entry["keyword_score"],
                    rerank_score=rerank_score,
                    semantic_rank=entry["semantic_rank"],
                    keyword_rank=entry["keyword_rank"],
                )
            )

        ranked.sort(key=lambda match: match.rerank_score, reverse=True)
        return ranked[:TOP_K], {
            "method": "hybrid_bm25_reciprocal_rank_fusion",
            "rerank_method": "reciprocal_rank_fusion",
            "candidate_k": candidate_k,
            "candidate_count": len(entries),
            "semantic_candidate_count": len(semantic_matches),
            "keyword_candidate_count": len(keyword_matches),
        }

    def retrieve(self, question, document_ids=None):
        if document_ids is not None:
            if not isinstance(document_ids, (list, tuple, set)) or any(
                isinstance(document_id, bool)
                or not isinstance(document_id, int)
                or document_id < 1
                for document_id in document_ids
            ):
                raise ValueError("Document ids must be positive integers")
            document_ids = sorted(set(document_ids))
            if not document_ids:
                return RetrievalMatches(
                    [],
                    {
                        "method": (
                            "hybrid_bm25_reciprocal_rank_fusion"
                            if self.keyword_search is not None
                            else "semantic"
                        ),
                        "candidate_count": 0,
                        "semantic_candidate_count": 0,
                        "keyword_candidate_count": 0,
                    },
                )

        if self.keyword_search is not None:
            matches, trace = self._hybrid_matches(question, document_ids)
        else:
            matches = self._search(
                self.vectorstore, self.retriever, question, document_ids
            )
            trace = {
                "method": "semantic",
                "candidate_count": len(matches),
                "semantic_candidate_count": len(matches),
                "keyword_candidate_count": 0,
            }

        if matches or self.shared_vectorstore is None or document_ids is not None:
            return RetrievalMatches(matches, trace)

        shared_matches = self._search(
            self.shared_vectorstore, self.shared_retriever, question
        )
        return RetrievalMatches(
            shared_matches,
            {
                "method": "semantic_shared_fallback",
                "candidate_count": len(shared_matches),
                "semantic_candidate_count": len(shared_matches),
                "keyword_candidate_count": 0,
            },
        )