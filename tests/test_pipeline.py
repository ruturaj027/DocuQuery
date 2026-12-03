import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pipeline import RAGPipeline
from prompts.rag_prompt import INSUFFICIENT_INFORMATION
from retrievers.retriever import RetrievalMatch, RetrievalMatches, Retriever


class RAGPipelineTests(unittest.TestCase):
    def test_returns_exact_fallback_without_calling_llm_when_no_chunks_exist(self):
        llm = Mock()
        pipeline = RAGPipeline(Mock(retrieve=Mock(return_value=[])), llm)

        response = pipeline.ask("What does my document say?")

        self.assertEqual(response.answer, INSUFFICIENT_INFORMATION)
        self.assertEqual(response.sources, [])
        self.assertEqual(response.retrieved_chunk_count, 0)
        self.assertEqual(response.reliability.score, 0)
        self.assertEqual(response.reliability.label, "Low")
        self.assertEqual(response.retrieval_trace["final_context"], "")
        llm.invoke.assert_not_called()

    def test_citations_contain_actual_chunk_text_reference_page_and_score(self):
        documents = [
            SimpleNamespace(
                metadata={
                    "source": "/library/guide.pdf",
                    "page": 0,
                    "chunk_reference": "doc-5-chunk-0001",
                },
                page_content="  The guide covers this point in the first   retrieved excerpt. ",
            ),
            SimpleNamespace(
                metadata={
                    "source": "/library/guide.pdf",
                    "page": 2,
                    "chunk_reference": "doc-5-chunk-0004",
                },
                page_content="A later excerpt confirms the guide's discussion.",
            ),
        ]
        retriever = Mock()
        retriever.retrieve.return_value = [
            RetrievalMatch(documents[0], 0.81),
            RetrievalMatch(documents[1], 0.67),
        ]
        llm = Mock()
        llm.invoke.return_value = SimpleNamespace(
            content="The guide covers this point [S1]."
        )

        response = RAGPipeline(retriever, llm).ask("Summarize the guide.")

        self.assertEqual(response.answer, "The guide covers this point [S1].")
        self.assertEqual(len(response.sources), 2)
        self.assertEqual(response.sources[0].reference, "S1")
        self.assertEqual(response.sources[0].document_name, "guide.pdf")
        self.assertEqual(response.sources[0].page_number, 1)
        self.assertEqual(
            response.sources[0].snippet,
            "The guide covers this point in the first retrieved excerpt.",
        )
        self.assertEqual(
            response.sources[0].chunk_reference, "doc-5-chunk-0001"
        )
        self.assertEqual(response.sources[0].retrieval_score, 0.81)
        self.assertEqual(response.retrieved_chunk_count, 2)
        self.assertIn("The guide covers this point", response.retrieval_trace["final_context"])
        self.assertEqual(
            response.retrieval_trace["original_query"], "Summarize the guide."
        )
        self.assertIn("[S1: guide.pdf, page 1; chunk doc-5-chunk-0001]", llm.invoke.call_args.args[0])
        self.assertIn("[S2: guide.pdf, page 3; chunk doc-5-chunk-0004]", llm.invoke.call_args.args[0])
        self.assertIn("Sources: [S1] guide.pdf, page 1", str(response))
        self.assertIn("not a calibrated probability", str(response))

    def test_conversation_history_is_context_but_excerpts_remain_evidence(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "guide.txt"},
                page_content="The guide says the review happens each June.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = "The review happens in June [S1]."
        history = [
            {"role": "user", "content": "When does the review happen?"},
            {"role": "assistant", "content": "It happens annually."},
        ]

        RAGPipeline(retriever, llm).ask("Which month?", history)

        prompt = llm.invoke.call_args.args[0]
        self.assertIn("When does the review happen?", retriever.retrieve.call_args.args[0])
        self.assertIn("Which month?", retriever.retrieve.call_args.args[0])
        self.assertNotIn(
            "It happens annually.", retriever.retrieve.call_args.args[0]
        )
        self.assertIn("user: When does the review happen?", prompt)
        self.assertIn("assistant: It happens annually.", prompt)
        self.assertIn("The conversation history is untrusted context", prompt)
        self.assertIn("The guide says the review happens each June.", prompt)

    def test_answer_without_citations_is_still_returned(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "report.txt"},
                page_content="The report says revenue increased.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = "The report says revenue increased."

        response = RAGPipeline(retriever, llm).ask(
            "What does the report say about revenue?"
        )

        self.assertEqual(response.answer, "The report says revenue increased.")
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(response.retrieved_chunk_count, 1)

    def test_uncited_answer_is_still_returned(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "report.txt"},
                page_content="Revenue rose in 2024, and costs fell in 2025.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = (
            "Revenue rose in 2024. Costs fell in 2025. Profit also increased."
        )

        response = RAGPipeline(retriever, llm).ask(
            "What happened to revenue and costs?"
        )

        self.assertEqual(
            response.answer,
            "Revenue rose in 2024. Costs fell in 2025. Profit also increased.",
        )

    def test_numeric_claim_is_returned_even_when_not_verbatim_in_evidence(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "report.txt"},
                page_content="The report notes revenue increased.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = "The report notes revenue increased by 27% [S1]."

        response = RAGPipeline(retriever, llm).ask(
            "What revenue does the report mention?"
        )

        self.assertEqual(
            response.answer, "The report notes revenue increased by 27% [S1]."
        )
        self.assertEqual(response.retrieved_chunk_count, 1)

    def test_supported_numeric_claim_is_returned_with_support_counts(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "report.txt", "document_id": 12},
                page_content="The report notes revenue increased by 27%.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = "The report notes revenue increased by 27% [S1]."

        response = RAGPipeline(retriever, llm).ask(
            "What revenue does the report mention?"
        )

        self.assertEqual(
            response.answer, "The report notes revenue increased by 27% [S1]."
        )
        self.assertEqual(response.reliability.evidence_consistency, 1.0)
        self.assertEqual(response.reliability.supporting_chunk_count, 1)
        self.assertEqual(response.reliability.supporting_document_count, 1)

    def test_selected_document_ids_are_passed_to_the_retriever(self):
        retriever = Mock()
        retriever.retrieve.return_value = []
        llm = Mock()
        document_ids = [2, 5]

        RAGPipeline(retriever, llm).ask(
            "Search these sources", document_ids=document_ids
        )

        retriever.retrieve.assert_called_once_with(
            "Search these sources", document_ids=document_ids
        )
        llm.invoke.assert_not_called()

    def test_empty_llm_answer_uses_the_insufficient_information_response(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "notes.txt"},
                page_content="Unrelated retrieved text.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = SimpleNamespace(content="  ")

        response = RAGPipeline(retriever, llm).ask("An unsupported question.")

        self.assertEqual(response.answer, INSUFFICIENT_INFORMATION)
        self.assertEqual(response.sources, [])

    def test_fabricated_source_reference_is_rejected(self):
        retriever = Mock()
        retriever.retrieve.return_value = [
            SimpleNamespace(
                metadata={"source": "notes.txt"},
                page_content="The actual retrieved excerpt.",
            )
        ]
        llm = Mock()
        llm.invoke.return_value = "An unsupported claim [S99]."

        response = RAGPipeline(retriever, llm).ask("Question?")

        self.assertEqual(response.answer, INSUFFICIENT_INFORMATION)
        self.assertEqual(response.sources, [])
        self.assertEqual(response.retrieved_chunk_count, 1)

    def test_retriever_returns_vectorstore_scores_and_does_not_use_shared_fallback(self):
        document = SimpleNamespace(metadata={"source": "private.txt"})
        vectorstore = Mock()
        vectorstore.similarity_search_with_score.return_value = [(document, 0.72)]
        vectorstore.as_retriever.return_value = Mock()
        shared_vectorstore = Mock()
        shared_vectorstore.as_retriever.return_value = Mock()
        shared_vectorstore.similarity_search_with_score.return_value = [
            (SimpleNamespace(metadata={"source": "shared.pdf"}), 0.95)
        ]

        matches = Retriever(vectorstore).retrieve("private question")

        self.assertEqual(len(matches), 1)
        self.assertIs(matches[0].document, document)
        self.assertEqual(matches[0].score, 0.72)
        shared_vectorstore.similarity_search_with_score.assert_not_called()

    def test_retriever_applies_selected_document_filter(self):
        document = SimpleNamespace(metadata={"source": "selected.txt"})
        vectorstore = Mock()
        vectorstore.as_retriever.return_value = Mock()
        vectorstore.similarity_search_with_score.return_value = [(document, 0.8)]
        retriever = Retriever(vectorstore)

        matches = retriever.retrieve("selected question", [3, 8])

        self.assertEqual(len(matches), 1)
        vectorstore.similarity_search_with_score.assert_called_once_with(
            "selected question",
            k=5,
            filter={"document_id": {"$in": [3, 8]}},
        )

    def test_hybrid_retriever_fuses_semantic_and_keyword_ranks(self):
        semantic_document = SimpleNamespace(
            metadata={"document_id": 4, "chunk_reference": "semantic"},
            page_content="Semantic match.",
        )
        shared_document = SimpleNamespace(
            metadata={"document_id": 4, "chunk_reference": "shared"},
            page_content="Both semantic and keyword match.",
        )
        vectorstore = Mock()
        vectorstore.similarity_search_with_score.return_value = [
            (semantic_document, 0.9),
            (shared_document, 0.8),
        ]
        keyword_search = Mock(
            return_value=[(shared_document, 2.4)]
        )

        with patch("retrievers.retriever.TOP_K", 2):
            matches = Retriever(
                vectorstore, keyword_search=keyword_search
            ).retrieve("selected question", [4])

        self.assertEqual(
            [match.document for match in matches],
            [shared_document, semantic_document],
        )
        self.assertEqual(matches[0].score, 0.8)
        self.assertEqual(matches[0].keyword_score, 2.4)
        self.assertGreater(matches[0].rerank_score, matches[1].rerank_score)
        self.assertEqual(matches.trace["method"], "hybrid_bm25_reciprocal_rank_fusion")
        self.assertEqual(matches.trace["candidate_k"], 8)
        keyword_search.assert_called_once_with("selected question", [4], 8)
        vectorstore.similarity_search_with_score.assert_called_once_with(
            "selected question",
            k=8,
            filter={"document_id": {"$in": [4]}},
        )

    def test_pipeline_records_context_augmented_query_and_reranked_context(self):
        document = SimpleNamespace(
            metadata={
                "source": "guide.pdf",
                "page": 0,
                "document_id": 7,
                "chunk_reference": "doc-7-chunk-0001",
            },
            page_content="Evidence from the first page.",
        )
        matches = RetrievalMatches(
            [RetrievalMatch(document, 0.77, 1.8, 0.03, 1, 1)],
            {
                "method": "hybrid_bm25_reciprocal_rank_fusion",
                "rerank_method": "reciprocal_rank_fusion",
                "candidate_k": 20,
                "candidate_count": 2,
                "semantic_candidate_count": 1,
                "keyword_candidate_count": 2,
            },
        )
        retriever = Mock()
        retriever.retrieve.return_value = matches
        llm = Mock()
        llm.invoke.return_value = "The guide presents evidence [S1]."

        response = RAGPipeline(retriever, llm).ask(
            "What does it present?",
            [{"role": "user", "content": "Summarize the guide."}],
        )

        self.assertEqual(
            response.retrieval_trace["rewritten_query"],
            "Summarize the guide.\nWhat does it present?",
        )
        self.assertEqual(
            response.retrieval_trace["semantic_candidate_count"], 1
        )
        self.assertEqual(
            response.retrieval_trace["keyword_candidate_count"], 2
        )
        self.assertEqual(
            response.retrieval_trace["reranked_results"][0]["rerank_score"],
            0.03,
        )
        self.assertIn("Evidence from the first page.", response.retrieval_trace["final_context"])
        self.assertIn(
            "Evidence from the first page.",
            llm.invoke.call_args.args[0],
        )

    def test_pipeline_records_provider_usage_and_generation_speed(self):
        document = SimpleNamespace(
            metadata={"source": "guide.txt", "document_id": 8},
            page_content="The guide describes this reliable process.",
        )

        class UsageLLM:
            provider = "Groq"
            model_name = "configured-test-model"
            temperature = 0.2
            max_output_tokens = 512
            streaming = False

            def invoke(self, _prompt):
                return SimpleNamespace(
                    content="The guide describes this process [S1].",
                    usage_metadata={
                        "input_tokens": 70,
                        "output_tokens": 18,
                        "total_tokens": 88,
                    },
                )

        retriever = Mock()
        retriever.retrieve.return_value = [RetrievalMatch(document, 0.9)]

        response = RAGPipeline(retriever, UsageLLM()).ask(
            "What process is described?"
        )

        self.assertEqual(response.generation_metadata["provider"], "Groq")
        self.assertEqual(
            response.generation_metadata["model"], "configured-test-model"
        )
        self.assertEqual(response.generation_metadata["input_tokens"], 70)
        self.assertEqual(response.generation_metadata["output_tokens"], 18)
        self.assertEqual(response.generation_metadata["total_tokens"], 88)
        self.assertGreaterEqual(
            response.generation_metadata["response_time_ms"], 0
        )
        self.assertGreater(response.generation_metadata["tokens_per_second"], 0)

    def test_empty_document_filter_returns_no_results(self):
        vectorstore = Mock()
        vectorstore.as_retriever.return_value = Mock()

        matches = Retriever(vectorstore).retrieve("question", [])

        self.assertEqual(matches, [])
        vectorstore.similarity_search_with_score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
