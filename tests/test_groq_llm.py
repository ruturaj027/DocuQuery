import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessageChunk

from llms.groq_llama import GroqLLM


class GroqLLMTests(unittest.TestCase):
    def test_default_output_tokens_uses_configured_default(self):
        with patch("llms.groq_llama.GROQ_API_KEY", "unit-test-key"), patch(
            "llms.groq_llama.GROQ_MODELS", ("configured-model",)
        ), patch("llms.groq_llama.GROQ_DEFAULT_MAX_OUTPUT_TOKENS", 512), patch(
            "llms.groq_llama.GROQ_OUTPUT_TOKEN_OPTIONS", (512,)
        ), patch("llms.groq_llama.ChatGroq") as chat_groq:
            GroqLLM(model_name="configured-model")

        chat_groq.assert_called_once_with(
            api_key="unit-test-key",
            model="configured-model",
            temperature=0.0,
            max_tokens=512,
        )

    def test_configured_streaming_model_aggregates_chunks_before_validation(self):
        with patch("llms.groq_llama.GROQ_API_KEY", "unit-test-key"), patch(
            "llms.groq_llama.GROQ_MODELS", ("configured-model",)
        ), patch("llms.groq_llama.ChatGroq") as chat_groq:
            chat_groq.return_value.stream.return_value = iter(
                [
                    AIMessageChunk(content="A grounded "),
                    AIMessageChunk(content="answer [S1]."),
                ]
            )
            llm = GroqLLM(
                model_name="configured-model",
                temperature=0.4,
                max_output_tokens=512,
                streaming=True,
            )
            response = llm.invoke("prompt")

        self.assertEqual(response.content, "A grounded answer [S1].")
        chat_groq.assert_called_once_with(
            api_key="unit-test-key",
            model="configured-model",
            temperature=0.4,
            max_tokens=512,
        )
        chat_groq.return_value.stream.assert_called_once_with("prompt")
        chat_groq.return_value.invoke.assert_not_called()

    def test_unconfigured_model_and_missing_key_are_rejected(self):
        with patch("llms.groq_llama.GROQ_API_KEY", "unit-test-key"), patch(
            "llms.groq_llama.GROQ_MODELS", ("configured-model",)
        ):
            with self.assertRaisesRegex(ValueError, "not configured"):
                GroqLLM(model_name="unknown-model")

        with patch("llms.groq_llama.GROQ_API_KEY", None):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                GroqLLM(model_name="configured-model")


if __name__ == "__main__":
    unittest.main()
