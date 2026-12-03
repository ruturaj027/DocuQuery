
import logging
import time

import groq
from langchain_groq import ChatGroq

from config import (
    GROQ_API_KEY,
    GROQ_DEFAULT_MAX_OUTPUT_TOKENS,
    GROQ_MODEL,
    GROQ_MODELS,
    GROQ_OUTPUT_TOKEN_OPTIONS,
)


# --------------------------------------------------
# LOGGER CONFIGURATION
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# RETRY CONFIGURATION
# --------------------------------------------------

_MAX_RATE_LIMIT_RETRIES = 4
_RATE_LIMIT_BACKOFF_BASE_SECONDS = 1.5


# --------------------------------------------------
# GROQ LLM CLASS
# --------------------------------------------------

class GroqLLM:

    provider = "Groq"

    def __init__(
        self,
        model_name=GROQ_MODEL,
        temperature=0.0,
        max_output_tokens=None,
        streaming=False,
        json_mode=False,
    ):

        # Check API key
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is missing. "
                "Configure it in Azure App Service environment variables."
            )

        # Check model
        if model_name not in GROQ_MODELS:
            raise ValueError(
                f"Model {model_name} is not configured."
            )

        # Check temperature
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):
            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        # Check streaming
        if not isinstance(streaming, bool):
            raise ValueError(
                "Streaming must be True or False."
            )

        # Default output tokens
        if max_output_tokens is None:
            max_output_tokens = GROQ_DEFAULT_MAX_OUTPUT_TOKENS

        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens not in GROQ_OUTPUT_TOKEN_OPTIONS
        ):
            raise ValueError(
                "Invalid maximum output-token value."
            )

        self.model_name = model_name
        self.temperature = float(temperature)
        self.max_output_tokens = max_output_tokens
        self.streaming = streaming
        self.json_mode = json_mode

        # Safe diagnostic information.
        # Never log the API key.
        logger.info(
            "Initializing Groq: key_present=%s, model=%s",
            bool(GROQ_API_KEY),
            self.model_name
        )

        try:
            self.llm = self._create_client(self.model_name)

            logger.info(
                "Groq client initialized successfully."
            )

        except Exception:
            logger.exception(
                "Failed to initialize Groq client."
            )
            raise

    # --------------------------------------------------
    # CLIENT FACTORY
    # --------------------------------------------------

    def _create_client(self, model_name):
        """Build a ChatGroq client for one model."""

        kwargs = {
            "api_key": GROQ_API_KEY,
            "model": model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }

        if self.json_mode:
            kwargs["response_format"] = {
                "type": "json_object"
            }

        return ChatGroq(**kwargs)

    # --------------------------------------------------
    # INVOKE METHOD
    # --------------------------------------------------

    def invoke(self, prompt):

        # Try the requested model first, then any other configured models.
        # Groq answers with 403 Forbidden when the API key cannot use a model,
        # so falling back keeps the app working when one model is restricted.
        models = [self.model_name] + [
            model for model in GROQ_MODELS if model != self.model_name
        ]

        denial = None

        for position, model_name in enumerate(models):

            llm = (
                self.llm
                if position == 0
                else self._create_client(model_name)
            )

            try:
                return self._invoke_with_rate_limit_retries(
                    llm, model_name, prompt
                )

            except groq.PermissionDeniedError as error:

                denial = error

                logger.error(
                    "Groq returned 403 Forbidden for model %s. "
                    "The API key cannot use this model; trying the "
                    "next configured model.",
                    model_name
                )

        logger.error(
            "Groq denied access to every configured model: %s. "
            "Verify that GROQ_API_KEY belongs to an account with "
            "access to these models.",
            ", ".join(models)
        )

        raise denial

    # --------------------------------------------------
    # RATE LIMIT RETRY WRAPPER
    # --------------------------------------------------

    def _invoke_with_rate_limit_retries(
        self, llm, model_name, prompt
    ):

        for attempt in range(
            _MAX_RATE_LIMIT_RETRIES + 1
        ):

            try:

                # Non-streaming response
                if not self.streaming:

                    return llm.invoke(prompt)

                # Streaming response
                response = None

                for chunk in llm.stream(prompt):

                    if response is None:
                        response = chunk
                    else:
                        response = response + chunk

                if response is None:
                    raise RuntimeError(
                        "Groq returned an empty streamed response."
                    )

                return response

            # ------------------------------------------
            # RATE LIMIT ERROR (429)
            # ------------------------------------------

            except groq.RateLimitError:

                if attempt >= _MAX_RATE_LIMIT_RETRIES:
                    logger.exception(
                        "Groq rate limit retries exhausted."
                    )
                    raise

                retry_after = (
                    _RATE_LIMIT_BACKOFF_BASE_SECONDS
                    * (2 ** attempt)
                )

                logger.warning(
                    "Groq rate limit reached. "
                    "Retrying in %.1f seconds. Attempt %s",
                    retry_after,
                    attempt + 1
                )

                time.sleep(retry_after)

            # ------------------------------------------
            # OTHER GROQ API ERRORS
            # ------------------------------------------

            except groq.APIStatusError as error:

                logger.error(
                    "Groq API request failed. Status: %s",
                    error.status_code
                )

                logger.error(
                    "Groq API response: %s",
                    error.response.text
                )

                logger.error(
                    "Groq model used: %s",
                    model_name
                )

                raise

            # ------------------------------------------
            # OTHER ERRORS
            # ------------------------------------------

            except Exception:

                logger.exception(
                    "Unexpected error during Groq invocation."
                )

                raise
