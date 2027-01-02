"""Domain-specific exceptions mapped to HTTP responses by the web layer."""


class KnowledgeForgeError(Exception):
    """Base error; ``status`` is the suggested HTTP status code."""

    status = 500


class ConfigurationError(KnowledgeForgeError):
    """Required configuration (e.g. GEMINI_API_KEY) is missing."""

    status = 503


class ValidationError(KnowledgeForgeError):
    """User input is invalid."""

    status = 400


class IngestionError(KnowledgeForgeError):
    """Content could not be extracted from a source."""

    status = 422


class LLMError(KnowledgeForgeError):
    """The language model failed or returned unusable output."""

    status = 502


class RateLimitError(KnowledgeForgeError):
    """Too many requests (from this client, or upstream at Gemini)."""

    status = 429


class NotFoundError(KnowledgeForgeError):
    """A referenced resource (e.g. a source) does not exist."""

    status = 404


MISSING_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set. Create a key at https://aistudio.google.com/apikey and "
    "export it (or add it to a local .env file), then restart the server. To run on local models "
    "instead, set LLM_PROVIDER=ollama; for an OpenAI-compatible API, set LLM_PROVIDER=openai_compat, groq or mistral."
)

OPENAI_MISSING_MODEL_MESSAGE = (
    "No API key is set for the OpenAI-compatible provider. Set OPENAI_API_KEY (or GROQ_API_KEY / MISTRAL_API_KEY "
    "for LLM_PROVIDER=groq / mistral), or, with LLM_PROVIDER=openai_compat, point OPENAI_BASE_URL at a server "
    "that needs no key, then restart the server."
)


class EmptyKnowledgeBase(KnowledgeForgeError):
    """An operation needs content but the knowledge base is empty."""

    status = 422

    def __init__(self, message: str = "Knowledge base is empty. Add a web page, document or video first.") -> None:
        super().__init__(message)
