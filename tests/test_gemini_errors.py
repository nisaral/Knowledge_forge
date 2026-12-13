from knowledge_forge import gemini
from knowledge_forge.errors import ConfigurationError, LLMError


class ApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def test_bad_key_on_400_points_to_the_key():
    err = gemini.translate_error(ApiError(400, "API key not valid. Please pass a valid API key."), "embedding")
    assert isinstance(err, ConfigurationError)
    assert "GEMINI_API_KEY" in str(err)


def test_other_failures_show_the_status_but_not_the_sdk_message():
    err = gemini.translate_error(ApiError(400, "secret detail"), "embedding")
    assert isinstance(err, LLMError)
    assert "HTTP 400" in str(err) and "secret" not in str(err)
