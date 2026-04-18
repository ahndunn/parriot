"""Constants."""

from typing import Final


class _EnvKey:
    GEMINI_API_KEY: Final = "GEMINI_API_KEY"
    GEMINI_MODEL_NAME: Final = "GEMINI_MODEL_NAME"
    OPENAI_RESPONSES_API_KEY: Final = "OPENAI_API_RESPONSES_KEY"
    OPENAI_RESPONSES_MODEL_NAME: Final = "OPENAI_REPSONSES_MODEL_NAME"


class Constants:
    """Constants."""

    ENV_KEYS: Final = _EnvKey
