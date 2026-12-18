"""Error payload parsing shared by the OpenAI adapters."""

from typing import Any


def error_payload(response: Any) -> Any:
    """Return the error payload carried by a failed response.

    OpenAI answers errors with a nested ``error`` object, but OpenAI-compatible servers
    (vLLM, Databricks) also return the message at the top level. Fall back to the parsed
    body so the provider's own message survives instead of becoming "Unknown model error".
    """
    try:
        body = response.json()
    except Exception:
        return response.text
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return error
        if isinstance(error, str) and error:
            return error
    return body
