"""Claude client (owner: B): complete_json() returns a validated Pydantic object; no offline mode.

.env: ANTHROPIC_API_KEY, optional LLM_MODEL (default claude-haiku-5-5).
"""

import logging
import os
import threading
import time
from functools import lru_cache
from typing import Literal, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16000  # thinking plus the JSON answer
Effort = Literal["low", "medium", "high"]


class LLMError(RuntimeError):
    """A Claude call failed, usually temporarily; retrying can help."""


class LLMConfigError(LLMError):
    """Claude is misconfigured (bad/missing key, unknown model); retrying won't help."""


def model() -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODEL


@lru_cache(maxsize=1)
def _client():
    import anthropic

    # Uses ANTHROPIC_API_KEY or an `ant auth login` profile.
    return anthropic.Anthropic()


# Lets the API refuse an interview Claude can't run, rather than fail on question 1.

_status_lock = threading.Lock()
_status: tuple[float, dict] | None = None
RECHECK_SECONDS = 30  # how soon a failed check is retried


def check_llm(force: bool = False) -> dict:
    """Return {"provider", "model", "ready", "kind", "reason"}; kind is "ok", "config" or "unavailable".

    Free Models API lookup; success is cached, failure re-checked after RECHECK_SECONDS.
    """
    global _status
    with _status_lock:
        if not force and _status:
            checked_at, result = _status
            if result["ready"] or time.monotonic() - checked_at < RECHECK_SECONDS:
                return result
        result = _check()
        _status = (time.monotonic(), result)
        if not result["ready"]:
            log.warning("Claude not ready: %s", result["reason"])
        return result


def _check() -> dict:
    import anthropic

    status = {"provider": "anthropic", "model": model(), "ready": False, "kind": "config", "reason": None}
    try:
        _client().models.retrieve(model(), timeout=10)
        status.update(ready=True, kind="ok")
    except TypeError as e:  # SDK raises TypeError when there are no credentials
        if "authentication" not in str(e).lower():
            raise
        status["reason"] = "No Anthropic API key found."
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        status["reason"] = "Anthropic rejected the API key."
    except anthropic.NotFoundError:
        status["reason"] = f"Model '{model()}' not found. Check LLM_MODEL in .env."
    except anthropic.APIConnectionError:
        status.update(kind="unavailable", reason="Could not reach the Anthropic API. Check the internet connection.")
    except anthropic.APIStatusError as e:
        status.update(kind="unavailable", reason=f"Anthropic API error {e.status_code}. Try again shortly.")
    return status


def complete_json(system: str, user: str, schema: type[T], *, effort: Effort = "low") -> T:
    """Retries once on invalid output. Raises LLMConfigError / LLMError."""
    import anthropic

    last_error: Exception | None = None
    for attempt in range(2):
        try:
            response = _client().messages.parse(
                model=model(),
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": effort},
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMConfigError("Anthropic rejected the API key.") from e
        except TypeError as e:
            # SDK raises TypeError when there are no credentials.
            if "authentication" not in str(e).lower():
                raise
            raise LLMConfigError("No Anthropic API key found.") from e
        except anthropic.NotFoundError as e:
            raise LLMConfigError(f"Model '{model()}' not found. Check LLM_MODEL in .env.") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Bad request to Claude: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate limited by Anthropic, even after retries. Wait a minute and try again.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API. Check your internet connection.") from e
        except ValidationError as e:
            last_error = e
            log.warning("Claude output failed validation (attempt %d): %s", attempt + 1, e)
            continue

        if response.stop_reason == "refusal":
            raise LLMError("Claude declined this request.")
        if response.stop_reason == "max_tokens":
            last_error = LLMError("response was cut off at max_tokens")
            log.warning("Claude hit max_tokens (attempt %d)", attempt + 1)
            continue
        if response.parsed_output is None:
            last_error = LLMError("no parsed output in response")
            continue
        return response.parsed_output

    raise LLMError(f"Claude output failed twice: {last_error}")
