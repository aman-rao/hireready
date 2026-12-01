"""LLM client (owner: B).

One function, complete_json(), returns a validated Pydantic object from Claude,
using the Anthropic SDK's structured outputs (messages.parse). Every LLM step
in the app goes through Claude; there is no offline or canned-response mode.
When Claude can't be used, calls raise LLMConfigError (missing or invalid key,
unknown model) or LLMError (temporary: network, rate limit, outage), and the
API turns those into clear messages for the user.

Settings in .env:
- ANTHROPIC_API_KEY: your key from console.anthropic.com
- LLM_MODEL: optional; defaults to claude-haiku-5-5 (cheap and fast).
"""

import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16000  # room for thinking plus the JSON answer; you pay only for tokens used
Effort = Literal["low", "medium", "high"]


class LLMError(RuntimeError):
    """A Claude call failed. Usually temporary (rate limit, network, outage): retrying can help."""


class LLMConfigError(LLMError):
    """Claude isn't usable as configured (missing or invalid key, unknown model). Retrying won't help."""


def model() -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODEL


@lru_cache(maxsize=1)
def _client():
    import anthropic

    # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.
    return anthropic.Anthropic()


# --- Status check -----------------------------------------------------------
# Lets the API refuse to start an interview Claude can't run, instead of
# failing on question 1, and lets the UI say what is wrong.

_status_lock = threading.Lock()
_status: tuple[float, dict] | None = None
RECHECK_SECONDS = 30  # how soon a failed check is retried (e.g. after the network comes back)


def check_llm(force: bool = False) -> dict:
    """{"provider", "model", "ready", "kind", "reason"}: whether Claude can be called.

    kind: "ok", "config" (fix .env: missing or invalid key, unknown model) or
    "unavailable" (network or API trouble; may pass on retry).

    Checks the key and model with the Models API (a lookup, not a generation,
    so it costs nothing). A successful result is cached for the process; a
    failed one is re-checked after RECHECK_SECONDS.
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
    except TypeError as e:  # the SDK raises TypeError when it finds no credentials at all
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


# --- Calls ------------------------------------------------------------------

# Test hook only: the test suite sets this to a stand-in so tests never call the
# real API or spend money. Nothing in the app or .env can set it.
_test_responder: Callable[[str, str, type], BaseModel] | None = None


def complete_json(system: str, user: str, schema: type[T], *, effort: Effort = "low") -> T:
    """Ask Claude for output matching schema. Retries once if validation fails.

    effort controls how much Claude thinks before answering: "low" for simple
    generation, "medium" where judgement matters (e.g. grading answers).
    Raises LLMConfigError or LLMError when Claude can't produce an answer.
    """
    if _test_responder is not None:
        return _test_responder(system, user, schema)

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
            # The SDK raises TypeError when it finds no credentials at all.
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
