"""
Anthropic client wrapper.

Three model tiers per the v2 plan:
  - Haiku  → cheap structured ops (title fallback, section labeling)
  - Sonnet → verification, critique, list extraction
  - Opus   → summary synthesis

JSON-only outputs are coaxed via system prompt + post-parse cleanup.
Retries on transient failures.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Optional

from config import MODEL_HAIKU, MODEL_OPUS, MODEL_SONNET

log = logging.getLogger(__name__)

# Lazy import so the module loads even without the SDK installed (e.g. for
# running deterministic-only smoke tests).
_client = None

# --- Usage / cost tracking --------------------------------------------------
# Process-wide collector: while a "usage session" is active, every successful
# call_with_usage() appends its normalized usage dict to a list. This is
# coarser than thread-local tracking but lets us cover m2.py's
# ThreadPoolExecutor map-reduce without changing call signatures everywhere.
# Sessions are intended to be opened once per doc in run.py:process_doc.

_usage_lock = threading.Lock()
_usage_collector: Optional[list[dict]] = None

# Prices ($ per 1M tokens): Anthropic first-party list prices, checked
# 2026-10-22. Bedrock prices separately, so verify against the AWS Bedrock
# invoice before quoting a cost as billed.
#
# Opus 4.5 and later cost a third of Opus 4 / 4.1. This table used to bill every
# Opus 4.x model at the old $15/$75, which put the v1 batch at $6.76/doc; the
# logged tokens price out at about $2.62/doc. First matching key wins, so
# specific versions sit above the generic fallbacks.
PRICES_USD_PER_M = {
    "opus-4-7":   {"input": 5.00, "output": 25.00},
    "opus-4-6":   {"input": 5.00, "output": 25.00},
    "opus-4-5":   {"input": 5.00, "output": 25.00},
    "opus-4":     {"input": 15.00, "output": 75.00},   # Opus 4 / 4.1
    "sonnet-4":   {"input": 3.00, "output": 15.00},    # Sonnet 4 / 4.5 / 4.6
    "haiku-4-5":  {"input": 1.00, "output": 5.00},
    "haiku":      {"input": 1.00, "output": 5.00},
}


def start_usage_session() -> None:
    """Begin recording per-call usages. Call before a logical unit of work."""
    global _usage_collector
    with _usage_lock:
        _usage_collector = []


def end_usage_session() -> list[dict]:
    """Stop recording; return the list of usage dicts captured since start."""
    global _usage_collector
    with _usage_lock:
        out = _usage_collector or []
        _usage_collector = None
        return out


def _record_usage(usage: dict) -> None:
    with _usage_lock:
        if _usage_collector is not None:
            _usage_collector.append(usage)


def price_for_model(model: str) -> dict:
    """Look up per-1M-token rates for a model id. Returns zeros if unknown.

    First matching key in PRICES_USD_PER_M wins, so order specific keys before
    generic ones.
    """
    m = (model or "").lower()
    for key, rates in PRICES_USD_PER_M.items():
        if key in m:
            return rates
    return {"input": 0.0, "output": 0.0}


def cost_for_usage(usage: dict) -> float:
    """USD cost estimate for one usage dict (the shape returned by _normalize_usage)."""
    rates = price_for_model(usage.get("model", ""))
    inp = usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
    cache_read = usage.get("cache_read_input_tokens", 0)
    out = usage.get("output_tokens", 0)
    # Cache reads are typically billed at 10% of the input rate; treat conservatively.
    return (inp * rates["input"] + cache_read * rates["input"] * 0.1 + out * rates["output"]) / 1_000_000


def aggregate_usages(usages: list[dict]) -> dict:
    """
    Sum a list of usage dicts. Per-model breakdown plus an overall total.

    Also reports the output-token budget distribution per model:
    `max_output_tokens_seen`, `min_output_headroom` and `n_calls_thin_headroom`.
    Every `max_tokens` in this pipeline is a judgement call defended in a comment
    -- "a cap, not a target" -- and until now nothing measured whether the caps
    were near binding. The 6,000-token reduce budget was believed ample right up
    to the run where it truncated 4 of 8 documents.
    """
    by_model: dict[str, dict] = {}
    for u in usages:
        if not u:
            continue
        m = u.get("model", "?")
        agg = by_model.setdefault(m, {
            "model": m,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cost_usd": 0.0,
            "max_output_tokens_seen": 0,
            "min_output_headroom": None,
            "n_calls_thin_headroom": 0,
        })
        agg["calls"] += 1
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            agg[k] += u.get(k, 0)
        agg["cost_usd"] += cost_for_usage(u)
        agg["max_output_tokens_seen"] = max(
            agg["max_output_tokens_seen"], u.get("output_tokens", 0) or 0
        )
        headroom = u.get("output_headroom")
        if headroom is not None:
            agg["min_output_headroom"] = (
                headroom
                if agg["min_output_headroom"] is None
                else min(agg["min_output_headroom"], headroom)
            )
            if headroom < HEADROOM_WARN_THRESHOLD:
                agg["n_calls_thin_headroom"] += 1
    total = {
        "calls": sum(v["calls"] for v in by_model.values()),
        "input_tokens": sum(v["input_tokens"] for v in by_model.values()),
        "output_tokens": sum(v["output_tokens"] for v in by_model.values()),
        "cache_creation_input_tokens": sum(v["cache_creation_input_tokens"] for v in by_model.values()),
        "cache_read_input_tokens": sum(v["cache_read_input_tokens"] for v in by_model.values()),
        "cost_usd": round(sum(v["cost_usd"] for v in by_model.values()), 4),
    }
    return {
        "by_model": [
            {**v, "cost_usd": round(v["cost_usd"], 4)} for v in by_model.values()
        ],
        "total": total,
    }


def _get_client():
    global _client
    if _client is None:
        try:
            import anthropic  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "anthropic SDK not installed. Run `pip install anthropic`."
            ) from e

        # Prefer Bedrock when the bearer token is present (no separate
        # ANTHROPIC_API_KEY needed). Fall back to direct Anthropic API when
        # an ANTHROPIC_API_KEY is set instead.
        bedrock_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        api_key = os.environ.get("ANTHROPIC_API_KEY")

        if bedrock_token:
            region = (
                os.environ.get("AWS_REGION")
                or os.environ.get("AWS_DEFAULT_REGION")
                or "us-east-1"
            )
            _client = anthropic.AnthropicBedrock(
                aws_region=region, timeout=REQUEST_TIMEOUT_S
            )
            log.info(f"LLM: using AnthropicBedrock (region={region})")
        elif api_key:
            _client = anthropic.Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_S)
            log.info("LLM: using direct Anthropic API")
        else:
            raise RuntimeError(
                "No credentials: set AWS_BEARER_TOKEN_BEDROCK (Bedrock) or "
                "ANTHROPIC_API_KEY (direct API)."
            )
    return _client


def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[: -3]
        s = s.strip()
        if s.startswith("json"):
            s = s[4:].strip()
    return s


def _extract_first_json_object(s: str) -> Optional[str]:
    """Find the first balanced {...} JSON object in s, ignoring braces inside strings."""
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def _normalize_usage(usage_obj, model: str) -> dict:
    """Pull (input_tokens, output_tokens, cache_*) off an SDK usage object into a plain dict."""
    if usage_obj is None:
        return {
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
    return {
        "model": model,
        "input_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
        "cache_creation_input_tokens": int(getattr(usage_obj, "cache_creation_input_tokens", 0) or 0),
        "cache_read_input_tokens": int(getattr(usage_obj, "cache_read_input_tokens", 0) or 0),
    }


# Warn when a response comes this close to its budget. Below this the next
# document with slightly more to say truncates, and a truncation costs the whole
# field (and, before `TruncatedResponse`, presented as a JSON parse error).
HEADROOM_WARN_THRESHOLD = 0.10


def _warn_on_thin_headroom(usage: dict, model: str, max_tokens: int) -> None:
    headroom = usage.get("output_headroom")
    if headroom is None or headroom >= HEADROOM_WARN_THRESHOLD:
        return
    log.warning(
        f"{model} used {usage.get('output_tokens', 0)}/{max_tokens} output tokens "
        f"({(1 - headroom) * 100:.1f}% of budget). Raise max_tokens at this call "
        f"site before it truncates on a longer document."
    )


def is_retryable(exc: BaseException) -> bool:
    """
    Whether re-sending the identical request could plausibly succeed.

    The retry loop used to catch bare `Exception` and sleep 1s then 2s on
    everything, so a 400 (malformed request), a 401/403 (bad credentials) or a 404
    (wrong model id) burned three identical calls and three seconds to arrive at
    the same error -- and did it on every document of a 2,000-document run.

    Retryable: connection and timeout errors, 429, and 5xx. Everything else is a
    property of the request or the account and will not change within three
    attempts. Where the SDK is importable its own exception types are used;
    otherwise the status code is read off the exception, so this works with the
    stubs the tests inject.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)

    if isinstance(status, int):
        return status == 429 or status >= 500

    try:  # pragma: no cover - depends on the installed SDK
        import anthropic

        if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
            return True
        if isinstance(exc, anthropic.RateLimitError):
            return True
        if isinstance(exc, anthropic.InternalServerError):
            return True
        if isinstance(exc, anthropic.APIStatusError):
            return False
    except Exception:  # noqa: BLE001 - SDK absent or restructured
        pass

    # Transport-level failures have no status. Timeouts and connection resets are
    # worth another attempt; a programming error is not.
    return isinstance(exc, (TimeoutError, ConnectionError))


class TruncatedResponse(RuntimeError):
    """
    The model hit `max_tokens` before finishing.

    Raised as its own type because the symptom is otherwise a baffling
    `JSONDecodeError: Unterminated string`, which reads like a model
    misbehaving when in fact the caller's budget was too small. This bit us on
    the build-item-#4 M2 rerun: the plain-language clause lengthened summaries
    and roughly doubled the number of quotes per subfield, so a reduce budget
    that had been fine for months started truncating on 4 of 8 documents.
    """

    def __init__(self, model: str, max_tokens: int, output_tokens: int, preview: str):
        self.model = model
        self.max_tokens = max_tokens
        self.output_tokens = output_tokens
        super().__init__(
            f"{model} stopped at max_tokens={max_tokens} "
            f"(emitted {output_tokens} output tokens) with an incomplete "
            f"response. Raise max_tokens at the call site. Preview: {preview[:200]!r}"
        )


# Above this `max_tokens`, use the streaming API.
#
# The SDK refuses a non-streaming request whose ESTIMATED duration exceeds 10
# minutes, and the estimate scales with max_tokens and the model's speed. It
# rejects the request outright, before generating anything -- so the symptom is
# an instant "Streaming is required for operations that may take longer than 10
# minutes", not a timeout.
#
# Measured on Opus 4.7 during the build-item-#4 M2 rerun: 6,000 passes, 8,000 is
# refused. The ceiling is model-dependent (Sonnet tolerates more, being faster),
# so rather than track per-model limits we stream anything over a conservative
# threshold. Streaming returns an identical final message, so this is
# transparent to callers.
STREAMING_MAX_TOKENS_THRESHOLD = 4096


# Seconds to wait before each retry of a retryable failure (429, 5xx, timeout).
# The loop used to wait 1s then 2s, which outlasts a momentary blip but not a
# sustained rate limit: on an unattended overnight batch, a few minutes of
# throttling failed whole documents that had already spent money. The waits now
# add up to about three minutes, so a document fails only when the endpoint has
# been unavailable for that long. The SDK's own retries sit inside each attempt.
RETRY_WAITS_S = (5, 15, 45, 120)
DEFAULT_MAX_RETRIES = len(RETRY_WAITS_S) + 1

# Seconds the SDK waits on one request before giving up (for a streamed
# request, the longest gap between chunks). The SDK default is 600, and it
# retries twice on its own inside each of our attempts, so a hung connection
# could hold one call for 5 x 3 x 600 s, about 2.5 hours. At 300 the worst case
# is about 1.3 hours, and the longest healthy calls here (4,096 output tokens
# non-streamed) finish in well under two minutes.
REQUEST_TIMEOUT_S = 300.0


def _create_message(client, kwargs: dict, *, stream: bool):
    """
    Issue one request, streaming or not, and return the final message object.

    Both paths yield the same shape (`.content`, `.usage`, `.stop_reason`), so
    everything downstream is indifferent to which was used.
    """
    if not stream:
        return client.messages.create(**kwargs)
    with client.messages.stream(**kwargs) as s:
        return s.get_final_message()


# --- Claude Code CLI backend --------------------------------------------------
# LLM_BACKEND=claude_cli sends every call through `claude -p` (Claude Code's
# headless mode) instead of the SDK, so calls draw on the logged-in Claude plan
# rather than a Bedrock or API key. Same prompts, same pinned model versions
# (the Bedrock ids are mapped to first-party ids below), same retry loop, same
# usage records -- `cost_usd` becomes a list-price notional figure, not a bill.
#
# What differs from the SDK path, measured 2026-11-18 on Claude Code 2.1.327:
#   - temperature cannot be set. The CLI has no flag for it. Opus already
#     ignored it; on Sonnet the default applies, so a RE_EXTRACT retry is a
#     plain resample. Every usage record says `temperature_applied: False`.
#   - each call carries ~700-1,000 input tokens of CLI overhead on top of the
#     pipeline's own prompt, even with the system prompt replaced.
#   - `max_tokens` is enforced through CLAUDE_CODE_MAX_OUTPUT_TOKENS, and
#     thinking is switched off (MAX_THINKING_TOKENS=0) to match the SDK calls,
#     which never asked for it.
# Isolation: no tools, no MCP servers, no slash commands, no user/project
# settings (so no hooks), no saved session, an empty working directory (so no
# CLAUDE.md), and the pipeline's system prompt replaces Claude Code's. Bedrock
# and API-key variables are stripped from the child's environment so it cannot
# silently bill a key instead of the plan.

CLI_BACKEND = "claude_cli"
CLI_BINARY_ENV = "CLAUDE_CLI_BIN"
# Whole-call timeout. Unlike the SDK's inter-chunk timeout this bounds the full
# response, and the M2 reduce call (up to 24k output tokens on Opus) can take
# several minutes on its own.
CLI_TIMEOUT_S = float(os.environ.get("CLAUDE_CLI_TIMEOUT_S", "1200"))
_CLI_STRIPPED_ENV = (
    "AWS_BEARER_TOKEN_BEDROCK",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)
_cli_workdir: Optional[str] = None
_cli_workdir_lock = threading.Lock()


def backend() -> str:
    """'sdk' (Bedrock / API key, the default) or 'claude_cli'. Read per call."""
    value = os.environ.get("LLM_BACKEND", "sdk").strip().lower() or "sdk"
    if value not in ("sdk", CLI_BACKEND):
        raise RuntimeError(f"LLM_BACKEND must be 'sdk' or '{CLI_BACKEND}', got {value!r}")
    return value


def cli_model_id(model: str) -> str:
    """
    Map a Bedrock inference-profile id to the first-party id the CLI takes.

        us.anthropic.claude-sonnet-4-6                -> claude-sonnet-4-6
        us.anthropic.claude-haiku-4-5-20251001-v1:0   -> claude-haiku-4-5-20251001
    """
    m = model.strip()
    for prefix in ("us.", "eu.", "apac.", "global."):
        if m.startswith(prefix):
            m = m[len(prefix):]
            break
    if m.startswith("anthropic."):
        m = m[len("anthropic."):]
    if "-v" in m and ":" in m:
        m = m[: m.rindex("-v")]
    return m


class CLIError(RuntimeError):
    """A `claude -p` call that returned an error. Carries the API status if any."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _cli_dir() -> str:
    global _cli_workdir
    with _cli_workdir_lock:
        if _cli_workdir is None:
            import tempfile

            _cli_workdir = tempfile.mkdtemp(prefix="eis_claude_cli_")
        return _cli_workdir


def _cli_create_message(model: str, system: str, user: str, *, max_tokens: int):
    """One `claude -p` call, returned in the SDK message shape call_with_usage reads."""
    import subprocess
    import tempfile
    from types import SimpleNamespace

    workdir = _cli_dir()
    # The system prompt goes through a file and the user turn through stdin: a
    # single argv string is capped at 128 KiB on Linux, and chunks exceed that.
    with tempfile.NamedTemporaryFile(
        "w", dir=workdir, suffix=".system.txt", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(system)
        system_file = fh.name
    env = {k: v for k, v in os.environ.items() if k not in _CLI_STRIPPED_ENV}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
    env["MAX_THINKING_TOKENS"] = "0"
    cmd = [
        os.environ.get(CLI_BINARY_ENV, "claude"), "-p",
        "--model", cli_model_id(model),
        "--system-prompt-file", system_file,
        "--tools", "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--setting-sources", "",
        "--output-format", "json",
    ]
    try:
        proc = subprocess.run(
            cmd, input=user, capture_output=True, text=True, cwd=workdir,
            env=env, timeout=CLI_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        raise TimeoutError(f"claude -p exceeded {CLI_TIMEOUT_S:.0f}s") from e
    finally:
        try:
            os.unlink(system_file)
        except OSError:
            pass

    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        detail = (proc.stderr or proc.stdout or "").strip()[:500]
        raise CLIError(f"claude -p exited {proc.returncode} without JSON: {detail}")

    if out.get("is_error"):
        status = out.get("api_error_status")
        raise CLIError(
            f"claude -p error ({out.get('subtype')}, status={status}): "
            f"{str(out.get('result'))[:500]}",
            status_code=int(status) if isinstance(status, (int, str)) and str(status).isdigit() else None,
        )

    u = out.get("usage") or {}
    usage = SimpleNamespace(
        input_tokens=u.get("input_tokens", 0),
        output_tokens=u.get("output_tokens", 0),
        cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0),
        cache_read_input_tokens=u.get("cache_read_input_tokens", 0),
    )
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=out.get("result") or "")],
        usage=usage,
        stop_reason=out.get("stop_reason"),
    )


# --- Temperature override ---------------------------------------------------
# None means "use whatever the call site asked for".
#
# Exists because no extractor in m1.py or m2.py takes a temperature: they call
# `sonnet(system=..., user=..., max_tokens=...)` and the default of 0.2 applies.
# MCAL_PLAN 7 Q8's re-extraction has to resample at +0.2, and threading a
# parameter through every extractor to serve one caller is worse than one
# explicit, scoped override.
#
# NOTE: Opus ignores temperature entirely here (`omit_temperature` below), so on
# Opus-routed fields -- which is all of `summary.*` -- the override is a no-op and
# a retry is a plain resample. `re_extract_fields` records the temperature it
# asked for, so this must not be mistaken for a temperature that was applied.
_TEMPERATURE_OVERRIDE: Optional[float] = None


@contextmanager
def temperature(value: Optional[float]):
    """Scoped temperature override for calls made inside the block."""
    global _TEMPERATURE_OVERRIDE
    prior = _TEMPERATURE_OVERRIDE
    _TEMPERATURE_OVERRIDE = value
    try:
        yield
    finally:
        _TEMPERATURE_OVERRIDE = prior


def effective_temperature(requested: float) -> float:
    return requested if _TEMPERATURE_OVERRIDE is None else _TEMPERATURE_OVERRIDE


def call_with_usage(
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 1500,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_RETRIES,
    fail_on_truncation: bool = True,
    stream: Optional[bool] = None,
) -> tuple[str, dict]:
    """
    Single Anthropic call. Returns (assistant_text, usage_dict).

    `stream` defaults to automatic: on when `max_tokens` exceeds
    `STREAMING_MAX_TOKENS_THRESHOLD`, because the SDK refuses large
    non-streaming requests (see that constant).

    `fail_on_truncation` turns a `stop_reason == "max_tokens"` response into a
    `TruncatedResponse` rather than handing back a half-finished string. Callers
    that genuinely want partial prose can switch it off; anything parsing JSON
    should leave it on, because a truncated object is unrecoverable and the
    resulting error otherwise points at the wrong culprit.
    """
    use_cli = backend() == CLI_BACKEND
    client = None if use_cli else _get_client()
    last_exc: Optional[Exception] = None
    omit_temperature = "opus" in model.lower()
    use_stream = (
        stream if stream is not None else max_tokens > STREAMING_MAX_TOKENS_THRESHOLD
    )
    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            if not omit_temperature:
                kwargs["temperature"] = effective_temperature(temperature)
            if use_cli:
                resp = _cli_create_message(model, system, user, max_tokens=max_tokens)
            else:
                resp = _create_message(client, kwargs, stream=use_stream)
            text = "".join(
                getattr(b, "text", "") for b in resp.content
                if getattr(b, "type", "") == "text"
            )
            usage = _normalize_usage(getattr(resp, "usage", None), model)
            # `max_tokens` is recorded alongside the tokens actually produced so
            # the headroom on every budget is measurable after the fact rather
            # than asserted. `SUMMARY_REDUCE_MAX_TOKENS = 24_000` is defended in
            # m2.py as "a cap, not a target", which was true but untested -- and
            # the 6,000 budget it replaced was also believed to be ample until it
            # truncated 4 of 8 documents.
            usage["max_tokens"] = max_tokens
            usage["backend"] = CLI_BACKEND if use_cli else "sdk"
            if use_cli:
                usage["temperature_applied"] = False
            usage["output_headroom"] = (
                round(1.0 - (usage.get("output_tokens", 0) / max_tokens), 4)
                if max_tokens
                else None
            )
            _record_usage(usage)
            _warn_on_thin_headroom(usage, model, max_tokens)

            # Usage is recorded before the truncation check: the tokens were
            # spent whether or not the response is usable, and a cost report
            # that hides failed attempts understates the real bill.
            if fail_on_truncation and getattr(resp, "stop_reason", None) == "max_tokens":
                raise TruncatedResponse(
                    model, max_tokens, usage.get("output_tokens", 0), text
                )
            return text, usage
        except TruncatedResponse:
            # Not retryable: the same request will truncate at the same budget.
            raise
        except Exception as e:
            last_exc = e
            if not is_retryable(e):
                # Fail immediately rather than sleeping through two more identical
                # rejections. Re-raised as-is so the caller sees the real error.
                log.error(
                    f"LLM call failed unrecoverably on attempt {attempt + 1}: "
                    f"{type(e).__name__}: {e}"
                )
                raise
            if attempt == max_retries - 1:
                break
            wait = RETRY_WAITS_S[min(attempt, len(RETRY_WAITS_S) - 1)]
            log.warning(
                f"LLM call failed (attempt {attempt + 1}/{max_retries}): {e}. "
                f"Retrying in {wait}s"
            )
            time.sleep(wait)
    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_exc}")


def call(
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 1500,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
    """Single Anthropic call. Returns the assistant text. Usage is discarded."""
    text, _ = call_with_usage(
        model, system, user,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
    )
    return text


def call_json_with_usage(
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 1500,
    temperature: float = 0.2,
) -> tuple[dict, dict]:
    """LLM call that must return JSON. Returns (parsed_json, usage_dict)."""
    raw, usage = call_with_usage(
        model, system, user,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    cleaned = _strip_code_fences(raw)
    try:
        return json.loads(cleaned), usage
    except json.JSONDecodeError:
        candidate = _extract_first_json_object(raw) or _extract_first_json_object(cleaned)
        if candidate:
            try:
                return json.loads(candidate), usage
            except json.JSONDecodeError as e:
                log.error(f"JSON parse failed (after extraction). Raw output: {raw[:500]}")
                raise RuntimeError(f"LLM did not return valid JSON: {e}") from e
        log.error(f"JSON parse failed. Raw output: {raw[:500]}")
        raise RuntimeError("LLM did not return valid JSON: no JSON object found")


def call_json(
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 1500,
    temperature: float = 0.2,
) -> dict:
    """LLM call that must return JSON. Strips code fences before parsing."""
    out, _ = call_json_with_usage(
        model, system, user,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return out


def haiku(system: str, user: str, **kw) -> dict:
    return call_json(MODEL_HAIKU, system, user, **kw)


def sonnet(system: str, user: str, **kw) -> dict:
    return call_json(MODEL_SONNET, system, user, **kw)


def opus(system: str, user: str, **kw) -> dict:
    return call_json(MODEL_OPUS, system, user, **kw)
