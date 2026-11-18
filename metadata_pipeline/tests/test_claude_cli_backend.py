"""
LLM_BACKEND=claude_cli: every model call goes through `claude -p` instead of the
SDK. These tests drive a fake `claude` executable, so they need no network or
login; what they pin is the contract with the real CLI as measured on Claude
Code 2.1.327 (its `--output-format json` result object).
"""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap

import pytest

import llm


def _fake_cli(tmp_path, result: dict) -> str:
    """A `claude` stand-in that records its argv/env/stdin and prints `result`."""
    log = tmp_path / "calls.jsonl"
    canned = tmp_path / "result.json"
    canned.write_text(json.dumps(result))
    script = tmp_path / "claude"
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, sys
        args = sys.argv[1:]
        sp = open(args[args.index("--system-prompt-file") + 1]).read()
        with open({str(log)!r}, "a") as fh:
            fh.write(json.dumps({{
                "args": args, "system": sp, "stdin": sys.stdin.read(),
                "cwd": os.getcwd(),
                "env": {{k: os.environ.get(k) for k in (
                    "AWS_BEARER_TOKEN_BEDROCK", "ANTHROPIC_API_KEY",
                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "MAX_THINKING_TOKENS")}},
            }}) + "\\n")
        print(open({str(canned)!r}).read())
    """))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _ok(text: str, **over) -> dict:
    base = {
        "type": "result", "subtype": "success", "is_error": False,
        "result": text, "stop_reason": "end_turn", "api_error_status": None,
        "usage": {"input_tokens": 700, "output_tokens": 8,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    }
    base.update(over)
    return base


@pytest.fixture
def cli(tmp_path, monkeypatch):
    def install(result: dict):
        monkeypatch.setenv("LLM_BACKEND", "claude_cli")
        monkeypatch.setenv(llm.CLI_BINARY_ENV, _fake_cli(tmp_path, result))
        monkeypatch.setattr(llm, "_get_client", lambda: pytest.fail("SDK client used"))
        return tmp_path / "calls.jsonl"
    return install


def _calls(log):
    return [json.loads(l) for l in log.read_text().splitlines()]


class TestBackendSwitch:
    def test_default_is_the_sdk(self, monkeypatch):
        monkeypatch.delenv("LLM_BACKEND", raising=False)
        assert llm.backend() == "sdk"

    def test_unknown_value_fails_loudly(self, monkeypatch):
        monkeypatch.setenv("LLM_BACKEND", "subagents")
        with pytest.raises(RuntimeError, match="LLM_BACKEND"):
            llm.backend()

    @pytest.mark.parametrize("bedrock, first_party", [
        ("us.anthropic.claude-sonnet-4-6", "claude-sonnet-4-6"),
        ("us.anthropic.claude-opus-4-7", "claude-opus-4-7"),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5-20251001"),
        ("claude-sonnet-4-6", "claude-sonnet-4-6"),
    ])
    def test_bedrock_ids_map_to_the_same_pinned_versions(self, bedrock, first_party):
        assert llm.cli_model_id(bedrock) == first_party


class TestCall:
    def test_round_trip_and_isolation(self, cli, monkeypatch):
        log = cli(_ok('{"ok": true}'))
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "secret")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
        llm.start_usage_session()
        got, usage = llm.call_json_with_usage(
            llm.MODEL_OPUS, "SYSTEM TEXT", "USER " * 50_000, max_tokens=1234,
        )
        assert got == {"ok": True}
        (call,) = _calls(log)
        args = call["args"]
        assert args[args.index("--model") + 1] == "claude-opus-4-7"
        assert args[args.index("--tools") + 1] == ""
        assert args[args.index("--setting-sources") + 1] == ""
        for flag in ("--strict-mcp-config", "--disable-slash-commands",
                     "--no-session-persistence"):
            assert flag in args
        # Large prompts travel by file and stdin, never argv.
        assert call["system"] == "SYSTEM TEXT"
        assert call["stdin"].startswith("USER USER")
        assert not any("USER" in a for a in args)
        # The child can only bill the logged-in plan, and honours the budget.
        assert call["env"]["AWS_BEARER_TOKEN_BEDROCK"] is None
        assert call["env"]["ANTHROPIC_API_KEY"] is None
        assert call["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "1234"
        assert call["env"]["MAX_THINKING_TOKENS"] == "0"
        assert os.listdir(call["cwd"]) == []  # no CLAUDE.md, temp file removed
        assert usage["backend"] == "claude_cli"
        assert usage["temperature_applied"] is False
        assert usage["input_tokens"] == 700
        assert llm.end_usage_session() == [usage]

    def test_truncation_still_raises(self, cli):
        cli(_ok('{"partial": "', stop_reason="max_tokens",
                usage={"input_tokens": 10, "output_tokens": 50}))
        with pytest.raises(llm.TruncatedResponse):
            llm.call_with_usage(llm.MODEL_SONNET, "s", "u", max_tokens=50)

    def test_rate_limit_is_retried(self, cli, monkeypatch):
        log = cli({"type": "result", "is_error": True, "subtype": "error",
                   "api_error_status": 429, "result": "rate limited"})
        waits = []
        monkeypatch.setattr(llm.time, "sleep", waits.append)
        with pytest.raises(RuntimeError, match="after 5 attempts"):
            llm.call_with_usage(llm.MODEL_SONNET, "s", "u")
        assert len(_calls(log)) == 5
        assert waits == list(llm.RETRY_WAITS_S)

    def test_a_client_error_is_not_retried(self, cli, monkeypatch):
        log = cli({"type": "result", "is_error": True, "subtype": "error",
                   "api_error_status": 400, "result": "bad model"})
        monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("slept"))
        with pytest.raises(llm.CLIError, match="status=400"):
            llm.call_with_usage(llm.MODEL_SONNET, "s", "u")
        assert len(_calls(log)) == 1
