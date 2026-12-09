from __future__ import annotations

import threading
from pathlib import Path

import pytest

from appy.cli import main
from appy.evaluation.answer_prompts import ANSWER_PROMPT, ANSWER_PROMPTS
from appy.evaluation.benchmark import load_config
from appy.evaluation.live import (
    AnswerCache,
    grade,
    live_arms,
    planned_calls,
    run_live,
    to_markdown,
)
from appy.evaluation.scenarios import Probe
from appy.memory.embeddings import HashingEmbedder
from appy.memory.rerank import OverlapReranker
from appy.model import text

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval.toml"


class EchoModel:
    """Repeats every memory line it is shown, and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.systems: set[str] = set()
        self._lock = threading.Lock()

    def reply(self, system, messages, tools):  # type: ignore[no-untyped-def]
        with self._lock:
            self.calls += 1
            self.systems.add(system)
        lines = [line for line in messages[0]["content"].splitlines() if line.startswith("- #")]
        return text(" ".join(lines) or "I don't know.")


def _run(model, cache: Path, arms: list[str], prompt: str = ANSWER_PROMPT) -> dict:  # type: ignore[no-untyped-def]
    return run_live(
        CONFIG,
        model,
        model_name="echo",
        personas=2,
        arms=arms,
        embedder=HashingEmbedder(),
        transformer=HashingEmbedder(64),
        reranker=OverlapReranker(),
        cache_path=cache,
        workers=4,
        prompt=prompt,
    )


def test_live_arms_match_the_plan():
    names = [
        a.name for a in live_arms(2, HashingEmbedder(), HashingEmbedder(64), OverlapReranker())
    ]
    plan = load_config(CONFIG)["live"]
    assert set(plan["arms"]) <= set(names)
    assert plan["candidate"] == "appy+rerank"  # the retriever the agent ships


def test_grading_separates_current_stale_and_both():
    probe = Probe("home_city", "q", 2, (1,), "Austin", True, ("Denver",))
    assert grade("You live in Austin.", probe) == {"correct": True, "stale": False}
    assert grade("You live in Denver.", probe) == {"correct": False, "stale": True}
    assert grade("Denver or Austin.", probe) == {"correct": False, "stale": False}
    assert grade("I don't know.", probe) == {"correct": False, "stale": False}


def test_run_scores_arms_and_resumes_from_cache(tmp_path):
    cache = tmp_path / "answers.jsonl"
    model = EchoModel()
    results = _run(model, cache, ["recent", "appy+rerank", "transformer"])
    assert model.calls == planned_calls(2, ["recent", "appy+rerank", "transformer"]) == 192
    assert set(results["accuracy"]) == {"recent", "appy+rerank", "transformer"}
    appy = results["accuracy"]["appy+rerank"]["all"]["correct"]["mean"]
    assert appy > results["accuracy"]["recent"]["all"]["correct"]["mean"]
    assert set(results["comparisons"]) == {"recent", "transformer"}
    assert results["pass_rule"]["passed"] in (True, False)
    assert "Round 3: end-to-end check" in to_markdown(results, "echo")

    # A second run pays for nothing and reproduces the same numbers.
    again = EchoModel()
    assert _run(again, cache, ["recent", "appy+rerank", "transformer"]) == results
    assert again.calls == 0
    assert len(AnswerCache(cache)) == 192


def test_rule_is_not_run_without_its_arms(tmp_path):
    results = _run(EchoModel(), tmp_path / "a.jsonl", ["recent"])
    assert results["pass_rule"]["passed"] is None
    assert "NOT RUN" in to_markdown(results, "echo")


def test_unknown_arm_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown arms"):
        _run(EchoModel(), tmp_path / "a.jsonl", ["recent", "oracle"])


def test_cli_states_the_spend_and_needs_confirmation(capsys):
    assert main(["eval-live", "--personas", "30"]) == 1
    out = capsys.readouterr().out
    assert "Up to 5,760 API calls to claude-opus-5-5" in out
    assert "--yes" in out


def test_transformer_arms_need_the_encoder(tmp_path):
    with pytest.raises(RuntimeError, match="default encoder"):
        run_live(
            CONFIG,
            EchoModel(),
            model_name="echo",
            personas=1,
            arms=["appy+transformer"],
            embedder=HashingEmbedder(),
            cache_path=tmp_path / "a.jsonl",
        )


def test_rerank_arm_needs_the_reranker(tmp_path):
    with pytest.raises(RuntimeError, match="default reranker"):
        run_live(
            CONFIG,
            EchoModel(),
            model_name="echo",
            personas=1,
            arms=["appy+rerank"],
            embedder=HashingEmbedder(),
            transformer=HashingEmbedder(64),
            cache_path=tmp_path / "a.jsonl",
        )


class SilentModel(EchoModel):
    """Spends its whole budget and says nothing, like a reasoning model cut off."""

    def reply(self, system, messages, tools):  # type: ignore[no-untyped-def]
        super().reply(system, messages, tools)
        reply = text("")
        reply.stop_reason = "max_tokens"
        return reply


def test_cache_keys_keep_the_first_runs_answers():
    # The first Groq run cached "v1" answers before prompts had versions.
    assert AnswerCache.key(1, "full", "q?", "m", "v1") == "m|1|full|q?"
    assert AnswerCache.key(1, "full", "q?", "m", "v2") == "m|1|full|q?|v2"
    assert ANSWER_PROMPT == "v2"


def test_the_model_gets_the_chosen_prompt(tmp_path):
    model = EchoModel()
    _run(model, tmp_path / "a.jsonl", ["recent"], prompt="v1")
    assert model.systems == {ANSWER_PROMPTS["v1"]}
    with pytest.raises(ValueError, match="unknown prompt"):
        _run(EchoModel(), tmp_path / "a.jsonl", ["recent"], prompt="v9")


def test_a_new_prompt_is_compared_with_cached_answers_for_free(tmp_path):
    cache = tmp_path / "answers.jsonl"
    arms = ["recent", "appy+rerank"]
    first = _run(EchoModel(), cache, arms, prompt="v1")
    assert first["earlier_prompts"] == {}  # nothing under v2 yet

    model = EchoModel()
    results = _run(model, cache, arms)
    assert model.calls == planned_calls(2, arms)  # v1 answers don't count as v2's
    diff = results["earlier_prompts"]["v1"]
    assert set(diff) == set(arms)
    # The echo model ignores its instructions, so the prompts score the same.
    assert diff["appy+rerank"]["all"]["mean"] == 0
    assert "Prompt `v2` minus prompt `v1`" in to_markdown(results, "echo")


def test_misses_are_put_down_to_retrieval_or_the_answer(tmp_path):
    results = _run(EchoModel(), tmp_path / "a.jsonl", ["recent", "appy+rerank"])
    diagnosis = results["diagnosis"]
    appy, recent = diagnosis["appy+rerank"]["all"], diagnosis["recent"]["all"]
    assert appy["shown"] > recent["shown"]
    assert 0 <= appy["correct_when_shown"] <= 1
    assert results["cut_off"] == {"recent": 0, "appy+rerank": 0}
    for miss in results["missed_when_shown"]:
        assert set(miss) == {"style", "question", "expected", "answer"}
    assert "Retrieval or answer?" in to_markdown(results, "echo")


def test_cut_off_answers_are_counted(tmp_path):
    results = _run(SilentModel(), tmp_path / "a.jsonl", ["recent"])
    assert results["cut_off"] == {"recent": 64}
    assert results["accuracy"]["recent"]["all"]["correct"]["mean"] == 0
