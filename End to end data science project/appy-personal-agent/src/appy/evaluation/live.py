"""Round 3: end-to-end check with a real model (docs/ANALYSIS_PLAN.md).

For a sample of benchmark personas, each arm picks memories for each held-out question and
the model answers from those memories alone. An answer is correct when it states the
current value and no earlier one.

This costs money (one API call per question per arm), so it never runs in CI and the CLI
asks for ``--yes``. Every answer is appended to a JSONL cache as it arrives, so an
interrupted run resumes where it stopped instead of paying for the same calls again.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from appy.evaluation.answer_prompts import ANSWER_PROMPT, ANSWER_PROMPTS
from appy.evaluation.benchmark import bootstrap_mean, load_config, paired_difference
from appy.evaluation.scenarios import SLOTS, Persona, Probe, build_personas
from appy.memory.embeddings import Embedder, WordLlamaEmbedder, default_transformer
from appy.memory.rerank import (
    RERANK_CANDIDATES,
    RERANK_WEIGHT,
    RerankedMemory,
    Reranker,
    default_reranker,
)
from appy.memory.retrieval import (
    EMBEDDING_WEIGHT,
    TRANSFORMER_WEIGHT,
    AppyMemory,
    EmbeddingMemory,
    FullMemory,
    LexicalMemory,
    RecentMemory,
    Retriever,
    render_context,
)
from appy.memory.text import estimate_tokens
from appy.model import Model

ANSWER_SYSTEM = ANSWER_PROMPTS[ANSWER_PROMPT]

_FILLER = {"a", "an", "the", "named", "and", "month"}
STYLES = ("direct", "indirect")


def mentions(answer: str, value: str) -> bool:
    """Does the answer state this value? Names and numbers must all appear; other values
    must appear as a phrase (ignoring articles)."""
    answer_l = answer.lower()
    anchors = re.findall(r"\b(?:[A-Z][\w'-]+|\d[\d:$,.]*)", value)
    anchors = [a for a in anchors if a.lower() not in _FILLER]
    if anchors:
        return all(a.lower() in answer_l for a in anchors)
    phrase = " ".join(w for w in value.lower().split() if w not in _FILLER)
    return phrase in answer_l


def grade(answer: str, probe: Probe) -> dict[str, bool]:
    current = mentions(answer, probe.expected)
    earlier = any(mentions(answer, v) for v in probe.stale_values)
    return {"correct": current and not earlier, "stale": earlier and not current}


def live_arms(
    core_max: int, wordllama: Embedder, transformer: Embedder, reranker: Reranker | None = None
) -> list[Retriever]:
    """Every method the live check knows; configs/eval.toml picks which ones run."""
    appy_transformer = AppyMemory(
        core_max=core_max,
        embedder=transformer,
        embedding_weight=TRANSFORMER_WEIGHT,
        name="appy+transformer",
    )
    arms: list[Retriever] = [
        RecentMemory(),
        LexicalMemory(),
        EmbeddingMemory(wordllama),
        EmbeddingMemory(transformer, name="transformer"),
        AppyMemory(core_max=core_max),
        AppyMemory(
            core_max=core_max,
            embedder=wordllama,
            embedding_weight=EMBEDDING_WEIGHT,
            name="appy+embed",
        ),
        appy_transformer,
        FullMemory(),
    ]
    if reranker is not None:
        arms.append(
            RerankedMemory(
                base=appy_transformer,
                reranker=reranker,
                candidates=RERANK_CANDIDATES,
                rerank_weight=RERANK_WEIGHT,
                name="appy+rerank",
            )
        )
    return arms


def planned_calls(personas: int, arms: Sequence[str]) -> int:
    """API calls a run makes before any cache hits: one per question per arm."""
    return personas * len(SLOTS) * len(STYLES) * len(arms)


class LiveRunStoppedError(RuntimeError):
    """The run stopped early on purpose; a rerun carries on from the cache."""


class AnswerCache:
    """Answers already paid for, keyed by persona, arm and question. Thread-safe."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._answers: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # a line cut short when a run was killed; it's asked again
                    self._answers[row["key"]] = row

    @staticmethod
    def key(
        persona_id: int, arm: str, question: str, model: str, prompt: str = ANSWER_PROMPT
    ) -> str:
        # "v1" answers were cached before prompts had versions, so its keys carry none.
        base = f"{model}|{persona_id}|{arm}|{question}"
        return base if prompt == "v1" else f"{base}|{prompt}"

    def get(self, key: str) -> dict[str, Any] | None:
        return self._answers.get(key)

    def put(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._answers[row["key"]] = row
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")

    def __len__(self) -> int:
        return len(self._answers)


def run_live(
    config_path: str | Path,
    model: Model,
    *,
    model_name: str,
    personas: int | None = None,
    arms: Sequence[str] | None = None,
    embedder: Embedder | None = None,
    transformer: Embedder | None = None,
    reranker: Reranker | None = None,
    cache_path: Path | None = None,
    workers: int = 8,
    progress: Callable[[int, int], None] | None = None,
    deadline: float | None = None,
    prompt: str = ANSWER_PROMPT,
) -> dict[str, Any]:
    """Run the check. ``deadline`` is a ``time.monotonic()`` time after which no new call
    starts. When a call fails or the deadline passes, no further calls are made and the
    error is raised; the answers saved so far stay in the cache for the next run."""
    if prompt not in ANSWER_PROMPTS:
        raise ValueError(f"unknown prompt {prompt!r}; choose from {', '.join(ANSWER_PROMPTS)}")
    system = ANSWER_PROMPTS[prompt]
    config = load_config(config_path)
    plan = config["live"]
    personas = personas or plan["personas"]
    arm_names = list(arms or plan["arms"])
    k, core_max = config["retrieval"]["k"], config["retrieval"]["core_max"]
    seed = config["benchmark"]["seed"]
    embedder = embedder or WordLlamaEmbedder()
    if transformer is None and any(
        a in ("transformer", "appy+transformer", "appy+rerank") for a in arm_names
    ):
        transformer = default_transformer()
        if transformer is None:
            raise RuntimeError(
                "the transformer arms need the default encoder: install the 'transformer' "
                "extra and allow one download (unset APPY_OFFLINE)"
            )
    if reranker is None and "appy+rerank" in arm_names:
        reranker = default_reranker()
        if reranker is None:
            raise RuntimeError(
                "the appy+rerank arm needs the default reranker: install the 'transformer' "
                "extra and allow one download (unset APPY_OFFLINE)"
            )
    chosen = [
        a
        for a in live_arms(core_max, embedder, transformer or embedder, reranker)
        if a.name in arm_names
    ]
    missing = set(arm_names) - {a.name for a in chosen}
    if missing:
        raise ValueError(f"unknown arms: {', '.join(sorted(missing))}")
    population = build_personas(dict(config["benchmark"], personas=personas))
    cache = AnswerCache(cache_path)

    # Build every job first: retrieval is cheap and deterministic, the API call is not.
    # Each job also records whether the memory holding the answer was in the prompt, so a
    # wrong answer can be put down to retrieval or to the model.
    jobs: list[tuple[Persona, Retriever, str, Probe, str, bool]] = []
    for persona in population:
        memories = persona.memories
        for arm in chosen:
            for style in STYLES:
                for probe in persona.probes[f"holdout_{style}"]:
                    picked = arm.retrieve(memories, probe.question, persona.now, k)
                    user_prompt = (
                        f"Memories:\n{render_context(picked)}\n\nToday is "
                        f"{persona.now:%Y-%m-%d}.\nQuestion: {probe.question}"
                    )
                    shown = probe.current_id in {m.id for m in picked}
                    jobs.append((persona, arm, style, probe, user_prompt, shown))

    done = 0
    lock = threading.Lock()
    failure: list[BaseException] = []

    def answer(job: tuple[Persona, Retriever, str, Probe, str, bool]) -> dict[str, Any]:
        nonlocal done
        persona, arm, style, probe, user_prompt, shown = job
        key = AnswerCache.key(persona.persona_id, arm.name, probe.question, model_name, prompt)
        row = cache.get(key)
        if row is None:
            # Once one call has failed (a daily limit, say), the rest would fail too.
            if failure:
                raise failure[0]
            if deadline is not None and time.monotonic() >= deadline:
                with lock:
                    if not failure:
                        failure.append(LiveRunStoppedError("the time budget for this run ran out"))
                raise failure[0]
            try:
                reply = model.reply(system, [{"role": "user", "content": user_prompt}], [])
            except Exception as error:
                with lock:
                    if not failure:
                        failure.append(error)
                raise
            text = " ".join(b["text"] for b in reply.content if b.get("type") == "text")
            row = {
                "key": key,
                "persona": persona.persona_id,
                "arm": arm.name,
                "style": style,
                "detail": probe.slot,
                "question": probe.question,
                "expected": probe.expected,
                "answer": text.strip(),
                "prompt_tokens": estimate_tokens(user_prompt),
                "stop_reason": reply.stop_reason,
            }
            cache.put(row)
        with lock:
            done += 1
            if progress is not None:
                progress(done, len(jobs))
        return {**row, **grade(row["answer"], probe), "style": style, "shown": shown}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(answer, jobs))

    # Answers to the same questions under other prompt versions, where every one is
    # already cached: they cost nothing and show what the prompt change did.
    earlier: dict[str, list[dict[str, Any]]] = {}
    for version in ANSWER_PROMPTS:
        if version == prompt:
            continue
        cached = []
        for persona, arm, style, probe, _, shown in jobs:
            old_row = cache.get(
                AnswerCache.key(persona.persona_id, arm.name, probe.question, model_name, version)
            )
            if old_row is None:
                break
            cached.append(
                {**old_row, **grade(old_row["answer"], probe), "style": style, "shown": shown}
            )
        else:
            earlier[version] = cached

    results = summarize_live(rows, population, [a.name for a in chosen], plan, seed, k)
    results["prompt"] = prompt
    results["earlier_prompts"] = {
        version: compare_prompts(rows, old_rows, population, [a.name for a in chosen], seed)
        for version, old_rows in earlier.items()
    }
    return results


def compare_prompts(
    rows: Sequence[dict[str, Any]],
    old_rows: Sequence[dict[str, Any]],
    population: Sequence[Persona],
    arm_names: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Per arm, correct answers with this prompt minus with an earlier one, paired by
    persona on the same questions."""
    ids = [p.persona_id for p in population]

    def per_persona(source: Sequence[dict[str, Any]], arm: str, style: str | None) -> np.ndarray:
        return np.array(
            [
                float(
                    np.mean(
                        [
                            r["correct"]
                            for r in source
                            if r["arm"] == arm
                            and r["persona"] == pid
                            and (style is None or r["style"] == style)
                        ]
                    )
                )
                for pid in ids
            ]
        )

    subsets = {"all": None, "direct": "direct", "indirect": "indirect"}
    return {
        arm: {
            name: paired_difference(
                per_persona(rows, arm, style), per_persona(old_rows, arm, style), 2000, 0.95, seed
            )
            for name, style in subsets.items()
        }
        for arm in arm_names
    }


def summarize_live(
    rows: list[dict[str, Any]],
    population: Sequence[Persona],
    arm_names: Sequence[str],
    plan: dict[str, Any],
    seed: int,
    k: int,
) -> dict[str, Any]:
    ids = [p.persona_id for p in population]

    def per_persona(arm: str, metric: str, style: str | None) -> np.ndarray:
        values = []
        for pid in ids:
            chosen = [
                r[metric]
                for r in rows
                if r["arm"] == arm
                and r["persona"] == pid
                and (style is None or r["style"] == style)
            ]
            values.append(float(np.mean(chosen)) if chosen else np.nan)
        return np.array(values)

    subsets = {"all": None, "direct": "direct", "indirect": "indirect"}
    accuracy = {
        arm: {
            name: {
                "correct": bootstrap_mean(per_persona(arm, "correct", style), 2000, 0.95, seed),
                "stale": bootstrap_mean(per_persona(arm, "stale", style), 2000, 0.95, seed),
            }
            for name, style in subsets.items()
        }
        for arm in arm_names
    }
    tokens = {
        arm: float(np.mean([r["prompt_tokens"] for r in rows if r["arm"] == arm]))
        for arm in arm_names
    }

    # Where the answers were lost: was the right memory in the prompt, and when it was,
    # how often did the model use it? Plain shares over all questions, no intervals.
    def share(values: list[bool]) -> float | None:
        return float(np.mean(values)) if values else None

    diagnosis = {
        arm: {
            name: {
                "shown": share(
                    [
                        bool(r.get("shown"))
                        for r in rows
                        if r["arm"] == arm and (style is None or r["style"] == style)
                    ]
                ),
                "correct_when_shown": share(
                    [
                        r["correct"]
                        for r in rows
                        if r["arm"] == arm
                        and r.get("shown")
                        and (style is None or r["style"] == style)
                    ]
                ),
            }
            for name, style in subsets.items()
        }
        for arm in arm_names
    }
    # Answers that came back empty or stopped at the length limit (a reasoning model can
    # spend its whole budget thinking): a wrong answer the model never got to give.
    cut_off = {
        arm: sum(
            1
            for r in rows
            if r["arm"] == arm and (r.get("stop_reason") == "max_tokens" or not r["answer"])
        )
        for arm in arm_names
    }

    candidate = plan["candidate"]
    comparisons: dict[str, Any] = {}
    if candidate in arm_names:
        for other in arm_names:
            if other == candidate:
                continue
            comparisons[other] = {
                name: paired_difference(
                    per_persona(candidate, "correct", style),
                    per_persona(other, "correct", style),
                    2000,
                    0.95,
                    seed,
                )
                for name, style in subsets.items()
            }

    rule = comparisons.get(plan["must_beat"], {}).get("all")
    # A fixed, spread-out sample for checking the grader by eye: every 97th answer.
    ordered = sorted(rows, key=lambda r: r["key"])
    examples = [
        {
            key: r[key]
            for key in ("arm", "style", "question", "expected", "answer", "correct", "stale")
        }
        for r in ordered[::97]
    ]
    # Every answer the candidate got wrong although the memory that answers it was shown.
    missed = [
        {key: r[key] for key in ("style", "question", "expected", "answer")}
        for r in ordered
        if r["arm"] == candidate and r.get("shown") and not r["correct"]
    ]
    return {
        "personas": len(ids),
        "questions_per_arm": len(ids) * len(STYLES) * len(SLOTS),
        "k": k,
        "accuracy": accuracy,
        "diagnosis": diagnosis,
        "cut_off": cut_off,
        "missed_when_shown": missed,
        "prompt_tokens": tokens,
        "comparisons": comparisons,
        "pass_rule": {
            "candidate": candidate,
            "must_beat": plan["must_beat"],
            "passed": None if rule is None else rule["low"] > 0,
        },
        "examples": examples,
    }


def to_markdown(results: dict[str, Any], model_name: str) -> str:
    def pct(stat: dict) -> str:
        return f"{100 * stat['mean']:.1f}% ({100 * stat['low']:.1f} to {100 * stat['high']:.1f})"

    def pts(stat: dict) -> str:
        return (
            f"{100 * stat['mean']:+.1f} pts ({100 * stat['low']:+.1f} to {100 * stat['high']:+.1f})"
        )

    rule = results["pass_rule"]
    verdict = {True: "PASSED", False: "FAILED", None: "NOT RUN (arm missing)"}[rule["passed"]]
    lines = [
        "# Round 3: end-to-end check",
        "",
        f"Model `{model_name}`. {results['personas']} personas, "
        f"{results['questions_per_arm']} questions per arm, k = {results['k']}. "
        "Intervals are 95% persona bootstrap.",
        "",
        f"**Pass rule (`{rule['candidate']}` beats `{rule['must_beat']}` on answer "
        f"accuracy): {verdict}**",
        "",
        "| Arm | Correct | Direct | Indirect | Stale answers | Prompt tokens |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for arm, stats in results["accuracy"].items():
        lines.append(
            f"| `{arm}` | {pct(stats['all']['correct'])} | "
            f"{100 * stats['direct']['correct']['mean']:.1f}% | "
            f"{100 * stats['indirect']['correct']['mean']:.1f}% | "
            f"{100 * stats['all']['stale']['mean']:.1f}% | "
            f"{results['prompt_tokens'][arm]:.0f} |"
        )

    def share(value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.1f}%"

    if results.get("diagnosis"):
        lines += [
            "",
            "## Retrieval or answer?",
            "",
            "Shown: the memory holding the answer was in the prompt. Used: of those, the "
            "share answered correctly. Cut off: answers that came back empty or hit the "
            "length limit.",
            "",
            "| Arm | Shown, direct | Used, direct | Shown, indirect | Used, indirect | Cut off |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for arm, stats in results["diagnosis"].items():
            lines.append(
                f"| `{arm}` | {share(stats['direct']['shown'])} | "
                f"{share(stats['direct']['correct_when_shown'])} | "
                f"{share(stats['indirect']['shown'])} | "
                f"{share(stats['indirect']['correct_when_shown'])} | "
                f"{results.get('cut_off', {}).get(arm, 0)} |"
            )
    for version, diffs in results.get("earlier_prompts", {}).items():
        lines += [
            "",
            f"## Prompt `{results.get('prompt')}` minus prompt `{version}`",
            "",
            "Same questions; the earlier answers came from the cache.",
            "",
            "| Arm | All | Direct | Indirect |",
            "| --- | --- | --- | --- |",
        ]
        for arm, diff in diffs.items():
            lines.append(
                f"| `{arm}` | {pts(diff['all'])} | {pts(diff['direct'])} | "
                f"{pts(diff['indirect'])} |"
            )
    if results["comparisons"]:
        lines += ["", f"`{rule['candidate']}` minus, on correct answers:", ""]
        for other, diff in results["comparisons"].items():
            lines.append(
                f"- `{other}`: {pts(diff['all'])} (direct {pts(diff['direct'])}, "
                f"indirect {pts(diff['indirect'])})"
            )
    lines += [
        "",
        "## Sample of graded answers",
        "",
        "| Arm | Question | Expected | Answer | Correct |",
        "| --- | --- | --- | --- | --- |",
    ]
    for ex in results["examples"]:
        answer = ex["answer"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{ex['arm']}` | {ex['question']} | {ex['expected']} | {answer} | "
            f"{'yes' if ex['correct'] else 'no'} |"
        )
    missed = results.get("missed_when_shown") or []
    if missed:
        lines += [
            "",
            f"## `{rule['candidate']}` answers marked wrong although the right memory was shown",
            "",
            "| Style | Question | Expected | Answer |",
            "| --- | --- | --- | --- |",
        ]
        for ex in missed:
            answer = ex["answer"].replace("|", "/").replace("\n", " ")
            lines.append(f"| {ex['style']} | {ex['question']} | {ex['expected']} | {answer} |")
    return "\n".join(lines) + "\n"
