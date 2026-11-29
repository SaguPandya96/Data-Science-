"""Learning how the user writes from the changes they make to Appy's drafts.

Every time the user edits a draft before approving it, the before and after are kept
(``record_edit``). ``profile`` reads those pairs, plus the final text of every email they
approved, and works out a few habits worth copying:

- how they open and close ("Hi Priya," / "Thanks, Alex"),
- how long they keep things compared with Appy's draft,
- whether they use contractions and exclamation marks,
- phrases they always cut or always change ("I hope this email finds you well" -> gone).

The habits become a short note in the agent's context, so the next draft starts closer to
their voice. A habit needs at least two examples before it counts, and nothing leaves the
machine: this is plain counting over the user's own text.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from statistics import median
from typing import Any

MIN_EXAMPLES = 2
_GREETING = re.compile(r"^(hi|hey|hello|dear|good (?:morning|afternoon|evening)|hiya|yo)\b", re.I)
_SIGNOFF = re.compile(
    r"^(thanks|thank you|cheers|best|best regards|regards|kind regards|warmly|talk soon|"
    r"many thanks|thx|ta)\b[ ,!.]*$",
    re.I,
)
_CONTRACTION = re.compile(r"\b\w+'(?:s|re|ve|ll|d|m|t)\b", re.I)
_EXPANDABLE = re.compile(
    r"\b(?:i am|i will|i have|it is|do not|does not|can not|cannot|we are|you are|that is|"
    r"i would|we will|let us|is not|are not|won't)\b",
    re.I,
)


@dataclass
class StyleProfile:
    examples: int = 0
    edits: int = 0
    greeting: str | None = None
    signoff: str | None = None
    length_ratio: float | None = None  # their final length / Appy's draft
    median_words: int | None = None
    contractions: bool | None = None
    exclamations: bool | None = None
    cut_phrases: list[str] = field(default_factory=list)
    swaps: list[tuple[str, str]] = field(default_factory=list)

    def notes(self) -> list[str]:
        """The habits as short instructions for whoever writes the next draft."""
        found = []
        if self.greeting:
            found.append(f'open with "{self.greeting}"')
        if self.signoff:
            found.append(f'sign off with "{self.signoff}"')
        if self.length_ratio is not None and self.length_ratio < 0.85:
            found.append(
                f"keep it short: they cut drafts to about {round(self.length_ratio * 100)}%"
                + (f" (around {self.median_words} words)" if self.median_words else "")
            )
        elif self.length_ratio is not None and self.length_ratio > 1.2:
            found.append("they tend to add detail, so don't be too terse")
        if self.contractions is True:
            found.append("use contractions (I'm, don't)")
        elif self.contractions is False:
            found.append("avoid contractions")
        if self.exclamations is False:
            found.append("no exclamation marks")
        found += [f'never write "{p}"' for p in self.cut_phrases[:5]]
        found += [f'say "{b}" rather than "{a}"' for a, b in self.swaps[:5]]
        return found

    def as_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["swaps"] = [list(s) for s in self.swaps]
        data["notes"] = self.notes()
        return data


def record_edit(
    conn: sqlite3.Connection,
    draft_id: int,
    body: str,
    now: datetime,
    *,
    subject: str | None = None,
) -> bool:
    """Change a draft that hasn't been sent and remember the change; False if unchanged."""
    draft = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    if draft is None:
        raise KeyError(f"no draft #{draft_id}")
    if draft["status"] != "draft":
        raise ValueError(f"draft #{draft_id} is already {draft['status']}")
    body = body.strip()
    if not body:
        raise ValueError("the new body is empty")
    new_subject = (subject or draft["subject"]).strip()
    if body == draft["body"].strip() and new_subject == draft["subject"]:
        return False
    with conn:
        # The first original is the one worth learning from: Appy's own wording.
        first = conn.execute(
            "SELECT original_body FROM draft_edits WHERE draft_id = ? ORDER BY id LIMIT 1",
            (draft_id,),
        ).fetchone()
        conn.execute(
            "INSERT INTO draft_edits (draft_id, original_body, final_body, edited_at)"
            " VALUES (?, ?, ?, ?)",
            (draft_id, first["original_body"] if first else draft["body"], body, now.isoformat()),
        )
        conn.execute(
            "UPDATE drafts SET body = ?, subject = ? WHERE id = ?", (body, new_subject, draft_id)
        )
    return True


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.strip().splitlines() if line.strip()]


def _greeting(text: str) -> str | None:
    lines = _lines(text)
    if not lines or not _GREETING.match(lines[0]):
        return None
    # "Hi Priya," -> "Hi {name},": the habit is the word and the punctuation.
    words = lines[0].split()
    first = words[0]
    if first.lower() == "good" and len(words) > 1:
        first = f"{words[0]} {words[1]}"
    rest = lines[0][len(first) :]
    tail = rest.rstrip()[-1] if rest.strip() and rest.rstrip()[-1] in ",!.-" else ""
    return f"{first} {{name}}{tail}" if len(rest.strip(" ,!.-")) else f"{first}{tail}"


def _signoff(text: str) -> str | None:
    lines = _lines(text)
    for i in range(len(lines) - 1, max(len(lines) - 4, -1), -1):
        if _SIGNOFF.match(lines[i]):
            return " ".join(lines[i:]).strip()
    return None


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'\u2019]+|[^\w\s]", text)


def _sentences(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]


def _changes(original: str, final: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Whole sentences of the draft the user deleted, and short word swaps they made."""
    kept = {w.lower() for w in re.findall(r"\w+", final)}
    cut = []
    for sentence in _sentences(original):
        words = [w.lower() for w in re.findall(r"\w+", sentence)]
        if len(words) >= 4 and sum(w in kept for w in words) / len(words) < 0.4:
            cut.append(_tidy(sentence))
    a, b = _words(original), _words(final)
    swapped = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "replace" and 1 <= i2 - i1 <= 4 and 1 <= j2 - j1 <= 4:
            swapped.append((_tidy(" ".join(a[i1:i2])), _tidy(" ".join(b[j1:j2]))))
    return cut, swapped


def _tidy(text: str) -> str:
    return re.sub(r"\s+([,.!?;:])", r"\1", text).strip(" ,.;:!?").lower()


def profile(conn: sqlite3.Connection) -> StyleProfile:
    edits = list(conn.execute("SELECT * FROM draft_edits ORDER BY id"))
    finals = [
        r["body"] for r in conn.execute("SELECT body FROM drafts WHERE status = 'sent' ORDER BY id")
    ]
    # Only the last edit of each draft is the user's settled wording.
    last: dict[int, sqlite3.Row] = {}
    for row in edits:
        last[row["draft_id"]] = row
    pairs = [(row["original_body"], row["final_body"]) for row in last.values()]
    texts = finals + [final for _, final in pairs if final not in finals]
    result = StyleProfile(examples=len(texts), edits=len(pairs))
    if not texts:
        return result

    def usual(values: list[str | None]) -> str | None:
        counted = Counter(v for v in values if v)
        if not counted:
            return None
        value, count = counted.most_common(1)[0]
        return value if count >= MIN_EXAMPLES and count / len(values) >= 0.5 else None

    result.greeting = usual([_greeting(t) for t in texts])
    result.signoff = usual([_signoff(t) for t in texts])
    if len(pairs) >= MIN_EXAMPLES:
        ratios = [len(_words(f)) / max(1, len(_words(o))) for o, f in pairs]
        result.length_ratio = round(median(ratios), 2)
        result.median_words = int(median(len(re.findall(r"\w+", f)) for _, f in pairs))
    joined = "\n".join(texts)
    used, avoided = len(_CONTRACTION.findall(joined)), len(_EXPANDABLE.findall(joined))
    if used + avoided >= 3 and used >= 2 * avoided:
        result.contractions = True
    elif used + avoided >= 3 and avoided >= 2 * used:
        result.contractions = False
    removed_bangs = sum(o.count("!") > f.count("!") for o, f in pairs)
    if len(texts) >= MIN_EXAMPLES and "!" not in joined and removed_bangs >= 1:
        result.exclamations = False
    cuts: Counter[str] = Counter()
    swaps: Counter[tuple[str, str]] = Counter()
    for original, final in pairs:
        cut, swapped = _changes(original, final)
        cuts.update(set(cut))
        swaps.update(set(swapped))
    result.cut_phrases = [p for p, n in cuts.most_common() if n >= MIN_EXAMPLES and p]
    result.swaps = [s for s, n in swaps.most_common() if n >= MIN_EXAMPLES and s[0] and s[1]]
    return result


def context_line(conn: sqlite3.Connection) -> str | None:
    """One line for the agent's context, or None until there is something to say."""
    notes = profile(conn).notes()
    return (
        "Writing style for drafts (from the user's own edits): " + "; ".join(notes)
        if notes
        else None
    )
