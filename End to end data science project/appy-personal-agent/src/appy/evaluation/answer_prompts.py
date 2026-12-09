"""Instructions the live check gives the model for answering (kept light to import)."""

from __future__ import annotations

# How the model is told to answer. "v1" ran in the first Groq run (December 2026); "v2"
# was written after reading its results, which showed the model saying "I don't know" to
# questions that only hint at their topic even when the memory that answers them was in
# the prompt. The wording is general and quotes no benchmark question. Answers are cached
# per version, so a run with a new version can be set against the cached answers of an
# earlier one on the same questions at no extra cost.
ANSWER_PROMPTS: dict[str, str] = {
    "v1": (
        "You answer questions about the user from their saved memories. Use only the "
        "memories given. If they don't contain the answer, say you don't know. Answer in "
        "one sentence."
    ),
    "v2": (
        "You answer questions about the user from their saved memories. Use only the "
        "memories given. Many questions only hint at what they need: work out which saved "
        "detail bears on the question, and answer by stating that detail itself, such as "
        "the name, number, place or preference, even when the question asks for a decision "
        "or a suggestion. When memories disagree, the newest one is current. Say you don't "
        "know only when no memory bears on the question. Answer in one sentence."
    ),
}
ANSWER_PROMPT = "v2"
