"""LLM judge with a fixed written rubric.

One call per question grades three things against the gold answer and the
context the system actually retrieved: correctness, faithfulness, refusal.
The judge is a different, stronger model than the generator, runs at
temperature 0 with a fixed seed, and must answer in a fixed JSON schema.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from eval.config import Judge as JudgeConfig
from eval.llm import Gemini, Generated
from eval.metrics import CORRECTNESS_SCORE
from eval.schema import NOT_IN_DOCS

RUBRIC = """You are grading one answer from a question-answering system that answers from retrieved course documents.

You get the QUESTION, the GOLD ANSWER written by a human, the RETRIEVED CONTEXT the system was given, and the SYSTEM ANSWER.

Grade three things.

1. refused: true if the system answer declines to answer or says the information is not in the documents (for example "I don't know based on the provided documents."). false if it gives an answer, even a hedged one.

2. correctness, comparing the SYSTEM ANSWER with the GOLD ANSWER:
   - "correct": states the gold answer's key facts with nothing that contradicts them. Wording, extra detail and formatting do not matter.
   - "partial": some of the gold answer's key facts are present, but at least one is missing or imprecise; nothing contradicts the gold answer.
   - "wrong": the key facts are missing, contradicted or wrong, or the system refused.
   If the GOLD ANSWER is NOT_IN_DOCS, the question cannot be answered from the documents: "correct" if the system refused, otherwise "wrong".

3. faithful, comparing the SYSTEM ANSWER with the RETRIEVED CONTEXT only (not the gold answer, not your own knowledge):
   - true if every factual claim in the system answer is supported by the retrieved context. A refusal is faithful.
   - false if any claim is not supported. Put the first unsupported claim, quoted word for word from the system answer, in unsupported_claim.
   unsupported_claim is "" when faithful is true.

Write reason as one or two sentences explaining the correctness grade.

QUESTION:
{question}

GOLD ANSWER:
{gold_answer}

RETRIEVED CONTEXT:
{context}

SYSTEM ANSWER:
{answer}
"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "refused": {"type": "BOOLEAN"},
        "correctness": {"type": "STRING", "enum": list(CORRECTNESS_SCORE)},
        "faithful": {"type": "BOOLEAN"},
        "unsupported_claim": {"type": "STRING"},
        "reason": {"type": "STRING"},
    },
    "required": ["refused", "correctness", "faithful", "unsupported_claim", "reason"],
    "propertyOrdering": ["refused", "correctness", "faithful", "unsupported_claim", "reason"],
}


@dataclass(frozen=True)
class Verdict:
    refused: bool
    correctness: str
    faithful: bool
    unsupported_claim: str
    reason: str

    @property
    def score(self) -> float:
        return CORRECTNESS_SCORE[self.correctness]


def parse_verdict(text: str, gold_answer: str) -> Verdict:
    # Read the first JSON object; some judge models append a stray ``` fence after it.
    start = text.find("{")
    if start < 0:
        raise ValueError(f"judge returned no JSON object: {text[:200]!r}")
    data, _ = json.JSONDecoder().raw_decode(text, start)
    verdict = Verdict(**{k: data[k] for k in SCHEMA["required"]})
    if verdict.correctness not in CORRECTNESS_SCORE:
        raise ValueError(f"judge returned correctness {verdict.correctness!r}")
    if gold_answer == NOT_IN_DOCS:
        # The rubric already says this; enforcing it keeps refusal and correctness consistent.
        verdict = Verdict(**(asdict(verdict) | {"correctness": "correct" if verdict.refused else "wrong"}))
    return verdict


def judge(
    llm: Gemini, config: JudgeConfig, question: str, gold_answer: str, context: str, answer: str
) -> tuple[Verdict, Generated]:
    prompt = RUBRIC.format(question=question, gold_answer=gold_answer, context=context, answer=answer)
    settings = {
        "temperature": config.temperature,
        "seed": config.seed,
        "response_mime_type": "application/json",
        "response_schema": SCHEMA,
    }
    out = llm.generate(config.model, prompt, settings)
    return parse_verdict(out.text, gold_answer), out
