"""RAGAS-style evaluation metrics for RAG quality assessment.

Implements four key metrics via LLM-as-judge:

* **Faithfulness** -- is the answer grounded in the retrieved context?
* **Answer Relevancy** -- does the answer actually address the question?
* **Context Precision** -- are the top-ranked chunks relevant?
* **Context Recall** -- does the context cover the ground-truth answer?

Each metric returns a score in [0, 1].  An overall quality score is the
harmonic mean of all four.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Scores for a single (question, answer, context) triple."""

    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    overall: float
    details: Dict[str, Any]


class RAGEvaluator:
    """Evaluate RAG output quality using LLM-as-judge."""

    def __init__(self, model: str = settings.openai_model) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> EvaluationResult:
        """Run all metrics and return an :class:`EvaluationResult`."""
        faithfulness = self._faithfulness(answer, contexts)
        relevancy = self._answer_relevancy(question, answer)
        precision = self._context_precision(question, contexts)
        recall = self._context_recall(question, contexts, ground_truth) if ground_truth else 1.0

        scores = [faithfulness, relevancy, precision, recall]
        # Harmonic mean (avoids rewarding one high score when others are low).
        non_zero = [s for s in scores if s > 0]
        overall = len(non_zero) / sum(1.0 / s for s in non_zero) if non_zero else 0.0

        return EvaluationResult(
            faithfulness=faithfulness,
            answer_relevancy=relevancy,
            context_precision=precision,
            context_recall=recall,
            overall=round(overall, 4),
            details={
                "question": question,
                "answer_preview": answer[:200],
                "num_contexts": len(contexts),
                "ground_truth_provided": ground_truth is not None,
            },
        )

    def evaluate_batch(
        self,
        test_cases: List[Dict[str, Any]],
    ) -> List[EvaluationResult]:
        """Evaluate multiple test cases.

        Each dict should contain ``question``, ``answer``, ``contexts``, and
        optionally ``ground_truth``.
        """
        return [
            self.evaluate(
                question=tc["question"],
                answer=tc["answer"],
                contexts=tc["contexts"],
                ground_truth=tc.get("ground_truth"),
            )
            for tc in test_cases
        ]

    # ------------------------------------------------------------------
    # Individual metrics
    # ------------------------------------------------------------------

    def _faithfulness(self, answer: str, contexts: List[str]) -> float:
        """Score how well the answer is grounded in the provided context."""
        context_block = "\n\n".join(f"Context {i+1}: {c}" for i, c in enumerate(contexts))
        prompt = (
            "You are an evaluation judge.  Given the following CONTEXT and ANSWER, "
            "determine what fraction of claims in the answer are supported by the "
            "context.  Return a JSON object: {\"score\": <float 0-1>, \"reasoning\": \"...\"}.\n\n"
            f"CONTEXT:\n{context_block}\n\n"
            f"ANSWER:\n{answer}"
        )
        return self._call_judge(prompt)

    def _answer_relevancy(self, question: str, answer: str) -> float:
        """Score whether the answer addresses the question."""
        prompt = (
            "You are an evaluation judge.  Given the QUESTION and ANSWER, rate how "
            "relevant and complete the answer is with respect to the question.  "
            "Return a JSON object: {\"score\": <float 0-1>, \"reasoning\": \"...\"}.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:\n{answer}"
        )
        return self._call_judge(prompt)

    def _context_precision(self, question: str, contexts: List[str]) -> float:
        """Score whether the retrieved contexts are relevant to the question."""
        context_block = "\n\n".join(f"Context {i+1}: {c}" for i, c in enumerate(contexts))
        prompt = (
            "You are an evaluation judge.  Given the QUESTION and retrieved CONTEXTS, "
            "determine what fraction of the contexts are relevant to answering the question.  "
            "Return a JSON object: {\"score\": <float 0-1>, \"reasoning\": \"...\"}.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"CONTEXTS:\n{context_block}"
        )
        return self._call_judge(prompt)

    def _context_recall(
        self, question: str, contexts: List[str], ground_truth: str
    ) -> float:
        """Score how much of the ground-truth answer is covered by the contexts."""
        context_block = "\n\n".join(f"Context {i+1}: {c}" for i, c in enumerate(contexts))
        prompt = (
            "You are an evaluation judge.  Given the QUESTION, GROUND TRUTH answer, "
            "and retrieved CONTEXTS, determine what fraction of the information in "
            "the ground truth is present in the contexts.  "
            "Return a JSON object: {\"score\": <float 0-1>, \"reasoning\": \"...\"}.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"GROUND TRUTH:\n{ground_truth}\n\n"
            f"CONTEXTS:\n{context_block}"
        )
        return self._call_judge(prompt)

    # ------------------------------------------------------------------
    # LLM judge helper
    # ------------------------------------------------------------------

    def _call_judge(self, prompt: str) -> float:
        """Call the LLM and parse a score from the JSON response."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=500,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            data = json.loads(raw)
            score = float(data.get("score", 0.0))
            return max(0.0, min(1.0, score))
        except Exception as exc:
            logger.warning("Judge call failed: %s", exc)
            return 0.0
