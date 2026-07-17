"""Generation-quality metrics used in the paper.

* :func:`rep_n` / :func:`rep4` - n-gram repetition rate within a response.
* :func:`closed_form_accuracy` - exact (normalised) match for yes/no & closed VQA.
* :func:`open_form_recall` - token-level recall used for open-form VQA, following
  the LLaVA-Med protocol.
"""
from __future__ import annotations

import re
from typing import List, Sequence


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rep_n(tokens: Sequence[str], n: int = 4) -> float:
    """Fraction of ``n``-grams in ``tokens`` that have appeared earlier.

    Returns 0.0 when there are no internal repetitions (or too few tokens).
    """
    toks = list(tokens)
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    seen = set()
    repeats = 0
    for g in grams:
        if g in seen:
            repeats += 1
        else:
            seen.add(g)
    return repeats / len(grams)


def rep4(text: str) -> float:
    """Convenience wrapper: rep-4 on whitespace/punctuation-tokenised text."""
    return rep_n(_tokenize(text), n=4)


def _normalize(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def closed_form_accuracy(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Normalised exact-match accuracy for closed-form (e.g. yes/no) answers.

    A prediction counts as correct if the (normalised) reference appears as a
    whole-word span in the (normalised) prediction, which tolerates the longer,
    free-form answers a diffusion model tends to produce.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    if not predictions:
        return 0.0
    correct = 0
    for p, r in zip(predictions, references):
        pn, rn = _normalize(p), _normalize(r)
        if not rn:
            continue
        if rn == pn or re.search(rf"\b{re.escape(rn)}\b", pn):
            correct += 1
    return correct / len(predictions)


def open_form_recall(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Mean token-level recall: fraction of reference tokens present in the prediction."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    if not predictions:
        return 0.0
    recalls = []
    for p, r in zip(predictions, references):
        ref_toks = _tokenize(r)
        if not ref_toks:
            continue
        pred_set = set(_tokenize(p))
        hit = sum(1 for tok in ref_toks if tok in pred_set)
        recalls.append(hit / len(ref_toks))
    return sum(recalls) / len(recalls) if recalls else 0.0
