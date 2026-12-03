"""Speaker-linkage metrics on attacker embeddings: EER and LID (CPU, numpy + scikit-learn).

LID (Local Information Disclosure) follows the reference implementation of
https://github.com/Speech-Interaction-Technology-Aalto-U/LID (commit 56b7d95),
re-implemented here (same equations, no code copied):

  1. profile per enrolled speaker = mean of L2-normalized enrollment embeddings
  2. score = cosine(trial, profile) for every trial against every profile
  3. z-normalize each trial's row of scores (sample std, ddof=1)
  4. LLR = w * z + b, from a class-balanced logistic regression fitted on dev
  5. p = softmax over profiles of the trial's LLRs
  6. LID = log2(N * p_mated) bits, N = number of profiles

Aggregates on test: ALID (mean LID), PDR / NDR (share of LID > 0 / <= 0),
LID+ / LID- (mean of positive / non-positive LIDs), LID_max.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Equal error rate of a detection task (labels 1 = target trial)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    n_pos, n_neg = labels.sum(), (1 - labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    s, lab = scores[order], labels[order]
    # Accept everything scoring >= threshold, threshold sweeping from +inf down.
    # Only the last position of each run of tied scores is a valid operating point.
    last = np.r_[s[1:] != s[:-1], True]
    fnr = np.concatenate([[1.0], (1 - np.cumsum(lab) / n_pos)[last]])
    fpr = np.concatenate([[0.0], (np.cumsum(1 - lab) / n_neg)[last]])
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fnr[i] + fpr[i]) / 2)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def speaker_profiles(embs: Sequence[np.ndarray], speakers: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """(sorted speaker names, (N, D) unit profiles): mean of unit embeddings, re-normalized."""
    E = _unit(np.stack(embs))
    names = sorted(set(speakers))
    spk = np.asarray(speakers)
    P = np.stack([E[spk == n].mean(0) for n in names])
    return names, _unit(P)


def score_matrix(trial_embs: Sequence[np.ndarray], profiles: np.ndarray) -> np.ndarray:
    """(T, N) cosine scores of every trial against every profile."""
    return _unit(np.stack(trial_embs)) @ profiles.T


def mated_mask(trial_speakers: Sequence[str], names: Sequence[str]) -> np.ndarray:
    M = np.asarray(trial_speakers)[:, None] == np.asarray(names)[None, :]
    if not (M.sum(1) == 1).all():
        raise ValueError("every trial speaker needs exactly one enrollment profile")
    return M


def asv_eer(trial_embs: Sequence[np.ndarray], trial_speakers: Sequence[str],
            enroll_embs: Sequence[np.ndarray], enroll_speakers: Sequence[str]) -> float:
    """Every trial against every enrolled speaker; target = same source speaker."""
    names, P = speaker_profiles(enroll_embs, enroll_speakers)
    S = score_matrix(trial_embs, P)
    return compute_eer(S.ravel(), mated_mask(trial_speakers, names).ravel().astype(int))


def znorm_rows(S: np.ndarray) -> np.ndarray:
    std = S.std(axis=1, ddof=1, keepdims=True)
    if (std == 0).any():
        raise ValueError("cannot z-normalize a trial whose scores are all equal")
    return (S - S.mean(axis=1, keepdims=True)) / std


def fit_calibration(dev_scores: np.ndarray, dev_mated: np.ndarray) -> tuple[float, float]:
    """(w, b) of LLR = w * z + b, balanced logistic regression on dev z-scores (scikit-learn defaults)."""
    from sklearn.linear_model import LogisticRegression

    z = znorm_rows(dev_scores).reshape(-1, 1)
    lr = LogisticRegression(class_weight="balanced").fit(z, dev_mated.ravel().astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def local_information_disclosure(test_scores: np.ndarray, test_mated: np.ndarray, w: float, b: float) -> np.ndarray:
    """Per-trial LID in bits."""
    from scipy.special import logsumexp

    llr = w * znorm_rows(test_scores) + b
    ln_p = llr - logsumexp(llr, axis=1, keepdims=True)
    return np.log2(test_scores.shape[1]) + ln_p[test_mated] / np.log(2)


def lid_summary(lids: np.ndarray) -> dict[str, Any]:
    pos, neg = lids[lids > 0], lids[lids <= 0]
    return {
        "ALID": float(lids.mean()),
        "PDR": float(len(pos) / len(lids)),
        "NDR": float(len(neg) / len(lids)),
        "LID+": float(pos.mean()) if len(pos) else None,
        "LID-": float(neg.mean()) if len(neg) else None,
        "LID_max": float(lids.max()),
    }


def lid_metrics(split_embs: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray]:
    """LID summary + per-trial test LIDs.

    ``split_embs[split]`` (dev and test) = {"enroll": embs, "enroll_spk": speakers,
    "trial": embs, "trial_spk": speakers}."""
    mats = {}
    for split in ("dev", "test"):
        d = split_embs[split]
        names, P = speaker_profiles(d["enroll"], d["enroll_spk"])
        mats[split] = (score_matrix(d["trial"], P), mated_mask(d["trial_spk"], names))
    w, b = fit_calibration(*mats["dev"])
    lids = local_information_disclosure(*mats["test"], w, b)
    return {**lid_summary(lids), "lid_w": w, "lid_b": b, "lid_profiles": int(mats["test"][0].shape[1])}, lids
