"""Avaliação de baselines clássicos locais (TF-IDF FeatureUnion + Regressão Logística / LinearSVC)."""

from __future__ import annotations

import math
import time
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def _infer_single(
    features: FeatureUnion,
    clf: Any,
    text: str,
    model_type: Literal["logreg", "linear_svc"],
) -> tuple[str, float]:
    """Executa predição em uma única mensagem e retorna (classe_predita, confiança)."""
    x_vec = features.transform([str(text)])
    if model_type == "logreg":
        probs = clf.predict_proba(x_vec)[0]
        pred_idx = int(np.argmax(probs))
        return str(clf.classes_[pred_idx]), float(probs[pred_idx])

    scores = np.asarray(clf.decision_function(x_vec), dtype=float)
    if scores.ndim == 1 or scores.shape[-1] == 1:
        margin = float(scores.ravel()[0])
        pred_idx = 1 if margin >= 0.0 else 0
        clipped = max(-50.0, min(50.0, margin))
        prob_pos = 1.0 / (1.0 + math.exp(-clipped))
        confidence = float(max(prob_pos, 1.0 - prob_pos))
        return str(clf.classes_[pred_idx]), confidence

    row_scores = scores[0]
    pred_idx = int(np.argmax(row_scores))
    probs = softmax(row_scores)
    return str(clf.classes_[pred_idx]), float(probs[pred_idx])


def train_and_evaluate_classical_model(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    test_texts: Sequence[str],
    model_type: Literal["logreg", "linear_svc"] = "logreg",
    seed: int = 42,
    warmup_runs: int = 5,
) -> tuple[pd.DataFrame, float]:
    """Treina modelo clássico TF-IDF no split train e avalia latência mensagem a mensagem."""
    if len(train_texts) != len(train_labels):
        raise ValueError("train_texts e train_labels devem ter o mesmo comprimento.")
    if not train_texts:
        raise ValueError("train_texts não pode ser vazio.")
    if model_type not in ("logreg", "linear_svc"):
        raise ValueError(
            f"model_type inválido: '{model_type}'. Use 'logreg' ou 'linear_svc'."
        )

    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    analyzer="word",
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    ngram_range=(3, 5),
                    analyzer="char_wb",
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    if model_type == "logreg":
        clf: Any = LogisticRegression(max_iter=1000, random_state=seed)
    else:
        clf = LinearSVC(random_state=seed)

    pipeline = Pipeline([("features", features), ("clf", clf)])

    train_start = time.perf_counter()
    pipeline.fit([str(t) for t in train_texts], [str(l) for l in train_labels])
    train_time_s = float(time.perf_counter() - train_start)

    columns = ["idx", "text", "pred_label", "confidence", "latency_ms"]
    if not test_texts:
        df_empty = pd.DataFrame(columns=columns)
        df_empty.attrs["train_time_s"] = train_time_s
        return df_empty, train_time_s

    fitted_features: FeatureUnion = pipeline.named_steps["features"]
    fitted_clf: Any = pipeline.named_steps["clf"]

    for _ in range(max(0, warmup_runs)):
        _infer_single(fitted_features, fitted_clf, str(test_texts[0]), model_type)

    rows: list[dict[str, Any]] = []
    for idx, text in enumerate(test_texts):
        msg = str(text)
        start = time.perf_counter()
        pred_label, confidence = _infer_single(
            fitted_features, fitted_clf, msg, model_type
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        rows.append(
            {
                "idx": idx,
                "text": msg,
                "pred_label": pred_label,
                "confidence": confidence,
                "latency_ms": latency_ms,
            }
        )

    df = pd.DataFrame(rows, columns=columns)
    df.attrs["train_time_s"] = train_time_s
    return df, train_time_s
