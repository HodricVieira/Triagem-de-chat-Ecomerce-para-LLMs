"""Testes unitários offline para o módulo de otimização e treino do BERTimbau."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import INTENT_LABELS


def _make_imbalanced_dataset() -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for idx, label in enumerate(INTENT_LABELS):
        count = 10 + (idx % 3) * 5  # entre 10 e 20 amostras por classe (>= 5 folds)
        for sample_i in range(count):
            texts.append(f"mensagem {label} amostra {sample_i}")
            labels.append(label)
    return texts, labels


def test_bertimbau_train_lazy_imports() -> None:
    import ast
    import src.bertimbau_train  # noqa: F401

    for heavy_pkg in ("torch", "transformers", "optuna"):
        assert heavy_pkg not in sys.modules, (
            f"Pacote pesado '{heavy_pkg}' não deve ser importado no topo de src.bertimbau_train."
        )

    module_path = REPO_ROOT / "src" / "bertimbau_train.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])

    for lazy_pkg in ("torch", "transformers", "optuna", "joblib"):
        assert lazy_pkg not in top_level_imports, (
            f"'{lazy_pkg}' deve ser importado apenas sob demanda em src/bertimbau_train.py."
        )


def test_training_config_validation_and_roundtrip() -> None:
    from src.bertimbau_train import TrainingConfig

    cfg = TrainingConfig(
        learning_rate=2.5e-5,
        per_device_train_batch_size=16,
        llrd_decay=0.92,
        loss_type="focal",
        focal_gamma=1.5,
        label_smoothing_factor=0.05,
        rdrop_alpha=0.5,
        seed=123,
    )
    payload = cfg.to_dict()
    restored = TrainingConfig.from_dict({**payload, "unknown_extra_key": "ignored"})
    assert restored == cfg

    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError, match="llrd_decay"):
        TrainingConfig(llrd_decay=1.1)
    with pytest.raises(ValueError, match="llrd_decay"):
        TrainingConfig(llrd_decay=0.0)
    with pytest.raises(ValueError, match="loss_type"):
        TrainingConfig(loss_type="hinge")
    with pytest.raises(ValueError, match="label_smoothing_factor"):
        TrainingConfig(label_smoothing_factor=1.0)
    with pytest.raises(ValueError, match="rdrop_alpha"):
        TrainingConfig(rdrop_alpha=-0.1)


def test_build_stratified_folds_disjoint_and_deterministic() -> None:
    from src.bertimbau_train import build_stratified_folds

    texts, labels = _make_imbalanced_dataset()
    folds_a = build_stratified_folds(texts, labels, n_splits=5, seed=42)
    folds_b = build_stratified_folds(texts, labels, n_splits=5, seed=42)

    assert len(folds_a) == 5
    for (tr_a, va_a), (tr_b, va_b) in zip(folds_a, folds_b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert len(set(tr_a.tolist()) & set(va_a.tolist())) == 0
        assert set(tr_a.tolist()) | set(va_a.tolist()) == set(range(len(texts)))
        val_fold_labels = {labels[i] for i in va_a}
        assert val_fold_labels == set(INTENT_LABELS)

    all_val_indices = [idx for _, va in folds_a for idx in va.tolist()]
    assert len(all_val_indices) == len(texts)
    assert set(all_val_indices) == set(range(len(texts)))

    with pytest.raises(ValueError, match="mesmo comprimento"):
        build_stratified_folds(texts[:-1], labels, n_splits=5)
    with pytest.raises(ValueError, match="maior ou igual a 2"):
        build_stratified_folds(texts, labels, n_splits=1)
    with pytest.raises(ValueError, match="minoritária"):
        build_stratified_folds(["a", "b", "c"], ["x", "x", "y"], n_splits=2)


def test_compute_class_weights_inv_and_sqrt_inv() -> None:
    from src.bertimbau_train import compute_class_weights

    # Classe 0: 100 exemplos, Classe 1: 25 exemplos, Classe 2: 5 exemplos
    y_encoded = np.array([0] * 100 + [1] * 25 + [2] * 5, dtype=np.int64)

    w_inv = compute_class_weights(y_encoded, num_classes=3, mode="inv")
    w_sqrt = compute_class_weights(y_encoded, num_classes=3, mode="sqrt_inv")

    assert w_inv.shape == (3,)
    assert w_sqrt.shape == (3,)
    assert float(np.mean(w_inv)) == pytest.approx(1.0, abs=1e-5)
    assert float(np.mean(w_sqrt)) == pytest.approx(1.0, abs=1e-5)

    assert w_inv[2] > w_inv[1] > w_inv[0]
    assert w_sqrt[2] > w_sqrt[1] > w_sqrt[0]
    # sqrt_inv deve ser menos extremo que inv
    assert (w_sqrt[2] / w_sqrt[0]) < (w_inv[2] / w_inv[0])

    with pytest.raises(ValueError, match="ausentes"):
        compute_class_weights([0, 0, 1], num_classes=3, mode="sqrt_inv")
    with pytest.raises(ValueError, match="mode inválido"):
        compute_class_weights([0, 1], num_classes=2, mode="unknown")


def test_build_llrd_param_group_specs_decay_and_no_decay() -> None:
    from src.bertimbau_train import build_llrd_param_group_specs

    param_names = [
        "bert.embeddings.word_embeddings.weight",
        "bert.embeddings.LayerNorm.weight",
        "bert.encoder.layer.0.attention.self.query.weight",
        "bert.encoder.layer.0.attention.self.query.bias",
        "bert.encoder.layer.11.output.LayerNorm.bias",
        "bert.encoder.layer.11.output.dense.weight",
        "bert.pooler.dense.weight",
        "classifier.weight",
        "classifier.bias",
    ]
    base_lr = 4e-5
    weight_decay = 0.01
    llrd_decay = 0.9

    specs = build_llrd_param_group_specs(
        param_names=param_names,
        base_lr=base_lr,
        weight_decay=weight_decay,
        llrd_decay=llrd_decay,
        num_layers=12,
    )
    by_name = {item["name"]: item for item in specs}

    assert by_name["classifier.weight"]["lr"] == pytest.approx(base_lr)
    assert by_name["classifier.weight"]["weight_decay"] == pytest.approx(weight_decay)
    assert by_name["classifier.bias"]["lr"] == pytest.approx(base_lr)
    assert by_name["classifier.bias"]["weight_decay"] == 0.0

    assert by_name["bert.pooler.dense.weight"]["lr"] == pytest.approx(base_lr)
    assert by_name["bert.encoder.layer.11.output.dense.weight"]["lr"] == pytest.approx(
        base_lr * (llrd_decay ** 1)
    )
    assert by_name["bert.encoder.layer.11.output.LayerNorm.bias"]["weight_decay"] == 0.0
    assert by_name["bert.encoder.layer.0.attention.self.query.weight"]["lr"] == pytest.approx(
        base_lr * (llrd_decay ** 12)
    )
    assert by_name["bert.encoder.layer.0.attention.self.query.bias"]["weight_decay"] == 0.0
    assert by_name["bert.embeddings.word_embeddings.weight"]["lr"] == pytest.approx(
        base_lr * (llrd_decay ** 13)
    )
    assert by_name["bert.embeddings.LayerNorm.weight"]["weight_decay"] == 0.0

    assert (
        by_name["classifier.weight"]["lr"]
        > by_name["bert.encoder.layer.11.output.dense.weight"]["lr"]
        > by_name["bert.encoder.layer.0.attention.self.query.weight"]["lr"]
        > by_name["bert.embeddings.word_embeddings.weight"]["lr"]
    )


def test_compute_trainer_metrics_and_oof_error_analysis() -> None:
    from src.bertimbau_train import build_oof_error_analysis, compute_trainer_metrics

    logits = np.array(
        [
            [5.0, 0.1, 0.1],
            [0.1, 4.0, 0.2],
            [3.0, 0.2, 0.1],  # erro: real=2, pred=0
        ],
        dtype=float,
    )
    label_ids = np.array([0, 1, 2], dtype=int)

    metrics_simple = compute_trainer_metrics((logits, label_ids))
    metrics_nested = compute_trainer_metrics(((logits, "hidden_states"), label_ids))
    assert metrics_simple == metrics_nested
    assert metrics_simple["accuracy"] == pytest.approx(2 / 3)
    assert 0.0 <= metrics_simple["f1_macro"] <= 1.0
    assert "cohen_kappa" in metrics_simple

    texts = ["msg 0", "msg 1", "msg 2", "msg 3"]
    y_true = ["reclamacao", "elogio", "reclamacao", "compra"]
    oof_pred = ["suporte_tecnico", "elogio", "suporte_tecnico", "outros"]

    probs = np.full((4, len(INTENT_LABELS)), 0.01, dtype=float)
    probs[0, INTENT_LABELS.index("suporte_tecnico")] = 0.88
    probs[0, INTENT_LABELS.index("reclamacao")] = 0.04
    probs[2, INTENT_LABELS.index("suporte_tecnico")] = 0.65
    probs[2, INTENT_LABELS.index("reclamacao")] = 0.27
    probs[3, INTENT_LABELS.index("outros")] = 0.92
    probs[3, INTENT_LABELS.index("compra")] = 0.02

    df_errors, df_pairs = build_oof_error_analysis(
        texts=texts,
        y_true=y_true,
        oof_pred=oof_pred,
        oof_probs=probs,
        labels=INTENT_LABELS,
    )
    assert list(df_errors.columns) == [
        "idx",
        "text",
        "true_label",
        "pred_label",
        "pred_confidence",
        "true_class_prob",
    ]
    assert len(df_errors) == 3
    # Ordenado por confiança errada decrescente: idx 3 (0.92), idx 0 (0.88), idx 2 (0.65)
    assert df_errors["idx"].tolist() == [3, 0, 2]
    assert df_errors.loc[0, "pred_confidence"] == pytest.approx(0.92)
    assert df_errors.loc[0, "true_class_prob"] == pytest.approx(0.02)

    assert list(df_pairs.columns) == ["true_label", "pred_label", "count"]
    assert df_pairs.loc[0, "true_label"] == "reclamacao"
    assert df_pairs.loc[0, "pred_label"] == "suporte_tecnico"
    assert int(df_pairs.loc[0, "count"]) == 2


def test_build_ablation_configs_and_multi_seed_summary() -> None:
    from src.bertimbau_train import (
        TrainingConfig,
        build_ablation_configs,
        summarize_multi_seed_results,
    )

    tuned = TrainingConfig(
        learning_rate=2.8e-5,
        per_device_train_batch_size=16,
        weight_decay=0.02,
        warmup_ratio=0.12,
        lr_scheduler_type="cosine",
        seed=42,
    )
    ablation = build_ablation_configs(tuned)
    assert list(ablation.keys()) == [
        "1_baseline_default_3ep",
        "2_hygienized_tuned",
        "3_plus_llrd",
        "4_plus_weighted_ce",
        "5_plus_focal_loss",
        "6_plus_label_smoothing",
        "7_plus_rdrop",
    ]
    assert ablation["1_baseline_default_3ep"].num_train_epochs == 3
    assert ablation["1_baseline_default_3ep"].early_stopping_patience == 0
    assert ablation["1_baseline_default_3ep"].learning_rate == pytest.approx(5e-5)
    assert ablation["3_plus_llrd"].llrd_decay == pytest.approx(0.92)
    assert ablation["4_plus_weighted_ce"].loss_type == "weighted_ce"
    assert ablation["5_plus_focal_loss"].loss_type == "focal"
    assert ablation["6_plus_label_smoothing"].label_smoothing_factor == pytest.approx(0.08)
    assert ablation["7_plus_rdrop"].rdrop_alpha == pytest.approx(0.5)

    rows = [
        {"candidate": "cand_A", "seed": 42, "val_f1_macro": 0.88, "val_accuracy": 0.89, "val_cohen_kappa": 0.86, "cv_f1_macro": 0.85},
        {"candidate": "cand_A", "seed": 123, "val_f1_macro": 0.90, "val_accuracy": 0.91, "val_cohen_kappa": 0.88, "cv_f1_macro": 0.85},
        {"candidate": "cand_B", "seed": 42, "val_f1_macro": 0.91, "val_accuracy": 0.92, "val_cohen_kappa": 0.90, "cv_f1_macro": 0.87},
        {"candidate": "cand_B", "seed": 123, "val_f1_macro": 0.91, "val_accuracy": 0.92, "val_cohen_kappa": 0.90, "cv_f1_macro": 0.87},
    ]
    summary = summarize_multi_seed_results(rows)
    assert summary["candidate"].tolist() == ["cand_B", "cand_A"]
    assert summary.loc[0, "val_f1_macro_mean"] == pytest.approx(0.91)
    assert summary.loc[0, "val_f1_macro_std"] == pytest.approx(0.0)
    assert summary.loc[1, "val_f1_macro_mean"] == pytest.approx(0.89)
    assert summary.loc[1, "cv_f1_macro_mean"] == pytest.approx(0.85)


def test_optimization_notebook_valid_and_colab_safe() -> None:
    nb_path = REPO_ROOT / "Otimizacao_BERTimbau.ipynb"
    assert nb_path.exists()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10

    all_sources = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    required_tokens = [
        "load_intent_splits",
        "run_optuna_search",
        "run_ablation_study",
        "run_multi_seed_validation",
        "export_best_model",
        "load_bertimbau_intent_model",
        "build_oof_error_analysis",
    ]
    for token in required_tokens:
        assert token in all_sources, f"Token obrigatório ausente no notebook: {token}"

    # Garante que o split test nunca é acessado nem passado ao treino/tuning
    assert 'splits["test"]' not in all_sources
    assert "splits['test']" not in all_sources

    windows_path_pattern = re.compile(r"[A-Za-z]:\\\\")
    for idx, cell in enumerate(nb["cells"]):
        cell_text = "".join(cell["source"])
        assert not windows_path_pattern.search(cell_text), (
            f"Caminho absoluto Windows encontrado na célula {idx}"
        )
        if cell["cell_type"] == "code":
            compile(cell_text, f"Otimizacao_BERTimbau.ipynb:cell_{idx}", "exec")
