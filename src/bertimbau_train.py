"""Treinamento, validação cruzada, otimização bayesiana (Optuna) e ablação do BERTimbau."""

from __future__ import annotations

import gc
import inspect
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from src.data_loader import INTENT_LABELS
from src.metrics_and_cost import compute_classification_metrics

VALID_LOSS_TYPES: tuple[str, ...] = ("ce", "weighted_ce", "focal")
VALID_CLASS_WEIGHT_MODES: tuple[str, ...] = ("inv", "sqrt_inv")

_LAYER_PATTERN = re.compile(r"encoder\.layer\.(\d+)\.")
_NO_DECAY_TOKENS: tuple[str, ...] = ("bias", "LayerNorm.weight", "LayerNorm.bias")


@dataclass
class TrainingConfig:
    """Configuração serializável de fine-tuning e ablação para classificação de intenção."""

    model_name: str = "neuralmind/bert-base-portuguese-cased"
    max_length: int = 128
    num_train_epochs: int = 8
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 32
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    label_smoothing_factor: float = 0.0
    loss_type: str = "ce"
    class_weight_mode: str = "sqrt_inv"
    focal_gamma: float = 2.0
    llrd_decay: float = 1.0
    rdrop_alpha: float = 0.0
    early_stopping_patience: int = 2
    seed: int = 42
    fp16: bool | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Valida hiperparâmetros e enums da configuração de treinamento."""
        if not self.model_name or not str(self.model_name).strip():
            raise ValueError("model_name deve ser uma string não vazia.")
        if self.max_length < 1:
            raise ValueError("max_length deve ser maior ou igual a 1.")
        if self.num_train_epochs < 1:
            raise ValueError("num_train_epochs deve ser maior ou igual a 1.")
        if self.per_device_train_batch_size < 1:
            raise ValueError("per_device_train_batch_size deve ser maior ou igual a 1.")
        if self.per_device_eval_batch_size < 1:
            raise ValueError("per_device_eval_batch_size deve ser maior ou igual a 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate deve ser estritamente positivo.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay deve ser maior ou igual a 0.0.")
        if not (0.0 <= self.warmup_ratio <= 1.0):
            raise ValueError("warmup_ratio deve estar no intervalo [0.0, 1.0].")
        if not self.lr_scheduler_type or not str(self.lr_scheduler_type).strip():
            raise ValueError("lr_scheduler_type deve ser uma string não vazia.")
        if self.max_grad_norm < 0.0:
            raise ValueError("max_grad_norm deve ser maior ou igual a 0.0.")
        if not (0.0 <= self.hidden_dropout_prob < 1.0):
            raise ValueError("hidden_dropout_prob deve estar no intervalo [0.0, 1.0).")
        if not (0.0 <= self.attention_probs_dropout_prob < 1.0):
            raise ValueError("attention_probs_dropout_prob deve estar no intervalo [0.0, 1.0).")
        if not (0.0 <= self.label_smoothing_factor < 1.0):
            raise ValueError("label_smoothing_factor deve estar no intervalo [0.0, 1.0).")
        if self.loss_type not in VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type inválido: '{self.loss_type}'. Use um de {VALID_LOSS_TYPES}."
            )
        if self.class_weight_mode not in VALID_CLASS_WEIGHT_MODES:
            raise ValueError(
                f"class_weight_mode inválido: '{self.class_weight_mode}'. "
                f"Use um de {VALID_CLASS_WEIGHT_MODES}."
            )
        if self.focal_gamma < 0.0:
            raise ValueError("focal_gamma deve ser maior ou igual a 0.0.")
        if not (0.0 < self.llrd_decay <= 1.0):
            raise ValueError("llrd_decay deve estar no intervalo (0.0, 1.0].")
        if self.rdrop_alpha < 0.0:
            raise ValueError("rdrop_alpha deve ser maior ou igual a 0.0.")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience deve ser maior ou igual a 0.")

    def to_dict(self) -> dict[str, Any]:
        """Serializa a configuração para dicionário JSON-friendly."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        """Reconstrói e valida uma TrainingConfig a partir de um dicionário."""
        allowed = {f_name for f_name in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


def _build_label_encoder(labels: Sequence[str] = INTENT_LABELS) -> LabelEncoder:
    """Cria um LabelEncoder ajustado exatamente ao conjunto canônico de classes."""
    encoder = LabelEncoder()
    encoder.fit(list(labels))
    return encoder


def build_stratified_folds(
    texts: Sequence[str],
    labels: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Gera índices estratificados determinísticos (train_idx, val_idx) sem sobreposição."""
    if len(texts) != len(labels):
        raise ValueError("texts e labels devem ter o mesmo comprimento.")
    if not texts:
        raise ValueError("texts e labels não podem estar vazios.")
    if n_splits < 2:
        raise ValueError("n_splits deve ser maior ou igual a 2.")

    counts = Counter(labels)
    min_count = min(counts.values())
    if min_count < n_splits:
        raise ValueError(
            f"Classe minoritária possui apenas {min_count} amostras; "
            f"são necessárias pelo menos {n_splits} para Stratified {n_splits}-Fold."
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    indices = np.arange(len(texts))
    return [
        (train_idx, val_idx)
        for train_idx, val_idx in splitter.split(indices, list(labels))
    ]


def compute_class_weights(
    y_encoded: Sequence[int] | np.ndarray,
    num_classes: int,
    mode: str = "sqrt_inv",
) -> np.ndarray:
    """Calcula pesos balanceados de classe normalizados (média 1.0) a partir do treino."""
    if num_classes < 2:
        raise ValueError("num_classes deve ser maior ou igual a 2.")
    if mode not in VALID_CLASS_WEIGHT_MODES:
        raise ValueError(
            f"mode inválido: '{mode}'. Use um de {VALID_CLASS_WEIGHT_MODES}."
        )

    arr = np.asarray(y_encoded, dtype=np.int64)
    if arr.size == 0:
        raise ValueError("y_encoded não pode estar vazio.")
    if np.any(arr < 0) or np.any(arr >= num_classes):
        raise ValueError(
            f"y_encoded contém rótulos fora do intervalo [0, {num_classes - 1}]."
        )

    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(
            f"Todas as classes devem aparecer no fold de treino; ausentes: {missing}."
        )

    total = float(arr.size)
    raw = total / (float(num_classes) * counts)
    if mode == "sqrt_inv":
        raw = np.sqrt(raw)

    normalized = raw / float(np.mean(raw))
    return normalized.astype(np.float32)


def build_llrd_param_group_specs(
    param_names: Sequence[str],
    base_lr: float,
    weight_decay: float,
    llrd_decay: float,
    num_layers: int = 12,
) -> list[dict[str, Any]]:
    """Mapeia nomes de parâmetros BERT para taxa de aprendizado (LLRD) e weight_decay."""
    if base_lr <= 0.0:
        raise ValueError("base_lr deve ser estritamente positivo.")
    if weight_decay < 0.0:
        raise ValueError("weight_decay deve ser maior ou igual a 0.0.")
    if not (0.0 < llrd_decay <= 1.0):
        raise ValueError("llrd_decay deve estar no intervalo (0.0, 1.0].")
    if num_layers < 1:
        raise ValueError("num_layers deve ser maior ou igual a 1.")

    specs: list[dict[str, Any]] = []
    for name in param_names:
        no_decay = any(token in name for token in _NO_DECAY_TOKENS)
        wd = 0.0 if no_decay else float(weight_decay)

        layer_match = _LAYER_PATTERN.search(name)
        if layer_match is not None:
            layer_idx = int(layer_match.group(1))
            exponent = max(0, num_layers - layer_idx)
            lr = float(base_lr) * (float(llrd_decay) ** exponent)
        elif "embeddings." in name:
            lr = float(base_lr) * (float(llrd_decay) ** (num_layers + 1))
        else:
            lr = float(base_lr)

        specs.append({"name": name, "lr": lr, "weight_decay": wd})

    return specs


def compute_trainer_metrics(eval_pred: Any) -> dict[str, float]:
    """Calcula métricas de avaliação compatíveis com o Hugging Face Trainer."""
    if hasattr(eval_pred, "predictions") and hasattr(eval_pred, "label_ids"):
        logits = eval_pred.predictions
        label_ids = eval_pred.label_ids
    else:
        logits, label_ids = eval_pred

    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    logits_arr = np.asarray(logits)
    labels_arr = np.asarray(label_ids)
    preds_arr = np.argmax(logits_arr, axis=-1)

    raw_kappa = cohen_kappa_score(labels_arr, preds_arr)
    kappa = 0.0 if np.isnan(raw_kappa) else float(raw_kappa)

    return {
        "accuracy": float(accuracy_score(labels_arr, preds_arr)),
        "f1_macro": float(f1_score(labels_arr, preds_arr, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(labels_arr, preds_arr, average="weighted", zero_division=0)
        ),
        "precision_macro": float(
            precision_score(labels_arr, preds_arr, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(labels_arr, preds_arr, average="macro", zero_division=0)
        ),
        "cohen_kappa": kappa,
    }


def build_oof_error_analysis(
    texts: Sequence[str],
    y_true: Sequence[str],
    oof_pred: Sequence[str],
    oof_probs: np.ndarray | Sequence[Sequence[float]] | None = None,
    labels: Sequence[str] = INTENT_LABELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extrai erros out-of-fold ordenados por confiança e os principais pares de confusão."""
    if not (len(texts) == len(y_true) == len(oof_pred)):
        raise ValueError("texts, y_true e oof_pred devem ter o mesmo comprimento.")

    label_list = list(labels)
    label_to_idx = {label: idx for idx, label in enumerate(label_list)}

    probs_arr: np.ndarray | None = None
    if oof_probs is not None:
        probs_arr = np.asarray(oof_probs, dtype=float)
        expected_shape = (len(texts), len(label_list))
        if probs_arr.shape != expected_shape:
            raise ValueError(
                f"oof_probs deve ter formato {expected_shape}, recebido {probs_arr.shape}."
            )

    error_rows: list[dict[str, Any]] = []
    for idx, (text, true_lbl, pred_lbl) in enumerate(zip(texts, y_true, oof_pred)):
        if true_lbl == pred_lbl:
            continue
        pred_conf = np.nan
        true_prob = np.nan
        if probs_arr is not None:
            if pred_lbl in label_to_idx:
                pred_conf = float(probs_arr[idx, label_to_idx[pred_lbl]])
            if true_lbl in label_to_idx:
                true_prob = float(probs_arr[idx, label_to_idx[true_lbl]])
        error_rows.append(
            {
                "idx": idx,
                "text": text,
                "true_label": true_lbl,
                "pred_label": pred_lbl,
                "pred_confidence": pred_conf,
                "true_class_prob": true_prob,
            }
        )

    error_columns = [
        "idx",
        "text",
        "true_label",
        "pred_label",
        "pred_confidence",
        "true_class_prob",
    ]
    pair_columns = ["true_label", "pred_label", "count"]

    if not error_rows:
        return pd.DataFrame(columns=error_columns), pd.DataFrame(columns=pair_columns)

    df_errors = pd.DataFrame(error_rows, columns=error_columns)
    df_errors = df_errors.sort_values(
        by=["pred_confidence", "idx"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)

    df_confusion_pairs = (
        df_errors.groupby(["true_label", "pred_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(by=["count", "true_label", "pred_label"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    return df_errors, df_confusion_pairs


def build_ablation_configs(best_base_config: TrainingConfig) -> dict[str, TrainingConfig]:
    """Gera as 7 variantes ordenadas para o estudo de ablação small-data."""
    base_dict = best_base_config.to_dict()

    baseline_default = TrainingConfig(
        model_name=best_base_config.model_name,
        max_length=best_base_config.max_length,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=5e-5,
        weight_decay=0.0,
        warmup_ratio=0.0,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        label_smoothing_factor=0.0,
        loss_type="ce",
        class_weight_mode="sqrt_inv",
        focal_gamma=2.0,
        llrd_decay=1.0,
        rdrop_alpha=0.0,
        early_stopping_patience=0,
        seed=best_base_config.seed,
        fp16=best_base_config.fp16,
    )

    return {
        "1_baseline_default_3ep": baseline_default,
        "2_hygienized_tuned": TrainingConfig.from_dict(base_dict),
        "3_plus_llrd": TrainingConfig.from_dict({**base_dict, "llrd_decay": 0.92}),
        "4_plus_weighted_ce": TrainingConfig.from_dict(
            {**base_dict, "loss_type": "weighted_ce", "class_weight_mode": "sqrt_inv"}
        ),
        "5_plus_focal_loss": TrainingConfig.from_dict(
            {**base_dict, "loss_type": "focal", "focal_gamma": 1.5}
        ),
        "6_plus_label_smoothing": TrainingConfig.from_dict(
            {**base_dict, "label_smoothing_factor": 0.08}
        ),
        "7_plus_rdrop": TrainingConfig.from_dict({**base_dict, "rdrop_alpha": 0.5}),
    }


def summarize_multi_seed_results(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Agrega resultados multi-seed por candidato calculando média e desvio padrão."""
    base_cols = [
        "candidate",
        "n_seeds",
        "val_f1_macro_mean",
        "val_f1_macro_std",
        "val_accuracy_mean",
        "val_accuracy_std",
        "val_cohen_kappa_mean",
        "val_cohen_kappa_std",
    ]
    if not rows:
        return pd.DataFrame(columns=base_cols)

    df = pd.DataFrame(rows)
    has_cv = "cv_f1_macro" in df.columns

    summary_rows: list[dict[str, Any]] = []
    for candidate, group in df.groupby("candidate", sort=False):
        n_seeds = int(len(group))
        ddof = 1 if n_seeds > 1 else 0
        row: dict[str, Any] = {
            "candidate": str(candidate),
            "n_seeds": n_seeds,
            "val_f1_macro_mean": float(group["val_f1_macro"].astype(float).mean()),
            "val_f1_macro_std": float(group["val_f1_macro"].astype(float).std(ddof=ddof)),
            "val_accuracy_mean": float(group["val_accuracy"].astype(float).mean()),
            "val_accuracy_std": float(group["val_accuracy"].astype(float).std(ddof=ddof)),
            "val_cohen_kappa_mean": float(group["val_cohen_kappa"].astype(float).mean()),
            "val_cohen_kappa_std": float(group["val_cohen_kappa"].astype(float).std(ddof=ddof)),
        }
        if has_cv:
            row["cv_f1_macro_mean"] = float(group["cv_f1_macro"].astype(float).mean())
        summary_rows.append(row)

    out_cols = [*base_cols, "cv_f1_macro_mean"] if has_cv else base_cols
    summary_df = pd.DataFrame(summary_rows, columns=out_cols)
    summary_df = summary_df.sort_values(
        by=["val_f1_macro_mean", "val_f1_macro_std", "candidate"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return summary_df


def set_global_seed(seed: int) -> None:
    """Fixa sementes aleatórias de Python, NumPy e PyTorch para reprodutibilidade."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_llrd_optimizer_grouped_parameters(
    model: Any,
    base_lr: float,
    weight_decay: float,
    llrd_decay: float,
) -> list[dict[str, Any]]:
    """Constrói grupos de parâmetros do AdamW com decaimento por camada (LLRD)."""
    named_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    num_layers = int(getattr(getattr(model, "config", None), "num_hidden_layers", 12))
    specs = build_llrd_param_group_specs(
        param_names=[name for name, _ in named_params],
        base_lr=base_lr,
        weight_decay=weight_decay,
        llrd_decay=llrd_decay,
        num_layers=num_layers,
    )

    grouped: dict[tuple[float, float], list[Any]] = {}
    for (_, param), spec in zip(named_params, specs):
        key = (float(spec["lr"]), float(spec["weight_decay"]))
        grouped.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in grouped.items()
    ]


def _build_custom_trainer_class() -> type:
    """Constrói dinamicamente a subclasse CustomIntentTrainer com lazy import de transformers."""
    import torch
    import torch.nn.functional as F
    from transformers import Trainer

    class CustomIntentTrainer(Trainer):
        """Trainer customizado com suporte a Class Weights, Focal Loss, R-Drop e LLRD."""

        def __init__(
            self,
            *args: Any,
            loss_type: str = "ce",
            class_weights: np.ndarray | None = None,
            focal_gamma: float = 2.0,
            loss_label_smoothing: float = 0.0,
            llrd_decay: float = 1.0,
            rdrop_alpha: float = 0.0,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.loss_type = loss_type
            self.class_weights_tensor = (
                torch.tensor(class_weights, dtype=torch.float32)
                if class_weights is not None
                else None
            )
            self.focal_gamma = float(focal_gamma)
            self.loss_label_smoothing = float(loss_label_smoothing)
            self.llrd_decay = float(llrd_decay)
            self.rdrop_alpha = float(rdrop_alpha)

        def _compute_base_loss(self, logits: Any, labels: Any) -> Any:
            weight = (
                self.class_weights_tensor.to(logits.device)
                if self.class_weights_tensor is not None
                else None
            )
            if self.loss_type == "focal":
                ce_per_sample = F.cross_entropy(
                    logits,
                    labels,
                    weight=weight,
                    reduction="none",
                    label_smoothing=self.loss_label_smoothing,
                )
                log_probs = F.log_softmax(logits, dim=-1)
                pt = torch.exp(log_probs.gather(1, labels.unsqueeze(1)).squeeze(1))
                focal_factor = (1.0 - pt) ** self.focal_gamma
                return (focal_factor * ce_per_sample).mean()

            return F.cross_entropy(
                logits,
                labels,
                weight=weight,
                label_smoothing=self.loss_label_smoothing,
            )

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            del num_items_in_batch
            model_inputs = dict(inputs)
            labels = model_inputs.pop("labels")

            outputs = model(**model_inputs)
            logits = outputs.logits

            if self.rdrop_alpha > 0.0 and model.training:
                outputs2 = model(**model_inputs)
                logits2 = outputs2.logits
                loss1 = self._compute_base_loss(logits, labels)
                loss2 = self._compute_base_loss(logits2, labels)
                ce_loss = 0.5 * (loss1 + loss2)

                p1 = F.softmax(logits, dim=-1)
                p2 = F.softmax(logits2, dim=-1)
                kl_1_2 = F.kl_div(F.log_softmax(logits, dim=-1), p2, reduction="batchmean")
                kl_2_1 = F.kl_div(F.log_softmax(logits2, dim=-1), p1, reduction="batchmean")
                loss = ce_loss + self.rdrop_alpha * 0.5 * (kl_1_2 + kl_2_1)
            else:
                loss = self._compute_base_loss(logits, labels)

            return (loss, outputs) if return_outputs else loss

        def create_optimizer(self) -> Any:
            if self.optimizer is None and self.llrd_decay < 1.0:
                grouped_params = get_llrd_optimizer_grouped_parameters(
                    self.model,
                    base_lr=float(self.args.learning_rate),
                    weight_decay=float(self.args.weight_decay),
                    llrd_decay=self.llrd_decay,
                )
                self.optimizer = torch.optim.AdamW(
                    grouped_params,
                    lr=float(self.args.learning_rate),
                )
                return self.optimizer
            return super().create_optimizer()

    return CustomIntentTrainer


def _create_tokenized_dataset(encodings: dict[str, Any], encoded_labels: np.ndarray) -> Any:
    """Cria um Dataset PyTorch compatível com DataCollatorWithPadding."""
    import torch

    class _EncodedIntentDataset(torch.utils.data.Dataset):
        def __init__(self, enc: dict[str, Any], lbls: np.ndarray) -> None:
            self.enc = enc
            self.lbls = lbls

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {key: val[idx] for key, val in self.enc.items()}
            item["labels"] = int(self.lbls[idx])
            return item

        def __len__(self) -> int:
            return len(self.lbls)

    return _EncodedIntentDataset(encodings, encoded_labels)


def _extract_best_epoch(log_history: Sequence[dict[str, Any]], fallback_epochs: int) -> float:
    """Extrai a época com maior eval_f1_macro a partir do log_history do Trainer."""
    eval_entries = [
        entry for entry in log_history if "eval_f1_macro" in entry and "epoch" in entry
    ]
    if not eval_entries:
        return float(fallback_epochs)
    best_entry = max(eval_entries, key=lambda item: float(item["eval_f1_macro"]))
    return float(best_entry["epoch"])


def _release_cuda_memory() -> None:
    """Libera referências e cache CUDA entre folds/trials no Colab."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def train_single_split(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    val_texts: Sequence[str],
    val_labels: Sequence[str],
    config: TrainingConfig,
    output_dir: str | Path,
    labels: Sequence[str] = INTENT_LABELS,
    use_early_stopping: bool = True,
    load_best_model: bool = True,
    return_model: bool = False,
) -> dict[str, Any]:
    """Executa treino em um único split treino/validação retornando predições e métricas."""
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        TrainingArguments,
    )

    config.validate()
    set_global_seed(config.seed)

    encoder = _build_label_encoder(labels)
    y_train_enc = encoder.transform(list(train_labels))
    y_val_enc = encoder.transform(list(val_labels))
    num_classes = len(encoder.classes_)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    train_encodings = tokenizer(
        list(train_texts),
        truncation=True,
        max_length=config.max_length,
    )
    val_encodings = tokenizer(
        list(val_texts),
        truncation=True,
        max_length=config.max_length,
    )

    train_dataset = _create_tokenized_dataset(train_encodings, y_train_enc)
    val_dataset = _create_tokenized_dataset(val_encodings, y_val_enc)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model_config = AutoConfig.from_pretrained(
        config.model_name,
        num_labels=num_classes,
        hidden_dropout_prob=config.hidden_dropout_prob,
        attention_probs_dropout_prob=config.attention_probs_dropout_prob,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        config=model_config,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    use_fp16 = bool(torch.cuda.is_available()) if config.fp16 is None else bool(config.fp16)

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_path),
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "lr_scheduler_type": config.lr_scheduler_type,
        "max_grad_norm": config.max_grad_norm,
        "label_smoothing_factor": 0.0,
        "save_strategy": "epoch" if load_best_model else "no",
        "save_total_limit": 1,
        "load_best_model_at_end": bool(load_best_model),
        "logging_steps": 10,
        "report_to": "none",
        "seed": config.seed,
        "fp16": use_fp16,
    }
    if load_best_model:
        ta_kwargs["metric_for_best_model"] = "f1_macro"
        ta_kwargs["greater_is_better"] = True

    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in ta_params:
        ta_kwargs["evaluation_strategy"] = "epoch"

    if "data_seed" in ta_params:
        ta_kwargs["data_seed"] = config.seed

    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = config.warmup_ratio
    elif "warmup_steps" in ta_params and config.warmup_ratio > 0.0:
        steps_per_epoch = max(1, int(np.ceil(len(train_texts) / config.per_device_train_batch_size)))
        ta_kwargs["warmup_steps"] = int(
            round(steps_per_epoch * config.num_train_epochs * config.warmup_ratio)
        )

    training_args = TrainingArguments(**ta_kwargs)

    class_weights: np.ndarray | None = None
    if config.loss_type in ("weighted_ce", "focal"):
        class_weights = compute_class_weights(
            y_train_enc,
            num_classes=num_classes,
            mode=config.class_weight_mode,
        )

    callbacks: list[Any] = []
    if use_early_stopping and load_best_model and config.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)
        )

    custom_trainer_cls = _build_custom_trainer_class()
    trainer_params = set(inspect.signature(custom_trainer_cls.__mro__[1].__init__).parameters)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_trainer_metrics,
        "callbacks": callbacks,
        "loss_type": config.loss_type,
        "class_weights": class_weights,
        "focal_gamma": config.focal_gamma,
        "loss_label_smoothing": config.label_smoothing_factor,
        "llrd_decay": config.llrd_decay,
        "rdrop_alpha": config.rdrop_alpha,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = custom_trainer_cls(**trainer_kwargs)
    train_result = trainer.train()

    pred_output = trainer.predict(val_dataset)
    raw_logits = pred_output.predictions
    if isinstance(raw_logits, (tuple, list)):
        raw_logits = raw_logits[0]
    logits_tensor = torch.tensor(np.asarray(raw_logits), dtype=torch.float32)
    probs = torch.softmax(logits_tensor, dim=-1).numpy()
    pred_ids = np.argmax(probs, axis=-1)
    val_preds = [str(lbl) for lbl in encoder.inverse_transform(pred_ids)]

    metrics = compute_classification_metrics(list(val_labels), val_preds, labels=labels)
    best_epoch = _extract_best_epoch(trainer.state.log_history, config.num_train_epochs)
    train_runtime_s = float(train_result.metrics.get("train_runtime", 0.0))

    result_payload: dict[str, Any] = {
        "val_preds": val_preds,
        "val_probs": probs,
        "metrics": metrics,
        "best_epoch": best_epoch,
        "train_runtime_s": train_runtime_s,
        "log_history": list(trainer.state.log_history),
    }
    if return_model:
        result_payload["model"] = trainer.model
        result_payload["tokenizer"] = tokenizer
        result_payload["encoder"] = encoder

    shutil.rmtree(out_path, ignore_errors=True)
    if not return_model:
        del trainer, model
        _release_cuda_memory()

    return result_payload


def evaluate_cv_config(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    config: TrainingConfig,
    n_splits: int = 5,
    work_dir: str | Path | None = None,
    labels: Sequence[str] = INTENT_LABELS,
    fold_report_callback: Callable[[int, float], None] | None = None,
) -> dict[str, Any]:
    """Avalia uma TrainingConfig usando Stratified K-Fold CV apenas no conjunto de treino."""
    config.validate()
    folds = build_stratified_folds(
        train_texts,
        train_labels,
        n_splits=n_splits,
        seed=config.seed,
    )

    n_samples = len(train_texts)
    n_classes = len(labels)
    oof_preds: list[str] = [""] * n_samples
    oof_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    fold_f1_macros: list[float] = []
    fold_accuracies: list[float] = []
    best_epochs: list[float] = []
    total_runtime_s = 0.0

    temp_root: Path | None = None
    if work_dir is None:
        temp_root = Path(tempfile.mkdtemp(prefix="bertimbau_cv_"))
        base_work_dir = temp_root
    else:
        base_work_dir = Path(work_dir)
        base_work_dir.mkdir(parents=True, exist_ok=True)

    try:
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            fold_train_texts = [train_texts[i] for i in tr_idx]
            fold_train_labels = [train_labels[i] for i in tr_idx]
            fold_val_texts = [train_texts[i] for i in va_idx]
            fold_val_labels = [train_labels[i] for i in va_idx]

            fold_dir = base_work_dir / f"fold_{fold_idx}"
            fold_res = train_single_split(
                train_texts=fold_train_texts,
                train_labels=fold_train_labels,
                val_texts=fold_val_texts,
                val_labels=fold_val_labels,
                config=config,
                output_dir=fold_dir,
                labels=labels,
                use_early_stopping=config.early_stopping_patience > 0,
                load_best_model=config.early_stopping_patience > 0,
                return_model=False,
            )

            for local_pos, orig_idx in enumerate(va_idx):
                oof_preds[int(orig_idx)] = fold_res["val_preds"][local_pos]
                oof_probs[int(orig_idx)] = fold_res["val_probs"][local_pos]

            fold_f1 = float(fold_res["metrics"]["f1_macro"])
            fold_acc = float(fold_res["metrics"]["accuracy"])
            fold_f1_macros.append(fold_f1)
            fold_accuracies.append(fold_acc)
            best_epochs.append(float(fold_res["best_epoch"]))
            total_runtime_s += float(fold_res["train_runtime_s"])

            if fold_report_callback is not None:
                running_mean_f1 = float(np.mean(fold_f1_macros))
                fold_report_callback(fold_idx, running_mean_f1)
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)

    oof_metrics = compute_classification_metrics(list(train_labels), oof_preds, labels=labels)
    df_errors, df_confusion_pairs = build_oof_error_analysis(
        texts=train_texts,
        y_true=train_labels,
        oof_pred=oof_preds,
        oof_probs=oof_probs,
        labels=labels,
    )

    mean_best_epoch = float(np.mean(best_epochs))
    recommended_epochs = max(1, int(round(mean_best_epoch)))

    return {
        "config": config.to_dict(),
        "fold_f1_macros": fold_f1_macros,
        "fold_accuracies": fold_accuracies,
        "cv_f1_macro_mean": float(np.mean(fold_f1_macros)),
        "cv_f1_macro_std": float(np.std(fold_f1_macros, ddof=1)) if len(fold_f1_macros) > 1 else 0.0,
        "cv_accuracy_mean": float(np.mean(fold_accuracies)),
        "cv_accuracy_std": float(np.std(fold_accuracies, ddof=1)) if len(fold_accuracies) > 1 else 0.0,
        "best_epochs": best_epochs,
        "mean_best_epoch": mean_best_epoch,
        "recommended_epochs": recommended_epochs,
        "total_train_runtime_s": total_runtime_s,
        "oof_preds": oof_preds,
        "oof_probs": oof_probs,
        "oof_metrics": oof_metrics,
        "error_analysis": {
            "df_errors": df_errors,
            "df_confusion_pairs": df_confusion_pairs,
        },
    }


def run_optuna_search(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    n_trials: int = 15,
    n_splits: int = 5,
    study_name: str = "bertimbau_intent_cv",
    storage_path: str | Path | None = None,
    base_model_name: str = "neuralmind/bert-base-portuguese-cased",
    seed: int = 42,
    work_dir: str | Path | None = None,
) -> tuple[Any, TrainingConfig, pd.DataFrame]:
    """Executa busca bayesiana (Optuna TPE + MedianPruner) em Stratified K-Fold CV."""
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=2)

    storage_url: str | None = None
    if storage_path is not None:
        db_path = Path(storage_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        storage_url = f"sqlite:///{db_path.resolve().as_posix()}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    temp_root: Path | None = None
    if work_dir is None:
        temp_root = Path(tempfile.mkdtemp(prefix="bertimbau_optuna_"))
        base_work_dir = temp_root
    else:
        base_work_dir = Path(work_dir)
        base_work_dir.mkdir(parents=True, exist_ok=True)

    def _objective(trial: Any) -> float:
        dropout = trial.suggest_float("dropout", 0.10, 0.30)
        cfg = TrainingConfig(
            model_name=base_model_name,
            learning_rate=trial.suggest_float("learning_rate", 1e-5, 6e-5, log=True),
            per_device_train_batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
            weight_decay=trial.suggest_float("weight_decay", 1e-3, 0.1, log=True),
            warmup_ratio=trial.suggest_float("warmup_ratio", 0.05, 0.20),
            lr_scheduler_type=trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine"]),
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            num_train_epochs=8,
            early_stopping_patience=2,
            seed=seed,
        )

        def _report_fold(step: int, value: float) -> None:
            trial.report(value, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        cv_res = evaluate_cv_config(
            train_texts=train_texts,
            train_labels=train_labels,
            config=cfg,
            n_splits=n_splits,
            work_dir=base_work_dir / f"trial_{trial.number}",
            fold_report_callback=_report_fold,
        )
        trial.set_user_attr("recommended_epochs", cv_res["recommended_epochs"])
        trial.set_user_attr("cv_f1_macro_std", cv_res["cv_f1_macro_std"])
        trial.set_user_attr("oof_f1_macro", cv_res["oof_metrics"]["f1_macro"])
        return float(cv_res["cv_f1_macro_mean"])

    try:
        remaining = max(0, n_trials - len(study.trials))
        if remaining > 0:
            study.optimize(_objective, n_trials=remaining)
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)

    best_params = study.best_trial.params
    best_dropout = float(best_params["dropout"])
    best_config = TrainingConfig(
        model_name=base_model_name,
        learning_rate=float(best_params["learning_rate"]),
        per_device_train_batch_size=int(best_params["batch_size"]),
        weight_decay=float(best_params["weight_decay"]),
        warmup_ratio=float(best_params["warmup_ratio"]),
        lr_scheduler_type=str(best_params["lr_scheduler_type"]),
        hidden_dropout_prob=best_dropout,
        attention_probs_dropout_prob=best_dropout,
        num_train_epochs=8,
        early_stopping_patience=2,
        seed=seed,
    )
    trials_df = study.trials_dataframe()
    return study, best_config, trials_df


def run_ablation_study(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    best_base_config: TrainingConfig,
    n_splits: int = 5,
    work_dir: str | Path | None = None,
    results_csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Executa estudo de ablação nos mesmos folds CV e grava resultados incrementais."""
    configs = build_ablation_configs(best_base_config)
    rows: list[dict[str, Any]] = []
    payloads: dict[str, dict[str, Any]] = {}

    csv_path = Path(results_csv_path) if results_csv_path is not None else None
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    temp_root: Path | None = None
    if work_dir is None:
        temp_root = Path(tempfile.mkdtemp(prefix="bertimbau_ablation_"))
        base_work_dir = temp_root
    else:
        base_work_dir = Path(work_dir)
        base_work_dir.mkdir(parents=True, exist_ok=True)

    try:
        for variant_name, cfg in configs.items():
            cv_res = evaluate_cv_config(
                train_texts=train_texts,
                train_labels=train_labels,
                config=cfg,
                n_splits=n_splits,
                work_dir=base_work_dir / variant_name,
            )
            payloads[variant_name] = cv_res
            report = cv_res["oof_metrics"]["report_dict"]
            rows.append(
                {
                    "variant": variant_name,
                    "cv_f1_macro_mean": round(float(cv_res["cv_f1_macro_mean"]), 4),
                    "cv_f1_macro_std": round(float(cv_res["cv_f1_macro_std"]), 4),
                    "cv_accuracy_mean": round(float(cv_res["cv_accuracy_mean"]), 4),
                    "oof_f1_macro": round(float(cv_res["oof_metrics"]["f1_macro"]), 4),
                    "oof_accuracy": round(float(cv_res["oof_metrics"]["accuracy"]), 4),
                    "oof_cohen_kappa": round(float(cv_res["oof_metrics"]["cohen_kappa"]), 4),
                    "recommended_epochs": int(cv_res["recommended_epochs"]),
                    "f1_elogio_oof": round(float(report.get("elogio", {}).get("f1-score", 0.0)), 4),
                    "f1_reclamacao_oof": round(
                        float(report.get("reclamacao", {}).get("f1-score", 0.0)), 4
                    ),
                    "f1_outros_oof": round(float(report.get("outros", {}).get("f1-score", 0.0)), 4),
                    "train_runtime_s": round(float(cv_res["total_train_runtime_s"]), 2),
                }
            )
            if csv_path is not None:
                pd.DataFrame(rows).to_csv(csv_path, index=False)
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)

    df_ablation = pd.DataFrame(rows).sort_values(
        by=["cv_f1_macro_mean", "cv_f1_macro_std", "variant"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    if csv_path is not None:
        df_ablation.to_csv(csv_path, index=False)

    return df_ablation, payloads


def run_multi_seed_validation(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    val_texts: Sequence[str],
    val_labels: Sequence[str],
    candidate_configs: dict[str, TrainingConfig],
    recommended_epochs_map: dict[str, int],
    seeds: Sequence[int] = (42, 123, 2024, 7, 99),
    work_dir: str | Path | None = None,
    results_csv_path: str | Path | None = None,
    cv_f1_map: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Avalia candidatos em múltiplas seeds treinando em train e avaliando passivamente em val."""
    csv_path = Path(results_csv_path) if results_csv_path is not None else None
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    temp_root: Path | None = None
    if work_dir is None:
        temp_root = Path(tempfile.mkdtemp(prefix="bertimbau_multiseed_"))
        base_work_dir = temp_root
    else:
        base_work_dir = Path(work_dir)
        base_work_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    try:
        for candidate_name, cfg in candidate_configs.items():
            if candidate_name not in recommended_epochs_map:
                raise ValueError(
                    f"recommended_epochs_map não contém '{candidate_name}'."
                )
            fixed_epochs = max(1, int(recommended_epochs_map[candidate_name]))

            for seed in seeds:
                seed_cfg = TrainingConfig.from_dict(
                    {
                        **cfg.to_dict(),
                        "num_train_epochs": fixed_epochs,
                        "early_stopping_patience": 0,
                        "seed": int(seed),
                    }
                )
                run_dir = base_work_dir / f"{candidate_name}_seed_{seed}"
                res = train_single_split(
                    train_texts=train_texts,
                    train_labels=train_labels,
                    val_texts=val_texts,
                    val_labels=val_labels,
                    config=seed_cfg,
                    output_dir=run_dir,
                    use_early_stopping=False,
                    load_best_model=False,
                    return_model=False,
                )
                metrics = res["metrics"]
                row: dict[str, Any] = {
                    "candidate": candidate_name,
                    "seed": int(seed),
                    "fixed_epochs": fixed_epochs,
                    "val_f1_macro": float(metrics["f1_macro"]),
                    "val_accuracy": float(metrics["accuracy"]),
                    "val_f1_weighted": float(metrics["f1_weighted"]),
                    "val_cohen_kappa": float(metrics["cohen_kappa"]),
                    "train_runtime_s": float(res["train_runtime_s"]),
                }
                if cv_f1_map is not None and candidate_name in cv_f1_map:
                    row["cv_f1_macro"] = float(cv_f1_map[candidate_name])
                raw_rows.append(row)

                if csv_path is not None:
                    pd.DataFrame(raw_rows).to_csv(csv_path, index=False)
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)

    df_raw = pd.DataFrame(raw_rows)
    df_summary = summarize_multi_seed_results(raw_rows)
    return df_raw, df_summary


def export_best_model(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    config: TrainingConfig,
    export_dir: str | Path,
    num_epochs: int | None = None,
    labels: Sequence[str] = INTENT_LABELS,
    metadata: dict[str, Any] | None = None,
    val_texts: Sequence[str] | None = None,
    val_labels: Sequence[str] | None = None,
) -> Path:
    """Treina o modelo vencedor em train e exporta no contrato de load_bertimbau_intent_model."""
    import joblib

    resolved_epochs = int(num_epochs) if num_epochs is not None else int(config.num_train_epochs)
    final_cfg = TrainingConfig.from_dict(
        {
            **config.to_dict(),
            "num_train_epochs": max(1, resolved_epochs),
            "early_stopping_patience": 0,
        }
    )

    eval_texts = list(val_texts) if val_texts is not None else list(train_texts[: min(16, len(train_texts))])
    eval_labels = list(val_labels) if val_labels is not None else list(train_labels[: min(16, len(train_labels))])

    temp_work_dir = Path(tempfile.mkdtemp(prefix="bertimbau_export_"))
    try:
        train_res = train_single_split(
            train_texts=train_texts,
            train_labels=train_labels,
            val_texts=eval_texts,
            val_labels=eval_labels,
            config=final_cfg,
            output_dir=temp_work_dir,
            labels=labels,
            use_early_stopping=False,
            load_best_model=False,
            return_model=True,
        )

        target_dir = Path(export_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        train_res["model"].save_pretrained(str(target_dir))
        train_res["tokenizer"].save_pretrained(str(target_dir))
        joblib.dump(train_res["encoder"], target_dir / "intent_encoder.joblib")

        meta_payload = {
            "config": final_cfg.to_dict(),
            "labels": list(labels),
            "num_train_samples": len(train_texts),
            "train_runtime_s": train_res["train_runtime_s"],
            "extra": metadata or {},
        }
        (target_dir / "training_metadata.json").write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        shutil.rmtree(temp_work_dir, ignore_errors=True)
        _release_cuda_memory()

    return Path(export_dir)
