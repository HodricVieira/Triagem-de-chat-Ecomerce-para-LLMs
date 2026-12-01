"""Cálculo de métricas de classificação, latência, consumo de tokens e projeção de custos."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_loader import INTENT_LABELS

DEFAULT_HOSTING_SCENARIOS: dict[str, float] = {
    "Local (custo marginal)": 0.0,
    "VPS CPU básica (US$ 10/mês)": 10.0,
    "Instância dedicada (US$ 40/mês)": 40.0,
}

DEFAULT_API_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.1-flash-lite-preview": {"input": 0.10, "output": 0.40},
    "gemini-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.5-flash": {"input": 0.30, "output": 2.50},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "perplexity/pplx-decider-v1.3:free": {"input": 0.0, "output": 0.0},
    "perplexity/pplx-decider-flash-v1.3:free": {"input": 0.0, "output": 0.0},
}


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str | None],
    labels: Sequence[str] = INTENT_LABELS,
) -> dict[str, Any]:
    """Calcula métricas globais, relatório por classe e matriz de confusão."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred devem ter o mesmo comprimento.")

    label_list = list(labels)
    y_true_clean = [str(item) for item in y_true]
    y_pred_clean = [str(item) if item is not None else "__erro__" for item in y_pred]

    accuracy = float(accuracy_score(y_true_clean, y_pred_clean))
    precision_macro = float(
        precision_score(
            y_true_clean, y_pred_clean, labels=label_list, average="macro", zero_division=0
        )
    )
    recall_macro = float(
        recall_score(
            y_true_clean, y_pred_clean, labels=label_list, average="macro", zero_division=0
        )
    )
    f1_macro = float(
        f1_score(
            y_true_clean, y_pred_clean, labels=label_list, average="macro", zero_division=0
        )
    )
    f1_weighted = float(
        f1_score(
            y_true_clean, y_pred_clean, labels=label_list, average="weighted", zero_division=0
        )
    )

    report_dict = classification_report(
        y_true_clean,
        y_pred_clean,
        labels=label_list,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_clean,
        y_pred_clean,
        labels=label_list,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_clean, y_pred_clean, labels=label_list).tolist()
    raw_kappa = cohen_kappa_score(y_true_clean, y_pred_clean)
    cohen_kappa = 0.0 if np.isnan(raw_kappa) else float(raw_kappa)
    label_set = set(label_list)
    num_invalid_predictions = sum(1 for item in y_pred_clean if item not in label_set)

    return {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "cohen_kappa": cohen_kappa,
        "num_invalid_predictions": num_invalid_predictions,
        "report_dict": report_dict,
        "report_text": report_text,
        "confusion_matrix": cm,
    }


def build_confusion_matrix_df(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str] = INTENT_LABELS,
    normalize: bool = False,
) -> pd.DataFrame:
    """Converte uma matriz de confusão em DataFrame rotulado (contagens ou proporções por linha)."""
    label_list = list(labels)
    arr = np.asarray(cm)
    expected_shape = (len(label_list), len(label_list))
    if arr.shape != expected_shape:
        raise ValueError(
            f"Matriz de confusão deve ter formato {expected_shape}, recebido {arr.shape}."
        )

    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        data = np.divide(
            arr.astype(float),
            row_sums,
            out=np.zeros_like(arr, dtype=float),
            where=row_sums > 0,
        )
    else:
        data = arr.astype(int)

    return pd.DataFrame(
        data,
        index=pd.Index(label_list, name="Real"),
        columns=pd.Index(label_list, name="Predito"),
    )


def compute_pairwise_cohen_kappa(
    model_predictions: dict[str, Sequence[str | None]],
) -> pd.DataFrame:
    """Calcula a matriz simétrica de Kappa de Cohen par a par entre conjuntos de predições."""
    if not model_predictions:
        return pd.DataFrame()

    names = list(model_predictions.keys())
    cleaned: dict[str, list[str]] = {}
    expected_len: int | None = None
    for name, preds in model_predictions.items():
        clean_preds = [str(item) if item is not None else "__erro__" for item in preds]
        if expected_len is None:
            expected_len = len(clean_preds)
        elif len(clean_preds) != expected_len:
            raise ValueError(
                "Todas as sequências de predições devem ter o mesmo comprimento."
            )
        cleaned[name] = clean_preds

    matrix = np.zeros((len(names), len(names)), dtype=float)
    for i, name_a in enumerate(names):
        for j in range(i, len(names)):
            name_b = names[j]
            raw_kappa = cohen_kappa_score(cleaned[name_a], cleaned[name_b])
            kappa = 0.0 if np.isnan(raw_kappa) else round(float(raw_kappa), 4)
            matrix[i, j] = kappa
            matrix[j, i] = kappa

    return pd.DataFrame(matrix, index=names, columns=names)


def summarize_latency_and_tokens(df: pd.DataFrame) -> dict[str, float]:
    """Resume latência (média, p50, p95) e consumo médio de tokens de um DataFrame de avaliação."""
    if df.empty:
        return {
            "latency_mean_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "avg_prompt_tokens": 0.0,
            "avg_output_tokens": 0.0,
            "avg_total_tokens": 0.0,
        }

    valid_df = df[df["status"] == "ok"] if "status" in df.columns else df
    if valid_df.empty:
        valid_df = df

    latencies = valid_df["latency_ms"].astype(float).to_numpy()
    avg_prompt = (
        float(valid_df["prompt_tokens"].astype(float).mean())
        if "prompt_tokens" in valid_df.columns
        else 0.0
    )
    avg_output = (
        float(valid_df["output_tokens"].astype(float).mean())
        if "output_tokens" in valid_df.columns
        else 0.0
    )
    avg_total = (
        float(valid_df["total_tokens"].astype(float).mean())
        if "total_tokens" in valid_df.columns
        else 0.0
    )

    return {
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "avg_prompt_tokens": avg_prompt,
        "avg_output_tokens": avg_output,
        "avg_total_tokens": avg_total,
    }


def build_comparison_table(model_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Consolida métricas de qualidade, latência e tokens de múltiplos modelos em uma tabela."""
    columns = [
        "Model",
        "Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "F1 (Macro)",
        "F1 (Weighted)",
        "Cohen's Kappa",
        "Latency Mean (ms)",
        "Latency P95 (ms)",
        "Avg Prompt Tokens",
        "Avg Output Tokens",
    ]

    rows: list[dict[str, Any]] = []
    for model_name, payload in model_results.items():
        metrics = payload.get("metrics", payload)
        stats = payload.get("stats", payload)
        rows.append(
            {
                "Model": model_name,
                "Accuracy": round(float(metrics["accuracy"]), 4),
                "Precision (Macro)": round(float(metrics["precision_macro"]), 4),
                "Recall (Macro)": round(float(metrics["recall_macro"]), 4),
                "F1 (Macro)": round(float(metrics["f1_macro"]), 4),
                "F1 (Weighted)": round(float(metrics["f1_weighted"]), 4),
                "Cohen's Kappa": round(float(metrics["cohen_kappa"]), 4),
                "Latency Mean (ms)": round(float(stats.get("latency_mean_ms", 0.0)), 2),
                "Latency P95 (ms)": round(float(stats.get("latency_p95_ms", 0.0)), 2),
                "Avg Prompt Tokens": round(float(stats.get("avg_prompt_tokens", 0.0)), 1),
                "Avg Output Tokens": round(float(stats.get("avg_output_tokens", 0.0)), 1),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def project_monthly_costs(
    avg_prompt_tokens: float,
    avg_output_tokens: float,
    input_price_per_1m: float = 0.10,
    output_price_per_1m: float = 0.40,
    volumes: Sequence[int] = (1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000),
    local_hosting_scenarios: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """Projeta custos mensais da API vs. hospedagem do BERTimbau e calcula ponto de break-even."""
    scenarios = (
        dict(local_hosting_scenarios)
        if local_hosting_scenarios is not None
        else dict(DEFAULT_HOSTING_SCENARIOS)
    )

    cost_per_message_usd = (
        avg_prompt_tokens * input_price_per_1m + avg_output_tokens * output_price_per_1m
    ) / 1_000_000.0

    rows: list[dict[str, Any]] = []
    for volume in volumes:
        api_monthly_cost = float(volume) * cost_per_message_usd
        row: dict[str, Any] = {
            "volume_mensal": int(volume),
            "custo_por_msg_usd": cost_per_message_usd,
            "api_custo_mensal_usd": round(api_monthly_cost, 4),
        }
        for scenario_name, fixed_cost in scenarios.items():
            row[f"{scenario_name} (USD)"] = round(float(fixed_cost), 2)
            if api_monthly_cost > 0:
                savings_pct = ((api_monthly_cost - fixed_cost) / api_monthly_cost) * 100.0
            else:
                savings_pct = 0.0
            row[f"Economia vs {scenario_name} (%)"] = round(savings_pct, 2)
        rows.append(row)

    breakeven_messages: dict[str, float | None] = {}
    for scenario_name, fixed_cost in scenarios.items():
        if cost_per_message_usd <= 0:
            breakeven_messages[scenario_name] = None
        elif fixed_cost <= 0:
            breakeven_messages[scenario_name] = 0.0
        else:
            breakeven_messages[scenario_name] = float(fixed_cost / cost_per_message_usd)

    return pd.DataFrame(rows), breakeven_messages


def build_multi_model_cost_comparison(
    model_cost_specs: dict[str, dict[str, Any]],
    volumes: Sequence[int] = (1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000),
    local_hosting_scenarios: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara projeção mensal de custos e break-even de múltiplos modelos/modos de API."""
    scenarios = (
        dict(local_hosting_scenarios)
        if local_hosting_scenarios is not None
        else dict(DEFAULT_HOSTING_SCENARIOS)
    )

    if not model_cost_specs:
        empty_costs = pd.DataFrame(
            columns=[
                "model",
                "avg_prompt_tokens",
                "avg_output_tokens",
                "input_price_per_1m",
                "output_price_per_1m",
                "volume_mensal",
                "custo_por_msg_usd",
                "api_custo_mensal_usd",
            ]
        )
        empty_breakeven = pd.DataFrame(
            columns=["model", "custo_por_msg_usd", *scenarios.keys()]
        )
        return empty_costs, empty_breakeven

    cost_frames: list[pd.DataFrame] = []
    breakeven_rows: list[dict[str, Any]] = []

    for model_label, spec in model_cost_specs.items():
        model_id = str(spec.get("model_name", ""))
        default_prices = DEFAULT_API_PRICING_PER_1M.get(
            model_id,
            DEFAULT_API_PRICING_PER_1M["gemini-flash-lite"],
        )
        avg_prompt = float(spec["avg_prompt_tokens"])
        avg_output = float(spec["avg_output_tokens"])
        input_price = float(spec.get("input_price_per_1m", default_prices["input"]))
        output_price = float(spec.get("output_price_per_1m", default_prices["output"]))

        df_model_cost, breakeven = project_monthly_costs(
            avg_prompt_tokens=avg_prompt,
            avg_output_tokens=avg_output,
            input_price_per_1m=input_price,
            output_price_per_1m=output_price,
            volumes=volumes,
            local_hosting_scenarios=scenarios,
        )

        df_model_cost.insert(0, "output_price_per_1m", output_price)
        df_model_cost.insert(0, "input_price_per_1m", input_price)
        df_model_cost.insert(0, "avg_output_tokens", round(avg_output, 2))
        df_model_cost.insert(0, "avg_prompt_tokens", round(avg_prompt, 2))
        df_model_cost.insert(0, "model", model_label)
        cost_frames.append(df_model_cost)

        cost_per_msg = (
            float(df_model_cost["custo_por_msg_usd"].iloc[0])
            if not df_model_cost.empty
            else 0.0
        )
        breakeven_row: dict[str, Any] = {
            "model": model_label,
            "custo_por_msg_usd": cost_per_msg,
        }
        for scenario_name in scenarios:
            breakeven_row[scenario_name] = breakeven.get(scenario_name)
        breakeven_rows.append(breakeven_row)

    df_monthly_costs = pd.concat(cost_frames, ignore_index=True)
    df_breakeven = pd.DataFrame(breakeven_rows)
    return df_monthly_costs, df_breakeven
