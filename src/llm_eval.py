"""Avaliação via Gemini API (Zero-shot e Few-shot) com saída estruturada e cache JSONL."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

from src.data_loader import INTENT_LABELS
from src.prompting import (
    INTENT_DESCRIPTIONS_V2,
    OUTPUT_COLUMNS,
    DynamicFewShotRetriever,
    IntentLiteral,
    IntentPrediction,
    IntentPredictionCoT,
    build_system_instruction,
    build_user_prompt,
)

__all__ = [
    "DynamicFewShotRetriever",
    "INTENT_DESCRIPTIONS_V2",
    "IntentLiteral",
    "IntentPrediction",
    "IntentPredictionCoT",
    "OUTPUT_COLUMNS",
    "build_system_instruction",
    "build_user_prompt",
    "evaluate_gemini",
]


def _load_cache(cache_path: Path) -> dict[int, dict[str, Any]]:
    """Carrega registros concluídos com sucesso de um arquivo JSONL."""
    cached: dict[int, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached

    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "ok" and "idx" in record:
                record.setdefault("reasoning", None)
                cached[int(record["idx"])] = record
    return cached


def _append_cache(cache_path: Path, record: dict[str, Any]) -> None:
    """Acrescenta uma predição concluída ao arquivo de cache JSONL."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_transient_error(exc: Exception) -> bool:
    """Identifica erros transitórios de rede ou limite de taxa elegíveis para retry."""
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "503",
        "500",
        "resource_exhausted",
        "resourceexhausted",
        "rate",
        "quota",
        "unavailable",
        "timeout",
        "timed out",
        "connection",
    )
    return any(marker in msg for marker in transient_markers)


def _is_daily_quota_error(exc: Exception) -> bool:
    """Identifica erros de cota diária esgotada ou limite zero (sem sentido fazer retry)."""
    msg = str(exc).lower()
    daily_markers = (
        "perday",
        "per_day",
        "requestsperday",
        "daily",
        "limit: 0",
    )
    return any(marker in msg for marker in daily_markers)


def _format_short_error(exc: Exception, max_len: int = 160) -> str:
    """Formata a mensagem de erro em linha única resumida para logs de progresso."""
    compact = " ".join(str(exc).split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


def _build_genai_client(
    genai_module: Any,
    types_module: Any,
    api_key: str,
    request_timeout_s: float | None,
) -> Any:
    """Instancia o cliente google-genai aplicando timeout HTTP explícito quando suportado."""
    if (
        request_timeout_s is not None
        and request_timeout_s > 0
        and hasattr(types_module, "HttpOptions")
    ):
        try:
            http_options = types_module.HttpOptions(timeout=int(request_timeout_s * 1000))
            return genai_module.Client(api_key=api_key, http_options=http_options)
        except (TypeError, ValueError):
            pass
    return genai_module.Client(api_key=api_key)


def _mock_predict(
    idx: int,
    text: str,
    system_instruction: str,
    user_prompt: str,
    use_cot: bool = False,
) -> dict[str, Any]:
    """Gera predição determinística offline para testes sem chamadas de rede."""
    digest = hashlib.md5(text.encode("utf-8")).digest()
    pred_label = INTENT_LABELS[digest[0] % len(INTENT_LABELS)]
    prompt_words = len(system_instruction.split()) + len(user_prompt.split())
    prompt_tokens = max(20, int(prompt_words * 1.4))
    output_tokens = 28 if use_cot else 8
    reasoning = (
        f"Raciocínio simulado: evidências apontam para '{pred_label}'."
        if use_cot
        else None
    )
    return {
        "idx": idx,
        "text": text,
        "pred_label": pred_label,
        "reasoning": reasoning,
        "latency_ms": 110.0 + float(digest[1] % 35),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "status": "ok",
        "error": None,
    }


def _call_gemini_with_retry(
    client: Any,
    types_module: Any,
    model_name: str,
    system_instruction: str,
    user_prompt: str,
    max_retries: int,
    use_cot: bool = False,
    thinking_budget: int | None = None,
    sample_idx: int | None = None,
    verbose: bool = False,
) -> tuple[str, str | None, float, int, int, int]:
    """Executa uma chamada ao Gemini com backoff exponencial para falhas transitórias."""
    schema = IntentPredictionCoT if use_cot else IntentPrediction
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": schema,
    }
    if thinking_budget is not None and hasattr(types_module, "ThinkingConfig"):
        config_kwargs["thinking_config"] = types_module.ThinkingConfig(
            thinking_budget=thinking_budget
        )
    config = types_module.GenerateContentConfig(**config_kwargs)

    last_exc: Exception | None = None
    attempt = 0
    thinking_fallback_used = False
    while attempt <= max_retries:
        try:
            start = time.perf_counter()
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=config,
            )
            latency_ms = (time.perf_counter() - start) * 1000.0

            parsed = schema.model_validate_json(response.text)
            reasoning = getattr(parsed, "reasoning", None)
            usage = getattr(response, "usage_metadata", None)
            prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
            output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
            total_tokens = int(
                getattr(usage, "total_token_count", 0) or (prompt_tokens + output_tokens)
            )
            return (
                parsed.intent,
                reasoning,
                latency_ms,
                prompt_tokens,
                output_tokens,
                total_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if (
                not thinking_fallback_used
                and "thinking_config" in config_kwargs
                and "thinking" in str(exc).lower()
            ):
                thinking_fallback_used = True
                config_kwargs.pop("thinking_config", None)
                config = types_module.GenerateContentConfig(**config_kwargs)
                if verbose:
                    print(
                        f"  [idx={sample_idx}] thinking_budget não suportado; "
                        "tentando novamente sem thinking_config.",
                        flush=True,
                    )
                continue

            if _is_daily_quota_error(exc):
                raise
            if attempt >= max_retries or not _is_transient_error(exc):
                raise

            msg = str(exc).lower()
            base = (
                3.0
                if ("429" in msg or "resource_exhausted" in msg or "resourceexhausted" in msg)
                else 1.5
            )
            sleep_s = min(30.0, base * (2**attempt)) + random.uniform(0.2, 0.8)
            if verbose:
                print(
                    f"  [idx={sample_idx}] erro transitório (tentativa {attempt + 1}/{max_retries + 1}): "
                    f"{_format_short_error(exc)} — aguardando {sleep_s:.1f}s...",
                    flush=True,
                )
            time.sleep(sleep_s)
            attempt += 1

    assert last_exc is not None
    raise last_exc


def evaluate_gemini(
    texts: Sequence[str],
    mode: Literal["zero_shot", "few_shot"] = "zero_shot",
    model_name: str = "gemini-3.1-flash-lite-preview",
    few_shot_examples: Sequence[dict[str, str]] | None = None,
    api_key: str | None = None,
    cache_path: str | Path | None = None,
    max_retries: int = 4,
    request_delay_s: float = 0.0,
    mock: bool = False,
    prompt_version: Literal["v1", "v2"] = "v2",
    use_cot: bool = False,
    few_shot_retriever: DynamicFewShotRetriever | None = None,
    dynamic_k: int = 9,
    request_timeout_s: float | None = 60.0,
    thinking_budget: int | None = None,
    max_consecutive_errors: int = 8,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Avalia uma lista de mensagens com Gemini em modo zero_shot ou few_shot."""
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Modo inválido: '{mode}'. Use 'zero_shot' ou 'few_shot'.")
    if mode == "few_shot" and not few_shot_examples and few_shot_retriever is None:
        raise ValueError(
            "few_shot_examples ou few_shot_retriever deve ser fornecido quando mode='few_shot'."
        )

    if not texts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    system_instruction = build_system_instruction(
        prompt_version=prompt_version,
        use_cot=use_cot,
    )

    resolved_cache_path = Path(cache_path) if cache_path is not None else None
    cached_records = _load_cache(resolved_cache_path) if resolved_cache_path else {}

    client: Any = None
    types_module: Any = None
    if not mock:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY não configurada. Defina a variável de ambiente ou passe api_key."
            )
        from google import genai
        from google.genai import types as genai_types

        client = _build_genai_client(genai, genai_types, resolved_key, request_timeout_s)
        types_module = genai_types

    iterator: Any = enumerate(texts)
    if not mock and show_progress:
        cached_hits = sum(
            1
            for i, t in enumerate(texts)
            if cached_records.get(i) is not None and cached_records[i].get("text") == t
        )
        print(
            f"[{model_name} | {mode}] Cache hit: {cached_hits}/{len(texts)} | "
            f"Chamadas pendentes: {len(texts) - cached_hits}",
            flush=True,
        )
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(enumerate(texts), total=len(texts), desc=f"{model_name} [{mode}]")
        except ImportError:
            iterator = enumerate(texts)

    consecutive_errors = 0
    aborted_reason: str | None = None
    records: list[dict[str, Any]] = []
    for idx, text in iterator:
        cached = cached_records.get(idx)
        if cached is not None and cached.get("text") == text:
            cached.setdefault("reasoning", None)
            records.append(cached)
            continue

        if aborted_reason is not None:
            records.append(
                {
                    "idx": idx,
                    "text": text,
                    "pred_label": None,
                    "reasoning": None,
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "status": "error",
                    "error": aborted_reason,
                }
            )
            continue

        if mode == "few_shot":
            active_examples = (
                few_shot_retriever.retrieve(text, k=dynamic_k)
                if few_shot_retriever is not None
                else few_shot_examples
            )
        else:
            active_examples = None

        user_prompt = build_user_prompt(
            text,
            few_shot_examples=active_examples,
            use_cot=use_cot,
        )

        if mock:
            record = _mock_predict(
                idx,
                text,
                system_instruction,
                user_prompt,
                use_cot=use_cot,
            )
        else:
            try:
                (
                    pred_label,
                    reasoning,
                    latency_ms,
                    prompt_tokens,
                    output_tokens,
                    total_tokens,
                ) = _call_gemini_with_retry(
                    client=client,
                    types_module=types_module,
                    model_name=model_name,
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    max_retries=max_retries,
                    use_cot=use_cot,
                    thinking_budget=thinking_budget,
                    sample_idx=idx,
                    verbose=show_progress,
                )
                consecutive_errors = 0
                record = {
                    "idx": idx,
                    "text": text,
                    "pred_label": pred_label,
                    "reasoning": reasoning,
                    "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "status": "ok",
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                consecutive_errors += 1
                short_err = _format_short_error(exc)
                if show_progress:
                    print(f"  [idx={idx}] FALHA: {short_err}", flush=True)
                if _is_daily_quota_error(exc):
                    aborted_reason = f"Abortado por cota diária esgotada: {short_err}"
                    if show_progress:
                        print(f"  {aborted_reason}", flush=True)
                elif max_consecutive_errors > 0 and consecutive_errors >= max_consecutive_errors:
                    aborted_reason = (
                        f"Abortado após {consecutive_errors} erros consecutivos "
                        f"(último: {short_err})"
                    )
                    if show_progress:
                        print(f"  {aborted_reason}", flush=True)
                record = {
                    "idx": idx,
                    "text": text,
                    "pred_label": None,
                    "reasoning": None,
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "status": "error",
                    "error": str(exc),
                }

            if request_delay_s > 0 and aborted_reason is None:
                time.sleep(request_delay_s)

        if resolved_cache_path is not None and record["status"] == "ok":
            _append_cache(resolved_cache_path, record)

        records.append(record)

    df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    return df.sort_values("idx").reset_index(drop=True)
