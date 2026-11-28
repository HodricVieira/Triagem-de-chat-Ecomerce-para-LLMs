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
) -> tuple[str, str | None, float, int, int, int]:
    """Executa uma chamada ao Gemini com backoff exponencial para falhas transitórias."""
    schema = IntentPredictionCoT if use_cot else IntentPrediction
    config = types_module.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=schema,
    )

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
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
            if attempt >= max_retries or not _is_transient_error(exc):
                raise
            sleep_s = (2**attempt) + random.uniform(0.1, 0.6)
            time.sleep(sleep_s)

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

        client = genai.Client(api_key=resolved_key)
        types_module = genai_types

    records: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        cached = cached_records.get(idx)
        if cached is not None and cached.get("text") == text:
            cached.setdefault("reasoning", None)
            records.append(cached)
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
                )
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

            if request_delay_s > 0:
                time.sleep(request_delay_s)

        if resolved_cache_path is not None and record["status"] == "ok":
            _append_cache(resolved_cache_path, record)

        records.append(record)

    df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    return df.sort_values("idx").reset_index(drop=True)
