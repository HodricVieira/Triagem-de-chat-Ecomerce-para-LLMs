"""Avaliação via OpenRouter Decisions API (ex.: Perplexity Decider V1.3 free)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

from src.data_loader import INTENT_DESCRIPTIONS, INTENT_LABELS
from src.prompting import (
    INTENT_DESCRIPTIONS_V2,
    INTENT_TIE_BREAKING_RULES,
    OUTPUT_COLUMNS,
    DynamicFewShotRetriever,
    build_user_prompt,
)

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"


def build_decision_payload(
    text: str,
    model_name: str = "perplexity/pplx-decider-v1.3:free",
    prompt_version: Literal["v1", "v2"] = "v2",
    few_shot_examples: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Constrói o payload estruturado para a OpenRouter Decisions API (type='choice')."""
    if prompt_version not in ("v1", "v2"):
        raise ValueError(
            f"prompt_version inválido: '{prompt_version}'. Use 'v1' ou 'v2'."
        )

    descriptions = INTENT_DESCRIPTIONS if prompt_version == "v1" else INTENT_DESCRIPTIONS_V2
    criteria = {label: descriptions[label] for label in INTENT_LABELS}

    instructions = (
        "Classifique a intenção principal da mensagem do cliente em português brasileiro "
        "(incluindo gírias, abreviações, erros de digitação e ausência de pontuação), "
        "escolhendo exatamente uma das 9 categorias."
    )
    if prompt_version == "v2":
        instructions = f"{instructions}\n\n{INTENT_TIE_BREAKING_RULES}"

    state = build_user_prompt(
        text,
        few_shot_examples=few_shot_examples,
        use_cot=False,
    )
    return {
        "model": model_name,
        "state": state,
        "questions": {
            "intent": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }


def parse_openrouter_decision_response(
    payload: dict[str, Any],
) -> tuple[str, float | None, int, int, int]:
    """Extrai rótulo, confiança e uso de tokens da resposta da Decisions API."""
    if not isinstance(payload, dict):
        raise ValueError("Resposta inválida da OpenRouter Decisions API: JSON deve ser objeto.")

    answers = payload.get("answers")
    intent_ans = answers.get("intent") if isinstance(answers, dict) else None
    if not isinstance(intent_ans, dict):
        raise ValueError(
            "Resposta inválida da OpenRouter Decisions API: campo 'answers.intent' ausente."
        )

    if intent_ans.get("type") == "refusal":
        raise ValueError(f"Modelo recusou classificar a mensagem (refusal): {intent_ans}")

    raw_choice = intent_ans.get("choice") or intent_ans.get("selection")
    probs = intent_ans.get("probabilities")
    if not raw_choice and isinstance(probs, dict) and probs:
        raw_choice = max(probs.items(), key=lambda item: float(item[1]))[0]

    pred_label = str(raw_choice) if raw_choice is not None else ""
    if pred_label not in INTENT_LABELS:
        raise ValueError(
            f"Rótulo inválido retornado pela OpenRouter Decisions API: '{pred_label}'."
        )

    confidence: float | None = None
    if intent_ans.get("confidence") is not None:
        confidence = float(intent_ans["confidence"])
    elif isinstance(probs, dict) and pred_label in probs:
        confidence = float(probs[pred_label])

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + output_tokens))
    return pred_label, confidence, prompt_tokens, output_tokens, total_tokens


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


def _is_auth_error(exc: Exception) -> bool:
    """Identifica falhas de autenticação/permissão sem retry útil."""
    msg = str(exc).lower()
    return "http 401" in msg or "http 403" in msg or "unauthorized" in msg


def _is_daily_quota_error(exc: Exception) -> bool:
    """Identifica erros de cota diária esgotada ou saldo insuficiente."""
    msg = str(exc).lower()
    daily_markers = (
        "perday",
        "per_day",
        "requestsperday",
        "daily",
        "insufficient_quota",
        "limit: 0",
    )
    return any(marker in msg for marker in daily_markers)


def _is_transient_error(exc: Exception) -> bool:
    """Identifica erros transitórios de rede ou limite de taxa elegíveis para retry."""
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "503",
        "500",
        "502",
        "504",
        "rate",
        "unavailable",
        "timeout",
        "timed out",
        "connection",
        "overloaded",
        "urlopen error",
    )
    return any(marker in msg for marker in transient_markers)


def _format_short_error(exc: Exception, max_len: int = 160) -> str:
    """Formata a mensagem de erro em linha única resumida para logs de progresso."""
    compact = " ".join(str(exc).split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


def _mock_predict(
    idx: int,
    text: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Gera predição determinística offline para testar o fluxo Decisions sem rede."""
    digest = hashlib.md5(text.encode("utf-8")).digest()
    pred_label = INTENT_LABELS[digest[0] % len(INTENT_LABELS)]
    serialized = json.dumps(payload, ensure_ascii=False)
    prompt_tokens = max(20, int(len(serialized.split()) * 1.35))
    return {
        "idx": idx,
        "text": text,
        "pred_label": pred_label,
        "reasoning": None,
        "latency_ms": 85.0 + float(digest[1] % 30),
        "prompt_tokens": prompt_tokens,
        "output_tokens": 0,
        "total_tokens": prompt_tokens,
        "status": "ok",
        "error": None,
    }


def _call_openrouter_decisions_with_retry(
    endpoint_url: str,
    api_key: str,
    payload: dict[str, Any],
    max_retries: int,
    request_timeout_s: float | None,
    sample_idx: int | None = None,
    verbose: bool = False,
) -> tuple[str, float, int, int, int]:
    """Envia requisição POST à OpenRouter Decisions API com backoff exponencial."""
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "Triagem-de-chat-Ecomerce-para-LLMs",
    }
    timeout = float(request_timeout_s) if request_timeout_s and request_timeout_s > 0 else 60.0

    last_exc: Exception | None = None
    attempt = 0
    while attempt <= max_retries:
        try:
            req = urllib.request.Request(
                endpoint_url,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            start = time.perf_counter()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            latency_ms = (time.perf_counter() - start) * 1000.0

            response_json = json.loads(raw_bytes.decode("utf-8"))
            pred_label, _confidence, prompt_tokens, output_tokens, total_tokens = (
                parse_openrouter_decision_response(response_json)
            )
            return pred_label, latency_ms, prompt_tokens, output_tokens, total_tokens
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                err_body = ""
            wrapped: Exception = RuntimeError(
                f"HTTP {exc.code} {exc.reason}: {err_body}".strip()
            )
            last_exc = wrapped
        except Exception as exc:  # noqa: BLE001
            last_exc = exc

        if _is_auth_error(last_exc) or _is_daily_quota_error(last_exc):
            raise last_exc
        if attempt >= max_retries or not _is_transient_error(last_exc):
            raise last_exc

        err_lower = str(last_exc).lower()
        base = 3.0 if ("429" in err_lower or "rate" in err_lower) else 1.5
        sleep_s = min(30.0, base * (2**attempt)) + random.uniform(0.2, 0.8)
        if verbose:
            print(
                f"  [idx={sample_idx}] erro transitório (tentativa {attempt + 1}/{max_retries + 1}): "
                f"{_format_short_error(last_exc)} — aguardando {sleep_s:.1f}s...",
                flush=True,
            )
        time.sleep(sleep_s)
        attempt += 1

    assert last_exc is not None
    raise last_exc


def evaluate_openrouter_decisions(
    texts: Sequence[str],
    mode: Literal["zero_shot", "few_shot"] = "zero_shot",
    model_name: str = "perplexity/pplx-decider-v1.3:free",
    few_shot_examples: Sequence[dict[str, str]] | None = None,
    api_key: str | None = None,
    cache_path: str | Path | None = None,
    max_retries: int = 4,
    request_delay_s: float = 0.0,
    mock: bool = False,
    prompt_version: Literal["v1", "v2"] = "v2",
    few_shot_retriever: DynamicFewShotRetriever | None = None,
    dynamic_k: int = 9,
    request_timeout_s: float | None = 60.0,
    max_consecutive_errors: int = 8,
    show_progress: bool = True,
    endpoint_url: str = OPENROUTER_DECISIONS_URL,
) -> pd.DataFrame:
    """Avalia mensagens usando modelos de decisão no OpenRouter (/api/alpha/decisions)."""
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Modo inválido: '{mode}'. Use 'zero_shot' ou 'few_shot'.")
    if prompt_version not in ("v1", "v2"):
        raise ValueError(f"prompt_version inválido: '{prompt_version}'. Use 'v1' ou 'v2'.")
    if mode == "few_shot" and not few_shot_examples and few_shot_retriever is None:
        raise ValueError(
            "few_shot_examples ou few_shot_retriever deve ser fornecido quando mode='few_shot'."
        )

    if not texts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not mock and not resolved_key:
        raise ValueError(
            "OPENROUTER_API_KEY não configurada. Defina a variável de ambiente ou passe api_key."
        )

    resolved_cache_path = Path(cache_path) if cache_path is not None else None
    cached_records = _load_cache(resolved_cache_path) if resolved_cache_path else {}

    iterator: Any = enumerate(texts)
    if not mock and show_progress:
        cached_hits = sum(
            1
            for i, t in enumerate(texts)
            if cached_records.get(i) is not None and cached_records[i].get("text") == t
        )
        print(
            f"[openrouter-decisions | {model_name} | {mode}] Cache hit: {cached_hits}/{len(texts)} | "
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

        payload = build_decision_payload(
            text=text,
            model_name=model_name,
            prompt_version=prompt_version,
            few_shot_examples=active_examples,
        )

        if mock:
            record = _mock_predict(idx=idx, text=text, payload=payload)
        else:
            try:
                (
                    pred_label,
                    latency_ms,
                    prompt_tokens,
                    output_tokens,
                    total_tokens,
                ) = _call_openrouter_decisions_with_retry(
                    endpoint_url=endpoint_url,
                    api_key=str(resolved_key),
                    payload=payload,
                    max_retries=max_retries,
                    request_timeout_s=request_timeout_s,
                    sample_idx=idx,
                    verbose=show_progress,
                )
                consecutive_errors = 0
                record = {
                    "idx": idx,
                    "text": text,
                    "pred_label": pred_label,
                    "reasoning": None,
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
                if _is_auth_error(exc):
                    aborted_reason = f"Abortado por erro de autenticação: {short_err}"
                    if show_progress:
                        print(f"  {aborted_reason}", flush=True)
                elif _is_daily_quota_error(exc):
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
