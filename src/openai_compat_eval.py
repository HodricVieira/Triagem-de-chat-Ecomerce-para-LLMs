"""Avaliação via API compatível com OpenAI (GitHub Models, OpenAI, OpenRouter, Groq)."""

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
    OUTPUT_COLUMNS,
    DynamicFewShotRetriever,
    IntentPrediction,
    IntentPredictionCoT,
    build_system_instruction,
    build_user_prompt,
)
from src.slm_eval import parse_slm_json_response

OPENAI_COMPAT_PROVIDERS: dict[str, dict[str, str | None]] = {
    "github_models": {
        "base_url": "https://models.github.ai/inference",
        "env_var": "GITHUB_TOKEN",
        "default_model": "openai/gpt-4o-mini",
    },
    "openai": {
        "base_url": None,
        "env_var": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_var": "OPENROUTER_API_KEY",
        "default_model": "openai/gpt-4o-mini",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "env_var": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
    },
}


def resolve_openai_compat_config(
    provider: str = "github_models",
    api_key: str | None = None,
    base_url: str | None = None,
    model_name: str | None = None,
) -> tuple[str | None, str | None, str]:
    """Resolve (api_key, base_url, model_name) para o provedor OpenAI-compatível."""
    if provider not in OPENAI_COMPAT_PROVIDERS:
        valid = ", ".join(sorted(OPENAI_COMPAT_PROVIDERS.keys()))
        raise ValueError(f"Provedor inválido: '{provider}'. Use um de: {valid}.")

    preset = OPENAI_COMPAT_PROVIDERS[provider]
    resolved_base_url = base_url if base_url is not None else preset["base_url"]
    resolved_model = model_name or str(preset["default_model"])
    env_var = str(preset["env_var"])
    resolved_key = api_key or os.getenv(env_var) or os.getenv("OPENAI_API_KEY")
    return resolved_key, resolved_base_url, resolved_model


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
        "502",
        "504",
        "rate",
        "unavailable",
        "timeout",
        "timed out",
        "connection",
        "overloaded",
    )
    return any(marker in msg for marker in transient_markers)


def _is_daily_quota_error(exc: Exception) -> bool:
    """Identifica erros de cota diária esgotada ou saldo insuficiente sem retry útil."""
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


def _format_short_error(exc: Exception, max_len: int = 160) -> str:
    """Formata a mensagem de erro em linha única resumida para logs de progresso."""
    compact = " ".join(str(exc).split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


def _build_strict_json_schema_response_format(schema: type[Any]) -> dict[str, Any]:
    """Constrói response_format com JSON Schema estrito a partir de um modelo Pydantic."""
    json_schema = dict(schema.model_json_schema())
    json_schema["additionalProperties"] = False
    props = json_schema.get("properties")
    if isinstance(props, dict):
        json_schema["required"] = list(props.keys())
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": True,
            "schema": json_schema,
        },
    }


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
        f"Raciocínio simulado (OpenAI-compat): evidências apontam para '{pred_label}'."
        if use_cot
        else None
    )
    return {
        "idx": idx,
        "text": text,
        "pred_label": pred_label,
        "reasoning": reasoning,
        "latency_ms": 95.0 + float(digest[1] % 35),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "status": "ok",
        "error": None,
    }


def _call_openai_compat_with_retry(
    client: Any,
    model_name: str,
    system_instruction: str,
    user_prompt: str,
    max_retries: int,
    use_cot: bool = False,
    sample_idx: int | None = None,
    verbose: bool = False,
) -> tuple[str, str | None, float, int, int, int]:
    """Executa chamada Chat Completions com schema estrito, fallback e backoff."""
    schema = IntentPredictionCoT if use_cot else IntentPrediction
    response_format = _build_strict_json_schema_response_format(schema)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_prompt},
    ]

    last_exc: Exception | None = None
    attempt = 0
    json_object_fallback_used = False
    while attempt <= max_retries:
        try:
            start = time.perf_counter()
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.0,
                response_format=response_format,
            )
            latency_ms = (time.perf_counter() - start) * 1000.0

            if isinstance(response, str):
                stripped_resp = response.strip()
                try:
                    loaded_resp = json.loads(stripped_resp)
                except json.JSONDecodeError:
                    loaded_resp = None
                if (
                    isinstance(loaded_resp, dict)
                    and isinstance(loaded_resp.get("choices"), list)
                    and loaded_resp["choices"]
                ):
                    first_choice = loaded_resp["choices"][0]
                    msg_obj = (
                        first_choice.get("message", {})
                        if isinstance(first_choice, dict)
                        else {}
                    )
                    raw_content = str(msg_obj.get("content") or "")
                    usage_obj = (
                        loaded_resp.get("usage")
                        if isinstance(loaded_resp.get("usage"), dict)
                        else {}
                    )
                    prompt_tokens = int(usage_obj.get("prompt_tokens") or 0)
                    output_tokens = int(usage_obj.get("completion_tokens") or 0)
                    total_tokens = int(
                        usage_obj.get("total_tokens") or (prompt_tokens + output_tokens)
                    )
                else:
                    raise RuntimeError(
                        "Resposta inesperada em texto puro (sem objeto ChatCompletion JSON): "
                        f"{response[:200]!r}"
                    )
            else:
                raw_content = response.choices[0].message.content or ""
                usage = getattr(response, "usage", None)
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                total_tokens = int(
                    getattr(usage, "total_tokens", 0) or (prompt_tokens + output_tokens)
                )

            parsed = parse_slm_json_response(raw_content, use_cot=use_cot)
            reasoning = getattr(parsed, "reasoning", None)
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
            err_lower = str(exc).lower()
            if not json_object_fallback_used and (
                "json_schema" in err_lower or "response_format" in err_lower
            ):
                json_object_fallback_used = True
                response_format = {"type": "json_object"}
                if not use_cot and '"intent"' not in messages[0]["content"]:
                    messages[0] = {
                        "role": "system",
                        "content": (
                            messages[0]["content"]
                            + '\nResponda em JSON válido no formato {"intent": "<rotulo>"}.'
                        ),
                    }
                if verbose:
                    print(
                        f"  [idx={sample_idx}] json_schema não suportado; "
                        "tentando novamente com response_format={'type': 'json_object'}.",
                        flush=True,
                    )
                continue

            if _is_daily_quota_error(exc):
                raise
            if attempt >= max_retries or not _is_transient_error(exc):
                raise

            base = 3.0 if ("429" in err_lower or "rate" in err_lower) else 1.5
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


def evaluate_openai_compat(
    texts: Sequence[str],
    mode: Literal["zero_shot", "few_shot"] = "zero_shot",
    model_name: str | None = None,
    provider: str = "github_models",
    base_url: str | None = None,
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
    max_consecutive_errors: int = 8,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Avalia mensagens usando API compatível com OpenAI (GitHub Models, OpenAI, etc.)."""
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Modo inválido: '{mode}'. Use 'zero_shot' ou 'few_shot'.")
    if mode == "few_shot" and not few_shot_examples and few_shot_retriever is None:
        raise ValueError(
            "few_shot_examples ou few_shot_retriever deve ser fornecido quando mode='few_shot'."
        )

    resolved_key, resolved_base_url, resolved_model = resolve_openai_compat_config(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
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
    if not mock:
        if not resolved_key:
            env_var = OPENAI_COMPAT_PROVIDERS[provider]["env_var"]
            raise ValueError(
                f"Chave de API não configurada para '{provider}'. "
                f"Defina {env_var} / OPENAI_API_KEY ou passe api_key."
            )
        from openai import OpenAI

        client_kwargs: dict[str, Any] = {"api_key": resolved_key, "max_retries": 0}
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url
        if request_timeout_s is not None and request_timeout_s > 0:
            client_kwargs["timeout"] = float(request_timeout_s)
        client = OpenAI(**client_kwargs)

    iterator: Any = enumerate(texts)
    if not mock and show_progress:
        cached_hits = sum(
            1
            for i, t in enumerate(texts)
            if cached_records.get(i) is not None and cached_records[i].get("text") == t
        )
        print(
            f"[{provider} | {resolved_model} | {mode}] Cache hit: {cached_hits}/{len(texts)} | "
            f"Chamadas pendentes: {len(texts) - cached_hits}",
            flush=True,
        )
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(enumerate(texts), total=len(texts), desc=f"{resolved_model} [{mode}]")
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
                ) = _call_openai_compat_with_retry(
                    client=client,
                    model_name=resolved_model,
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    max_retries=max_retries,
                    use_cot=use_cot,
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
