"""Avaliação de SLM local (ex.: Qwen2.5-7B-Instruct em 4-bit) com lazy imports e cache JSONL."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
from pydantic import ValidationError

from src.data_loader import INTENT_LABELS
from src.prompting import (
    OUTPUT_COLUMNS,
    DynamicFewShotRetriever,
    IntentPrediction,
    IntentPredictionCoT,
    build_system_instruction,
    build_user_prompt,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def _extract_balanced_json_objects(text: str) -> list[str]:
    """Extrai substrings JSON balanceadas `{...}` respeitando strings e escapes."""
    candidates: list[str] = []
    depth = 0
    start_idx: int | None = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                candidates.append(text[start_idx : idx + 1])
                start_idx = None

    return candidates


def parse_slm_json_response(
    raw_text: str,
    use_cot: bool = False,
) -> IntentPrediction | IntentPredictionCoT:
    """Extrai e valida JSON estruturado da resposta textual de um SLM."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Resposta vazia do SLM; nenhum JSON encontrado.")

    schema = IntentPredictionCoT if use_cot else IntentPrediction
    stripped = raw_text.strip()

    candidates: list[str] = [stripped]
    for match in _FENCE_RE.findall(stripped):
        cleaned = match.strip()
        if cleaned:
            candidates.append(cleaned)
    candidates.extend(_extract_balanced_json_objects(stripped))

    last_error: Exception | None = None
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            return schema.model_validate_json(candidate)
        except (ValidationError, ValueError) as exc:
            last_error = exc

    raise ValueError(
        f"Falha ao validar JSON do SLM ({schema.__name__}): {last_error}"
    ) from last_error


def load_local_slm(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    load_in_4bit: bool = True,
    device_map: str | None = "auto",
) -> tuple[Any, Any, str]:
    """Carrega modelo SLM local com quantização 4-bit NF4 (CUDA) ou fallback CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    has_cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit and has_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map or "auto",
        )
        resolved_device = "cuda"
    elif has_cuda:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device_map or "auto",
        )
        resolved_device = "cuda"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        )
        model.to("cpu")
        resolved_device = "cpu"

    model.eval()
    return model, tokenizer, resolved_device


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


def _mock_predict_slm(
    idx: int,
    text: str,
    system_instruction: str,
    user_prompt: str,
    use_cot: bool = False,
) -> dict[str, Any]:
    """Gera predição determinística offline para testar o fluxo SLM sem GPU."""
    digest = hashlib.md5(text.encode("utf-8")).digest()
    pred_label = INTENT_LABELS[digest[0] % len(INTENT_LABELS)]
    prompt_words = len(system_instruction.split()) + len(user_prompt.split())
    prompt_tokens = max(24, int(prompt_words * 1.35))
    output_tokens = 28 if use_cot else 8
    reasoning = (
        f"Raciocínio simulado (SLM): termos indicam '{pred_label}'."
        if use_cot
        else None
    )
    return {
        "idx": idx,
        "text": text,
        "pred_label": pred_label,
        "reasoning": reasoning,
        "latency_ms": 180.0 + float(digest[1] % 60),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "status": "ok",
        "error": None,
    }


def _infer_slm_single(
    model: Any,
    tokenizer: Any,
    system_instruction: str,
    user_prompt: str,
    use_cot: bool,
    max_new_tokens: int,
    torch_module: Any,
    use_cuda_sync: bool,
) -> tuple[str, str | None, float, int, int, int]:
    """Executa geração em uma única mensagem no SLM local e faz parsing Pydantic."""
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_text = f"{system_instruction}\n\n{user_prompt}"

    inputs = tokenizer(prompt_text, return_tensors="pt")
    target_device = getattr(model, "device", None)
    if target_device is not None and str(target_device) != "meta":
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

    prompt_tokens = int(inputs["input_ids"].shape[-1])
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)

    if use_cuda_sync:
        torch_module.cuda.synchronize()
    start = time.perf_counter()
    with torch_module.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
        )
    if use_cuda_sync:
        torch_module.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000.0

    generated_ids = output_ids[0][prompt_tokens:]
    output_tokens = int(len(generated_ids))
    total_tokens = prompt_tokens + output_tokens

    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    parsed = parse_slm_json_response(raw_output, use_cot=use_cot)
    reasoning = getattr(parsed, "reasoning", None)
    return parsed.intent, reasoning, latency_ms, prompt_tokens, output_tokens, total_tokens


def evaluate_local_slm(
    texts: Sequence[str],
    model: Any = None,
    tokenizer: Any = None,
    mode: Literal["zero_shot", "few_shot"] = "zero_shot",
    few_shot_examples: Sequence[dict[str, str]] | None = None,
    few_shot_retriever: DynamicFewShotRetriever | None = None,
    dynamic_k: int = 9,
    prompt_version: Literal["v1", "v2"] = "v2",
    use_cot: bool = False,
    cache_path: str | Path | None = None,
    max_new_tokens: int = 192,
    warmup_runs: int = 1,
    mock: bool = False,
) -> pd.DataFrame:
    """Avalia uma lista de mensagens usando SLM local em 4-bit ou modo offline mock."""
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Modo inválido: '{mode}'. Use 'zero_shot' ou 'few_shot'.")
    if mode == "few_shot" and not few_shot_examples and few_shot_retriever is None:
        raise ValueError(
            "few_shot_examples ou few_shot_retriever deve ser fornecido quando mode='few_shot'."
        )
    if not mock and (model is None or tokenizer is None):
        raise ValueError("model e tokenizer devem ser fornecidos quando mock=False.")

    if not texts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    system_instruction = build_system_instruction(
        prompt_version=prompt_version,
        use_cot=use_cot,
    )
    resolved_cache_path = Path(cache_path) if cache_path is not None else None
    cached_records = _load_cache(resolved_cache_path) if resolved_cache_path else {}

    torch_module: Any = None
    use_cuda_sync = False
    if not mock:
        import torch

        torch_module = torch
        model_device = getattr(model, "device", None)
        use_cuda_sync = torch.cuda.is_available() and (
            model_device is None or str(model_device).startswith("cuda")
        )

        first_examples = None
        if mode == "few_shot":
            first_examples = (
                few_shot_retriever.retrieve(texts[0], k=dynamic_k)
                if few_shot_retriever is not None
                else few_shot_examples
            )
        warmup_prompt = build_user_prompt(
            texts[0],
            few_shot_examples=first_examples,
            use_cot=use_cot,
        )
        for _ in range(max(0, warmup_runs)):
            try:
                _infer_slm_single(
                    model=model,
                    tokenizer=tokenizer,
                    system_instruction=system_instruction,
                    user_prompt=warmup_prompt,
                    use_cot=use_cot,
                    max_new_tokens=max_new_tokens,
                    torch_module=torch_module,
                    use_cuda_sync=use_cuda_sync,
                )
            except Exception:  # noqa: BLE001
                break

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
            record = _mock_predict_slm(
                idx=idx,
                text=text,
                system_instruction=system_instruction,
                user_prompt=user_prompt,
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
                ) = _infer_slm_single(
                    model=model,
                    tokenizer=tokenizer,
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    use_cot=use_cot,
                    max_new_tokens=max_new_tokens,
                    torch_module=torch_module,
                    use_cuda_sync=use_cuda_sync,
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

        if resolved_cache_path is not None and record["status"] == "ok":
            _append_cache(resolved_cache_path, record)

        records.append(record)

    df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    return df.sort_values("idx").reset_index(drop=True)
