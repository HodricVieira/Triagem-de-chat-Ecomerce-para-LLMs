"""Testes unitários offline para o pipeline de comparação BERTimbau vs. Gemini."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.metrics import cohen_kappa_score

from src.data_loader import INTENT_LABELS, select_few_shot_examples
from src.llm_eval import OUTPUT_COLUMNS, evaluate_gemini
from src.metrics_and_cost import (
    build_comparison_table,
    build_confusion_matrix_df,
    compute_classification_metrics,
    compute_pairwise_cohen_kappa,
    project_monthly_costs,
    summarize_latency_and_tokens,
)


def _make_synthetic_train(n_per_class: int = 3) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for label in INTENT_LABELS:
        for i in range(n_per_class):
            texts.append(f"mensagem de treino {label} exemplo {i}")
            labels.append(label)
    return texts, labels


def test_select_few_shot_examples_stratified_and_deterministic() -> None:
    train_texts, train_labels = _make_synthetic_train(n_per_class=4)

    first = select_few_shot_examples(train_texts, train_labels, k_per_class=2, seed=42)
    second = select_few_shot_examples(train_texts, train_labels, k_per_class=2, seed=42)

    assert len(first) == len(INTENT_LABELS) * 2
    assert first == second
    assert {item["intent"] for item in first} == set(INTENT_LABELS)
    assert all(item["text"] in train_texts for item in first)


def test_select_few_shot_examples_validation_errors() -> None:
    train_texts, train_labels = _make_synthetic_train(n_per_class=1)

    with pytest.raises(ValueError, match="pelo menos 2"):
        select_few_shot_examples(train_texts, train_labels, k_per_class=2)

    with pytest.raises(ValueError, match="mesmo comprimento"):
        select_few_shot_examples(train_texts[:-1], train_labels, k_per_class=1)

    with pytest.raises(ValueError, match="maior ou igual a 1"):
        select_few_shot_examples(train_texts, train_labels, k_per_class=0)


def test_evaluate_gemini_mock_tokens_and_cache_reuse(tmp_path: Path) -> None:
    train_texts, train_labels = _make_synthetic_train(n_per_class=2)
    few_shot_examples = select_few_shot_examples(train_texts, train_labels, k_per_class=1, seed=7)
    test_texts = [
        "bom dia gostaria de saber o preco",
        "quero cancelar meu plano agora",
        "obrigado pelo otimo atendimento",
    ]

    zs_cache = tmp_path / "zs_cache.jsonl"
    df_zs = evaluate_gemini(
        test_texts,
        mode="zero_shot",
        cache_path=zs_cache,
        mock=True,
    )
    df_fs = evaluate_gemini(
        test_texts,
        mode="few_shot",
        few_shot_examples=few_shot_examples,
        cache_path=tmp_path / "fs_cache.jsonl",
        mock=True,
    )

    assert list(df_zs.columns) == OUTPUT_COLUMNS
    assert len(df_zs) == len(test_texts)
    assert set(df_zs["pred_label"]).issubset(set(INTENT_LABELS))
    assert (df_zs["status"] == "ok").all()
    assert df_fs["prompt_tokens"].mean() > df_zs["prompt_tokens"].mean()

    # Garante que uma segunda execução reutiliza o cache sem duplicar linhas no JSONL
    lines_before = zs_cache.read_text(encoding="utf-8").splitlines()
    assert len(lines_before) == len(test_texts)

    # Marca um registro no cache com rótulo específico para comprovar reuso real
    modified_first = json.loads(lines_before[0])
    modified_first["pred_label"] = "elogio"
    zs_cache.write_text(
        "\n".join([json.dumps(modified_first, ensure_ascii=False), *lines_before[1:]]) + "\n",
        encoding="utf-8",
    )

    df_zs_cached = evaluate_gemini(
        test_texts,
        mode="zero_shot",
        cache_path=zs_cache,
        mock=True,
    )
    lines_after = zs_cache.read_text(encoding="utf-8").splitlines()
    assert len(lines_after) == len(test_texts)
    assert df_zs_cached.loc[0, "pred_label"] == "elogio"


def test_evaluate_gemini_requires_examples_for_few_shot() -> None:
    with pytest.raises(ValueError, match="few_shot_examples"):
        evaluate_gemini(["oi"], mode="few_shot", mock=True)


def test_metrics_and_comparison_table() -> None:
    y_true = list(INTENT_LABELS)
    y_pred = list(INTENT_LABELS)
    y_pred[0] = "reclamacao"  # 8/9 corretas

    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(8 / 9)
    assert metrics["cohen_kappa"] == pytest.approx(cohen_kappa_score(y_true, y_pred))
    assert metrics["num_invalid_predictions"] == 0
    assert len(metrics["confusion_matrix"]) == len(INTENT_LABELS)
    assert metrics["confusion_matrix"][0][INTENT_LABELS.index("reclamacao")] == 1

    import pandas as pd

    df_bert = pd.DataFrame(
        {
            "idx": range(len(y_true)),
            "text": ["msg"] * len(y_true),
            "pred_label": y_pred,
            "confidence": [0.95] * len(y_true),
            "latency_ms": [12.0] * len(y_true),
        }
    )
    bert_stats = summarize_latency_and_tokens(df_bert)
    assert bert_stats["latency_mean_ms"] == pytest.approx(12.0)
    assert bert_stats["avg_prompt_tokens"] == 0.0

    table = build_comparison_table(
        {"BERTimbau (Fine-tuned)": {"metrics": metrics, "stats": bert_stats}}
    )
    expected_cols = [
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
    assert list(table.columns) == expected_cols
    assert table.loc[0, "Accuracy"] == pytest.approx(round(8 / 9, 4))
    assert table.loc[0, "Cohen's Kappa"] == pytest.approx(round(metrics["cohen_kappa"], 4))


def test_cohen_kappa_penalizes_errors_and_pairwise_matrix() -> None:
    y_true = list(INTENT_LABELS)
    y_pred_perfect = list(INTENT_LABELS)
    y_pred_with_error: list[str | None] = list(INTENT_LABELS)
    y_pred_with_error[0] = None

    perfect_metrics = compute_classification_metrics(y_true, y_pred_perfect)
    assert perfect_metrics["cohen_kappa"] == pytest.approx(1.0)
    assert perfect_metrics["num_invalid_predictions"] == 0

    err_metrics = compute_classification_metrics(y_true, y_pred_with_error)
    assert err_metrics["num_invalid_predictions"] == 1
    assert err_metrics["cohen_kappa"] < 1.0
    assert err_metrics["cohen_kappa"] == pytest.approx(
        cohen_kappa_score(y_true, ["__erro__", *y_true[1:]])
    )

    degenerate = compute_classification_metrics(["compra", "compra"], ["compra", "compra"])
    assert degenerate["cohen_kappa"] == 0.0

    pairwise = compute_pairwise_cohen_kappa(
        {
            "Real": y_true,
            "Modelo A": y_pred_perfect,
            "Modelo B": y_pred_with_error,
        }
    )
    assert list(pairwise.index) == ["Real", "Modelo A", "Modelo B"]
    assert list(pairwise.columns) == ["Real", "Modelo A", "Modelo B"]
    assert pairwise.loc["Real", "Real"] == pytest.approx(1.0)
    assert pairwise.loc["Real", "Modelo A"] == pytest.approx(1.0)
    assert pairwise.loc["Real", "Modelo B"] == pytest.approx(
        round(err_metrics["cohen_kappa"], 4)
    )
    assert pairwise.loc["Real", "Modelo B"] == pairwise.loc["Modelo B", "Real"]

    with pytest.raises(ValueError, match="mesmo comprimento"):
        compute_pairwise_cohen_kappa({"A": ["compra"], "B": ["compra", "elogio"]})


def test_build_confusion_matrix_df() -> None:
    y_true = list(INTENT_LABELS[:3])
    y_pred = [INTENT_LABELS[0], INTENT_LABELS[2], INTENT_LABELS[2]]
    metrics = compute_classification_metrics(y_true, y_pred)

    cm_df = build_confusion_matrix_df(metrics["confusion_matrix"])
    assert cm_df.shape == (len(INTENT_LABELS), len(INTENT_LABELS))
    assert cm_df.index.name == "Real"
    assert cm_df.columns.name == "Predito"
    assert list(cm_df.index) == list(INTENT_LABELS)
    assert list(cm_df.columns) == list(INTENT_LABELS)
    assert cm_df.loc[INTENT_LABELS[0], INTENT_LABELS[0]] == 1
    assert cm_df.loc[INTENT_LABELS[1], INTENT_LABELS[2]] == 1

    cm_norm = build_confusion_matrix_df(metrics["confusion_matrix"], normalize=True)
    assert cm_norm.loc[INTENT_LABELS[0]].sum() == pytest.approx(1.0)
    assert cm_norm.loc[INTENT_LABELS[1]].sum() == pytest.approx(1.0)
    assert cm_norm.loc[INTENT_LABELS[3]].sum() == pytest.approx(0.0)
    assert not cm_norm.isna().any().any()

    with pytest.raises(ValueError, match="formato"):
        build_confusion_matrix_df([[1, 0], [0, 1]])


def test_project_monthly_costs_and_breakeven() -> None:
    # 500 input tokens * $0.10/1M + 10 output tokens * $0.40/1M = $0.000054/msg
    df_cost, breakeven = project_monthly_costs(
        avg_prompt_tokens=500.0,
        avg_output_tokens=10.0,
        input_price_per_1m=0.10,
        output_price_per_1m=0.40,
        volumes=(100_000, 1_000_000),
        local_hosting_scenarios={"Local": 0.0, "VPS": 10.0},
    )

    assert df_cost.loc[0, "custo_por_msg_usd"] == pytest.approx(0.000054)
    assert df_cost.loc[0, "api_custo_mensal_usd"] == pytest.approx(5.4)
    assert df_cost.loc[1, "api_custo_mensal_usd"] == pytest.approx(54.0)
    # Em 1M msgs: API=$54 vs VPS=$10 -> economia = (54-10)/54 * 100 = 81.48%
    assert df_cost.loc[1, "Economia vs VPS (%)"] == pytest.approx(81.48, abs=0.01)
    assert breakeven["Local"] == 0.0
    assert breakeven["VPS"] == pytest.approx(10.0 / 0.000054)

    _, breakeven_zero = project_monthly_costs(
        avg_prompt_tokens=0.0,
        avg_output_tokens=0.0,
        volumes=(1_000,),
        local_hosting_scenarios={"VPS": 10.0},
    )
    assert breakeven_zero["VPS"] is None


def test_notebook_json_and_python_syntax_valid() -> None:
    nb_path = REPO_ROOT / "Comparacao_BERTimbau_vs_LLM.ipynb"
    assert nb_path.exists()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            compile(code, f"Comparacao_BERTimbau_vs_LLM.ipynb:cell_{idx}", "exec")


def test_prompting_v1_vs_v2_cot_and_llm_eval_reexports() -> None:
    from src import llm_eval
    from src.prompting import (
        INTENT_DESCRIPTIONS_V2,
        IntentPrediction,
        IntentPredictionCoT,
        build_system_instruction,
        build_user_prompt,
    )

    assert list(IntentPredictionCoT.model_fields.keys()) == ["reasoning", "intent"]
    assert set(INTENT_DESCRIPTIONS_V2.keys()) == set(INTENT_LABELS)

    sys_v1 = build_system_instruction(prompt_version="v1", use_cot=False)
    sys_v2_cot = build_system_instruction(prompt_version="v2", use_cot=True)
    assert "Regras explícitas de desempate" not in sys_v1
    assert "Regras explícitas de desempate" in sys_v2_cot
    assert "reclamacao vs suporte_tecnico" in sys_v2_cot
    assert '"reasoning"' in sys_v2_cot

    with pytest.raises(ValueError, match="prompt_version"):
        build_system_instruction(prompt_version="v3")  # type: ignore[arg-type]

    usr_plain = build_user_prompt("oi tudo bem")
    usr_cot = build_user_prompt(
        "quero cancelar",
        few_shot_examples=[{"text": "cancele meu pedido", "intent": "cancelamento"}],
        use_cot=True,
    )
    assert '"reasoning"' not in usr_plain
    assert '"reasoning"' in usr_cot
    assert "cancele meu pedido" in usr_cot

    # Retrocompatibilidade de reexportação em src.llm_eval
    assert llm_eval.IntentPrediction is IntentPrediction
    assert llm_eval.IntentPredictionCoT is IntentPredictionCoT
    assert llm_eval.build_system_instruction is build_system_instruction
    assert llm_eval.build_user_prompt is build_user_prompt


def test_dynamic_few_shot_retriever_train_only_and_validation() -> None:
    from src.prompting import DynamicFewShotRetriever

    train_texts = [
        "quero cancelar meu pedido urgente",
        "cancele minha assinatura hoje",
        "qual o preco dessa camisa azul",
        "tem estoque desse tenis tamanho 40",
        "meu aplicativo travou no login erro 500",
        "nao consigo configurar minha conta no app",
    ]
    train_labels = [
        "cancelamento",
        "cancelamento",
        "duvida_produto",
        "duvida_produto",
        "suporte_tecnico",
        "suporte_tecnico",
    ]
    test_only_text = "texto exclusivo do conjunto de teste isolado"

    retriever = DynamicFewShotRetriever(train_texts, train_labels)
    results = retriever.retrieve("preciso cancelar o pedido agora", k=2)
    assert len(results) == 2
    assert all(item["text"] in train_texts for item in results)
    assert all(item["text"] != test_only_text for item in results)
    assert results[0]["intent"] == "cancelamento"

    with pytest.raises(ValueError, match="mesmo comprimento"):
        DynamicFewShotRetriever(train_texts[:-1], train_labels)
    with pytest.raises(ValueError, match="vazio"):
        DynamicFewShotRetriever([], [])
    with pytest.raises(ValueError, match="maior ou igual a 1"):
        retriever.retrieve("oi", k=0)


def test_classical_eval_logreg_and_linear_svc() -> None:
    from src.classical_eval import train_and_evaluate_classical_model

    train_texts, train_labels = _make_synthetic_train(n_per_class=4)
    test_texts = [
        "mensagem de treino compra exemplo 0",
        "mensagem de treino cancelamento exemplo 1",
        "mensagem de treino elogio exemplo 2",
    ]
    y_test = ["compra", "cancelamento", "elogio"]

    for model_type in ("logreg", "linear_svc"):
        df_res, train_time_s = train_and_evaluate_classical_model(
            train_texts=train_texts,
            train_labels=train_labels,
            test_texts=test_texts,
            model_type=model_type,
            seed=42,
            warmup_runs=2,
        )
        assert train_time_s >= 0.0
        assert df_res.attrs["train_time_s"] == pytest.approx(train_time_s)
        assert list(df_res.columns) == ["idx", "text", "pred_label", "confidence", "latency_ms"]
        assert len(df_res) == len(test_texts)
        assert set(df_res["pred_label"]).issubset(set(INTENT_LABELS))
        assert ((df_res["confidence"] >= 0.0) & (df_res["confidence"] <= 1.0)).all()
        assert (df_res["latency_ms"] >= 0.0).all()

        metrics = compute_classification_metrics(y_test, df_res["pred_label"].tolist())
        stats = summarize_latency_and_tokens(df_res)
        assert metrics["accuracy"] >= 0.0
        assert stats["avg_prompt_tokens"] == 0.0

    df_empty, empty_train_s = train_and_evaluate_classical_model(
        train_texts=train_texts,
        train_labels=train_labels,
        test_texts=[],
        model_type="logreg",
    )
    assert empty_train_s >= 0.0
    assert df_empty.empty

    with pytest.raises(ValueError, match="model_type"):
        train_and_evaluate_classical_model(
            train_texts, train_labels, test_texts, model_type="rf"  # type: ignore[arg-type]
        )


def test_slm_parse_json_response_and_lazy_imports() -> None:
    from src.slm_eval import parse_slm_json_response

    for heavy_pkg in ("torch", "transformers", "bitsandbytes"):
        assert heavy_pkg not in sys.modules

    plain = parse_slm_json_response('{"intent": "compra"}', use_cot=False)
    assert plain.intent == "compra"

    fenced = parse_slm_json_response(
        'Aqui está a análise:\n```json\n{"reasoning": "Cliente quer comprar.", "intent": "compra"}\n```',
        use_cot=True,
    )
    assert fenced.intent == "compra"
    assert fenced.reasoning == "Cliente quer comprar."

    prose_with_braces = parse_slm_json_response(
        'Resultado final: {"reasoning": "Uso de {chaves} no texto indica defeito.", "intent": "reclamacao"} fim.',
        use_cot=True,
    )
    assert prose_with_braces.intent == "reclamacao"

    with pytest.raises(ValueError):
        parse_slm_json_response("", use_cot=False)
    with pytest.raises(ValueError):
        parse_slm_json_response('{"intent": "classe_inexistente"}', use_cot=False)
    with pytest.raises(ValueError):
        parse_slm_json_response('{"intent": "compra"}', use_cot=True)


def test_evaluate_local_slm_mock_cot_dynamic_cache_and_retry(tmp_path: Path) -> None:
    from src.prompting import DynamicFewShotRetriever
    from src.slm_eval import evaluate_local_slm

    train_texts, train_labels = _make_synthetic_train(n_per_class=2)
    retriever = DynamicFewShotRetriever(train_texts, train_labels)
    test_texts = ["quero cancelar minha compra", "oi bom dia"]

    slm_cache = tmp_path / "slm_cache.jsonl"
    df_zs = evaluate_local_slm(
        test_texts,
        mode="zero_shot",
        prompt_version="v2",
        use_cot=False,
        cache_path=slm_cache,
        mock=True,
    )
    df_fs_cot = evaluate_local_slm(
        test_texts,
        mode="few_shot",
        few_shot_retriever=retriever,
        dynamic_k=4,
        prompt_version="v2",
        use_cot=True,
        cache_path=tmp_path / "slm_fs_cot.jsonl",
        mock=True,
    )

    assert list(df_zs.columns) == OUTPUT_COLUMNS
    assert df_zs["reasoning"].isna().all()
    assert df_fs_cot["reasoning"].notna().all()
    assert df_fs_cot["output_tokens"].mean() > df_zs["output_tokens"].mean()
    assert df_fs_cot["prompt_tokens"].mean() > df_zs["prompt_tokens"].mean()

    # Garante reprocessamento automático de registros com status != "ok"
    slm_cache.write_text(
        json.dumps(
            {
                "idx": 0,
                "text": test_texts[0],
                "pred_label": None,
                "reasoning": None,
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "status": "error",
                "error": "transient error",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    df_retried = evaluate_local_slm(
        test_texts,
        mode="zero_shot",
        cache_path=slm_cache,
        mock=True,
    )
    assert (df_retried["status"] == "ok").all()
    assert set(df_retried["pred_label"]).issubset(set(INTENT_LABELS))

    for heavy_pkg in ("torch", "transformers", "bitsandbytes"):
        assert heavy_pkg not in sys.modules

    with pytest.raises(ValueError, match="few_shot_examples"):
        evaluate_local_slm(["oi"], mode="few_shot", mock=True)
    with pytest.raises(ValueError, match="model e tokenizer"):
        evaluate_local_slm(["oi"], mode="zero_shot", mock=False)


def test_evaluate_gemini_v2_cot_dynamic_few_shot_and_status_retry_mock(
    tmp_path: Path,
) -> None:
    from src.prompting import DynamicFewShotRetriever

    train_texts, train_labels = _make_synthetic_train(n_per_class=2)
    retriever = DynamicFewShotRetriever(train_texts, train_labels)
    test_texts = ["qual o valor do produto?", "o app deu erro ao entrar"]

    cache_file = tmp_path / "gemini_v2_cot.jsonl"
    # Simula cache com registro antigo sem "reasoning" + registro com status="error"
    cache_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "idx": 0,
                        "text": test_texts[0],
                        "pred_label": "duvida_produto",
                        "latency_ms": 100.0,
                        "prompt_tokens": 50,
                        "output_tokens": 8,
                        "total_tokens": 58,
                        "status": "ok",
                        "error": None,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "idx": 1,
                        "text": test_texts[1],
                        "pred_label": None,
                        "reasoning": None,
                        "latency_ms": 0.0,
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "status": "error",
                        "error": "429 rate limit",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = evaluate_gemini(
        test_texts,
        mode="few_shot",
        prompt_version="v2",
        use_cot=True,
        few_shot_retriever=retriever,
        dynamic_k=5,
        cache_path=cache_file,
        mock=True,
    )
    assert list(df.columns) == OUTPUT_COLUMNS
    assert df.loc[0, "pred_label"] == "duvida_produto"
    import pandas as pd

    assert pd.isna(df.loc[0, "reasoning"])
    assert df.loc[1, "status"] == "ok"
    assert isinstance(df.loc[1, "reasoning"], str) and df.loc[1, "reasoning"]
    assert df.loc[1, "output_tokens"] > 8


def test_build_multi_model_cost_comparison() -> None:
    from src.metrics_and_cost import (
        DEFAULT_API_PRICING_PER_1M,
        build_multi_model_cost_comparison,
    )

    assert "gemini-3.5-flash" in DEFAULT_API_PRICING_PER_1M
    assert "gpt-4o-mini" in DEFAULT_API_PRICING_PER_1M
    assert "openai/gpt-4o-mini" in DEFAULT_API_PRICING_PER_1M
    specs = {
        "Gemini Lite ZS": {
            "model_name": "gemini-3.1-flash-lite-preview",
            "avg_prompt_tokens": 400.0,
            "avg_output_tokens": 10.0,
            "input_price_per_1m": 0.10,
            "output_price_per_1m": 0.40,
        },
        "Gemini 3.5 Flash FS+CoT": {
            "model_name": "gemini-3.5-flash",
            "avg_prompt_tokens": 900.0,
            "avg_output_tokens": 35.0,
            "input_price_per_1m": 0.30,
            "output_price_per_1m": 2.50,
        },
    }
    df_costs, df_breakeven = build_multi_model_cost_comparison(
        model_cost_specs=specs,
        volumes=(10_000, 100_000),
        local_hosting_scenarios={"VPS": 10.0, "Dedicada": 40.0},
    )
    assert len(df_costs) == 4
    assert len(df_breakeven) == 2
    lite_100k = df_costs[
        (df_costs["model"] == "Gemini Lite ZS") & (df_costs["volume_mensal"] == 100_000)
    ]["api_custo_mensal_usd"].iloc[0]
    strong_100k = df_costs[
        (df_costs["model"] == "Gemini 3.5 Flash FS+CoT")
        & (df_costs["volume_mensal"] == 100_000)
    ]["api_custo_mensal_usd"].iloc[0]
    assert strong_100k > lite_100k
    assert (
        df_breakeven.loc[df_breakeven["model"] == "Gemini 3.5 Flash FS+CoT", "VPS"].iloc[0]
        < df_breakeven.loc[df_breakeven["model"] == "Gemini Lite ZS", "VPS"].iloc[0]
    )

    empty_costs, empty_be = build_multi_model_cost_comparison({})
    assert empty_costs.empty
    assert empty_be.empty


def test_notebook_r6_r7_compliance() -> None:
    import re

    nb_path = REPO_ROOT / "Comparacao_BERTimbau_vs_LLM.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_sources = "\n".join("".join(cell["source"]) for cell in nb["cells"])

    required_tokens = [
        "RUN_CLASSICAL_BASELINES",
        "RUN_LOCAL_SLM",
        "SLM_MODEL_NAME",
        "SLM_LOAD_IN_4BIT",
        "GEMINI_LITE_MODEL",
        "GEMINI_STRONG_MODEL",
        "RUN_GEMINI_STRONG",
        "RUN_VALIDATION_CALIBRATION",
        "PROMPT_VERSION",
        "USE_COT",
        "FEW_SHOT_STRATEGY",
        "K_PER_CLASS = 3",
        "DYNAMIC_K = 9",
        "DynamicFewShotRetriever",
        "torch.cuda.empty_cache()",
        "gc.collect()",
        "cache_{slug}_{mode}_{tag}.jsonl",
        "build_multi_model_cost_comparison",
    ]
    for token in required_tokens:
        assert token in all_sources, f"Token obrigatório ausente no notebook: {token}"

    windows_path_pattern = re.compile(r"[A-Za-z]:\\\\")
    for idx, cell in enumerate(nb["cells"]):
        cell_text = "".join(cell["source"])
        assert not windows_path_pattern.search(cell_text), (
            f"Caminho absoluto Windows encontrado na célula {idx}"
        )


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch, fake_client_cls: type) -> dict[str, Any]:
    import types as py_types

    captured: dict[str, Any] = {"clients": []}

    class FakeHttpOptions:
        def __init__(self, timeout: int | None = None) -> None:
            self.timeout = timeout

    class FakeThinkingConfig:
        def __init__(self, thinking_budget: int | None = None) -> None:
            self.thinking_budget = thinking_budget

    class FakeGenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_types = py_types.ModuleType("google.genai.types")
    fake_types.HttpOptions = FakeHttpOptions  # type: ignore[attr-defined]
    fake_types.ThinkingConfig = FakeThinkingConfig  # type: ignore[attr-defined]
    fake_types.GenerateContentConfig = FakeGenerateContentConfig  # type: ignore[attr-defined]

    def _client_factory(**kwargs: Any) -> Any:
        instance = fake_client_cls(**kwargs)
        captured["clients"].append({"kwargs": kwargs, "instance": instance})
        return instance

    fake_genai = py_types.ModuleType("google.genai")
    fake_genai.Client = _client_factory  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]

    fake_google = py_types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    return captured


def test_gemini_fail_fast_on_consecutive_errors_and_daily_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.llm_eval as llm_eval_mod

    monkeypatch.setattr(llm_eval_mod.time, "sleep", lambda *_args, **_kwargs: None)

    call_counts = {"count": 0}

    class FakeModels429:
        def generate_content(self, **_kwargs: Any) -> Any:
            call_counts["count"] += 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED rate limit exceeded")

    class FakeClient429:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = FakeModels429()

    _install_fake_genai(monkeypatch, FakeClient429)

    texts = ["msg 0", "msg 1", "msg 2", "msg 3", "msg 4"]
    cache_path = tmp_path / "fail_fast.jsonl"
    cache_path.write_text(
        json.dumps(
            {
                "idx": 0,
                "text": texts[0],
                "pred_label": "compra",
                "reasoning": None,
                "latency_ms": 50.0,
                "prompt_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "status": "ok",
                "error": None,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    df = evaluate_gemini(
        texts,
        mode="zero_shot",
        api_key="fake-key",
        cache_path=cache_path,
        max_retries=0,
        max_consecutive_errors=2,
        show_progress=False,
        mock=False,
    )
    assert call_counts["count"] == 2
    assert df.loc[0, "status"] == "ok"
    assert df.loc[0, "pred_label"] == "compra"
    assert (df.loc[1:4, "status"] == "error").all()
    assert "Abortado" in str(df.loc[3, "error"])
    assert "Abortado" in str(df.loc[4, "error"])

    # Testa erro de cota diária: não deve fazer retry e aborta imediatamente
    daily_calls = {"count": 0}

    class FakeModelsDaily:
        def generate_content(self, **_kwargs: Any) -> Any:
            daily_calls["count"] += 1
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"
            )

    class FakeClientDaily:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = FakeModelsDaily()

    _install_fake_genai(monkeypatch, FakeClientDaily)

    df_daily = evaluate_gemini(
        ["a", "b", "c"],
        mode="zero_shot",
        api_key="fake-key",
        max_retries=4,
        max_consecutive_errors=8,
        show_progress=False,
        mock=False,
    )
    assert daily_calls["count"] == 1
    assert (df_daily["status"] == "error").all()
    assert "cota diária" in str(df_daily.loc[1, "error"])


def test_gemini_thinking_budget_timeout_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.llm_eval as llm_eval_mod

    sleep_calls: list[float] = []
    monkeypatch.setattr(
        llm_eval_mod.time, "sleep", lambda seconds: sleep_calls.append(seconds)
    )

    observed_configs: list[dict[str, Any]] = []

    class FakeUsage:
        prompt_token_count = 40
        candidates_token_count = 12
        total_token_count = 52

    class FakeResponse:
        text = '{"intent": "compra"}'
        usage_metadata = FakeUsage()

    class FakeModelsFallback:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs: Any) -> Any:
            self.calls += 1
            cfg_kwargs = dict(kwargs["config"].kwargs)
            observed_configs.append(cfg_kwargs)
            if self.calls == 1:
                raise RuntimeError("thinking_budget is not supported for this model")
            return FakeResponse()

    class FakeClientFallback:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = FakeModelsFallback()

    captured = _install_fake_genai(monkeypatch, FakeClientFallback)

    df = evaluate_gemini(
        ["quero comprar agora"],
        mode="zero_shot",
        api_key="fake-key",
        cache_path=tmp_path / "fallback.jsonl",
        request_timeout_s=45.0,
        thinking_budget=0,
        max_retries=2,
        show_progress=False,
        mock=False,
    )

    assert len(captured["clients"]) == 1
    http_opts = captured["clients"][0]["kwargs"]["http_options"]
    assert http_opts.timeout == 45000

    assert len(observed_configs) == 2
    assert observed_configs[0]["thinking_config"].thinking_budget == 0
    assert "thinking_config" not in observed_configs[1]
    assert sleep_calls == []
    assert df.loc[0, "status"] == "ok"
    assert df.loc[0, "pred_label"] == "compra"


def test_openai_compat_mock_cot_dynamic_cache_and_lazy_import(tmp_path: Path) -> None:
    from src.openai_compat_eval import evaluate_openai_compat
    from src.prompting import DynamicFewShotRetriever

    assert "openai" not in sys.modules

    train_texts, train_labels = _make_synthetic_train(n_per_class=2)
    retriever = DynamicFewShotRetriever(train_texts, train_labels)
    test_texts = ["quero comprar um curso online", "oi tudo bem"]

    zs_cache = tmp_path / "oai_zs.jsonl"
    df_zs = evaluate_openai_compat(
        test_texts,
        mode="zero_shot",
        provider="github_models",
        prompt_version="v2",
        use_cot=False,
        cache_path=zs_cache,
        mock=True,
    )
    df_fs = evaluate_openai_compat(
        test_texts,
        mode="few_shot",
        provider="github_models",
        few_shot_retriever=retriever,
        dynamic_k=4,
        prompt_version="v2",
        use_cot=True,
        cache_path=tmp_path / "oai_fs_cot.jsonl",
        mock=True,
    )

    assert "openai" not in sys.modules
    assert list(df_zs.columns) == OUTPUT_COLUMNS
    assert df_zs["reasoning"].isna().all()
    assert df_fs["reasoning"].notna().all()
    assert df_fs["prompt_tokens"].mean() > df_zs["prompt_tokens"].mean()
    assert df_fs["output_tokens"].mean() > df_zs["output_tokens"].mean()

    # Reprocessa entradas com status="error" e preserva entradas "ok"
    zs_cache.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "idx": 0,
                        "text": test_texts[0],
                        "pred_label": "compra",
                        "latency_ms": 80.0,
                        "prompt_tokens": 45,
                        "output_tokens": 8,
                        "total_tokens": 53,
                        "status": "ok",
                        "error": None,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "idx": 1,
                        "text": test_texts[1],
                        "pred_label": None,
                        "reasoning": None,
                        "latency_ms": 0.0,
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "status": "error",
                        "error": "429 rate limit",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df_retried = evaluate_openai_compat(
        test_texts,
        mode="zero_shot",
        cache_path=zs_cache,
        mock=True,
    )
    assert df_retried.loc[0, "pred_label"] == "compra"
    assert df_retried.loc[1, "status"] == "ok"
    assert set(df_retried["pred_label"]).issubset(set(INTENT_LABELS))
    assert "openai" not in sys.modules


def _install_fake_openai(
    monkeypatch: pytest.MonkeyPatch, fake_completions_cls: type
) -> dict[str, Any]:
    import types as py_types

    captured: dict[str, Any] = {"clients": []}

    class FakeChat:
        def __init__(self, completions: Any) -> None:
            self.completions = completions

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            completions = fake_completions_cls()
            self.chat = FakeChat(completions)
            captured["clients"].append({"kwargs": kwargs, "completions": completions})

    fake_openai_mod = py_types.ModuleType("openai")
    fake_openai_mod.OpenAI = FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai_mod)
    return captured


def test_openai_compat_provider_resolution_schema_fallback_and_fail_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.openai_compat_eval as oai_eval_mod
    from src.openai_compat_eval import (
        evaluate_openai_compat,
        resolve_openai_compat_config,
    )

    monkeypatch.setattr(
        oai_eval_mod.time, "sleep", lambda *_args, **_kwargs: None
    )

    key, base_url, model_name = resolve_openai_compat_config(
        provider="github_models",
        api_key="ghp_test_token",
    )
    assert key == "ghp_test_token"
    assert base_url == "https://models.github.ai/inference"
    assert model_name == "openai/gpt-4o-mini"

    with pytest.raises(ValueError, match="Provedor inválido"):
        resolve_openai_compat_config(provider="desconhecido")

    # 1. Testa fallback json_schema -> json_object sem dormir e parâmetros do cliente OpenAI
    observed_calls: list[dict[str, Any]] = []
    sleep_calls: list[float] = []
    monkeypatch.setattr(
        oai_eval_mod.time, "sleep", lambda seconds: sleep_calls.append(seconds)
    )

    class FakeMessage:
        content = '{"intent": "compra"}'

    class FakeChoice:
        message = FakeMessage()

    class FakeUsage:
        prompt_tokens = 120
        completion_tokens = 9
        total_tokens = 129

    class FakeCompletionResponse:
        choices = [FakeChoice()]
        usage = FakeUsage()

    class FakeCompletionsFallback:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs: Any) -> Any:
            self.calls += 1
            observed_calls.append(dict(kwargs))
            if self.calls == 1:
                raise RuntimeError("json_schema response_format is not supported")
            return FakeCompletionResponse()

    captured = _install_fake_openai(monkeypatch, FakeCompletionsFallback)

    df_ok = evaluate_openai_compat(
        ["quero comprar agora"],
        mode="zero_shot",
        provider="github_models",
        api_key="ghp_test_token",
        cache_path=tmp_path / "oai_fallback.jsonl",
        request_timeout_s=45.0,
        max_retries=2,
        show_progress=False,
        mock=False,
    )
    assert len(captured["clients"]) == 1
    client_kwargs = captured["clients"][0]["kwargs"]
    assert client_kwargs["base_url"] == "https://models.github.ai/inference"
    assert client_kwargs["timeout"] == 45.0
    assert client_kwargs["max_retries"] == 0

    assert len(observed_calls) == 2
    assert observed_calls[0]["response_format"]["type"] == "json_schema"
    assert observed_calls[1]["response_format"] == {"type": "json_object"}
    assert sleep_calls == []
    assert df_ok.loc[0, "status"] == "ok"
    assert df_ok.loc[0, "pred_label"] == "compra"
    assert df_ok.loc[0, "prompt_tokens"] == 120
    assert df_ok.loc[0, "output_tokens"] == 9

    # 2. Testa fail-fast com erros consecutivos preservando cache
    consec_calls = {"count": 0}

    class FakeCompletions429:
        def create(self, **_kwargs: Any) -> Any:
            consec_calls["count"] += 1
            raise RuntimeError("429 rate limit exceeded")

    _install_fake_openai(monkeypatch, FakeCompletions429)

    texts = ["msg 0", "msg 1", "msg 2", "msg 3"]
    ff_cache = tmp_path / "oai_ff.jsonl"
    ff_cache.write_text(
        json.dumps(
            {
                "idx": 0,
                "text": texts[0],
                "pred_label": "saudacao",
                "reasoning": None,
                "latency_ms": 40.0,
                "prompt_tokens": 20,
                "output_tokens": 5,
                "total_tokens": 25,
                "status": "ok",
                "error": None,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    df_ff = evaluate_openai_compat(
        texts,
        mode="zero_shot",
        provider="github_models",
        api_key="ghp_test_token",
        cache_path=ff_cache,
        max_retries=0,
        max_consecutive_errors=2,
        show_progress=False,
        mock=False,
    )
    assert consec_calls["count"] == 2
    assert df_ff.loc[0, "status"] == "ok"
    assert df_ff.loc[0, "pred_label"] == "saudacao"
    assert (df_ff.loc[1:3, "status"] == "error").all()
    assert "Abortado" in str(df_ff.loc[3, "error"])

    # 3. Testa abort imediato em insufficient_quota / cota diária
    quota_calls = {"count": 0}

    class FakeCompletionsQuota:
        def create(self, **_kwargs: Any) -> Any:
            quota_calls["count"] += 1
            raise RuntimeError("429 insufficient_quota: daily limit reached")

    _install_fake_openai(monkeypatch, FakeCompletionsQuota)

    df_quota = evaluate_openai_compat(
        ["a", "b", "c"],
        mode="zero_shot",
        provider="openai",
        api_key="sk-test",
        max_retries=4,
        max_consecutive_errors=8,
        show_progress=False,
        mock=False,
    )
    assert quota_calls["count"] == 1
    assert (df_quota["status"] == "error").all()
    assert "cota diária" in str(df_quota.loc[1, "error"])

    # 4. Testa erro claro quando o endpoint retorna string pura (ex.: "OK")
    class FakeCompletionsRawStr:
        def create(self, **_kwargs: Any) -> Any:
            return "OK"

    _install_fake_openai(monkeypatch, FakeCompletionsRawStr)

    df_raw_str = evaluate_openai_compat(
        ["oi"],
        mode="zero_shot",
        provider="github_models",
        api_key="ghp_test_token",
        max_retries=0,
        show_progress=False,
        mock=False,
    )
    assert df_raw_str.loc[0, "status"] == "error"
    assert "texto puro" in str(df_raw_str.loc[0, "error"])


def test_openrouter_decisions_payload_parser_and_mock_cache(tmp_path: Path) -> None:
    from src.openrouter_decisions_eval import (
        build_decision_payload,
        evaluate_openrouter_decisions,
        parse_openrouter_decision_response,
    )
    from src.prompting import DynamicFewShotRetriever

    p_v1 = build_decision_payload("oi quero cancelar", prompt_version="v1")
    p_v2 = build_decision_payload(
        "oi quero cancelar",
        prompt_version="v2",
        few_shot_examples=[{"text": "cancele meu pedido", "intent": "cancelamento"}],
    )
    assert set(p_v1["questions"]["intent"]["criteria"].keys()) == set(INTENT_LABELS)
    assert p_v1["questions"]["intent"]["type"] == "choice"
    assert "Regras explícitas de desempate" not in p_v1["questions"]["intent"]["instructions"]
    assert "Regras explícitas de desempate" in p_v2["questions"]["intent"]["instructions"]
    assert "cancele meu pedido" in p_v2["state"]

    with pytest.raises(ValueError, match="prompt_version"):
        build_decision_payload("oi", prompt_version="v3")  # type: ignore[arg-type]

    # Choice direta + usage com input_tokens/output_tokens
    label1, conf1, in1, out1, tot1 = parse_openrouter_decision_response(
        {
            "answers": {
                "intent": {
                    "type": "choice",
                    "choice": "cancelamento",
                    "confidence": 0.93,
                    "probabilities": {"cancelamento": 0.93, "reclamacao": 0.07},
                }
            },
            "usage": {"input_tokens": 110, "output_tokens": 0},
        }
    )
    assert (label1, conf1, in1, out1, tot1) == ("cancelamento", pytest.approx(0.93), 110, 0, 110)

    # Selection / fallback por argmax em probabilities
    label2, conf2, in2, out2, tot2 = parse_openrouter_decision_response(
        {
            "answers": {
                "intent": {
                    "probabilities": {"elogio": 0.12, "compra": 0.88},
                }
            },
            "usage": {"prompt_tokens": 90, "completion_tokens": 0, "total_tokens": 90},
        }
    )
    assert (label2, conf2, in2, out2, tot2) == ("compra", pytest.approx(0.88), 90, 0, 90)

    with pytest.raises(ValueError, match="recusou"):
        parse_openrouter_decision_response(
            {"answers": {"intent": {"type": "refusal", "reason": "policy"}}}
        )
    with pytest.raises(ValueError, match="Rótulo inválido"):
        parse_openrouter_decision_response(
            {"answers": {"intent": {"choice": "desconhecido"}}}
        )

    train_texts, train_labels = _make_synthetic_train(n_per_class=2)
    retriever = DynamicFewShotRetriever(train_texts, train_labels)
    test_texts = ["quero comprar um produto", "o app travou no login"]

    cache_file = tmp_path / "decider_zs.jsonl"
    df_zs = evaluate_openrouter_decisions(
        test_texts,
        mode="zero_shot",
        cache_path=cache_file,
        mock=True,
    )
    df_fs = evaluate_openrouter_decisions(
        test_texts,
        mode="few_shot",
        few_shot_retriever=retriever,
        dynamic_k=4,
        cache_path=tmp_path / "decider_fs.jsonl",
        mock=True,
    )
    assert list(df_zs.columns) == OUTPUT_COLUMNS
    assert df_zs["reasoning"].isna().all()
    assert (df_zs["status"] == "ok").all()
    assert df_fs["prompt_tokens"].mean() > df_zs["prompt_tokens"].mean()

    cache_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "idx": 0,
                        "text": test_texts[0],
                        "pred_label": "compra",
                        "latency_ms": 60.0,
                        "prompt_tokens": 40,
                        "output_tokens": 0,
                        "total_tokens": 40,
                        "status": "ok",
                        "error": None,
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "idx": 1,
                        "text": test_texts[1],
                        "pred_label": None,
                        "reasoning": None,
                        "latency_ms": 0.0,
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "status": "error",
                        "error": "HTTP 429",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    df_retried = evaluate_openrouter_decisions(
        test_texts,
        mode="zero_shot",
        cache_path=cache_file,
        mock=True,
    )
    assert df_retried.loc[0, "pred_label"] == "compra"
    assert df_retried.loc[1, "status"] == "ok"


def test_openrouter_decisions_http_mock_and_fail_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error
    import src.openrouter_decisions_eval as dec_mod
    from src.openrouter_decisions_eval import (
        OPENROUTER_DECISIONS_URL,
        evaluate_openrouter_decisions,
    )

    monkeypatch.setattr(dec_mod.time, "sleep", lambda *_args, **_kwargs: None)

    captured_requests: list[dict[str, Any]] = []

    class FakeHttpResponse:
        def __init__(self, body_bytes: bytes) -> None:
            self._body = body_bytes

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> "FakeHttpResponse":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    def _fake_urlopen_ok(req: Any, timeout: float = 0.0) -> FakeHttpResponse:
        captured_requests.append(
            {
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "timeout": timeout,
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        resp_payload = {
            "answers": {
                "intent": {
                    "type": "choice",
                    "selection": "cancelamento",
                    "probabilities": {"cancelamento": 0.91},
                }
            },
            "usage": {"prompt_tokens": 150, "completion_tokens": 0, "total_tokens": 150},
        }
        return FakeHttpResponse(json.dumps(resp_payload).encode("utf-8"))

    monkeypatch.setattr(dec_mod.urllib.request, "urlopen", _fake_urlopen_ok)

    df_ok = evaluate_openrouter_decisions(
        ["quero cancelar meu plano"],
        mode="zero_shot",
        api_key="or-secret-key",
        cache_path=tmp_path / "decider_http.jsonl",
        request_timeout_s=40.0,
        show_progress=False,
        mock=False,
    )
    assert len(captured_requests) == 1
    assert captured_requests[0]["url"] == OPENROUTER_DECISIONS_URL
    assert captured_requests[0]["headers"]["authorization"] == "Bearer or-secret-key"
    assert captured_requests[0]["timeout"] == 40.0
    assert captured_requests[0]["body"]["model"] == "perplexity/pplx-decider-v1.3:free"
    assert df_ok.loc[0, "status"] == "ok"
    assert df_ok.loc[0, "pred_label"] == "cancelamento"
    assert df_ok.loc[0, "prompt_tokens"] == 150
    assert df_ok.loc[0, "output_tokens"] == 0

    # Cota diária 429: não faz retry e aborta restante
    daily_calls = {"count": 0}

    def _fake_urlopen_daily(req: Any, timeout: float = 0.0) -> Any:
        daily_calls["count"] += 1
        raise urllib.error.HTTPError(
            req.full_url,
            429,
            "Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b'{"error": {"message": "RequestsPerDay exceeded"}}'),
        )

    monkeypatch.setattr(dec_mod.urllib.request, "urlopen", _fake_urlopen_daily)

    df_daily = evaluate_openrouter_decisions(
        ["a", "b", "c"],
        mode="zero_shot",
        api_key="or-secret-key",
        max_retries=4,
        max_consecutive_errors=8,
        show_progress=False,
        mock=False,
    )
    assert daily_calls["count"] == 1
    assert (df_daily["status"] == "error").all()
    assert "cota diária" in str(df_daily.loc[1, "error"])

    # Erros consecutivos: aborta após max_consecutive_errors=2
    consec_calls = {"count": 0}

    def _fake_urlopen_503(req: Any, timeout: float = 0.0) -> Any:
        consec_calls["count"] += 1
        raise urllib.error.HTTPError(
            req.full_url,
            503,
            "Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b"upstream busy"),
        )

    monkeypatch.setattr(dec_mod.urllib.request, "urlopen", _fake_urlopen_503)

    df_consec = evaluate_openrouter_decisions(
        ["a", "b", "c", "d"],
        mode="zero_shot",
        api_key="or-secret-key",
        max_retries=0,
        max_consecutive_errors=2,
        show_progress=False,
        mock=False,
    )
    assert consec_calls["count"] == 2
    assert (df_consec["status"] == "error").all()
    assert "Abortado" in str(df_consec.loc[3, "error"])
