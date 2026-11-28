"""Centralização de schemas, instruções de sistema (V1/V2, CoT) e recuperação dinâmica few-shot."""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from src.data_loader import INTENT_DESCRIPTIONS, INTENT_LABELS

IntentLiteral = Literal[
    "cancelamento",
    "compra",
    "duvida_produto",
    "duvida_servico",
    "elogio",
    "outros",
    "reclamacao",
    "saudacao",
    "suporte_tecnico",
]

OUTPUT_COLUMNS: list[str] = [
    "idx",
    "text",
    "pred_label",
    "reasoning",
    "latency_ms",
    "prompt_tokens",
    "output_tokens",
    "total_tokens",
    "status",
    "error",
]

INTENT_DESCRIPTIONS_V2: dict[str, str] = {
    "cancelamento": (
        "Cliente pede explicitamente para cancelar pedido, assinatura, plano, contrato, "
        "reserva ou agendamento (ex.: 'quero cancelar', 'desisto da compra')."
    ),
    "compra": (
        "Cliente manifesta intenção clara de comprar, contratar, fechar pedido ou pede "
        "link/forma de pagamento para concluir a aquisição."
    ),
    "duvida_produto": (
        "Cliente pergunta sobre preço, estoque, especificações, tamanho, cor, compatibilidade "
        "ou entrega de um produto específico, sem ainda fechar o pedido."
    ),
    "duvida_servico": (
        "Cliente pergunta sobre funcionamento de um serviço, planos, prazos, regras, "
        "horários, cobertura ou agendamento, sem pedir suporte técnico."
    ),
    "elogio": (
        "Cliente expressa satisfação, agradecimento ou elogio ao atendimento, produto, "
        "entrega ou serviço prestado."
    ),
    "outros": (
        "Mensagens que não se encaixam em nenhuma das outras 8 intenções (confirmações "
        "genéricas, assuntos fora do escopo ou texto ambíguo sem pedido claro)."
    ),
    "reclamacao": (
        "Cliente relata insatisfação, atraso, cobrança indevida, produto com defeito ou "
        "atendimento ruim, sem solicitar passo a passo técnico nem cancelamento."
    ),
    "saudacao": (
        "Mensagem inicial exclusivamente de cumprimento ou abertura de contato "
        "(ex.: 'oi', 'olá', 'bom dia', 'tudo bem?'), sem pergunta ou solicitação adicional."
    ),
    "suporte_tecnico": (
        "Cliente relata erro, falha de sistema/app/equipamento ou pede ajuda prática para "
        "configurar, acessar, instalar ou resolver problema operacional."
    ),
}

INTENT_TIE_BREAKING_RULES: str = (
    "Regras explícitas de desempate:\n"
    "1. reclamacao vs suporte_tecnico: Se o cliente expressa apenas insatisfação, frustração, "
    "atraso, cobrança errada ou defeito recebido sem pedir orientação operacional, escolha "
    "'reclamacao'. Se pede ajuda/instruções para fazer algo funcionar, corrigir erro técnico, "
    "login ou configuração, escolha 'suporte_tecnico'. Se pedir explicitamente para cancelar, "
    "escolha 'cancelamento'.\n"
    "2. compra vs duvida_produto / duvida_servico: Só escolha 'compra' quando houver decisão "
    "ou pedido explícito para adquirir/contratar/pagar agora. Se o cliente está apenas "
    "consultando preço, disponibilidade, características de item, escolha 'duvida_produto'; "
    "se pergunta sobre regras, planos, prazos ou funcionamento de um serviço, escolha "
    "'duvida_servico'.\n"
    "3. saudacao: Use 'saudacao' APENAS quando a mensagem contiver somente cumprimento. "
    "Se houver cumprimento seguido de pergunta ou solicitação (ex.: 'Oi, quero cancelar'), "
    "classifique pela solicitação principal.\n"
    "4. outros: Use 'outros' somente em último caso, quando nenhuma das 8 intenções "
    "específicas se aplicar."
)


class IntentPrediction(BaseModel):
    """Schema estruturado garantindo que o modelo retorne uma das 9 intenções válidas."""

    intent: IntentLiteral = Field(
        description="Rótulo exato da intenção principal da mensagem do cliente."
    )


class IntentPredictionCoT(BaseModel):
    """Schema estruturado com Chain-of-Thought (raciocínio antes do rótulo final)."""

    reasoning: str = Field(
        description=(
            "Justificativa concisa em português explicando os indícios da mensagem e "
            "eventual regra de desempate aplicada antes da decisão final."
        )
    )
    intent: IntentLiteral = Field(
        description="Rótulo exato da intenção principal da mensagem do cliente."
    )


def build_system_instruction(
    prompt_version: Literal["v1", "v2"] = "v2",
    use_cot: bool = False,
) -> str:
    """Constrói a instrução de sistema em PT-BR para classificação das 9 intenções."""
    if prompt_version not in ("v1", "v2"):
        raise ValueError(
            f"prompt_version inválido: '{prompt_version}'. Use 'v1' ou 'v2'."
        )

    descriptions = INTENT_DESCRIPTIONS if prompt_version == "v1" else INTENT_DESCRIPTIONS_V2
    classes_block = "\n".join(
        f"- {label}: {descriptions[label]}" for label in INTENT_LABELS
    )

    rules_block = ""
    if prompt_version == "v2":
        rules_block = f"\n\n{INTENT_TIE_BREAKING_RULES}"

    if use_cot:
        output_guidance = (
            "Antes de escolher a intenção final, escreva um raciocínio breve no campo "
            '"reasoning" identificando o pedido principal do cliente e aplicando as regras '
            'de desempate quando houver ambiguidade. Em seguida, preencha "intent" com '
            "EXATAMENTE UM dos 9 rótulos válidos.\n"
            'Responda estritamente em JSON válido no formato: '
            '{"reasoning": "<justificativa breve>", "intent": "<rotulo>"}.'
        )
    else:
        output_guidance = (
            "Responda estritamente no formato JSON solicitado, escolhendo apenas um dos "
            "rótulos exatos listados acima."
        )

    return (
        "Você é um sistema de triagem automática de mensagens informais de atendimento "
        "ao cliente em português brasileiro (gírias, abreviações, erros de digitação e "
        "ausência de pontuação).\n"
        "Sua tarefa é classificar a mensagem do cliente em EXATAMENTE UMA das "
        "intenções abaixo:\n"
        f"{classes_block}"
        f"{rules_block}\n\n"
        f"{output_guidance}"
    )


def build_user_prompt(
    text: str,
    few_shot_examples: Sequence[dict[str, str]] | None = None,
    use_cot: bool = False,
) -> str:
    """Formata o prompt do usuário para inferência zero-shot ou few-shot."""
    if few_shot_examples:
        formatted_examples = "\n".join(
            f'{idx}. Mensagem: "{ex["text"]}" -> Intenção: {ex["intent"]}'
            for idx, ex in enumerate(few_shot_examples, start=1)
        )
        base_prompt = (
            "Considere os exemplos rotulados abaixo como referência:\n"
            f"{formatted_examples}\n\n"
            "Agora classifique a nova mensagem abaixo:\n"
            f'Mensagem do cliente: "{text}"'
        )
    else:
        base_prompt = (
            "Classifique a intenção da mensagem abaixo:\n"
            f'Mensagem do cliente: "{text}"'
        )

    if use_cot:
        return (
            f"{base_prompt}\n"
            'Responda apenas em JSON com as chaves "reasoning" e "intent".'
        )
    return base_prompt


class DynamicFewShotRetriever:
    """Recupera exemplos few-shot por similaridade de cosseno TF-IDF sobre o split train."""

    def __init__(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[str],
    ) -> None:
        if len(train_texts) != len(train_labels):
            raise ValueError("train_texts e train_labels devem ter o mesmo comprimento.")
        if not train_texts:
            raise ValueError("train_texts não pode ser vazio.")

        self.train_texts: list[str] = [str(item) for item in train_texts]
        self.train_labels: list[str] = [str(item) for item in train_labels]
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        analyzer="word",
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        ngram_range=(3, 5),
                        analyzer="char_wb",
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self._train_matrix = self.vectorizer.fit_transform(self.train_texts)

    def retrieve(self, query_text: str, k: int = 9) -> list[dict[str, str]]:
        """Retorna os k exemplos de treino mais similares à mensagem de consulta."""
        if k < 1:
            raise ValueError("k deve ser maior ou igual a 1.")

        query_vec = self.vectorizer.transform([str(query_text)])
        sims = cosine_similarity(query_vec, self._train_matrix).ravel()
        top_k = min(int(k), len(self.train_texts))
        ranked_indices = sorted(
            range(len(self.train_texts)),
            key=lambda idx: (-float(sims[idx]), idx),
        )[:top_k]
        return [
            {"text": self.train_texts[idx], "intent": self.train_labels[idx]}
            for idx in ranked_indices
        ]
