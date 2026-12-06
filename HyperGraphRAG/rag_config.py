import asyncio
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from hypergraphrag import HyperGraphRAG
from hypergraphrag.llm import openai_complete_if_cache
from hypergraphrag.utils import EmbeddingFunc


# ============================================================
# 默认配置
# ============================================================
"""
DEFAULT_WORKING_DIR = "PGM/baseline/HyperGraphRAG/KG-v3/KG-qwen3.8-flash"
DEFAULT_LLM_MODEL = "qwen3.8-flash"
DEFAULT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
"""
DEFAULT_WORKING_DIR = "PGM/baseline/HyperGraphRAG/KG-v3/KG-gpt-6-luna"
DEFAULT_LLM_MODEL = "openai/gpt-6-luna"
DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL_PATH = "/home/ubuntu/Qwen3-Embedding-0.6B"
DEFAULT_EMBEDDING_MAX_LENGTH = 1200
DEFAULT_EMBEDDING_BATCH_SIZE = 16

DEFAULT_THINKING_CONFIGS = {
    # OpenRouter / OpenAI / Anthropic 系
    "anthropic/claude-haiku-5.5":      {"reasoning": {"enabled": False}},
    "openai/gpt-6-luna":               {"reasoning": {"effort": "none"}},
    "google/gemini-3.5-flash-lite":    {"reasoning": {"effort": "minimal"}},

    # 智谱 GLM：只能用 reasoning_effort 控制深度，无法关闭
    "ZHIPU/GLM-5.3-Flash":             {"reasoning_effort": "low"},

    # 阿里云 Qwen：关闭思考用 enable_thinking
    "qwen3.8-flash":                   {"enable_thinking": False},

    # "其他模型": {"xxx": False},
}

# ============================================================
# 创建 HyperGraphRAG
# ============================================================

def create_rag(
    enable_cache: bool = True,
    *,
    working_dir: str = DEFAULT_WORKING_DIR,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_base_url: str = DEFAULT_LLM_BASE_URL,
    llm_api_key: str | None = None,
    embedding_model_path: str = DEFAULT_EMBEDDING_MODEL_PATH,
    embedding_max_length: int = DEFAULT_EMBEDDING_MAX_LENGTH,
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    embedding_device: str = "cuda",
    thinking_configs: dict | None = None,
) -> HyperGraphRAG:

    thinking_configs = thinking_configs or DEFAULT_THINKING_CONFIGS

    # ---------- 加载本地 Embedding 模型 ----------
    print(f"Loading embedding model from: {embedding_model_path}")

    embedding_model = SentenceTransformer(
        embedding_model_path,
        device=embedding_device,
    )
    # 限制单条输入最大长度，防止极长文本占用过多显存
    embedding_model.max_seq_length = embedding_max_length

    embedding_dimension = int(
        embedding_model.get_sentence_embedding_dimension()
    )
    if embedding_dimension != 1024:
        raise RuntimeError(
            "Qwen3-Embedding-0.6B 的预期维度应为 1024，"
            f"但当前检测到 {embedding_dimension}。"
        )

    # ---------- Embedding 函数（闭包，捕获上面的局部变量）----------
    async def qwen3_embedding(texts: list[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty(
                shape=(0, embedding_dimension),
                dtype=np.float32,
            )
        embeddings = await asyncio.to_thread(
            embedding_model.encode,
            texts,
            batch_size=embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    qwen3_embedding_func = EmbeddingFunc(
        embedding_dim=embedding_dimension,
        max_token_size=embedding_max_length,
        func=qwen3_embedding,
        concurrent_limit=1,  # 同一张 GPU 上不要同时 encode
    )

    # ---------- LLM 函数（闭包）----------
    async def llm_complete(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list | None = None,
        **kwargs,
    ) -> str:
        # 优先使用参数传入的 key，否则回退到环境变量
        api_key = llm_api_key or os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "未提供 llm_api_key，且环境变量 OPENROUTER_API_KEY 为空。"
            )

        # 防止上层传入 model 覆盖
        kwargs.pop("model", None)

        extra_body = dict(kwargs.pop("extra_body", {}) or {})
        # 按模型名查配置
        if llm_model in thinking_configs:
            extra_body = dict(thinking_configs.get(llm_model, {}))
            extra_body.update(kwargs.pop("extra_body", None) or {})

        return await openai_complete_if_cache(
            model=llm_model,
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            base_url=llm_base_url,
            api_key=api_key,
            extra_body=extra_body,
            **kwargs,
        )

    # ---------- 构造 HyperGraphRAG ----------
    return HyperGraphRAG(
        working_dir=working_dir,

        # ---------- LLM ----------
        llm_model_func=llm_complete,
        llm_model_name=llm_model,
        llm_model_kwargs={
            "temperature": 0.0,
            "max_tokens": 8192,
        },
        llm_model_max_async=4,
        llm_model_max_token_size=1024,

        # ---------- Embedding ----------
        embedding_func=qwen3_embedding_func,
        embedding_batch_num=16,
        embedding_func_max_async=1,

        # ---------- Chunk ----------
        chunk_token_size=1200,
        chunk_overlap_token_size=100,
        tiktoken_model_name="gpt-4o-mini",

        # ---------- Extraction ----------
        entity_extract_max_gleaning=0,
        addon_params={"language": "English"},
        enable_llm_cache=enable_cache,
    )