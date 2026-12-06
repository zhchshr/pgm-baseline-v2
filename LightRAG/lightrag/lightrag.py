import os
import time
from dataclasses import asdict, dataclass, field
from tqdm import tqdm
from nano_vectordb import NanoVectorDB
from typing import Literal, Optional, Dict
from .prompt import PROMPTS 
from .llm_new import LLMWrapper

from .base import (
    QueryParam,
)

from .operate1 import (
    chunking_by_token_size,
    extract_entities,
    merge_kg,
    kg_query,
    naive_query,
)

from .storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    NetworkXStorage,
)

from .utils import (
    EmbeddingFunc1,
    compute_mdhash_id,
    logger,
    set_logger,
    save_json_file,
    load_json,
    write_json
)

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

@dataclass
class LightRAG:
    working_dir : str = 'LightRAG/default_working_dir'

    llm_api_base_url: Optional[str] = None
    llm_api_model_name: str = "google/gemini-3.5-flash-lite"
    llm_api_key: Optional[str] = None
    llm_model_max_token_size : int = 1024 #4000
    thinking_config : Dict[str, dict] = field(default_factory=DEFAULT_THINKING_CONFIGS)
    

    #embedding_model_name : str = "/home/ubuntu/Qwen3-Embedding-0.6B" #embedding model在utils.py改
    embedding_batch_num : int = 16
    embedding_func: EmbeddingFunc1 = field(default_factory=EmbeddingFunc1)

    current_log_level = logger.level
    log_level: str = field(default=current_log_level)

    # text chunking
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    tiktoken_model_name: str = "gpt-4o-mini"

    entity_extract_max_gleaning: int = 0
    entity_summary_to_max_tokens: int = 512
    addon_params: dict = field(default_factory=dict) 

    def __post_init__(self):
        if not os.path.exists(self.working_dir):
            os.makedirs(self.working_dir)

        log_file = os.path.join(f"{self.working_dir}/drag.log")
        set_logger(log_file)
        logger.setLevel(self.log_level)

        logger.info(f"Logger initialized for working directory: {self.working_dir}")

        self.llm = LLMWrapper(
            llm_api_base_url=self.llm_api_base_url,
            llm_api_model_name=self.llm_api_model_name,
            llm_api_key=self.llm_api_key,
            thinking_config=self.thinking_config
        )

        self.kv_text_chunks = JsonKVStorage(
            namespace = "text_chunks",
            global_config=asdict(self),
        )
        self.chunk_entity_relation_graph = NetworkXStorage(
            namespace="chunk_entity_relation",
            global_config=asdict(self),
        )

        self.entities_vdb = NanoVectorDBStorage(
            namespace="entities",
            global_config=asdict(self),
            meta_fields={"entity_name"},
        )
        self.relationships_vdb = NanoVectorDBStorage(
            namespace="relationships",
            global_config=asdict(self),
            meta_fields={"src_id", "tgt_id"},
        )
        self.chunks_vdb = NanoVectorDBStorage(
            namespace="chunks",
            global_config=asdict(self),
        )

        """
        # cache
        self.kv_response_cache = JsonKVStorage(
            namespace = "response_cache",
            global_config=asdict(self),
        )
        """

    def insert(self, docs, doc_metadata = None):
        # format check
        if isinstance(docs, str):
            docs = [docs]

        #chunk
        inserting_chunks = {}
        for doc in tqdm(
            docs, desc="Chunking documents", unit="doc"
        ):
            chunks = {
                compute_mdhash_id(dp["content"], prefix="chunk-"): {
                    **dp,
                    "full_doc_meta_data": doc_metadata,
                }
                for dp in chunking_by_token_size(
                    doc,
                    overlap_token_size=self.chunk_overlap_token_size,
                    max_token_size=self.chunk_token_size,
                    tiktoken_model=self.tiktoken_model_name,
                )
            }
            inserting_chunks.update(chunks)
        _add_chunk_keys = self.kv_text_chunks.filter_keys(
            list(inserting_chunks.keys())
        )
        inserting_chunks = {
            k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
        }
        if not len(inserting_chunks):
            logger.warning("All chunks are already in the storage")
            return
        logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")
        self.chunks_vdb.upsert(inserting_chunks)
        self.chunks_vdb.index_done_callback()

        self.kv_text_chunks.upsert(inserting_chunks)
        self.kv_text_chunks.index_done_callback()        
        
        #entity extraction
        logger.info("[Entity Extraction]...")
        maybe_new_kg = extract_entities(
            inserting_chunks,
            knowledge_graph_inst=self.chunk_entity_relation_graph,
            entity_vdb=self.entities_vdb,
            relationships_vdb=self.relationships_vdb,
            llm_func=self.llm,
            global_config=asdict(self),
        )
        if maybe_new_kg is None:
            logger.warning("No new entities and relationships found")
            return
        self.chunk_entity_relation_graph = maybe_new_kg

    def merge(self, merge_dir: list[str]):
        maybe_new_kg = merge_kg(
            merge_dir = merge_dir,
            knowledge_graph_inst = self.chunk_entity_relation_graph,
            kv_text_chunks = self.kv_text_chunks,
            chunks_vdb= self.chunks_vdb,
            entity_vdb=self.entities_vdb,
            relationships_vdb=self.relationships_vdb,
            llm_func=self.llm,
            global_config=asdict(self),
        )
        self.chunk_entity_relation_graph = maybe_new_kg

    def query(self, query, index, param: QueryParam = QueryParam()):
        response, time_list = kg_query(
            query,
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            self.kv_text_chunks,
            param,
            llm_func=self.llm,
            global_config = asdict(self),
            # self.kv_response_cache
        )
    
        my_data = {index: {'answer':response, 'query':query, 'time':time_list, 'index':index}}
        
        save_json_file(os.path.join(self.working_dir, "answer.json"), my_data)
        return response