import os
import time
import json
import re
from tqdm import tqdm
from typing import Union, Dict
from collections import Counter, defaultdict
import warnings
import networkx as nx
from nano_vectordb import NanoVectorDB
from sentence_transformers import SentenceTransformer, util
from dataclasses import asdict, dataclass, field
import numpy as np
from numpy.linalg import norm
import torch

from .utils import (
    logger,
    clean_str,
    compute_mdhash_id,
    decode_tokens_by_tiktoken,
    encode_string_by_tiktoken,
    is_float_regex,
    list_of_list_to_csv,
    csv_string_to_list,
    pack_user_ass_to_openai_messages,
    split_string_by_multi_markers,
    truncate_list_by_token_size,
    truncate_text_by_token_size,
    process_combine_contexts,
    process_combine_contexts_with_number,
    locate_json_string_body_from_string
)

from .base import (
    # BaseGraphStorage,
    # BaseKVStorage,
    # BaseVectorStorage,
    TextChunkSchema,
    QueryParam,
)

from .storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    NetworkXStorage,
)
from .prompt import GRAPH_FIELD_SEP, PROMPTS

def chunking_by_token_size(
    content: str, overlap_token_size=128, max_token_size=1024, tiktoken_model="gpt-4o"
):
    tokens = encode_string_by_tiktoken(content, model_name=tiktoken_model)
    results = []
    for index, start in enumerate(
        range(0, len(tokens), max_token_size - overlap_token_size)
    ):
        chunk_content = decode_tokens_by_tiktoken(
            tokens[start : start + max_token_size], model_name=tiktoken_model
        )
        results.append(
            {
                "tokens": min(max_token_size, len(tokens) - start),
                "content": chunk_content.strip(),
                "chunk_order_index": index,
            }
        )
    return results

def _handle_entity_relation_summary(
    entity_or_relation_name: str,
    description: str,
    llm_func = None,
    global_config=None,
) -> str:
    if llm_func is None:
        # 兜底：没有传就用默认配置，保持向后兼容
        from .llm_new import LLMWrapper
        llm_func = LLMWrapper()
        
    llm_max_tokens = global_config["llm_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["entity_summary_to_max_tokens"]
    language = global_config["addon_params"].get(
        "language", PROMPTS["DEFAULT_LANGUAGE"]
    )

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return description
    prompt_template = PROMPTS["summarize_entity_descriptions"]
    use_description = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        entity_name=entity_or_relation_name,
        description_list=use_description.split(GRAPH_FIELD_SEP),
        language=language,
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {entity_or_relation_name}")
    summary = llm_func.llm_batch_func(use_prompt)

    return summary[0]

def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 4 or (record_attributes[0] != '"entity"' and record_attributes[0] != "entity") :
        return None

    # Clean and validate entity name
    entity_name = clean_str(record_attributes[1]).strip('"')
    if not entity_name.strip():
        logger.warning(
            f"Entity extraction error: empty entity name in: {record_attributes}"
        )
        return None

    # Clean and validate entity type
    entity_type = clean_str(record_attributes[2]).strip('"')
    if not entity_type.strip() or entity_type.startswith('("'):
        logger.warning(
            f"Entity extraction error: invalid entity type in: {record_attributes}"
        )
        return None

    # Clean and validate description
    entity_description = clean_str(record_attributes[3]).strip('"')
    if not entity_description.strip():
        logger.warning(
            f"Entity extraction error: empty description for entity '{entity_name}' of type '{entity_type}'"
        )
        return None

    return dict(
        entity_name=entity_name,
        entity_type=entity_type,
        description=entity_description,
        source_id=chunk_key,
        metadata={"created_at": time.time()},
    )


def _handle_single_relationship_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 5 or (record_attributes[0] != '"relationship"' and record_attributes[0] != "relationship"):
        return None
    # add this record as edge
    source = clean_str(record_attributes[1]).strip('"')
    target = clean_str(record_attributes[2]).strip('"')
    edge_description = clean_str(record_attributes[3]).strip('"')
    edge_keywords = clean_str(record_attributes[4]).strip('"')
    edge_source_id = chunk_key
    weight = (
        float(record_attributes[-1].strip('"'))
        if is_float_regex(record_attributes[-1])
        else 1.0
    )
    return dict(
        src_id=source,
        tgt_id=target,
        weight=weight,
        description=edge_description,
        keywords=edge_keywords,
        source_id=edge_source_id,
        metadata={"created_at": time.time()},
    )

def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_graph_inst: NetworkXStorage,
    llm_func = None,
    global_config=None,
) -> str:
    if llm_func is None:
        # 兜底：没有传就用默认配置，保持向后兼容
        from .llm_new import LLMWrapper
        llm_func = LLMWrapper()
        
    already_entity_types = []
    already_source_ids = []
    already_description = []

    already_node = knowledge_graph_inst.get_node(entity_name)
    if already_node is not None:
        already_entity_types.append(already_node["entity_type"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_node["description"])

    entity_type = sorted(
        Counter(
            [dp["entity_type"] for dp in nodes_data] + already_entity_types
        ).items(),
        key=lambda x: x[1],
        reverse=True,
    )[0][0]
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in nodes_data] + already_description))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in nodes_data] + already_source_ids)
    )
    description = _handle_entity_relation_summary(
        entity_name, description, llm_func, global_config
    )
    node_data = dict(
        entity_type=entity_type,
        description=description,
        source_id=source_id,
    )
    knowledge_graph_inst.upsert_node(
        entity_name,
        node_data=node_data,
    )
    node_data["entity_name"] = entity_name
    return node_data

def _merge_edges_then_upsert(
    src_id: str,
    tgt_id: str,
    edges_data: list[dict],
    knowledge_graph_inst: NetworkXStorage,
    llm_func = None,
    global_config=None,
) -> str:
    if llm_func is None:
        # 兜底：没有传就用默认配置，保持向后兼容
        from .llm_new import LLMWrapper
        llm_func = LLMWrapper()
        
    already_weights = []
    already_source_ids = []
    already_description = []
    already_keywords = []

    if knowledge_graph_inst.has_edge(src_id, tgt_id):
        already_edge = knowledge_graph_inst.get_edge(src_id, tgt_id)
        already_weights.append(already_edge["weight"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_edge["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_edge["description"])
        already_keywords.extend(
            split_string_by_multi_markers(already_edge["keywords"], [GRAPH_FIELD_SEP])
        )

    weight = sum([dp["weight"] for dp in edges_data] + already_weights)
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in edges_data] + already_description))
    )
    keywords = GRAPH_FIELD_SEP.join(
        sorted(set([dp["keywords"] for dp in edges_data] + already_keywords))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in edges_data] + already_source_ids)
    )
    for need_insert_id in [src_id, tgt_id]:
        if not (knowledge_graph_inst.has_node(need_insert_id)):
            knowledge_graph_inst.upsert_node(
                need_insert_id,
                node_data={
                    "source_id": source_id,
                    "description": description,
                    "entity_type": '"UNKNOWN"',
                },
            )
    description = _handle_entity_relation_summary(
        f"({src_id}, {tgt_id})", description, llm_func, global_config
    )
    knowledge_graph_inst.upsert_edge(
        src_id,
        tgt_id,
        edge_data=dict(
            weight=weight,
            description=description,
            keywords=keywords,
            source_id=source_id,
        ),
    )

    edge_data = dict(
        src_id=src_id,
        tgt_id=tgt_id,
        description=description,
        keywords=keywords,
        weight=weight,
        source_id=source_id,
    )

    return edge_data

def extract_entities(
    chunks: dict[str, TextChunkSchema],
    knowledge_graph_inst,# : BaseGraphStorage,
    entity_vdb,# : BaseVectorStorage,
    relationships_vdb,#: BaseVectorStorage,
    llm_func=None,
    global_config=None,
) :
    if llm_func is None:
        # 兜底：没有传就用默认配置，保持向后兼容
        from .llm_new import LLMWrapper
        llm_func = LLMWrapper()

    if not os.path.exists(os.path.join(global_config["working_dir"], f"raw_vdb_entity.json")):
        with open(os.path.join(global_config["working_dir"], f"raw_vdb_entity.json"), 'w', encoding='utf-8') as f:
            json.dump({}, f, indent=4, ensure_ascii=False)
    if not os.path.exists(os.path.join(global_config["working_dir"], f"raw_vdb_relationship.json")):
        with open(os.path.join(global_config["working_dir"], f"raw_vdb_relationship.json"), 'w', encoding='utf-8') as f:
            json.dump({}, f, indent=4, ensure_ascii=False)
    entity_extract_max_gleaning = global_config["entity_extract_max_gleaning"]

    ordered_chunks = list(chunks.items()) #list [(hash id, info)])
    # add language and example number params to prompt
    language = global_config["addon_params"].get(
        "language", PROMPTS["DEFAULT_LANGUAGE"]
    )
    entity_types = global_config["addon_params"].get(
        "entity_types", PROMPTS["DEFAULT_ENTITY_TYPES"]
    )
    example_number = global_config["addon_params"].get("example_number", None)
    if example_number and example_number < len(PROMPTS["entity_extraction_examples"]):
        examples = "\n".join(
            PROMPTS["entity_extraction_examples"][: int(example_number)]
        )
    else:
        # examples = "\n".join(PROMPTS["entity_extraction_examples"])
        examples = "\n".join(PROMPTS["simple_entity_extraction_examples"])

    example_context_base = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        entity_types=",".join(entity_types),
        language=language,
    )
    # add example's format
    examples = examples.format(**example_context_base)

    entity_extract_prompt = PROMPTS["entity_extraction"]
    context_base = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        entity_types=",".join(entity_types),
        examples=examples,
        language=language,
    )

    continue_prompt = PROMPTS["entiti_continue_extraction"]
    if_loop_prompt = PROMPTS["entiti_if_loop_extraction"]

    already_processed = 0
    already_entities = 0
    already_relations = 0
    
    def _process_extraction_result(result: str, chunk_key: str):
        """Process a single extraction result (either initial or gleaning)
        Args:
            result (str): The extraction result to process
            chunk_key (str): The chunk key for source tracking
        Returns:
            tuple: (nodes_dict, edges_dict) containing the extracted entities and relationships
        """
        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)

        records = split_string_by_multi_markers(
            result,
            [context_base["record_delimiter"], context_base["completion_delimiter"]],
        )

        for record in records:
            record = re.search(r"\((.*)\)", record)
            if record is None:
                continue
            record = record.group(1)
            record_attributes = split_string_by_multi_markers(
                record, [context_base["tuple_delimiter"]]
            )

            if_entities = _handle_single_entity_extraction(
                record_attributes, chunk_key
            )
            if if_entities is not None:
                maybe_nodes[if_entities["entity_name"]].append(if_entities)
                continue

            if_relation = _handle_single_relationship_extraction(
                record_attributes, chunk_key
            )
            if if_relation is not None:
                maybe_edges[(if_relation["src_id"], if_relation["tgt_id"])].append(
                    if_relation
                )

        return maybe_nodes, maybe_edges
    

    def chunk_batch_process(ordered_chunks: list[tuple], global_config: dict, batch_size: int= 1):
        # model_func = global_config["model_func"]
        nonlocal already_processed, already_entities, already_relations
        batch_maybe_nodes = defaultdict(list)
        batch_maybe_edges = defaultdict(list)

        batch_chunks : list[list[tuple[str, TextChunkSchema]]] = []
        batch_chunks = [ordered_chunks[i:i + batch_size] for i in range(0, len(ordered_chunks), batch_size)]

        for this_batch in tqdm(
            batch_chunks,
            total=len(batch_chunks),
            desc="Extracting entities from chunks",
            unit="batch",
        ):
            batch_prompts = []
            for this_chunk in this_batch:
                batch_prompts.append(
                    entity_extract_prompt.format(
                        **context_base, input_text="{input_text}"
                    ).format(**context_base, input_text=this_chunk[1]['content'])
                )
            batch_results = llm_func.llm_batch_func(prompt=batch_prompts) # list
            # history :list[list]
            history = [pack_user_ass_to_openai_messages(prompt, result) for prompt, result in zip(batch_prompts, batch_results)]
            #print(len(batch_results))
            #print(len([continue_prompt]*batch_size))
            #print(len(history))
            for now_glean_index in range(entity_extract_max_gleaning):
                glean_result = llm_func.llm_batch_func([continue_prompt]*batch_size, history_messages=history)
                # for index, this_glean_result in enumerate(glean_result):
                #     history[index] += pack_user_ass_to_openai_messages(continue_prompt, this_glean_result)
                batch_results = [x + y for x, y in zip(batch_results, glean_result)]
                if now_glean_index == entity_extract_max_gleaning - 1:
                    break
        
            for this_result, chunk_key in zip(batch_results, [this_chunk[0] for this_chunk in this_batch]):
                m_nodes, m_edges = _process_extraction_result(
                    this_result, chunk_key
                )
                for k, v in m_nodes.items():
                    batch_maybe_nodes[k].extend(v)
                for k, v in m_edges.items():
                    batch_maybe_edges[tuple(sorted(k))].extend(v)
        
            already_processed += len(this_batch)
            already_entities += len(m_nodes)
            already_relations += len(m_edges)
            now_ticks = PROMPTS["process_tickers"][
                already_processed % len(PROMPTS["process_tickers"])
            ]
            print(
                f"{now_ticks} Processed {already_processed} chunks, {already_entities} entities(duplicated), {already_relations} relations(duplicated)\r",
                end="",
                flush=True,
            )

        return dict(batch_maybe_nodes), dict(batch_maybe_edges)
          
    results = [chunk_batch_process(ordered_chunks, global_config, batch_size = 1)]

    maybe_nodes = defaultdict(list)
    maybe_edges = defaultdict(list)
    for m_nodes, m_edges in results:
        for k, v in m_nodes.items():
            maybe_nodes[k].extend(v)
        for k, v in m_edges.items():
            maybe_edges[tuple(sorted(k))].extend(v)
    # graph store
    logger.info("Inserting entities into storage...")
    all_entities_data = []
    for result in tqdm(
        [
            _merge_nodes_then_upsert(k, v, knowledge_graph_inst, llm_func, global_config)
            for k, v in maybe_nodes.items()
        ],
        total=len(maybe_nodes),
        desc="Inserting entities",
        unit="entity",
    ):
        all_entities_data.append(result)
    
    logger.info("Inserting relationships into storage...")
    all_relationships_data = []
    for result in tqdm(
        [
            _merge_edges_then_upsert(
                k[0], k[1], v, knowledge_graph_inst, llm_func, global_config
            )
            for k, v in maybe_edges.items()
        ],
        total=len(maybe_edges),
        desc="Inserting relationships",
        unit="relationship",
    ):
        all_relationships_data.append(result)

    if not len(all_entities_data) and not len(all_relationships_data):
        logger.warning(
            "Didn't extract any entities and relationships, maybe your LLM is not working"
        )
        return None

    if not len(all_entities_data):
        logger.warning("Didn't extract any entities")
    if not len(all_relationships_data):
        logger.warning("Didn't extract any relationships")

    knowledge_graph_inst.index_done_callback()

    print("len maybe nodes: ",len(maybe_nodes))
    print("len maybe edges: ",len(maybe_edges))
    print("len all entity data", len(all_entities_data))
    print("len all relation data ", len(all_relationships_data))
    
    entity_dict, relation_dict = {}, {}
    # vector store    
    if entity_vdb is not None:
        data_for_vdb = {}
        for dp in all_entities_data:
            hash_id = compute_mdhash_id(dp["entity_name"], prefix="ent-")
            data_for_vdb.update({
                hash_id: {
                    "content": dp["entity_name"] + dp["description"],
                    "entity_name": dp["entity_name"],
                }  
            })
            entity_dict.update({
                hash_id:{
                    'entity_name': dp["entity_name"],
                    'nodes_data': [{
                        "entity_type": dp["entity_type"],
                        "description": dp["description"],
                        "source_id": dp["source_id"],
                    }]
                }
            })
        with open(os.path.join(global_config["working_dir"], f"raw_vdb_entity.json"), "r", encoding="utf-8") as f:
            raw_vdb_entity_data = json.load(f)
        raw_vdb_entity_data.update(entity_dict)
        with open(os.path.join(global_config["working_dir"], f"raw_vdb_entity.json"), "w", encoding="utf-8") as f:
            json.dump(raw_vdb_entity_data, f, indent=4, ensure_ascii=False)
        entity_vdb.upsert(data_for_vdb)
        entity_vdb.index_done_callback()

    if relationships_vdb is not None:
        data_for_vdb = {}
        for dp in all_relationships_data:
            hash_id = compute_mdhash_id(dp["src_id"] + dp["tgt_id"], prefix="rel-")
            data_for_vdb.update({
                hash_id: {
                    "src_id": dp["src_id"],
                    "tgt_id": dp["tgt_id"],
                    "content": dp["keywords"]
                    + dp["src_id"]
                    + dp["tgt_id"]
                    + dp["description"],
                }            
            })
            relation_dict.update({
                hash_id: {
                    'src_id': dp['src_id'],
                    'tgt_id': dp['tgt_id'],
                    'edges_data': [{
                        "description": dp["description"],
                        "keywords": dp["keywords"],
                        "weight": dp["weight"],
                        "source_id": dp["source_id"]            
                    }],
                }
            })
        with open(os.path.join(global_config["working_dir"], f"raw_vdb_relationship.json"), "r", encoding="utf-8") as f:
            raw_vdb_relationship_data = json.load(f)
        raw_vdb_relationship_data.update(relation_dict)
        with open(os.path.join(global_config["working_dir"], f"raw_vdb_relationship.json"), "w", encoding="utf-8") as f:
            json.dump(raw_vdb_relationship_data, f, indent=4, ensure_ascii=False)
        relationships_vdb.upsert(data_for_vdb)
        relationships_vdb.index_done_callback()
    
    return knowledge_graph_inst

def merge_kg(
    merge_dir: list[str],
    knowledge_graph_inst: NetworkXStorage,
    kv_text_chunks,
    chunks_vdb,
    entity_vdb,
    relationships_vdb,
    llm_func = None,
    global_config=None,
) -> str:
    if llm_func is None:
        # 兜底：没有传就用默认配置，保持向后兼容
        from .llm_new import LLMWrapper
        llm_func = LLMWrapper()

    # merge check
    if len(merge_dir) == 0:
        print("No dir to merge")
        return
    """
    # chunk and pre-load..
    maybe_nodes = {}
    maybe_edges = {}
    merge_chunks = {}
    for dir in merge_dir:
        maybe_nodes.update(load_json(os.path.join(dir, "raw_vdb_entity.json")))
        maybe_edges.update(load_json(os.path.join(dir, "raw_vdb_relationship.json")))
        merge_chunks.update(load_json(os.path.join(dir, "kv_store_text_chunks.json")))
    
    kv_text_chunks.upsert(merge_chunks)
    kv_text_chunks.index_done_callback()
    chunks_vdb.upsert(merge_chunks)
    chunks_vdb.index_done_callback()

    # graph store
    logger.info("Inserting entities into storage...")
    all_entities_data = []
    for result in tqdm(
        [
            _merge_nodes_then_upsert(v['entity_name'], v['nodes_data'], knowledge_graph_inst, llm_func, global_config)
            for k, v in maybe_nodes.items()
        ],
        total=len(maybe_nodes),
        desc="Inserting entities",
        unit="entity",
    ):
        all_entities_data.append(result)
    
    logger.info("Inserting relationships into storage...")
    all_relationships_data = []
    for result in tqdm(
        [
            _merge_edges_then_upsert(
                v['src_id'], v['tgt_id'], v['edges_data'], knowledge_graph_inst, llm_func, global_config
            )
            for k, v in maybe_edges.items()
        ],
        total=len(maybe_edges),
        desc="Inserting relationships",
        unit="relationship",
    ):
        all_relationships_data.append(result)

    knowledge_graph_inst.index_done_callback()

    # vector store    
    if entity_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                "content": dp["entity_name"] + dp["description"],
                "entity_name": dp["entity_name"],
            }
            for dp in all_entities_data
        }
        entity_vdb.upsert(data_for_vdb)
        entity_vdb.index_done_callback()

    if relationships_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(dp["src_id"] + dp["tgt_id"], prefix="rel-"): {
                "src_id": dp["src_id"],
                "tgt_id": dp["tgt_id"],
                "content": dp["keywords"]
                + dp["src_id"]
                + dp["tgt_id"]
                + dp["description"],
            }
            for dp in all_relationships_data
        }
        relationships_vdb.upsert(data_for_vdb)
        relationships_vdb.index_done_callback()
    """
    all_entities_data_1: list[dict] = []
    for node_id, attr in knowledge_graph_inst._graph.nodes(data=True):
        if attr.get("entity_type") == "\"UNKNOWN\"":
            all_entities_data_1.append(
                {
                    "entity_name": node_id,            # NetworkX 的节点 id
                    "entity_type": attr.get("entity_type", ""),
                    "description": attr.get("description", ""),
                    "source_id": attr.get("source_id", ""),
                }
            )
    print("收集到 UNKNOWN 节点数:", len(all_entities_data_1))

    data_for_vdb: Dict[str, Dict[str, str]] = {
        compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
            "content": dp["entity_name"] + " " + dp["description"],
            "entity_name": dp["entity_name"],
        }
        for dp in all_entities_data_1
    }

    print("entity")
    entity_vdb.upsert(data_for_vdb)
    entity_vdb.index_done_callback()
    
    logger.info(f"Merge done:{merge_dir}")
    return knowledge_graph_inst

def kg_query(
    query,
    knowledge_graph_inst: NetworkXStorage,
    entities_vdb: NanoVectorDBStorage,
    relationships_vdb: NanoVectorDBStorage,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    query_param: QueryParam,
    llm_func = None,
    global_config=None,
) -> str:
    if llm_func is None:
        # 兜底：没有传就用默认配置，保持向后兼容
        from .llm_new import LLMWrapper
        llm_func = LLMWrapper()

    time1 = time.time()
    example_number = global_config["addon_params"].get("example_number", None)
    if example_number and example_number < len(PROMPTS["keywords_extraction_examples"]):
        examples = "\n".join(
            PROMPTS["keywords_extraction_examples"][: int(example_number)]
        )
    else:
        examples = "\n".join(PROMPTS["keywords_extraction_examples"])
    language = global_config["addon_params"].get(
        "language", PROMPTS["DEFAULT_LANGUAGE"]
    )

    # Set mode
    if query_param.mode not in ["local", "global", "hybrid"]:
        logger.error(f"Unknown mode {query_param.mode} in kg_query")
        return PROMPTS["fail_response"]

    # LLM generate keywords
    kw_prompt_temp = PROMPTS["keywords_extraction"]
    kw_prompt = kw_prompt_temp.format(query=query, examples=examples, language=language)
    result = llm_func.llm_batch_func(kw_prompt)
    result = locate_json_string_body_from_string(result[0])
    result = re.sub(r'(?<=\w)\"(?=\w)|(?<=s)\"(?=\s[a-zA-Z0-9])', r"\\\'", result) # 原本有的
    #result = re.sub(r'"([^"]*)""', r"'\1'\\\"", result)
    logger.info("kw_prompt result:")
    print(result) # print keywords
    try:
        match = re.search(r"\{.*\}", result, re.DOTALL)
        if match:
            result = match.group(0)
            keywords_data = json.loads(result)

            hl_keywords = keywords_data.get("high_level_keywords", [])
            ll_keywords = keywords_data.get("low_level_keywords", [])
        else:
            logger.error("No JSON-like structure found in the result.")
            return PROMPTS["fail_response"]
    except json.JSONDecodeError as e: # Handle parsing error
        print(f"JSON parsing error: {e} {result}")
        return PROMPTS["fail_response"]

    # Handdle keywords missing
    if hl_keywords == [] and ll_keywords == []:
        logger.warning("low_level_keywords and high_level_keywords is empty")
        return PROMPTS["fail_response"]
    if ll_keywords == [] and query_param.mode in ["local", "hybrid"]:
        logger.warning("low_level_keywords is empty")
        return PROMPTS["fail_response"]
    else:
        ll_keywords = ", ".join(ll_keywords)
    if hl_keywords == [] and query_param.mode in ["global", "hybrid"]:
        logger.warning("high_level_keywords is empty")
        return PROMPTS["fail_response"]
    else:
        hl_keywords = ", ".join(hl_keywords)

    # Build context
    keywords = [ll_keywords, hl_keywords]
    context = _build_query_context(
        keywords,
        knowledge_graph_inst,
        entities_vdb,
        relationships_vdb,
        text_chunks_db,
        query_param,
    )
    print(context)
    time2 = time.time()

    if query_param.only_need_context_and_keywords:
        return context, keywords
    if query_param.only_need_context:
        return context
    if context is None:
        return PROMPTS["fail_response"]
    
    sys_prompt_temp = PROMPTS["rag_response"]
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )

    if query_param.only_need_prompt:
        return sys_prompt
    response = llm_func.llm_batch_func(
        prompt=query+"""
            Do NOT include any explanation, reasoning, or additional text outside the specified output format. Do NOT output Non-Clinical Info.
            Output:
        """,
        system_prompt=sys_prompt,
    )
    response = response[0]

    if isinstance(response, str) and len(response) > len(sys_prompt):
        response = (
            response.replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )
    time3 = time.time()
    print(f"context:{time2-time1},query:{time3-time2}")

    return response, [time2-time1, time3-time2]

def _build_query_context(
    query: list,
    knowledge_graph_inst: NetworkXStorage,
    entities_vdb: NanoVectorDBStorage,
    relationships_vdb: NanoVectorDBStorage,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    # ll_entities_context, ll_relations_context, ll_text_units_context = "", "", ""
    # hl_entities_context, hl_relations_context, hl_text_units_context = "", "", ""

    ll_kewwords, hl_keywrds = query[0], query[1]
    if query_param.mode in ["local", "hybrid"]:
        if type(ll_kewwords) == str and ll_kewwords == "":
            ll_entities_context, ll_relations_context, ll_text_units_context = (
                "",
                "",
                "",
            )
            warnings.warn(
                "Low Level context is None. Return empty Low entity/relationship/source"
            )
            query_param.mode = "global"
        else:
            (
                ll_entities_context,
                ll_relations_context,
                ll_text_units_context,
            ) = _get_node_data(
                ll_kewwords,
                knowledge_graph_inst,
                entities_vdb,
                relationships_vdb,
                text_chunks_db,
                query_param,
            )
    if query_param.mode in ["global", "hybrid"]:
        if type(hl_keywrds) == str and hl_keywrds == "":
            hl_entities_context, hl_relations_context, hl_text_units_context = (
                "",
                "",
                "",
            )
            warnings.warn(
                "High Level context is None. Return empty High entity/relationship/source"
            )
            query_param.mode = "local"
        else:
            (
                hl_entities_context,
                hl_relations_context,
                hl_text_units_context,
            ) = _get_edge_data(
                hl_keywrds,
                knowledge_graph_inst,
                entities_vdb,
                relationships_vdb,
                text_chunks_db,
                query_param,
            )
            if (
                hl_entities_context == ""
                and hl_relations_context == ""
                and hl_text_units_context == ""
            ):
                logger.warn("No high level context found. Switching to local mode.")
                query_param.mode = "local"
    if query_param.mode == "hybrid":
        entities_context, relations_context, text_units_context = combine_contexts(
            [hl_entities_context, ll_entities_context],
            [hl_relations_context, ll_relations_context],
            [hl_text_units_context, ll_text_units_context],
        )
    elif query_param.mode == "local":
        entities_context, relations_context, text_units_context = (
            ll_entities_context,
            ll_relations_context,
            ll_text_units_context,
        )
    elif query_param.mode == "global":
        entities_context, relations_context, text_units_context = (
            hl_entities_context,
            hl_relations_context,
            hl_text_units_context,
        )

    return f"""
-----Entities-----
```csv
{entities_context}
```
-----Relationships-----
```csv
{relations_context}
```
-----Sources-----
```csv
{text_units_context}
```
"""

def _get_node_data(
    keywords,
    knowledge_graph_inst: NetworkXStorage,
    entities_vdb: NanoVectorDBStorage,
    relationships_vdb: NanoVectorDBStorage,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    query_param: QueryParam,
    query_embedding = None,
    chunks_vdb: NanoVectorDBStorage = None,
):
    # get similar entities
    t1 = time.time()
    results = entities_vdb.query(keywords, top_k=query_param.top_k)
    if not len(results):
        return "", "", ""
    # get entity information
    node_datas = [knowledge_graph_inst.get_node(r["entity_name"]) for r in results]
    if not all([n is not None for n in node_datas]):
        logger.warning("Some nodes are missing, maybe the storage is damaged")

    # get entity degree
    node_degrees = [knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    node_datas = [
        {**n, "entity_name": k["entity_name"], "rank": d, "sim": k["__metrics__"]}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]
    t2 = time.time()
    # get entitytext chunk
    use_text_units = _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_graph_inst, query_embedding, chunks_vdb
    )
    t3 = time.time()
    # get relate edges
    use_relations = _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_graph_inst, relationships_vdb, query_embedding
    )
    t4 = time.time()
    print(f"entity:{t2-t1}s\nrelation:{t3-t2}\nchunks:{t4-t3}")
    logger.info(
        f"Local query uses {len(node_datas)} entites, {len(use_relations)} relations, {len(use_text_units)} text units"
    )

    if query_param.only_need_context_with_similarity:
        # build prompt
        #entites_section_list = [["id", "entity", "type", "description", "rank", "sim"]]
        entites_section_list = []
        for i, n in enumerate(node_datas):
            entites_section_list.append(
                [
                    i,
                    n["entity_name"],
                    n.get("entity_type", "UNKNOWN"),
                    n.get("description", "UNKNOWN"),
                    n["rank"],
                    n["sim"]
                ]
            )
        
        relations_section_list = []
        #relations_section_list = [
        #    ["id", "source", "target", "description", "keywords", "weight", "rank", "sim"]
        #]
        for i, e in enumerate(use_relations):
            relations_section_list.append(
                [
                    i,
                    e["src_tgt"][0],
                    e["src_tgt"][1],
                    e["description"],
                    e["keywords"],
                    e["weight"],
                    e["rank"],
                    e["sim"]
                ]
            )

        #text_units_section_list = [["id", "content", "sim"]]
        text_units_section_list = []
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t["content"], t["sim"]])

        return entites_section_list, relations_section_list, text_units_section_list
    else:
        # build prompt
        entities_section_list = [["id", "entity", "type", "description", "rank"]]
        for i, n in enumerate(node_datas):
            entities_section_list.append(
                [
                    i,
                    n["entity_name"],
                    n.get("entity_type", "UNKNOWN"),
                    n.get("description", "UNKNOWN"),
                    n["rank"],
                ]
            )
        entities_context = list_of_list_to_csv(entities_section_list)

        relations_section_list = [
            ["id", "source", "target", "description", "keywords", "weight", "rank"]
        ]
        for i, e in enumerate(use_relations):
            relations_section_list.append(
                [
                    i,
                    e["src_tgt"][0],
                    e["src_tgt"][1],
                    e["description"],
                    e["keywords"],
                    e["weight"],
                    e["rank"],
                ]
            )
        relations_context = list_of_list_to_csv(relations_section_list)

        text_units_section_list = [["id", "content"]]
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t["content"]])
        text_units_context = list_of_list_to_csv(text_units_section_list)

        return entities_context, relations_context, text_units_context


def _find_most_related_text_unit_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    knowledge_graph_inst: NetworkXStorage,
    query_embedding,
    chunks_vdb: NanoVectorDBStorage = None
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in node_datas
    ]
    edges = [knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    all_one_hop_nodes = set()
    for this_edges in edges:
        if not this_edges:
            continue
        all_one_hop_nodes.update([e[1] for e in this_edges])

    all_one_hop_nodes = list(all_one_hop_nodes)
    all_one_hop_nodes_data = [knowledge_graph_inst.get_node(e) for e in all_one_hop_nodes]
    
    # Add null check for node data
    all_one_hop_text_units_lookup = {
        k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP]))
        for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
        if v is not None and "source_id" in v  # Add source_id check
    }

    all_text_units_lookup = {}
    for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):
        for c_id in this_text_units:
            if c_id not in all_text_units_lookup:
                all_text_units_lookup[c_id] = {
                    "data": text_chunks_db.get_by_id(c_id),
                    "order": index,
                    "relation_counts": 0,
                }

            if this_edges:
                for e in this_edges:
                    if (
                        e[1] in all_one_hop_text_units_lookup
                        and c_id in all_one_hop_text_units_lookup[e[1]]
                    ):
                        all_text_units_lookup[c_id]["relation_counts"] += 1

    # Filter out None values and ensure data has content
    all_text_units = [
        {"id": k, **v}
        for k, v in all_text_units_lookup.items()
        if v is not None and v.get("data") is not None and "content" in v["data"]
    ]

    if not all_text_units:
        logger.warning("No valid text units found")
        return []

    all_text_units = sorted(
        all_text_units, key=lambda x: (x["order"], -x["relation_counts"])
    )

    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )
    if query_param.only_need_context_with_similarity:
        new_units = []
        for t in all_text_units:
            res = chunks_vdb.query(
                query_embedding,
                top_k=1,
                threshold_flag = False,
                filter_lambda=lambda x, tid=t["id"]: x["__id__"] == tid
            )
            if res != [] :
                new_units.append({**t["data"], "sim": res[0]["__metrics__"]})
        all_text_units = new_units
    else:
        all_text_units = [t["data"] for t in all_text_units]
    return all_text_units

def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: NetworkXStorage,
    relationships_vdb: NanoVectorDBStorage,
    query_embedding,
):
    all_related_edges = [knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    all_edges = []
    seen = set()

    for this_edges in all_related_edges:
        for e in this_edges:
            sorted_edge = tuple(sorted(e))
            if sorted_edge not in seen:
                seen.add(sorted_edge)
                all_edges.append(sorted_edge)

    all_edges_pack = [knowledge_graph_inst.get_edge(e[0], e[1]) for e in all_edges]
    all_edges_degree = [knowledge_graph_inst.edge_degree(e[0], e[1]) for e in all_edges]
    if query_param.only_need_context_with_similarity:
        new_edges = []
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree):
            if v is None:
                continue
            res = relationships_vdb.query(
                query_embedding,
                top_k=1,
                threshold_flag = False,
                filter_lambda=lambda x, src_tgt=k: x["__id__"] == compute_mdhash_id(
                    src_tgt[0] + src_tgt[1], prefix="rel-"
                )
            )
            if res != []:
                new_edges.append(
                    {"src_tgt": k, "rank": d, **v, "sim": res[0]["__metrics__"]}
                )
        all_edges_data = new_edges
    else:
        all_edges_data = [
            {"src_tgt": k, "rank": d, **v}
            for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
            if v is not None
        ]        
    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    all_edges_data = truncate_list_by_token_size(
        all_edges_data,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_global_context,
    )
    return all_edges_data

def _get_edge_data(
    keywords,
    knowledge_graph_inst: NetworkXStorage,
    entities_vdb:NanoVectorDBStorage,
    relationships_vdb:NanoVectorDBStorage,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    query_param: QueryParam,
    query_embedding = None,
    chunks_vdb: NanoVectorDBStorage= None,
):
    results = relationships_vdb.query(keywords, top_k=query_param.top_k)

    if not len(results):
        return "", "", ""

    edge_datas = [knowledge_graph_inst.get_edge(r["src_id"], r["tgt_id"]) for r in results]

    if not all([n is not None for n in edge_datas]):
        logger.warning("Some edges are missing, maybe the storage is damaged")
    edge_degree = [knowledge_graph_inst.edge_degree(r["src_id"], r["tgt_id"]) for r in results]
    edge_datas = [
        {"src_id": k["src_id"], "tgt_id": k["tgt_id"], "rank": d, **v, "sim": k["__metrics__"]}
        for k, v, d in zip(results, edge_datas, edge_degree)
        if v is not None
    ]
    edge_datas = sorted(
        edge_datas, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    edge_datas = truncate_list_by_token_size(
        edge_datas,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_global_context,
    )

    use_entities = _find_most_related_entities_from_relationships(
        edge_datas, query_param, knowledge_graph_inst, query_embedding, entities_vdb
    )
    use_text_units = _find_related_text_unit_from_relationships(
        edge_datas, query_param, text_chunks_db, knowledge_graph_inst, query_embedding, chunks_vdb
    )
    logger.info(
        f"Global query uses {len(use_entities)} entites, {len(edge_datas)} relations, {len(use_text_units)} text units"
    )

    if query_param.only_need_context_with_similarity:
        # build prompt
        #entites_section_list = [["id", "entity", "type", "description", "rank", "sim"]]
        entites_section_list = []
        for i, n in enumerate(use_entities):
            entites_section_list.append(
                [
                    i,
                    n["entity_name"],
                    n.get("entity_type", "UNKNOWN"),
                    n.get("description", "UNKNOWN"),
                    n["rank"],
                    n["sim"]
                ]
            )
        
        #relations_section_list = [
        #    ["id", "source", "target", "description", "keywords", "weight", "rank", "sim"]
        #]
        relations_section_list = []
        for i, e in enumerate(edge_datas):
            relations_section_list.append(
                [
                    i,
                    e["src_id"],
                    e["tgt_id"],
                    e["description"],
                    e["keywords"],
                    e["weight"],
                    e["rank"],
                    e["sim"]
                ]
            )

        #text_units_section_list = [["id", "content", "sim"]]
        text_units_section_list = []
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t["content"], t["sim"]])

        return entites_section_list, relations_section_list, text_units_section_list
    else:
        relations_section_list = [
            ["id", "source", "target", "description", "keywords", "weight", "rank"]
        ]
        for i, e in enumerate(edge_datas):
            relations_section_list.append(
                [
                    i,
                    e["src_id"],
                    e["tgt_id"],
                    e["description"],
                    e["keywords"],
                    e["weight"],
                    e["rank"],
                ]
            )
        relations_context = list_of_list_to_csv(relations_section_list)

        entites_section_list = [["id", "entity", "type", "description", "rank"]]
        for i, n in enumerate(use_entities):
            entites_section_list.append(
                [
                    i,
                    n["entity_name"],
                    n.get("entity_type", "UNKNOWN"),
                    n.get("description", "UNKNOWN"),
                    n["rank"],
                ]
            )
        entities_context = list_of_list_to_csv(entites_section_list)

        text_units_section_list = [["id", "content"]]
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t["content"]])
        text_units_context = list_of_list_to_csv(text_units_section_list)
        return entities_context, relations_context, text_units_context

def _find_most_related_entities_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: NetworkXStorage,
    query_embedding,
    entities_vdb: NanoVectorDBStorage,
):
    entity_names = []
    seen = set()

    for e in edge_datas:
        if e["src_id"] not in seen:
            entity_names.append(e["src_id"])
            seen.add(e["src_id"])
        if e["tgt_id"] not in seen:
            entity_names.append(e["tgt_id"])
            seen.add(e["tgt_id"])

    node_datas = [knowledge_graph_inst.get_node(entity_name) for entity_name in entity_names]
    node_degrees = [knowledge_graph_inst.node_degree(entity_name) for entity_name in entity_names]
    if query_param.only_need_context_with_similarity:
        new_nodes = []
        for k, n, d in zip(entity_names, node_datas, node_degrees):
            res = entities_vdb.query(
                query_embedding,
                top_k=1,
                threshold_flag = False,
                filter_lambda=lambda x, key=k: x["__id__"] == compute_mdhash_id(key, prefix="ent-")
            )
            if res != []: 
                new_nodes.append({**n, "entity_name": k, "rank": d, "sim": res[0]['__metrics__']})
        node_datas = new_nodes
    else:
        node_datas = [
            {**n, "entity_name": k, "rank": d}
            for k, n, d in zip(entity_names, node_datas, node_degrees)
        ]

    node_datas = truncate_list_by_token_size(
        node_datas,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_local_context,
    )

    return node_datas

def _find_related_text_unit_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    knowledge_graph_inst: NetworkXStorage,
    query_embedding,
    chunks_vdb: NanoVectorDBStorage = None
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in edge_datas
    ]
    all_text_units_lookup = {}

    for index, unit_list in enumerate(text_units):
        for c_id in unit_list:
            if c_id not in all_text_units_lookup:
                chunk_data = text_chunks_db.get_by_id(c_id)
                # Only store valid data
                if chunk_data is not None and "content" in chunk_data:
                    all_text_units_lookup[c_id] = {
                        "data": chunk_data,
                        "order": index,
                    }

    if not all_text_units_lookup:
        logger.warning("No valid text chunks found")
        return []

    all_text_units = [{"id": k, **v} for k, v in all_text_units_lookup.items()]
    all_text_units = sorted(all_text_units, key=lambda x: x["order"])

    # Ensure all text chunks have content
    valid_text_units = [
        t for t in all_text_units if t["data"] is not None and "content" in t["data"]
    ]

    if not valid_text_units:
        logger.warning("No valid text chunks after filtering")
        return []

    truncated_text_units = truncate_list_by_token_size(
        valid_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )
    
    if query_param.only_need_context_with_similarity:
        new_units = []
        for t in all_text_units:
            res = chunks_vdb.query(
                query_embedding,
                top_k=1,
                threshold_flag = False,
                filter_lambda=lambda x, tid=t["id"]: x["__id__"] == tid
            )
            if res != [] :
                new_units.append({**t["data"], "sim": res[0]["__metrics__"]})
        all_text_units = new_units
    else:
        all_text_units: list[TextChunkSchema] = [t["data"] for t in truncated_text_units]
    return all_text_units

def combine_contexts(entities, relationships, sources):
    # Function to extract entities, relationships, and sources from context strings
    hl_entities, ll_entities = entities[0], entities[1]
    hl_relationships, ll_relationships = relationships[0], relationships[1]
    hl_sources, ll_sources = sources[0], sources[1]
    # Combine and deduplicate the entities
    combined_entities = process_combine_contexts(hl_entities, ll_entities)

    # Combine and deduplicate the relationships
    combined_relationships = process_combine_contexts(
        hl_relationships, ll_relationships
    )

    # Combine and deduplicate the sources
    combined_sources = process_combine_contexts_with_number(hl_sources, ll_sources)

    return combined_entities, combined_relationships, combined_sources
 
def naive_query(
    query,
    chunks_vdb: NanoVectorDBStorage,
    text_chunks_db: JsonKVStorage[TextChunkSchema],
    query_param: QueryParam,
    # global_config: dict,
    # hashing_kv: JsonKVStorage = None,
):

    results = chunks_vdb.query(query, top_k=query_param.top_k)
    if not len(results):
        return PROMPTS["fail_response"]

    chunks_ids = [r["id"] for r in results]
    chunks = text_chunks_db.get_by_ids(chunks_ids)

    # Filter out invalid chunks
    valid_chunks = [
        chunk for chunk in chunks if chunk is not None and "content" in chunk
    ]

    if not valid_chunks:
        logger.warning("No valid chunks found after filtering")
        return PROMPTS["fail_response"]

    maybe_trun_chunks = truncate_list_by_token_size(
        valid_chunks,
        key=lambda x: x["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )

    if not maybe_trun_chunks:
        logger.warning("No chunks left after truncation")
        return PROMPTS["fail_response"]

    logger.info(f"Truncate {len(chunks)} to {len(maybe_trun_chunks)} chunks")
    section = "\n--New Chunk--\n".join([c["content"] for c in maybe_trun_chunks])

    if query_param.only_need_context:
        return section

    sys_prompt_temp = PROMPTS["naive_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        content_data=section, response_type=query_param.response_type
    )

    if query_param.only_need_prompt:
        return sys_prompt
    """
    response = model_func.llm_hf_func(
        query,
        system_prompt=sys_prompt,
    )
    """
    response = ""
    
    if len(response) > len(sys_prompt):
        response = (
            response[len(sys_prompt) :]
            .replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )
    """
    # Save to cache
    await save_to_cache(
        hashing_kv,
        CacheData(
            args_hash=args_hash,
            content=response,
            prompt=query,
            quantized=quantized,
            min_val=min_val,
            max_val=max_val,
            mode=query_param.mode,
        ),
    )
    """
    return response
