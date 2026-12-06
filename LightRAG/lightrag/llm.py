import os
import copy
from transformers import AutoTokenizer, AutoModelForCausalLM
from functools import lru_cache
# from vllm import SamplingParams
from dataclasses import asdict, dataclass, field
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

@dataclass
class SamplingConfig:
    """采样参数配置，替代 vLLM 的 SamplingParams"""
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 1024
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，用于 API 调用"""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "stop": self.stop if self.stop else None,
        }
    
@dataclass
class LLMWrapper:
    model_name : str = "Qwen3.5-9B"
    sampling_params : SamplingConfig = field(default_factory=SamplingConfig)

    # API 模型：用于 llm_api_func
    api_model_name: str = "qwen-max"
    api_key_env: str = "empty"
    api_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    
    # vLLM API 配置（新增）
    vllm_api_base_url: str = "http://127.0.0.1:8000/v1"  # vLLM API 端点
    vllm_api_model_name: str = "Qwen3.5-9B"  # vLLM 服务中的模型名称
    vllm_api_key: str = "EMPTY"  # vLLM 默认不需要 key，可以设为 "EMPTY"
    max_workers: int = 1  # 并发请求数

    # @lru_cache(maxsize=1)
    def __post_init__(self):
        # 保留原 vLLM 实例（可选，如果不需要可以注释掉）
        # self.vllm = LLM(model=self.model_name, trust_remote_code=True, max_model_len=30000, gpu_memory_utilization=0.6)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, device_map="cuda", trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, device_map="cuda", trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        """
        # DashScope API 客户端
        api_key = os.getenv(self.api_key_env)
        if api_key is None:
            raise ValueError(
                f"未检测到环境变量 {self.api_key_env}，请先设置 API Key。"
            )
        
        self.api_client = OpenAI(
            api_key=api_key,
            base_url=self.api_base_url,
        )
        """
        # vLLM API 客户端（新增）
        self.vllm_api_client = OpenAI(
            api_key=self.vllm_api_key,
            base_url=self.vllm_api_base_url,
            timeout=60.0,
            max_retries=2,
        )

    def build_messages(
        self,
        prompt=None,
        system_prompt=None,
        history_messages=None,
    ):
        if history_messages is None:
            history_messages = []

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.extend(history_messages)

        if prompt:
            messages.append({
                "role": "user",
                "content": prompt,
            })

        return messages
    """
    def llm_api_func(
        self,
        prompt=None,
        system_prompt=None,
        history_messages=None,
        **kwargs,
    ) -> str:

        messages = self.build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
        )

        if messages == []:
            return "no messages"

        response = self.api_client.chat.completions.create(
            model=kwargs.get("model", self.api_model_name),
            messages=messages,
            temperature=kwargs.get("temperature", 0.8),
            top_p=kwargs.get("top_p", 0.95),
            max_tokens=kwargs.get("max_tokens", 1024),
        )

        return response.choices[0].message.content
    """
    def llm_hf_func(
        self,
        prompt=None,
        system_prompt=None,
        history_messages=None,
        **kwargs,
    ) -> str:
        
        messages = self.build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
        )

        if messages == []:
            return "no messages"

        input_prompt = ""

        try:
            input_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            try:
                ori_message = copy.deepcopy(messages)
                if messages[0]["role"] == "system":
                    messages[1]["content"] = (
                        "<system>"
                        + messages[0]["content"]
                        + "</system>\n"
                        + messages[1]["content"]
                    )
                    messages = messages[1:]
                    input_prompt = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            except Exception:
                len_message = len(ori_message)
                for msgid in range(len_message):
                    input_prompt = (
                        input_prompt
                        + "<"
                        + ori_message[msgid]["role"]
                        + ">"
                        + ori_message[msgid]["content"]
                        + "</"
                        + ori_message[msgid]["role"]
                        + ">\n"
                    )

        input_ids = self.tokenizer(
            input_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to("cuda")

        inputs = {k: v.to(self.model.device) for k, v in input_ids.items()}

        output = self.model.generate(
            **inputs,
            max_new_tokens=kwargs.get("max_new_tokens", 512),
            num_return_sequences=1,
            do_sample=kwargs.get("do_sample", True),
            temperature=kwargs.get("temperature", 0.8),
            top_p=kwargs.get("top_p", 0.95),
        )

        response_text = self.tokenizer.decode(
            output[0][len(inputs["input_ids"][0]):],
            skip_special_tokens=True,
        )

        return response_text

    def _single_vllm_api_call(
        self,
        messages: list,
        **kwargs
    ) -> str:
        """单个 vLLM API 调用"""
        try:
            response = self.vllm_api_client.chat.completions.create(
                model=kwargs.get("model", self.vllm_api_model_name),
                messages=messages,
                temperature=kwargs.get("temperature", self.sampling_params.temperature),
                top_p=kwargs.get("top_p", self.sampling_params.top_p),
                max_tokens=kwargs.get("max_tokens", self.sampling_params.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"vLLM API 调用失败: {e}")
            return f"Error: {str(e)}"

    def llm_batch_func(
        self,
        prompt: list | str = None,
        system_prompt: list | str = None,
        history_messages: list[list] = None,
        **kwargs,
    ) -> list[str]:
        """
        使用 vLLM API（OpenAI 兼容接口）进行批量调用。
        支持并发请求以提高效率。
        """

        if isinstance(prompt, str):
            prompt = [prompt]

        if history_messages is None or history_messages == []:
            history_messages = [[] for _ in range(len(prompt))]

        if isinstance(system_prompt, str):
            system_prompt = [system_prompt] * len(prompt)
        elif system_prompt is None:
            system_prompt = [None] * len(prompt)

        # 构建所有消息
        all_messages = []
        for this_prompt, this_system_prompt, history in zip(
            prompt,
            system_prompt,
            history_messages,
        ):
            messages = self.build_messages(
                prompt=this_prompt,
                system_prompt=this_system_prompt,
                history_messages=history,
            )
            all_messages.append(messages)

        # 使用并发请求
        responses = [None] * len(all_messages)
        
        with ThreadPoolExecutor(max_workers=kwargs.get("max_workers", self.max_workers)) as executor:
            future_to_index = {
                executor.submit(self._single_vllm_api_call, messages, **kwargs): idx
                for idx, messages in enumerate(all_messages)
            }
            
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    responses[idx] = future.result()
                except Exception as e:
                    print(f"批量调用第 {idx} 个请求失败: {e}")
                    responses[idx] = f"Error: {str(e)}"

        return responses