from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
import os


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1024
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        params = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }

        if self.stop:
            params["stop"] = self.stop

        return params

@dataclass
class LLMWrapper:
    llm_api_base_url: Optional[str] = "https://openrouter.ai/api/v1"
    llm_api_model_name: str = "google/gemini-3.5-flash-lite"
    llm_api_key: Optional[str] = "sk-or-"
    #llm_api_base_url: Optional[str] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    #llm_api_model_name: str = "ZHIPU/GLM-5.3-Flash"
    #llm_api_key: Optional[str] = "sk-443d0b887ae94786bb12f410989d0273"
    thinking_config: Dict[str, dict] = field(default_factory=dict)

    sampling_params: SamplingConfig = field(default_factory=SamplingConfig)
    max_workers: int = 10

    def __post_init__(self):
        api_key = self.llm_api_key

        if not api_key:
            raise ValueError(
                "缺少 OpenAI API Key。"
            )

        client_kwargs = {
            "api_key": api_key,
            "timeout": 60.0,
            "max_retries": 2,
        }

        if self.llm_api_base_url:
            client_kwargs["base_url"] = self.llm_api_base_url

        self.openai_api_client = OpenAI(**client_kwargs)

        # 保留原属性名，避免其他代码直接访问 self.llm_api_client 时失效。
        self.llm_api_client = self.openai_api_client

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

    def llm_func(
        self,
        prompt=None,
        system_prompt=None,
        history_messages=None,
        **kwargs,
    ) -> str:
        """
        给 LightRAG 用的单次同步 LLM 函数。
        注意：返回 str，不返回 list。
        """
        model_name = kwargs.pop("model", self.llm_api_model_name)

        extra_body = {}
        if self.thinking_config:
            extra_body = dict(self.thinking_config.get(model_name, {}))
        extra_body.update(kwargs.pop("extra_body", None) or {})

        messages = self.build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
        )

        if not messages:
            return ""

        params = self.sampling_params.to_dict()

        allowed_keys = {
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "frequency_penalty",
            "presence_penalty",
            "stop",
        }

        for k, v in kwargs.items():
            if k in allowed_keys and v is not None:
                params[k] = v

        # OpenAI Chat Completions 中 max_tokens 已逐步被 max_completion_tokens 替代；
        # 对外仍保留 max_tokens 入参，内部转换以兼容更新的 OpenAI 模型。
        if "max_tokens" in params and "max_completion_tokens" not in params:
            params["max_completion_tokens"] = params.pop("max_tokens")
        else:
            params.pop("max_tokens", None)

        

        try:
            response = self.openai_api_client.chat.completions.create(
                model=model_name,
                messages=messages,
                extra_body=extra_body or None,
                **params,
            )
            return response.choices[0].message.content or ""

        except Exception as e:
            raise RuntimeError(
                f"OpenAI API 调用失败: "
                f"model={model_name}, "
                f"messages_count={len(messages)}, "
                f"error={repr(e)}"
            ) from e

    def llm_batch_func(
        self,
        prompt: list | str = None,
        system_prompt: list | str = None,
        history_messages: list[list] = None,
        **kwargs,
    ) -> List[str]:
        """
        只有当 LightRAG 真的传入 list[prompt] 时才用这个。
        """

        if isinstance(prompt, str):
            prompt = [prompt]

        if prompt is None:
            return []

        if history_messages is None:
            history_messages = [[] for _ in range(len(prompt))]

        if isinstance(system_prompt, str):
            system_prompt = [system_prompt] * len(prompt)
        elif system_prompt is None:
            system_prompt = [None] * len(prompt)

        responses = [None] * len(prompt)

        with ThreadPoolExecutor(
            max_workers=8 #kwargs.get("max_workers", self.max_workers)
        ) as executor:
            future_to_index = {}

            for idx, this_prompt in enumerate(prompt):
                future = executor.submit(
                    self.llm_func,
                    prompt=this_prompt,
                    system_prompt=system_prompt[idx],
                    history_messages=history_messages[idx],
                    **kwargs,
                )
                future_to_index[future] = idx

            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                responses[idx] = future.result()
        print(responses)
        return responses
