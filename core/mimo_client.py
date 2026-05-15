from openai import OpenAI
from config.settings import MIMO_API_KEY, MIMO_BASE_URL, MIMO_MODEL
from typing import Optional


class MiMoClient:
    """Xiaomi MiMo API client — OpenAI-compatible interface."""

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.client = OpenAI(
            api_key=api_key or MIMO_API_KEY,
            base_url=base_url or MIMO_BASE_URL,
        )
        self.default_model = MIMO_MODEL

    def chat(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        stream: bool = False,
    ) -> str:
        response = self.client.chat.completions.create(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )
        if stream:
            collected = []
            for chunk in response:
                delta = chunk.choices[0].delta.content
                if delta:
                    collected.append(delta)
            return "".join(collected)
        return response.choices[0].message.content

    def chat_with_system(
        self,
        user_message: str,
        system_prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        return self.chat(messages, model, temperature, max_tokens)
