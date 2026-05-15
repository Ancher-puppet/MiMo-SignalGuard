from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from core.mimo_client import MiMoClient
from config.settings import AgentConfig
import logging

logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    """Shared context passed between agents during collaboration."""
    task_id: str
    original_query: str
    shared_data: dict = field(default_factory=dict)
    conversation_history: list[dict] = field(default_factory=list)
    round_count: int = 0

    def add_message(self, role: str, agent_name: str, content: str):
        self.conversation_history.append({
            "role": role,
            "agent": agent_name,
            "content": content,
        })

    def get_history_for_llm(self) -> list[dict]:
        return [
            {"role": m["role"], "content": f"[{m['agent']}]: {m['content']}"}
            for m in self.conversation_history
        ]


class BaseAgent(ABC):
    """Abstract base for all specialized agents."""

    def __init__(self, config: AgentConfig, client: MiMoClient):
        self.config = config
        self.client = client

    @property
    def name(self) -> str:
        return self.config.name

    def think(self, prompt: str, context: AgentContext | None = None) -> str:
        messages = [{"role": "system", "content": self.config.system_prompt}]
        if context:
            messages.extend(context.get_history_for_llm())
        messages.append({"role": "user", "content": prompt})

        logger.info(f"[{self.name}] Processing: {prompt[:100]}...")
        response = self.client.chat(
            messages=messages,
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        if context:
            context.add_message("assistant", self.name, response)
        return response

    @abstractmethod
    def process(self, task: dict, context: AgentContext) -> dict:
        """Process a subtask and return structured results."""
        ...
