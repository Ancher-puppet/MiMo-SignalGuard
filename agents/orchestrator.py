import json
import logging
from typing import Any

from core.agent_base import BaseAgent, AgentContext
from core.message_bus import MessageBus, Message, MessageType
from config.settings import app_config

logger = logging.getLogger(__name__)


class OrchestratorAgent(BaseAgent):
    """Master agent that decomposes tasks and coordinates multi-agent workflows."""

    def __init__(self, client, message_bus: MessageBus):
        super().__init__(app_config.agents["orchestrator"], client)
        self.bus = message_bus
        self.bus.subscribe(self.name, self._on_message)

    def _on_message(self, msg: Message):
        logger.debug(f"[{self.name}] Received: {msg.msg_type.value} from {msg.sender}")

    def decompose_task(self, user_query: str) -> list[dict]:
        prompt = f"""Decompose the following communication signal analysis task into subtasks.
Return a JSON array of subtasks. Each subtask must have:
  - "id": short string identifier
  - "agent": one of [SignalProcessor, ChannelEstimator, ProtocolAnalyzer]
  - "description": what this agent should do
  - "input_params": key parameters for the task

User request: {user_query}

Respond ONLY with valid JSON array, no other text."""
        response = self.think(prompt)
        try:
            tasks = json.loads(response)
            return tasks
        except json.JSONDecodeError:
            start = response.find("[")
            end = response.rfind("]") + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
            logger.error(f"Failed to parse task decomposition: {response[:200]}")
            return []

    def dispatch(self, tasks: list[dict], context: AgentContext) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for task in tasks:
            msg = Message.create(
                msg_type=MessageType.TASK,
                sender=self.name,
                recipient=task["agent"],
                payload=task,
            )
            self.bus.publish(msg)
            context.add_message("user", self.name, json.dumps(task))
            results[task["id"]] = {"status": "dispatched", "recipient": task["agent"]}
        return results

    def synthesize(self, agent_results: dict[str, Any], context: AgentContext) -> str:
        prompt = f"""Synthesize the following agent results into a unified analysis.
Provide a coherent summary that reconciles any differences.

Agent Results:
{json.dumps(agent_results, indent=2, ensure_ascii=False)}

Collaboration debate history:
{len(context.conversation_history)} messages exchanged over {context.round_count} rounds.

Provide:
1. Unified analysis summary
2. Confidence level (0-1)
3. Any discrepancies requiring further investigation
4. Recommended next steps"""
        return self.think(prompt, context)

    def process(self, task: dict, context: AgentContext) -> dict:
        """Full orchestration pipeline: decompose → dispatch → collect → synthesize."""
        user_query = task.get("query", "")

        subtasks = self.decompose_task(user_query)
        logger.info(f"[{self.name}] Decomposed into {len(subtasks)} subtasks")
        context.shared_data["subtasks"] = subtasks

        self.dispatch(subtasks, context)
        return {
            "agent": self.name,
            "subtasks": subtasks,
            "num_subtasks": len(subtasks),
        }
