from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
import uuid
import logging

logger = logging.getLogger(__name__)


class MessageType(Enum):
    TASK = "task"
    RESULT = "result"
    QUERY = "query"
    CONSENSUS = "consensus"
    ERROR = "error"


@dataclass
class Message:
    msg_id: str
    msg_type: MessageType
    sender: str
    recipient: str
    payload: dict
    reply_to: str | None = None

    @classmethod
    def create(cls, msg_type: MessageType, sender: str, recipient: str,
               payload: dict, reply_to: str | None = None) -> "Message":
        return cls(
            msg_id=str(uuid.uuid4())[:8],
            msg_type=msg_type,
            sender=sender,
            recipient=recipient,
            payload=payload,
            reply_to=reply_to,
        )


class MessageBus:
    """Event-driven message bus for inter-agent communication."""

    def __init__(self):
        self._subscribers: dict[str, list[Callable]] = {}
        self._message_log: list[Message] = []

    def subscribe(self, agent_name: str, callback: Callable):
        if agent_name not in self._subscribers:
            self._subscribers[agent_name] = []
        self._subscribers[agent_name].append(callback)

    def publish(self, message: Message):
        self._message_log.append(message)
        logger.debug(f"[Bus] {message.sender} -> {message.recipient}: {message.msg_type.value}")

        if message.recipient in self._subscribers:
            for callback in self._subscribers[message.recipient]:
                callback(message)
        elif message.recipient == "*":
            for subscribers in self._subscribers.values():
                for callback in subscribers:
                    callback(message)

    def get_history(self) -> list[Message]:
        return list(self._message_log)

    def clear(self):
        self._message_log.clear()
