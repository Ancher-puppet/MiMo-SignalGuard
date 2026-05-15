import json
import logging
from typing import Any

from core.agent_base import BaseAgent, AgentContext
from core.message_bus import MessageBus, Message, MessageType
from config.settings import app_config

logger = logging.getLogger(__name__)


class ProtocolAnalyzerAgent(BaseAgent):
    """Agent specialized in communication protocol stack analysis and frame decoding."""

    def __init__(self, client, message_bus: MessageBus):
        super().__init__(app_config.agents["protocol_analyzer"], client)
        self.bus = message_bus
        self.bus.subscribe(self.name, self._on_message)

    def _on_message(self, msg: Message):
        if msg.recipient != self.name:
            return
        logger.info(f"[{self.name}] Task received: {msg.payload.get('id')}")
        context = msg.payload.get("context")
        if context:
            result = self.process(msg.payload, context)
            reply = Message.create(
                msg_type=MessageType.RESULT,
                sender=self.name,
                recipient=msg.sender,
                payload=result,
                reply_to=msg.msg_id,
            )
            self.bus.publish(reply)

    def decode_frame_structure(self, frame_data: dict[str, Any]) -> dict[str, Any]:
        prompt = f"""Analyze the received frame structure.

Frame metadata:
{json.dumps(frame_data, indent=2)}

Determine:
1. Radio access technology (5G NR/LTE/WiFi/custom)
2. Frame/subframe/slot configuration
3. Reference signal pattern (DMRS/CSI-RS/SRS/PT-RS)
4. Control channel structure (PDCCH/PCFICH/PHICH or equivalents)
5. Data channel resource allocation

Respond in JSON format with keys: rat, frame_config, reference_signals, control_channels, resource_allocation."""
        return json.loads(self.think(prompt))

    def analyze_mcs(self, sinr_db: float, bler_target: float,
                    num_layers: int) -> dict[str, Any]:
        prompt = f"""Determine the optimal Modulation and Coding Scheme (MCS).

Link conditions:
- SINR: {sinr_db} dB
- Target BLER: {bler_target}
- Number of MIMO layers: {num_layers}

Recommend:
1. Optimal MCS index (3GPP 38.214 tables)
2. Modulation order and code rate
3. Spectral efficiency (bps/Hz)
4. Transport block size estimate
5. CQI/PMI/RI feedback recommendation

Respond in JSON format with keys: mcs_index, modulation, code_rate, spectral_efficiency, tbs_estimate, csi_feedback."""
        return json.loads(self.think(prompt))

    def detect_protocol_anomalies(self, protocol_logs: str) -> dict[str, Any]:
        prompt = f"""Analyze the following communication protocol logs for anomalies.

Protocol Logs:
{protocol_logs[:4000]}

Identify:
1. Abnormal signaling patterns
2. Potential protocol violations
3. Security concerns (unencrypted payloads, weak cipher suites)
4. Handover/handoff issues
5. Resource scheduling inefficiencies

Respond in JSON format."""
        return json.loads(self.think(prompt))

    def process(self, task: dict, context: AgentContext) -> dict:
        task_id = task.get("id", "unknown")
        description = task.get("description", "")
        params = task.get("input_params", {})

        logger.info(f"[{self.name}] Processing task: {task_id}")

        result = {
            "agent": self.name,
            "task_id": task_id,
            "analysis": self.think(
                f"Perform protocol analysis for: {description}\nParameters: {params}",
                context,
            ),
        }

        if context:
            context.shared_data[f"protocol_analyzer_{task_id}"] = result

        return result
