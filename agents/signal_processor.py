import json
import logging
from typing import Any

import numpy as np
from core.agent_base import BaseAgent, AgentContext
from core.message_bus import MessageBus, Message, MessageType
from config.settings import app_config

logger = logging.getLogger(__name__)


class SignalProcessorAgent(BaseAgent):
    """Agent specialized in digital signal processing for communication signals."""

    def __init__(self, client, message_bus: MessageBus):
        super().__init__(app_config.agents["signal_processor"], client)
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

    def analyze_modulation(self, iq_samples: np.ndarray, snr_db: float) -> dict[str, Any]:
        prompt = f"""Analyze the provided IQ signal data for modulation classification.

Signal characteristics:
- Sample length: {len(iq_samples) if iq_samples is not None else 'N/A'}
- Estimated SNR: {snr_db:.1f} dB
- Signal statistics: mean={np.mean(iq_samples):.4f}, std={np.std(iq_samples):.4f}

Based on these signal statistics and the constellation pattern, determine:
1. Most likely modulation scheme (BPSK, QPSK, 16QAM, 64QAM, 256QAM, OFDM)
2. Confidence score (0-1)
3. Key discriminating features observed
4. Baud rate estimate

Respond in JSON format with keys: modulation, confidence, features, baud_rate_estimate."""
        return json.loads(self.think(prompt))

    def design_filter(self, filter_type: str, cutoff: float, transition: float,
                      stopband_attenuation: float) -> dict[str, Any]:
        prompt = f"""Design a digital filter for communication signal processing.

Specifications:
- Filter type: {filter_type} (lowpass/highpass/bandpass/bandstop)
- Cutoff frequency: {cutoff} Hz
- Transition bandwidth: {transition} Hz
- Stopband attenuation: {stopband_attenuation} dB

Recommend:
1. Optimal filter design method (FIR/IIR)
2. Filter order estimate
3. Windowing function (if FIR)
4. Implementation considerations for real-time SDR

Respond in JSON format with keys: method, order, window, notes."""
        return json.loads(self.think(prompt))

    def detect_anomalies(self, signal_features: dict[str, Any]) -> dict[str, Any]:
        prompt = f"""Analyze these signal features for anomalies or interference.

Signal Features:
{json.dumps(signal_features, indent=2)}

Identify:
1. Potential interference sources (narrowband, wideband, impulsive)
2. Signal quality issues (clipping, DC offset, IQ imbalance)
3. Recommended mitigation strategies

Respond in JSON format with keys: interference, quality_issues, mitigations."""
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
                f"Perform signal processing analysis for: {description}\nParameters: {params}",
                context,
            ),
        }

        if context:
            context.shared_data[f"signal_processor_{task_id}"] = result

        return result
