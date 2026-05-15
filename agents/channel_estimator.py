import json
import logging
from typing import Any

import numpy as np
from core.agent_base import BaseAgent, AgentContext
from core.message_bus import MessageBus, Message, MessageType
from config.settings import app_config

logger = logging.getLogger(__name__)


class ChannelEstimatorAgent(BaseAgent):
    """Agent specialized in MIMO channel estimation and wireless propagation modeling."""

    def __init__(self, client, message_bus: MessageBus):
        super().__init__(app_config.agents["channel_estimator"], client)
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

    def estimate_channel(self, tx_symbols: np.ndarray, rx_symbols: np.ndarray,
                         pilots: np.ndarray, num_tx: int, num_rx: int) -> dict[str, Any]:
        prompt = f"""Estimate the MIMO channel matrix from known pilot symbols.

System Configuration:
- TX antennas: {num_tx}
- RX antennas: {num_rx}
- Pilot symbols provided: {len(pilots) if pilots is not None else 'unknown'}
- Channel rank (estimate based on SVD of H)

Perform:
1. LS (Least Squares) channel estimation
2. MMSE estimation if noise variance is known
3. Compute condition number of estimated channel matrix
4. Assess spatial correlation between antenna pairs
5. Recommend precoding strategy

Respond in JSON format with keys: h_matrix_condition, spatial_correlation, rank, precoding_strategy, estimation_method."""
        return json.loads(self.think(prompt))

    def model_channel(self, scenario: str, frequency_ghz: float, bandwidth_mhz: float,
                      ue_speed_kmh: float, num_clusters: int) -> dict[str, Any]:
        prompt = f"""Model the wireless propagation channel for the given scenario.

Parameters:
- Scenario: {scenario} (UMi/UMa/RMa/Indoor)
- Carrier frequency: {frequency_ghz} GHz
- Bandwidth: {bandwidth_mhz} MHz
- UE speed: {ue_speed_kmh} km/h
- Number of clusters: {num_clusters}

Determine:
1. Appropriate 3GPP channel model (CDL-A/B/C or TDL-A/B/C)
2. Delay spread estimate
3. Angular spread (Azimuth/Elevation)
4. Doppler shift and coherence time
5. Coherence bandwidth
6. Expected spatial multiplexing gain

Respond in JSON format."""
        return json.loads(self.think(prompt))

    def beamforming_design(self, h_matrix: np.ndarray, num_streams: int,
                           algorithm: str) -> dict[str, Any]:
        prompt = f"""Design beamforming weights for MIMO transmission.

Parameters:
- MIMO configuration: {h_matrix.shape if h_matrix is not None else 'unknown'}
- Number of data streams: {num_streams}
- Algorithm preference: {algorithm} (ZF/MR/MRT/MMSE/SVD)

Compute and recommend:
1. Optimal precoding matrix
2. Achievable rate per stream
3. Inter-stream interference analysis
4. Power allocation strategy (water-filling)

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
                f"Perform channel estimation/analysis for: {description}\nParameters: {params}",
                context,
            ),
        }

        if context:
            context.shared_data[f"channel_estimator_{task_id}"] = result

        return result
