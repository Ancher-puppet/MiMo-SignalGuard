import json
import logging
from datetime import datetime, timezone
from typing import Any

from core.agent_base import BaseAgent, AgentContext
from core.message_bus import MessageBus, Message, MessageType
from config.settings import app_config

logger = logging.getLogger(__name__)


class ReportGeneratorAgent(BaseAgent):
    """Agent that compiles all analysis results into comprehensive technical reports."""

    def __init__(self, client, message_bus: MessageBus):
        super().__init__(app_config.agents["report_generator"], client)
        self.bus = message_bus
        self.bus.subscribe(self.name, self._on_message)

    def _on_message(self, msg: Message):
        if msg.recipient != self.name:
            return
        logger.info(f"[{self.name}] Message received: {msg.msg_type.value}")

    def generate_report(self, task_summary: dict[str, Any],
                        agent_results: dict[str, Any],
                        context: AgentContext) -> str:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        prompt = f"""Generate a comprehensive technical report based on the multi-agent analysis.

Original Request: {context.original_query}
Report Time: {now}
Collaboration Rounds: {context.round_count}

Task Summary:
{json.dumps(task_summary, indent=2, ensure_ascii=False)}

Agent Analysis Results:
{json.dumps(agent_results, indent=2, ensure_ascii=False)[:6000]}

Structure the report with these sections (use Markdown):

# Signal Analysis Report

## Executive Summary
(2-3 sentence overview of findings and conclusions)

## 1. Task Overview
- Original request and decomposition strategy
- Agents involved and their roles
- Collaboration summary

## 2. Signal Processing Analysis
- Detailed findings from the Signal Processor agent
- Modulation analysis results
- Signal quality assessment

## 3. Channel Estimation Results
- MIMO channel characteristics
- Propagation model findings
- Beamforming/precoding recommendations

## 4. Protocol Analysis
- Frame structure findings
- MCS recommendations
- Protocol anomaly detection results

## 5. Integrated Findings
- Cross-agent consensus analysis
- Discrepancies and resolutions
- Confidence levels per finding

## 6. Recommendations
- Actionable next steps
- Further investigation needed
- Optimization suggestions

## Appendix
- Agent collaboration metrics
- Key parameters used

Be thorough and technically precise. Target audience: communication systems engineers."""
        return self.think(prompt, context)

    def generate_executive_summary(self, full_report: str) -> str:
        prompt = f"""Extract or write a concise executive summary (3-5 sentences) from this report:

{full_report[:3000]}

Focus on key findings, critical issues, and actionable recommendations."""
        return self.think(prompt)

    def process(self, task: dict, context: AgentContext) -> dict:
        task_summary = task.get("task_summary", {})
        agent_results = task.get("agent_results", {})

        logger.info(f"[{self.name}] Generating report for task: {context.task_id}")

        report = self.generate_report(task_summary, agent_results, context)
        summary = self.generate_executive_summary(report)

        result = {
            "agent": self.name,
            "task_id": context.task_id,
            "report": report,
            "executive_summary": summary,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        if context:
            context.shared_data["final_report"] = result

        return result
