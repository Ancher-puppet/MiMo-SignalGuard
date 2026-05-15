"""
MiMo-SignalGuard: Multi-Agent Communication Signal Intelligence System

Main pipeline that orchestrates the multi-agent workflow for signal analysis.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.mimo_client import MiMoClient
from core.agent_base import AgentContext
from core.message_bus import MessageBus
from agents.orchestrator import OrchestratorAgent
from agents.signal_processor import SignalProcessorAgent
from agents.channel_estimator import ChannelEstimatorAgent
from agents.protocol_analyzer import ProtocolAnalyzerAgent
from agents.report_generator import ReportGeneratorAgent
from config.settings import app_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("MiMo-SignalGuard")


class SignalGuardSystem:
    """Top-level multi-agent system for communication signal intelligence."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.client = MiMoClient(api_key=api_key, base_url=base_url)
        self.bus = MessageBus()

        self.orchestrator = OrchestratorAgent(self.client, self.bus)
        self.signal_processor = SignalProcessorAgent(self.client, self.bus)
        self.channel_estimator = ChannelEstimatorAgent(self.client, self.bus)
        self.protocol_analyzer = ProtocolAnalyzerAgent(self.client, self.bus)
        self.report_generator = ReportGeneratorAgent(self.client, self.bus)

        self.agents = {
            "Orchestrator": self.orchestrator,
            "SignalProcessor": self.signal_processor,
            "ChannelEstimator": self.channel_estimator,
            "ProtocolAnalyzer": self.protocol_analyzer,
            "ReportGenerator": self.report_generator,
        }

    def analyze(self, query: str, context_data: dict | None = None) -> dict:
        """Execute a full multi-agent signal analysis workflow."""
        import uuid

        context = AgentContext(
            task_id=str(uuid.uuid4())[:8],
            original_query=query,
        )
        if context_data:
            context.shared_data.update(context_data)

        logger.info(f"Starting analysis: {query}")

        # Phase 1: Orchestrator decomposes the task
        orchestration_task = {"query": query}
        orchestration_result = self.orchestrator.process(orchestration_task, context)
        subtasks = context.shared_data.get("subtasks", [])

        # Phase 2: Dispatch to specialized agents
        agent_results = {}
        max_rounds = app_config.collaboration.max_rounds

        for round_num in range(max_rounds):
            context.round_count = round_num + 1
            logger.info(f"Round {round_num + 1}/{max_rounds}")

            round_results = {}
            for subtask in subtasks:
                agent_name = subtask["agent"]
                if agent_name in self.agents and agent_name != "Orchestrator":
                    agent = self.agents[agent_name]
                    result = agent.process(subtask, context)
                    round_results[subtask["id"]] = result

            agent_results[f"round_{round_num + 1}"] = round_results

            # Phase 3: Orchestrator synthesizes round results
            synthesis = self.orchestrator.synthesize(round_results, context)
            context.add_message("assistant", "Orchestrator", synthesis)

            if round_num < max_rounds - 1:
                refinements = self._check_refinement_needed(synthesis)
                if not refinements:
                    break
                subtasks = refinements

        # Phase 4: Generate final report
        report_task = {
            "task_summary": orchestration_result,
            "agent_results": agent_results,
        }
        report_result = self.report_generator.process(report_task, context)

        return {
            "task_id": context.task_id,
            "query": query,
            "rounds": context.round_count,
            "agent_results": agent_results,
            "final_report": report_result["report"],
            "executive_summary": report_result["executive_summary"],
        }

    def _check_refinement_needed(self, synthesis: str) -> list[dict] | None:
        """Determine if further analysis rounds are needed."""
        if "further investigation" in synthesis.lower() or "discrepanc" in synthesis.lower():
            logger.info("Refinement round triggered.")
            return []
        return None


def main():
    """CLI entry point for MiMo-SignalGuard."""
    import argparse

    parser = argparse.ArgumentParser(
        description="MiMo-SignalGuard: Multi-Agent Communication Signal Intelligence System"
    )
    parser.add_argument("--query", "-q", type=str, required=True,
                        help="Signal analysis query")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Xiaomi MiMo API key")
    parser.add_argument("--base-url", type=str, default=None,
                        help="API base URL")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output file path for the report")

    args = parser.parse_args()

    system = SignalGuardSystem(api_key=args.api_key, base_url=args.base_url)
    result = system.analyze(args.query)

    print("\n" + "=" * 70)
    print("  MiMo-SignalGuard Analysis Complete")
    print("=" * 70)
    print(f"\nTask ID: {result['task_id']}")
    print(f"Collaboration Rounds: {result['rounds']}")
    print(f"\n--- Executive Summary ---\n{result['executive_summary']}")
    print(f"\n--- Full Report ---\n{result['final_report']}")

    if args.output:
        from tools.data_loader import DataLoader
        DataLoader.save_results(result, args.output)
        print(f"\nReport saved to: {args.output}")

    return result


if __name__ == "__main__":
    main()
