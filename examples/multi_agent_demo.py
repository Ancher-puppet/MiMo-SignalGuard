"""
Demo 2: Full Multi-Agent Collaborative Signal Analysis

Uses the MiMo API to run a complete multi-agent signal intelligence workflow.
Requires XIAOMIMIMO_API_KEY environment variable or .env file.
"""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from main import SignalGuardSystem

# Demo queries demonstrating different use cases
DEMO_QUERIES = {
    "modulation_id": (
        "Analyze the received IQ samples at 2.4 GHz with unknown modulation. "
        "Identify the modulation scheme, estimate SNR, and detect any signal impairments. "
        "The signal occupies approximately 20 MHz bandwidth and was captured in an urban environment."
    ),
    "channel_assessment": (
        "Evaluate the MIMO channel conditions for a 4x4 system at 3.5 GHz carrier frequency. "
        "The UE is moving at 30 km/h in an urban micro (UMi) scenario. "
        "Estimate the channel matrix, compute achievable capacity, and recommend optimal precoding."
    ),
    "protocol_inspection": (
        "Inspect the captured 5G NR downlink signal at 3.5 GHz. "
        "Decode the frame structure, identify the MCS being used, "
        "check for protocol anomalies, and validate the resource allocation pattern."
    ),
}


def run_demo():
    api_key = os.getenv("XIAOMIMIMO_API_KEY", "")
    base_url = os.getenv("XIAOMIMIMO_BASE_URL", "https://api.xiaomimimo.com/v1")

    if not api_key:
        print("=" * 60)
        print("  MiMo-SignalGuard: Multi-Agent Demo")
        print("=" * 60)
        print("\n[!] No MiMo API key found.")
        print("    Set XIAOMIMIMO_API_KEY in .env or environment.")
        print("    For the local DSP demo, run: python examples/signal_analysis_demo.py")
        print("\n    Expected workflow (with API):")
        print("    1. Orchestrator decomposes the task")
        print("    2. SignalProcessor analyzes modulation & impairments")
        print("    3. ChannelEstimator models MIMO propagation")
        print("    4. ProtocolAnalyzer decodes frame structure")
        print("    5. ReportGenerator compiles comprehensive report")
        return

    system = SignalGuardSystem(api_key=api_key, base_url=base_url)

    print("=" * 60)
    print("  MiMo-SignalGuard: Multi-Agent Signal Analysis")
    print("  Powered by Xiaomi MiMo API")
    print("=" * 60)

    for name, query in DEMO_QUERIES.items():
        print(f"\n{'─' * 60}")
        print(f"  Scenario: {name}")
        print(f"  Query: {query[:80]}...")
        print(f"{'─' * 60}")

        result = system.analyze(query)

        print(f"\n  Task ID: {result['task_id']}")
        print(f"  Rounds: {result['rounds']}")
        print(f"\n  Executive Summary:")
        print(f"  {result['executive_summary'][:300]}...")


if __name__ == "__main__":
    run_demo()
