# MiMo-SignalGuard
## Multi-Agent Collaborative Communication Signal Intelligence System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![MiMo](https://img.shields.io/badge/Powered%20by-Xiaomi%20MiMo-orange)](https://platform.xiaomimimo.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**MiMo-SignalGuard** is a multi-agent collaborative system designed for intelligent communication signal processing and analysis. Built on Xiaomi's MiMo API and classical DSP algorithms, it combines **LLM-powered reasoning** with **physics-based signal processing** to deliver comprehensive communication intelligence.

> Built for the [Xiaomi MiMo Orbit 百万亿Token Creator Incentive Program](https://100t.xiaomimimo.com).

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Orchestrator Agent                        │
│          (Task Decomposition & Multi-Agent Coordination)      │
└──────┬────────────────┬──────────────────┬───────────────────┘
       │                │                  │
       ▼                ▼                  ▼
┌─────────────┐ ┌─────────────┐ ┌──────────────────┐
│  Signal     │ │  Channel    │ │  Protocol        │
│  Processor  │ │  Estimator  │ │  Analyzer        │
│  Agent      │ │  Agent      │ │  Agent           │
├─────────────┤ ├─────────────┤ ├──────────────────┤
│ • Modulation│ │ • MIMO Est  │ │ • Frame Decode   │
│   Classify  │ │ • Prop Model│ │ • MCS Analysis   │
│ • Filter    │ │ • Beamform  │ │ • Anomaly Detect │
│   Design    │ │ • Precoding │ │ • Stack Analysis │
│ • Impairment│ │ • Capacity  │ │ • Security Audit │
│   Detection │ │   Analysis  │ │                  │
└──────┬───────┘ └──────┬──────┘ └────────┬─────────┘
       │                │                  │
       └────────────────┼──────────────────┘
                        │
                        ▼
              ┌─────────────────┐
              │  Report         │
              │  Generator      │
              │  Agent          │
              └─────────────────┘
```

### Agents

| Agent | Role | Key Capabilities |
|-------|------|------------------|
| **Orchestrator** | Task decomposition & coordination | Query understanding, subtask dispatch, result synthesis, debate facilitation |
| **Signal Processor** | Digital signal processing | Modulation recognition, filter design, anomaly detection, EVM/BER analysis |
| **Channel Estimator** | MIMO channel modeling | LS/MMSE estimation, propagation modeling (3GPP CDL/TDL), beamforming design, water-filling |
| **Protocol Analyzer** | Communication protocol stack analysis | Frame decoding, MCS recommendation, protocol anomaly detection, 5G NR/LTE/WiFi analysis |
| **Report Generator** | Technical report compilation | Multi-agent result synthesis, comprehensive technical reports, executive summaries |

### Collaboration Mechanism

1. **Task Decomposition** — Orchestrator breaks down user query into specialized subtasks
2. **Parallel Processing** — Specialized agents process subtasks concurrently
3. **Multi-Round Debate** — Agents compare findings, resolve discrepancies through iterative refinement
4. **Consensus Synthesis** — Orchestrator synthesizes results with confidence scoring
5. **Report Generation** — Comprehensive technical report with actionable recommendations

---

## Project Structure

```
XiaomiMIMO/
├── main.py                          # Main pipeline & CLI entry point
├── requirements.txt                 # Python dependencies
├── .env.example                     # API key configuration template
├── README.md
│
├── config/
│   ├── __init__.py
│   ├── settings.py                  # Configuration loader (YAML + env)
│   └── agent_config.yaml            # Agent system prompts & parameters
│
├── core/
│   ├── __init__.py
│   ├── mimo_client.py               # Xiaomi MiMo API client (OpenAI-compatible)
│   ├── agent_base.py                # Abstract base agent & shared context
│   └── message_bus.py               # Event-driven inter-agent message bus
│
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py              # Master coordinator agent
│   ├── signal_processor.py          # DSP & modulation analysis agent
│   ├── channel_estimator.py         # MIMO channel estimation agent
│   ├── protocol_analyzer.py         # Protocol stack analysis agent
│   └── report_generator.py          # Technical report compilation agent
│
├── signal_processing/
│   ├── __init__.py
│   ├── modulation.py                # QAM/BPSK/QPSK modulation, AWGN, EVM, BER
│   ├── filtering.py                 # FIR/RRC filter design, matched filter, SNR estimation
│   ├── fft_analyzer.py              # Spectrum/spectrogram analysis, cyclic autocorrelation
│   └── channel_models.py            # Rayleigh/Rician MIMO channel, LS/MMSE est, water-filling
│
├── tools/
│   ├── __init__.py
│   ├── sdr_interface.py             # SDR hardware abstraction (RTL-SDR, HackRF, simulation)
│   ├── data_loader.py               # IQ binary/CSV/SigMF/protocol log loader
│   └── visualization.py             # Spectrum, constellation, spectrogram, BER, capacity plots
│
├── examples/
│   ├── __init__.py
│   ├── signal_analysis_demo.py      # Local DSP demo (no API key needed)
│   └── multi_agent_demo.py          # Full multi-agent pipeline demo (API key required)
│
└── tests/
    ├── __init__.py
    └── test_agents.py               # Unit tests for modulation, filtering, MIMO, message bus
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Copy the environment template and add your MiMo API key:

```bash
cp .env.example .env
# Edit .env and set XIAOMIMIMO_API_KEY=your_key_here
```

Get your API key at [platform.xiaomimimo.com](https://platform.xiaomimimo.com).

### 3. Run Local DSP Demo (No API Key Required)

```bash
python examples/signal_analysis_demo.py
```

This demonstrates:
- 64QAM modulation with 4x4 MIMO
- Rayleigh/Rician channel modeling
- LS channel estimation
- Spectrum analysis & visualization
- Water-filling power allocation

### 4. Run Full Multi-Agent Pipeline

```bash
# Single query analysis
python main.py -q "Analyze this 5G NR signal at 3.5 GHz for modulation and protocol anomalies"

# Run all demo scenarios
python examples/multi_agent_demo.py

# Save report to file
python main.py -q "Estimate 4x4 MIMO channel capacity at 28 GHz mmWave" -o report.json
```

### 5. Run Tests

```bash
python -m pytest tests/ -v
```

---

## Example Output

```
======================================================================
  MiMo-SignalGuard: MIMO Signal Processing Demo
======================================================================

[1] Generating 64QAM modulated signal...
[2] Creating 4x4 MIMO Rayleigh fading channel...
    Channel rank: 4
    Condition number: 5.87
    Capacity at 20dB SNR: 18.42 bps/Hz
[3] Transmitting through MIMO channel with AWGN...
[4] Performing channel estimation...
    LS estimation Frobenius error: 0.0012
[5] Analyzing signal spectrum...
    Peak frequency: 0.05 MHz
    Occupied bandwidth: 19.85 MHz
[6] Estimated SNR: 14.8 dB
[7] Computing water-filling power allocation...
    Power allocation across 4 eigenmodes: [0.38, 0.31, 0.22, 0.09]
[8] Generating visualizations...
    Spectrum plot: outputs/figures/spectrum.png
    Constellation plot: outputs/figures/constellation.png
    Spectrogram plot: outputs/figures/spectrogram.png
    Capacity plot: outputs/figures/mimo_capacity.png
```

---

## Technical Background

### Why Multi-Agent for Communication Signals?

Communication signal analysis traditionally requires expertise across multiple domains:
- **Signal Processing** — modulation, filtering, spectral analysis
- **Channel Modeling** — MIMO, propagation, beamforming
- **Protocol Stack** — frame structure, coding, resource allocation

A single model struggles to hold all this domain knowledge simultaneously. By deploying **specialized agents** that each focus on one domain and **collaboratively debate** findings, we achieve higher accuracy and more comprehensive analysis than a monolithic approach.

### Xiaomi MiMo API Integration

MiMo-SignalGuard uses the Xiaomi MiMo API as its reasoning backend. The API is **OpenAI-compatible**, making it easy to swap between MiMo, GPT, or other providers. Key features leveraged:

- **System prompts** — Each agent has a carefully engineered system prompt defining its domain expertise
- **Multi-turn conversations** — Agents maintain dialogue history for iterative refinement
- **Structured outputs** — Agents return JSON-structured analysis for programmatic consumption
- **High throughput** — Parallel agent invocation maximizes throughput

### Signal Processing Capabilities

| Capability | Methods |
|------------|---------|
| Modulation | BPSK, QPSK, 16/64/256QAM, OFDM recognition |
| Channel Estimation | LS, MMSE, with pilot-based training |
| Channel Models | Rayleigh, Rician, 3GPP CDL-A/B/C, TDL-A/B/C |
| Filtering | FIR (windowed), RRC pulse shaping, matched filter |
| Spectral Analysis | FFT power spectrum, spectrogram, cyclic autocorrelation |
| Performance Metrics | EVM, BER, SNR estimation, channel capacity |

---

## Application Scenarios

- **Software-Defined Radio (SDR)** signal intelligence
- **5G NR / LTE** network optimization & troubleshooting
- **Spectrum monitoring** and interference detection
- **Communication system design** verification
- **Academic research** in wireless communications
- **Protocol reverse engineering** and security auditing

---

## Configuration

Edit `config/agent_config.yaml` to customize agent behavior:

```yaml
agents:
  signal_processor:
    model: "MiMo-V2.5-Pro"     # Model selection
    temperature: 0.2            # Lower = more deterministic
    max_tokens: 4096            # Response length

collaboration:
  max_rounds: 5                 # Max debate rounds
  consensus_threshold: 0.85     # Agreement threshold
  debate_mode: true             # Enable agent debate

signal_processing:
  sample_rate: 30.72e6          # Default SDR sample rate
  fft_size: 2048                # FFT size for spectrum analysis
```

---

## Requirements

- Python 3.10+
- Xiaomi MiMo API key (for LLM-powered agents)
- Optional: RTL-SDR / HackRF hardware (for live signal capture)

---

## License

MIT License — See [LICENSE](LICENSE) file.

---

## Acknowledgments

Built for the **Xiaomi MiMo Orbit 百万亿Token Creator Incentive Program**.  
Special thanks to Xiaomi for democratizing AI access for developers worldwide.
