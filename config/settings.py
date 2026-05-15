import os
import yaml
from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

CONFIG_DIR = Path(__file__).parent


class AgentConfig(BaseModel):
    name: str
    model: str
    temperature: float
    max_tokens: int
    system_prompt: str


class CollaborationConfig(BaseModel):
    max_rounds: int
    consensus_threshold: float
    debate_mode: bool


class SignalProcessingConfig(BaseModel):
    sample_rate: float
    fft_size: int
    default_modulations: list[str]


class AppConfig(BaseModel):
    agents: dict[str, AgentConfig]
    collaboration: CollaborationConfig
    signal_processing: SignalProcessingConfig


def load_config() -> AppConfig:
    config_path = CONFIG_DIR / "agent_config.yaml"
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    agents = {k: AgentConfig(**v) for k, v in raw["agents"].items()}
    collaboration = CollaborationConfig(**raw["collaboration"])
    signal_proc = SignalProcessingConfig(**raw["signal_processing"])

    return AppConfig(
        agents=agents,
        collaboration=collaboration,
        signal_processing=signal_proc,
    )


MIMO_API_KEY = os.getenv("XIAOMIMIMO_API_KEY", "")
MIMO_BASE_URL = os.getenv("XIAOMIMIMO_BASE_URL", "https://api.xiaomimimo.com/v1")
MIMO_MODEL = os.getenv("XIAOMIMIMO_MODEL", "MiMo-V2.5-Pro")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

app_config = load_config()
