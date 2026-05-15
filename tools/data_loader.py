import json
import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class DataLoader:
    """Load communication signal data from various formats."""

    @staticmethod
    def load_iq_binary(filepath: str, dtype: np.dtype = np.complex64) -> np.ndarray:
        """Load IQ samples from raw binary file."""
        raw = np.fromfile(filepath, dtype=dtype)
        return raw

    @staticmethod
    def load_iq_csv(filepath: str, i_col: str = "I", q_col: str = "Q") -> np.ndarray:
        """Load IQ samples from CSV file with I/Q columns."""
        df = pd.read_csv(filepath)
        return (df[i_col].values + 1j * df[q_col].values).astype(np.complex64)

    @staticmethod
    def load_sigml(filepath: str) -> dict[str, Any]:
        """Load signal metadata from SigMF/JSON format."""
        with open(filepath) as f:
            return json.load(f)

    @staticmethod
    def load_protocol_log(filepath: str) -> str:
        """Load protocol analysis log file."""
        return Path(filepath).read_text()

    @staticmethod
    def save_results(results: dict[str, Any], filepath: str):
        """Save analysis results to JSON."""
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
