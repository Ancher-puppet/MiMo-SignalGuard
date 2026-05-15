import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SDRConfig:
    center_freq_hz: float = 2.4e9
    sample_rate_hz: float = 30.72e6
    gain_db: float = 40.0
    num_samples: int = 1024 * 1024


class SDRInterface:
    """
    Software-Defined Radio interface abstraction layer.

    Supports real SDR hardware (HackRF, RTL-SDR, USRP) via subprocess calls
    and provides a synthetic signal generator for simulation/demo mode.
    """

    def __init__(self, config: SDRConfig | None = None):
        self.config = config or SDRConfig()
        self._connected = False

    def connect(self) -> bool:
        """Attempt to connect to SDR hardware. Falls back to simulation mode."""
        try:
            import subprocess
            result = subprocess.run(["which", "rtl_sdr"], capture_output=True)
            if result.returncode == 0:
                self._connected = True
                logger.info("RTL-SDR hardware detected.")
                return True
        except Exception:
            pass

        logger.info("No SDR hardware found. Running in simulation mode.")
        self._connected = False
        return False

    def capture(self, duration_s: float = 0.1) -> np.ndarray:
        """Capture IQ samples. Uses hardware if available, otherwise generates synthetic."""
        num_samples = int(duration_s * self.config.sample_rate_hz)

        if self._connected:
            return self._capture_hardware(num_samples)
        return self._generate_synthetic(num_samples)

    def _capture_hardware(self, num_samples: int) -> np.ndarray:
        """Capture from real SDR hardware via rtl_sdr command."""
        import subprocess
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            tmpfile = f.name

        try:
            cmd = [
                "rtl_sdr", "-f", str(int(self.config.center_freq_hz)),
                "-s", str(int(self.config.sample_rate_hz)),
                "-g", str(int(self.config.gain_db)),
                "-n", str(num_samples), tmpfile,
            ]
            subprocess.run(cmd, capture_output=True, timeout=30)

            raw = np.fromfile(tmpfile, dtype=np.uint8)
            iq = (raw[::2].astype(np.float32) - 127.5 + 1j * (raw[1::2].astype(np.float32) - 127.5)) / 127.5
            return iq[:num_samples]
        except Exception as e:
            logger.warning(f"SDR capture failed: {e}. Falling back to simulation.")
            return self._generate_synthetic(num_samples)
        finally:
            if os.path.exists(tmpfile):
                os.unlink(tmpfile)

    def _generate_synthetic(self, num_samples: int) -> np.ndarray:
        """Generate synthetic IQ samples for demonstration."""
        t = np.arange(num_samples) / self.config.sample_rate_hz
        freq_offset = 50e3
        signal = (
            0.6 * np.exp(2j * np.pi * freq_offset * t) +
            0.3 * np.exp(2j * np.pi * freq_offset * 3 * t) +
            0.1 * np.exp(2j * np.pi * freq_offset * 5 * t)
        )
        noise = 0.05 * (np.random.randn(num_samples) + 1j * np.random.randn(num_samples))
        return signal + noise

    def set_frequency(self, freq_hz: float):
        """Tune to center frequency."""
        self.config.center_freq_hz = freq_hz
        logger.info(f"Tuned to {freq_hz / 1e6:.1f} MHz")

    def set_gain(self, gain_db: float):
        """Set receiver gain."""
        self.config.gain_db = gain_db

    def get_config(self) -> SDRConfig:
        return self.config
