import numpy as np
from scipy import signal
from typing import Literal

MODULATION_SCHEMES = {
    "BPSK": {"bits_per_symbol": 1, "order": 2},
    "QPSK": {"bits_per_symbol": 2, "order": 4},
    "16QAM": {"bits_per_symbol": 4, "order": 16},
    "64QAM": {"bits_per_symbol": 6, "order": 64},
    "256QAM": {"bits_per_symbol": 8, "order": 256},
}


def generate_qam_symbols(modulation: str) -> np.ndarray:
    """Generate the ideal constellation symbols for a given QAM modulation."""
    if modulation == "BPSK":
        return np.array([-1 + 0j, 1 + 0j]) / np.sqrt(2)

    order = MODULATION_SCHEMES[modulation]["order"]
    m = int(np.sqrt(order))
    real = np.arange(-m + 1, m, 2)
    imag = np.arange(-m + 1, m, 2)
    constellation = (real[:, None] + 1j * imag[None, :]).flatten()
    constellation /= np.sqrt(np.mean(np.abs(constellation) ** 2))
    return constellation


def modulate_bits(bits: np.ndarray, modulation: str) -> np.ndarray:
    """Map bits to complex symbols using the specified modulation scheme."""
    if modulation == "BPSK":
        return 2.0 * bits - 1.0

    order = MODULATION_SCHEMES[modulation]["order"]
    m = int(np.sqrt(order))
    bps = MODULATION_SCHEMES[modulation]["bits_per_symbol"]
    symbols_per_chunk = len(bits) // bps
    bits = bits[:symbols_per_chunk * bps]
    bit_chunks = bits.reshape(-1, bps)

    k = bps // 2
    real_bits = bit_chunks[:, :k]
    imag_bits = bit_chunks[:, k:]

    real_vals = 2 * np.packbits(real_bits.astype(np.uint8), axis=-1, bitorder="big").flatten()[:len(real_bits)] - (2**k - 1)
    imag_vals = 2 * np.packbits(imag_bits.astype(np.uint8), axis=-1, bitorder="big").flatten()[:len(imag_bits)] - (2**k - 1)

    symbols = real_vals + 1j * imag_vals
    symbols /= np.sqrt((2 * (m - 1) ** 2) / 3)
    return symbols


def add_awgn(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """Add Additive White Gaussian Noise to a signal."""
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
    )
    return signal + noise


def compute_evm(received: np.ndarray, reference: np.ndarray) -> float:
    """Compute Error Vector Magnitude in percent."""
    error = received - reference
    evm = np.sqrt(np.mean(np.abs(error) ** 2) / np.mean(np.abs(reference) ** 2)) * 100
    return evm


def compute_ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """Compute Bit Error Rate."""
    errors = np.sum(tx_bits != rx_bits)
    return errors / len(tx_bits)
