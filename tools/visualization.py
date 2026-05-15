from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from signal_processing.fft_analyzer import SpectrumResult


class Visualizer:
    """Generate publication-quality visualizations for signal analysis reports."""

    OUTPUT_DIR = Path("outputs/figures")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def plot_spectrum(cls, spectrum: SpectrumResult, title: str = "Power Spectrum",
                      save_path: Optional[str] = None) -> str:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(spectrum.frequencies / 1e6, spectrum.power_spectrum, linewidth=0.8)
        ax.set_xlabel("Frequency (MHz)")
        ax.set_ylabel("Power (dB)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        for pf in spectrum.peak_frequencies:
            ax.axvline(x=pf / 1e6, color="red", linestyle="--", alpha=0.7)

        path = save_path or str(cls.OUTPUT_DIR / "spectrum.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    @classmethod
    def plot_constellation(cls, symbols: np.ndarray, title: str = "Constellation Diagram",
                           save_path: Optional[str] = None) -> str:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(symbols.real, symbols.imag, s=1, alpha=0.5, color="steelblue")
        ax.set_xlabel("In-Phase (I)")
        ax.set_ylabel("Quadrature (Q)")
        ax.set_title(title)
        ax.axhline(y=0, color="gray", linewidth=0.5)
        ax.axvline(x=0, color="gray", linewidth=0.5)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

        path = save_path or str(cls.OUTPUT_DIR / "constellation.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    @classmethod
    def plot_spectrogram(cls, f: np.ndarray, t: np.ndarray, Sxx: np.ndarray,
                         title: str = "Spectrogram", save_path: Optional[str] = None) -> str:
        fig, ax = plt.subplots(figsize=(10, 5))
        pcm = ax.pcolormesh(t * 1e3, f / 1e6, Sxx, shading="auto", cmap="inferno")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Frequency (MHz)")
        ax.set_title(title)
        fig.colorbar(pcm, ax=ax, label="Power (dB)")

        path = save_path or str(cls.OUTPUT_DIR / "spectrogram.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    @classmethod
    def plot_ber_curve(cls, snr_range_db: np.ndarray, ber_values: np.ndarray,
                       label: str = "Simulated",
                       save_path: Optional[str] = None) -> str:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogy(snr_range_db, ber_values, "o-", label=label, linewidth=1.5)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("BER")
        ax.set_title("Bit Error Rate vs SNR")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend()

        path = save_path or str(cls.OUTPUT_DIR / "ber_curve.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    @classmethod
    def plot_mimo_capacity(cls, snr_range_db: np.ndarray, capacity: np.ndarray,
                           num_tx: int, num_rx: int,
                           save_path: Optional[str] = None) -> str:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(snr_range_db, capacity, linewidth=2, label=f"{num_tx}x{num_rx} MIMO")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Capacity (bps/Hz)")
        ax.set_title(f"MIMO Channel Capacity ({num_tx}x{num_rx})")
        ax.grid(True, alpha=0.3)
        ax.legend()

        path = save_path or str(cls.OUTPUT_DIR / "mimo_capacity.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
