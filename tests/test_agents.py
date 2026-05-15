"""Tests for MiMo-SignalGuard multi-agent system."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from signal_processing.modulation import (
    generate_qam_symbols, modulate_bits, add_awgn, compute_ber,
)
from signal_processing.filtering import (
    design_fir_filter, raised_cosine_filter, estimate_snr,
)
from signal_processing.channel_models import (
    rayleigh_channel, rician_channel, apply_channel, MIMOChannel,
    ls_estimate, water_filling_power,
)
from core.message_bus import MessageBus, Message, MessageType


class TestModulation:
    def test_bpsk_symbols(self):
        constellation = generate_qam_symbols("BPSK")
        assert len(constellation) == 2

    def test_qpsk_constellation_size(self):
        constellation = generate_qam_symbols("QPSK")
        assert len(constellation) == 4

    def test_qam64_constellation_size(self):
        constellation = generate_qam_symbols("64QAM")
        assert len(constellation) == 64

    def test_awgn_adds_noise(self):
        signal = np.ones(10000, dtype=complex)
        noisy = add_awgn(signal, snr_db=20)
        assert not np.allclose(signal, noisy)

    def test_ber_zero_noise(self):
        bits = np.random.randint(0, 2, 1000)
        recovered = bits.copy()
        assert compute_ber(bits, recovered) == 0.0


class TestFiltering:
    def test_lowpass_filter_design(self):
        taps = design_fir_filter(cutoff=1e6, fs=10e6, num_taps=51, filter_type="lowpass")
        assert len(taps) == 51
        assert np.isreal(taps).all()

    def test_rrc_filter_energy(self):
        h = raised_cosine_filter(beta=0.35, sps=8, span=6)
        assert abs(np.sum(h**2) - 1.0) < 0.01

    def test_snr_estimation(self):
        signal = np.random.randn(10000) + 1j * np.random.randn(10000)
        snr = estimate_snr(signal)
        assert snr > 0


class TestMIMOChannel:
    def test_rayleigh_dimensions(self):
        ch = rayleigh_channel(num_rx=4, num_tx=4)
        assert ch.h_matrix.shape == (4, 4)

    def test_channel_rank(self):
        ch = rayleigh_channel(num_rx=4, num_tx=2)
        assert ch.rank <= 2

    def test_rician_dimensions(self):
        ch = rician_channel(num_rx=2, num_tx=2, k_factor_db=10)
        assert ch.h_matrix.shape == (2, 2)

    def test_capacity_nonnegative(self):
        ch = rayleigh_channel(num_rx=4, num_tx=4)
        cap = ch.capacity(snr_linear=100)
        assert cap > 0

    def test_ls_estimation(self):
        ch = rayleigh_channel(num_rx=2, num_tx=2)
        pilots = np.eye(2, dtype=complex)
        rx = apply_channel(pilots, ch)
        h_est = ls_estimate(rx, pilots)
        assert h_est.shape == (2, 2)
        assert np.allclose(h_est, ch.h_matrix, atol=1e-10)

    def test_water_filling(self):
        s = np.array([3.0, 2.0, 1.0, 0.5])
        alloc = water_filling_power(s, total_power=1.0, noise_power=0.1)
        assert len(alloc) == 4
        assert np.all(alloc >= 0)
        assert abs(np.sum(alloc) - 1.0) < 0.1


class TestMessageBus:
    def test_subscribe_and_publish(self):
        bus = MessageBus()
        received = []

        def handler(msg):
            received.append(msg)

        bus.subscribe("AgentA", handler)
        msg = Message.create(MessageType.TASK, "Sender", "AgentA", {"data": "test"})
        bus.publish(msg)
        assert len(received) == 1
        assert received[0].payload["data"] == "test"

    def test_broadcast(self):
        bus = MessageBus()
        results = {"A": [], "B": []}

        bus.subscribe("A", lambda m: results["A"].append(m))
        bus.subscribe("B", lambda m: results["B"].append(m))

        msg = Message.create(MessageType.QUERY, "Orch", "*", {"q": "broadcast"})
        bus.publish(msg)
        assert len(results["A"]) == 1
        assert len(results["B"]) == 1

    def test_message_log(self):
        bus = MessageBus()
        msg = Message.create(MessageType.RESULT, "A", "B", {"x": 1})
        bus.publish(msg)
        assert len(bus.get_history()) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
