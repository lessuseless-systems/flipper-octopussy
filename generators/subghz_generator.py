"""
Sub-GHz Signal Generator for Flipper Zero

Supports OOK, ASK, FSK, GFSK modulations at common frequencies:
- 315 MHz, 433.92 MHz, 868 MHz, 915 MHz

Generates both Flipper .sub file format and raw IQ samples for ML training.
"""

import numpy as np
from typing import Union, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SubGhzConfig:
    """Configuration for Sub-GHz signal generation"""
    frequency: float = 433.92e6  # Hz
    sample_rate: float = 1e6  # 1 MHz
    modulation: str = "ook"  # ook, ask, fsk, gfsk
    bit_rate: int = 1000  # bps
    deviation: float = 25e3  # FSK deviation (Hz)
    amplitude: float = 1.0


class SubGhzGenerator:
    """Generate Sub-GHz signals for Flipper Zero training data"""

    def __init__(self, config: Optional[SubGhzConfig] = None):
        self.config = config or SubGhzConfig()

    def generate_bitstream(self, length: int, pattern: Optional[str] = None) -> str:
        """Generate random or patterned bitstream

        Args:
            length: Number of bits
            pattern: Optional pattern like 'alternating', 'preamble', or custom binary string

        Returns:
            Binary string of specified length
        """
        if pattern == 'alternating':
            return '01' * (length // 2) + ('0' if length % 2 else '')
        elif pattern == 'preamble':
            # Common preamble: alternating bits followed by sync word
            preamble = '10101010' * 4  # 32-bit preamble
            sync = '1100110011001100'   # 16-bit sync
            data_len = length - len(preamble) - len(sync)
            data = ''.join([str(np.random.randint(0, 2)) for _ in range(max(0, data_len))])
            return (preamble + sync + data)[:length]
        elif pattern and all(c in '01' for c in pattern):
            # Custom pattern, repeat to fill length
            repeats = (length // len(pattern)) + 1
            return (pattern * repeats)[:length]
        else:
            # Random bits
            return ''.join([str(np.random.randint(0, 2)) for _ in range(length)])

    def ook_modulate(self, bitstream: str) -> np.ndarray:
        """On-Off Keying modulation

        Args:
            bitstream: Binary string

        Returns:
            Complex IQ samples
        """
        samples_per_bit = int(self.config.sample_rate / self.config.bit_rate)
        signal = []

        for bit in bitstream:
            if bit == '1':
                # Carrier on
                t = np.linspace(0, 1/self.config.bit_rate, samples_per_bit)
                carrier = self.config.amplitude * np.exp(1j * 2 * np.pi * self.config.frequency * t)
            else:
                # Carrier off
                carrier = np.zeros(samples_per_bit, dtype=complex)
            signal.extend(carrier)

        return np.array(signal)

    def ask_modulate(self, bitstream: str, levels: int = 2) -> np.ndarray:
        """Amplitude Shift Keying modulation

        Args:
            bitstream: Binary string
            levels: Number of amplitude levels (2 for binary, 4 for 4-ASK, etc.)

        Returns:
            Complex IQ samples
        """
        samples_per_bit = int(self.config.sample_rate / self.config.bit_rate)
        signal = []

        # Convert bits to symbols (for multi-level ASK)
        bits_per_symbol = int(np.log2(levels))

        for i in range(0, len(bitstream), bits_per_symbol):
            symbol_bits = bitstream[i:i+bits_per_symbol]
            if len(symbol_bits) < bits_per_symbol:
                symbol_bits += '0' * (bits_per_symbol - len(symbol_bits))

            symbol_value = int(symbol_bits, 2)
            amplitude = self.config.amplitude * (symbol_value / (levels - 1))

            t = np.linspace(0, bits_per_symbol/self.config.bit_rate, samples_per_bit * bits_per_symbol)
            carrier = amplitude * np.exp(1j * 2 * np.pi * self.config.frequency * t)
            signal.extend(carrier)

        return np.array(signal)

    def fsk_modulate(self, bitstream: str, continuous_phase: bool = False) -> np.ndarray:
        """Frequency Shift Keying modulation

        Args:
            bitstream: Binary string
            continuous_phase: If True, use CPFSK for smooth phase transitions

        Returns:
            Complex IQ samples
        """
        samples_per_bit = int(self.config.sample_rate / self.config.bit_rate)
        signal = []
        phase = 0.0  # For continuous phase

        for bit in bitstream:
            if bit == '1':
                freq = self.config.frequency + self.config.deviation
            else:
                freq = self.config.frequency - self.config.deviation

            t = np.linspace(0, 1/self.config.bit_rate, samples_per_bit)

            if continuous_phase:
                # CPFSK: maintain phase continuity
                carrier = self.config.amplitude * np.exp(1j * (2 * np.pi * freq * t + phase))
                phase = (2 * np.pi * freq * t[-1] + phase) % (2 * np.pi)
            else:
                carrier = self.config.amplitude * np.exp(1j * 2 * np.pi * freq * t)

            signal.extend(carrier)

        return np.array(signal)

    def gfsk_modulate(self, bitstream: str, bt: float = 0.5) -> np.ndarray:
        """Gaussian Frequency Shift Keying modulation

        Args:
            bitstream: Binary string
            bt: Bandwidth-time product for Gaussian filter

        Returns:
            Complex IQ samples
        """
        # Convert bits to NRZ: 0 -> -1, 1 -> +1
        nrz = np.array([1 if b == '1' else -1 for b in bitstream])

        # Upsample
        samples_per_bit = int(self.config.sample_rate / self.config.bit_rate)
        upsampled = np.repeat(nrz, samples_per_bit)

        # Gaussian filter
        filter_len = 4 * samples_per_bit
        t = np.linspace(-2, 2, filter_len)
        gaussian = np.exp(-2 * np.pi**2 * bt**2 * t**2 / np.log(2))
        gaussian /= gaussian.sum()

        # Filter and integrate
        filtered = np.convolve(upsampled, gaussian, mode='same')
        phase = 2 * np.pi * self.config.deviation / self.config.bit_rate * np.cumsum(filtered) / self.config.sample_rate

        # Modulate
        t_total = np.arange(len(phase)) / self.config.sample_rate
        signal = self.config.amplitude * np.exp(1j * (2 * np.pi * self.config.frequency * t_total + phase))

        return signal

    def generate_signal(self, bitstream_length: int = 100, pattern: Optional[str] = None) -> dict:
        """Generate complete Sub-GHz signal

        Args:
            bitstream_length: Length of data in bits
            pattern: Bitstream pattern

        Returns:
            Dictionary with signal data and metadata
        """
        bitstream = self.generate_bitstream(bitstream_length, pattern)

        # Select modulation
        if self.config.modulation.lower() == 'ook':
            signal = self.ook_modulate(bitstream)
        elif self.config.modulation.lower() == 'ask':
            signal = self.ask_modulate(bitstream)
        elif self.config.modulation.lower() == 'fsk':
            signal = self.fsk_modulate(bitstream, continuous_phase=False)
        elif self.config.modulation.lower() == 'gfsk':
            signal = self.gfsk_modulate(bitstream)
        elif self.config.modulation.lower() == 'cpfsk':
            signal = self.fsk_modulate(bitstream, continuous_phase=True)
        else:
            raise ValueError(f"Unknown modulation: {self.config.modulation}")

        return {
            'signal': signal,
            'bitstream': bitstream,
            'modulation': self.config.modulation,
            'frequency': self.config.frequency,
            'sample_rate': self.config.sample_rate,
            'bit_rate': self.config.bit_rate,
            'metadata': {
                'duration': len(signal) / self.config.sample_rate,
                'num_samples': len(signal),
                'num_bits': len(bitstream),
            }
        }

    def to_flipper_sub_raw(self, bitstream: str, pulse_us: int = 333) -> str:
        """Generate Flipper .sub RAW format

        Args:
            bitstream: Binary string
            pulse_us: Pulse duration in microseconds

        Returns:
            Flipper .sub file content
        """
        output = f"""Filetype: Flipper SubGhz RAW File
Version: 1
Frequency: {int(self.config.frequency)}
Preset: FuriHalSubGhzPresetOok650Async
Protocol: RAW
RAW_Data: """

        timing_data = []
        for bit in bitstream:
            if bit == '1':
                # High pulse, low pulse
                timing_data.append(f"{pulse_us} -{pulse_us}")
            else:
                # Short high, long low
                timing_data.append(f"{pulse_us//3} -{pulse_us*2}")

        output += " ".join(timing_data)
        return output

    def to_flipper_sub_parsed(self, bitstream: str, protocol: str = "Princeton",
                              te: int = 400) -> str:
        """Generate Flipper .sub parsed format

        Args:
            bitstream: Binary string (will be hex encoded)
            protocol: Protocol name (Princeton, KeeLoq, etc.)
            te: Time element in microseconds

        Returns:
            Flipper .sub file content
        """
        # Convert bitstream to hex
        bit_count = len(bitstream)
        # Pad to byte boundary
        padded = bitstream + '0' * (8 - len(bitstream) % 8 if len(bitstream) % 8 else 0)
        hex_bytes = []
        for i in range(0, len(padded), 8):
            byte = padded[i:i+8]
            hex_bytes.append(f"{int(byte, 2):02X}")

        key_data = " ".join(hex_bytes)

        output = f"""Filetype: Flipper SubGhz Key File
Version: 1
Frequency: {int(self.config.frequency)}
Preset: FuriHalSubGhzPresetOok650Async
Protocol: {protocol}
Bit: {bit_count}
Key: {key_data}
TE: {te}
"""
        return output


if __name__ == "__main__":
    # Example usage
    config = SubGhzConfig(
        frequency=433.92e6,
        modulation="ook",
        bit_rate=1000
    )

    generator = SubGhzGenerator(config)

    # Generate signal
    result = generator.generate_signal(bitstream_length=64, pattern='preamble')
    print(f"Generated {result['metadata']['num_samples']} samples")
    print(f"Duration: {result['metadata']['duration']*1000:.2f} ms")
    print(f"Bitstream: {result['bitstream'][:32]}...")

    # Generate Flipper format
    flipper_raw = generator.to_flipper_sub_raw(result['bitstream'])
    print("\nFlipper RAW format:")
    print(flipper_raw[:200] + "...")
