"""
Infrared Signal Generator for Flipper Zero

Supports major IR protocols:
- NEC (9ms leader, 32-bit data, PWM encoding)
- RC5 (bi-phase/Manchester, 14 bits)
- RC6 (Manchester variant with trailer bit)
- Samsung (extended NEC variant)
- SIRC (Sony, PPM encoding)

Generates raw signal data and Flipper .ir file format.
"""

import numpy as np
from typing import Optional, List, Tuple
from dataclasses import dataclass


@dataclass
class IRConfig:
    """Configuration for IR signal generation"""
    carrier_freq: float = 38000  # 38 kHz (most common)
    sample_rate: float = 1e6  # 1 MHz
    duty_cycle: float = 0.33  # 33% duty cycle
    protocol: str = "nec"  # nec, rc5, rc6, samsung, sirc


class InfraredGenerator:
    """Generate Infrared signals for Flipper Zero training data"""

    def __init__(self, config: Optional[IRConfig] = None):
        self.config = config or IRConfig()

    def generate_carrier(self, duration_us: float, enabled: bool = True) -> np.ndarray:
        """Generate IR carrier burst

        Args:
            duration_us: Duration in microseconds
            enabled: If True, generate carrier; if False, generate silence

        Returns:
            Signal array
        """
        num_samples = int(duration_us * self.config.sample_rate / 1e6)
        t = np.arange(num_samples) / self.config.sample_rate

        if enabled:
            # Generate carrier with duty cycle
            carrier = np.sin(2 * np.pi * self.config.carrier_freq * t)
            # Apply duty cycle by zeroing portions
            cycle_samples = int(self.config.sample_rate / self.config.carrier_freq)
            on_samples = int(cycle_samples * self.config.duty_cycle)

            for i in range(0, len(carrier), cycle_samples):
                if i + on_samples < len(carrier):
                    carrier[i+on_samples:min(i+cycle_samples, len(carrier))] = 0
            return carrier
        else:
            return np.zeros(num_samples)

    def generate_nec_frame(self, address: int, command: int, extended: bool = False) -> List[Tuple[float, bool]]:
        """Generate NEC protocol frame

        NEC Format:
        - 9ms leading pulse
        - 4.5ms space
        - Address (8 or 16 bits)
        - Address inverse (if not extended)
        - Command (8 bits)
        - Command inverse (8 bits)
        - Bit encoding: 0 = 562.5us pulse + 562.5us space
        -                1 = 562.5us pulse + 1687.5us space

        Args:
            address: Address byte (0-255) or word (0-65535 for extended)
            command: Command byte (0-255)
            extended: If True, use 16-bit address

        Returns:
            List of (duration_us, carrier_on) tuples
        """
        pulses = []

        # Leading pulse burst
        pulses.append((9000, True))
        pulses.append((4500, False))

        # Build data frame
        if extended:
            # 16-bit address
            data = (address & 0xFFFF) | ((command & 0xFF) << 16) | ((~command & 0xFF) << 24)
            num_bits = 32
        else:
            # 8-bit address with inverse
            data = (address & 0xFF) | ((~address & 0xFF) << 8) | \
                   ((command & 0xFF) << 16) | ((~command & 0xFF) << 24)
            num_bits = 32

        # Encode 32 bits
        for i in range(num_bits):
            bit = (data >> i) & 1
            pulses.append((562.5, True))  # Mark
            if bit:
                pulses.append((1687.5, False))  # Logical 1 space
            else:
                pulses.append((562.5, False))   # Logical 0 space

        # Final pulse
        pulses.append((562.5, True))

        return pulses

    def generate_rc5_frame(self, address: int, command: int, toggle: int = 0) -> List[Tuple[float, bool]]:
        """Generate RC5 protocol frame

        RC5 Format (14 bits, Manchester encoding):
        - 2 start bits (both 1)
        - 1 toggle bit
        - 5-bit address
        - 6-bit command
        - Bit period: 1.778ms (889us per half-bit)

        Args:
            address: Address (0-31)
            command: Command (0-63)
            toggle: Toggle bit (0 or 1)

        Returns:
            List of (duration_us, carrier_on) tuples
        """
        # Build 14-bit frame: S1(1) S2(1) T A4 A3 A2 A1 A0 C5 C4 C3 C2 C1 C0
        frame = 0b11  # Start bits
        frame = (frame << 1) | (toggle & 1)
        frame = (frame << 5) | (address & 0x1F)
        frame = (frame << 6) | (command & 0x3F)

        pulses = []
        half_bit_us = 889  # 889us per half-bit

        # Manchester encoding: 0 = high-low, 1 = low-high
        for i in range(13, -1, -1):  # MSB first
            bit = (frame >> i) & 1
            if bit:
                # Logic 1: space then mark
                pulses.append((half_bit_us, False))
                pulses.append((half_bit_us, True))
            else:
                # Logic 0: mark then space
                pulses.append((half_bit_us, True))
                pulses.append((half_bit_us, False))

        return pulses

    def generate_samsung_frame(self, address: int, command: int) -> List[Tuple[float, bool]]:
        """Generate Samsung protocol frame (extended NEC variant)

        Samsung32 Format:
        - 4.5ms leading pulse
        - 4.5ms space
        - 16-bit custom code
        - 8-bit data
        - 8-bit data inverse

        Args:
            address: 16-bit address
            command: 8-bit command

        Returns:
            List of (duration_us, carrier_on) tuples
        """
        pulses = []

        # Leading pulse
        pulses.append((4500, True))
        pulses.append((4500, False))

        # Build data
        data = (address & 0xFFFF) | ((command & 0xFF) << 16) | ((~command & 0xFF) << 24)

        # Encode 32 bits (same as NEC)
        for i in range(32):
            bit = (data >> i) & 1
            pulses.append((560, True))
            if bit:
                pulses.append((1690, False))
            else:
                pulses.append((560, False))

        pulses.append((560, True))

        return pulses

    def generate_sirc_frame(self, command: int, address: int, bits: int = 12) -> List[Tuple[float, bool]]:
        """Generate Sony SIRC protocol frame

        SIRC Format (PPM encoding):
        - 2.4ms start pulse
        - 7-bit command
        - 5-bit address (12-bit version)
        - Bit encoding: 0 = 600us pulse + 600us space
        -                1 = 1200us pulse + 600us space

        Args:
            command: Command value
            address: Address value
            bits: Protocol variant (12, 15, or 20 bits)

        Returns:
            List of (duration_us, carrier_on) tuples
        """
        pulses = []

        # Start pulse
        pulses.append((2400, True))
        pulses.append((600, False))

        # Build frame based on bit count
        if bits == 12:
            # 7-bit command + 5-bit address
            frame = (command & 0x7F) | ((address & 0x1F) << 7)
            num_bits = 12
        elif bits == 15:
            # 7-bit command + 8-bit address
            frame = (command & 0x7F) | ((address & 0xFF) << 7)
            num_bits = 15
        elif bits == 20:
            # 7-bit command + 5-bit address + 8-bit extended
            frame = (command & 0x7F) | ((address & 0x1F) << 7) | ((address >> 5) & 0xFF) << 12
            num_bits = 20
        else:
            raise ValueError(f"Invalid SIRC bit count: {bits}")

        # Encode bits (LSB first)
        for i in range(num_bits):
            bit = (frame >> i) & 1
            if bit:
                pulses.append((1200, True))
            else:
                pulses.append((600, True))
            pulses.append((600, False))

        return pulses

    def pulses_to_signal(self, pulses: List[Tuple[float, bool]]) -> np.ndarray:
        """Convert pulse list to continuous signal

        Args:
            pulses: List of (duration_us, carrier_on) tuples

        Returns:
            Signal array
        """
        signal = []
        for duration_us, carrier_on in pulses:
            segment = self.generate_carrier(duration_us, carrier_on)
            signal.extend(segment)
        return np.array(signal)

    def pulses_to_flipper_raw(self, pulses: List[Tuple[float, bool]]) -> str:
        """Convert pulses to Flipper RAW format

        Args:
            pulses: List of (duration_us, carrier_on) tuples

        Returns:
            Timing string for Flipper (positive=pulse, negative=space)
        """
        timings = []
        for duration_us, carrier_on in pulses:
            duration_int = int(duration_us)
            if carrier_on:
                timings.append(str(duration_int))
            else:
                timings.append(str(-duration_int))
        return ' '.join(timings)

    def generate_signal(self, address: int = None, command: int = None, **kwargs) -> dict:
        """Generate IR signal based on configured protocol

        Args:
            address: Protocol address
            command: Protocol command
            **kwargs: Protocol-specific parameters

        Returns:
            Dictionary with signal and metadata
        """
        # Generate random values if not provided
        if address is None:
            address = np.random.randint(0, 256)
        if command is None:
            command = np.random.randint(0, 256)

        # Generate pulses based on protocol
        if self.config.protocol == "nec":
            pulses = self.generate_nec_frame(address, command, extended=kwargs.get('extended', False))
        elif self.config.protocol == "rc5":
            pulses = self.generate_rc5_frame(address & 0x1F, command & 0x3F, toggle=kwargs.get('toggle', 0))
        elif self.config.protocol == "samsung":
            pulses = self.generate_samsung_frame(address, command)
        elif self.config.protocol == "sirc":
            pulses = self.generate_sirc_frame(command, address, bits=kwargs.get('bits', 12))
        else:
            raise ValueError(f"Unknown protocol: {self.config.protocol}")

        # Convert to signal
        signal = self.pulses_to_signal(pulses)

        return {
            'signal': signal,
            'pulses': pulses,
            'protocol': self.config.protocol,
            'address': address,
            'command': command,
            'carrier_freq': self.config.carrier_freq,
            'sample_rate': self.config.sample_rate,
            'metadata': {
                'duration': len(signal) / self.config.sample_rate,
                'num_samples': len(signal),
                'num_pulses': len(pulses),
            }
        }

    def to_flipper_ir(self, address: int, command: int, name: str = "Signal", **kwargs) -> str:
        """Generate Flipper .ir file format

        Args:
            address: Protocol address
            command: Protocol command
            name: Signal name
            **kwargs: Protocol-specific parameters

        Returns:
            Flipper .ir file content
        """
        result = self.generate_signal(address, command, **kwargs)

        if self.config.protocol == "nec":
            # Parsed format for NEC
            output = f"""Filetype: IR signals file
Version: 1
#
name: {name}
type: parsed
protocol: NEC
address: {address:02X} 00 00 00
command: {command:02X} 00 00 00
"""
        elif self.config.protocol == "samsung":
            output = f"""Filetype: IR signals file
Version: 1
#
name: {name}
type: parsed
protocol: Samsung32
address: {address:04X} 00 00
command: {command:02X} 00 00 00
"""
        else:
            # RAW format for other protocols
            raw_data = self.pulses_to_flipper_raw(result['pulses'])
            output = f"""Filetype: IR signals file
Version: 1
#
name: {name}
type: raw
frequency: {int(self.config.carrier_freq)}
duty_cycle: {self.config.duty_cycle}
data: {raw_data}
"""

        return output


if __name__ == "__main__":
    # Example usage
    print("=== NEC IR Generator ===")
    config_nec = IRConfig(protocol="nec", carrier_freq=38000)
    generator_nec = InfraredGenerator(config_nec)

    result = generator_nec.generate_signal(address=0x40, command=0x1A)
    print(f"Protocol: {result['protocol']}")
    print(f"Address: 0x{result['address']:02X}")
    print(f"Command: 0x{result['command']:02X}")
    print(f"Duration: {result['metadata']['duration']*1000:.2f} ms")
    print(f"Pulses: {result['metadata']['num_pulses']}")

    flipper_ir = generator_nec.to_flipper_ir(0x40, 0x1A, name="TV_Power")
    print("\nFlipper .ir format:")
    print(flipper_ir)

    print("\n=== RC5 IR Generator ===")
    config_rc5 = IRConfig(protocol="rc5", carrier_freq=36000)
    generator_rc5 = InfraredGenerator(config_rc5)

    result_rc5 = generator_rc5.generate_signal(address=0x05, command=0x0C, toggle=1)
    print(f"Protocol: {result_rc5['protocol']}")
    print(f"Address: 0x{result_rc5['address']:02X}")
    print(f"Command: 0x{result_rc5['command']:02X}")
    print(f"Duration: {result_rc5['metadata']['duration']*1000:.2f} ms")

    print("\n=== SIRC IR Generator ===")
    config_sirc = IRConfig(protocol="sirc", carrier_freq=40000)
    generator_sirc = InfraredGenerator(config_sirc)

    result_sirc = generator_sirc.generate_signal(command=0x15, address=0x01, bits=12)
    print(f"Protocol: {result_sirc['protocol']}")
    print(f"Command: 0x{result_sirc['command']:02X}")
    print(f"Address: 0x{result_sirc['address']:02X}")
    print(f"Duration: {result_sirc['metadata']['duration']*1000:.2f} ms")
