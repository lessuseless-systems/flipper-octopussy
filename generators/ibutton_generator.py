"""
iButton (1-Wire) Signal Generator for Flipper Zero

Supports Dallas Semiconductor 1-Wire protocol:
- DS1990A (64-bit ROM only)
- Precise timing requirements
- CRC-8 calculation

Generates raw signal data and Flipper .ibtn file format.
"""

import numpy as np
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class iButtonConfig:
    """Configuration for iButton signal generation"""
    sample_rate: float = 1e6  # 1 MHz
    protocol: str = "ds1990a"  # ds1990a (ROM only key)


class iButtonGenerator:
    """Generate iButton (1-Wire) signals for Flipper Zero training data"""

    # 1-Wire timing parameters (microseconds)
    RESET_LOW_MIN = 480
    RESET_LOW_TYP = 500
    RESET_HIGH = 480
    PRESENCE_LOW = 60
    PRESENCE_HIGH = 240

    WRITE_1_LOW = 10
    WRITE_0_LOW = 80
    WRITE_RECOVERY = 10

    READ_LOW = 10
    READ_SAMPLE = 15
    READ_RECOVERY = 55

    SLOT_DURATION = 120  # Total slot time

    # CRC-8 polynomial: x^8 + x^5 + x^4 + 1
    CRC_POLY = 0x8C

    def __init__(self, config: Optional[iButtonConfig] = None):
        self.config = config or iButtonConfig()

    def calculate_crc8(self, data: List[int]) -> int:
        """Calculate CRC-8 for 1-Wire protocol

        Polynomial: x^8 + x^5 + x^4 + 1 (0x8C)

        Args:
            data: List of bytes

        Returns:
            CRC-8 value
        """
        crc = 0
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x01:
                    crc = (crc >> 1) ^ self.CRC_POLY
                else:
                    crc >>= 1
        return crc

    def generate_rom_code(self, family_code: int = 0x01) -> List[int]:
        """Generate 64-bit ROM code

        ROM structure (8 bytes):
        - Byte 0: Family code (0x01 for DS1990A)
        - Bytes 1-6: Unique 48-bit serial number
        - Byte 7: CRC-8 of first 7 bytes

        Args:
            family_code: 1-Wire family code (default 0x01 for DS1990A)

        Returns:
            List of 8 bytes
        """
        rom = [family_code]

        # Generate 6 random bytes for serial number
        serial = [np.random.randint(0, 256) for _ in range(6)]
        rom.extend(serial)

        # Calculate CRC
        crc = self.calculate_crc8(rom)
        rom.append(crc)

        return rom

    def generate_reset_pulse(self) -> List[Tuple[float, int]]:
        """Generate reset pulse and presence detection

        Sequence:
        1. Master pulls low for 480-960us
        2. Master releases (high) for 480us
        3. Slave responds with presence pulse (60-240us low)

        Returns:
            List of (duration_us, level) tuples
        """
        pulses = []

        # Reset pulse (master pulls low)
        pulses.append((self.RESET_LOW_TYP, 0))

        # Release and wait for presence
        pulses.append((self.PRESENCE_LOW, 1))

        # Presence pulse (slave pulls low)
        pulses.append((self.PRESENCE_LOW, 0))

        # Recovery
        pulses.append((self.RESET_HIGH - self.PRESENCE_LOW, 1))

        return pulses

    def write_bit(self, bit: int) -> List[Tuple[float, int]]:
        """Generate write bit slot

        Write 1: Pull low for 10-15us, then release
        Write 0: Pull low for 60-120us, then release

        Args:
            bit: 0 or 1

        Returns:
            List of (duration_us, level) tuples
        """
        pulses = []

        if bit == 1:
            # Write 1: short low pulse
            pulses.append((self.WRITE_1_LOW, 0))
            pulses.append((self.SLOT_DURATION - self.WRITE_1_LOW, 1))
        else:
            # Write 0: long low pulse
            pulses.append((self.WRITE_0_LOW, 0))
            pulses.append((self.SLOT_DURATION - self.WRITE_0_LOW, 1))

        return pulses

    def read_bit(self, bit: int) -> List[Tuple[float, int]]:
        """Generate read bit slot

        Read sequence:
        1. Master pulls low for 1-15us
        2. Master samples at 15us
        3. Slave holds line according to bit value
        4. Recovery time

        Args:
            bit: Bit value being read (from slave perspective)

        Returns:
            List of (duration_us, level) tuples
        """
        pulses = []

        # Master initiates read
        pulses.append((self.READ_LOW, 0))

        # Slave responds
        if bit == 1:
            # Bit 1: release line (pulled high by resistor)
            pulses.append((self.SLOT_DURATION - self.READ_LOW, 1))
        else:
            # Bit 0: hold line low
            pulses.append((self.READ_SAMPLE, 0))
            pulses.append((self.SLOT_DURATION - self.READ_LOW - self.READ_SAMPLE, 1))

        return pulses

    def write_byte(self, byte: int) -> List[Tuple[float, int]]:
        """Write a byte (LSB first)

        Args:
            byte: Byte value (0-255)

        Returns:
            List of (duration_us, level) tuples
        """
        pulses = []
        for i in range(8):
            bit = (byte >> i) & 1
            pulses.extend(self.write_bit(bit))
        return pulses

    def read_byte(self, byte: int) -> List[Tuple[float, int]]:
        """Read a byte (LSB first)

        Args:
            byte: Byte value being read

        Returns:
            List of (duration_us, level) tuples
        """
        pulses = []
        for i in range(8):
            bit = (byte >> i) & 1
            pulses.extend(self.read_bit(bit))
        return pulses

    def generate_read_rom_sequence(self, rom_code: List[int]) -> List[Tuple[float, int]]:
        """Generate complete Read ROM sequence

        Sequence:
        1. Reset pulse + presence
        2. Read ROM command (0x33)
        3. 8 bytes of ROM code

        Args:
            rom_code: 8-byte ROM code

        Returns:
            List of (duration_us, level) tuples
        """
        pulses = []

        # Reset and presence
        pulses.extend(self.generate_reset_pulse())

        # Read ROM command (0x33)
        pulses.extend(self.write_byte(0x33))

        # Read 8 bytes of ROM
        for byte in rom_code:
            pulses.extend(self.read_byte(byte))

        return pulses

    def pulses_to_signal(self, pulses: List[Tuple[float, int]]) -> np.ndarray:
        """Convert pulse list to continuous signal

        Args:
            pulses: List of (duration_us, level) tuples

        Returns:
            Signal array (1D, values 0 or 1)
        """
        signal = []
        for duration_us, level in pulses:
            num_samples = int(duration_us * self.config.sample_rate / 1e6)
            signal.extend([float(level)] * num_samples)
        return np.array(signal)

    def generate_signal(self, rom_code: Optional[List[int]] = None,
                       command: str = "read_rom") -> dict:
        """Generate iButton signal

        Args:
            rom_code: Optional 8-byte ROM code. If None, generates random.
            command: 1-Wire command to simulate (read_rom, match_rom, skip_rom)

        Returns:
            Dictionary with signal and metadata
        """
        if rom_code is None:
            rom_code = self.generate_rom_code()

        # Validate ROM code
        if len(rom_code) != 8:
            raise ValueError("ROM code must be 8 bytes")

        # Verify CRC
        calculated_crc = self.calculate_crc8(rom_code[:7])
        if calculated_crc != rom_code[7]:
            print(f"Warning: CRC mismatch. Expected {calculated_crc:02X}, got {rom_code[7]:02X}")

        # Generate pulse sequence
        if command == "read_rom":
            pulses = self.generate_read_rom_sequence(rom_code)
        elif command == "match_rom":
            # Reset + Match ROM command (0x55) + 64-bit ROM
            pulses = self.generate_reset_pulse()
            pulses.extend(self.write_byte(0x55))
            for byte in rom_code:
                pulses.extend(self.write_byte(byte))
        elif command == "skip_rom":
            # Reset + Skip ROM command (0xCC)
            pulses = self.generate_reset_pulse()
            pulses.extend(self.write_byte(0xCC))
        else:
            raise ValueError(f"Unknown command: {command}")

        # Convert to signal
        signal = self.pulses_to_signal(pulses)

        # Format ROM as hex string
        rom_hex = ''.join([f"{b:02X}" for b in rom_code])

        return {
            'signal': signal,
            'rom_code': rom_code,
            'rom_hex': rom_hex,
            'family_code': rom_code[0],
            'serial_number': rom_code[1:7],
            'crc': rom_code[7],
            'protocol': self.config.protocol,
            'command': command,
            'sample_rate': self.config.sample_rate,
            'metadata': {
                'duration': len(signal) / self.config.sample_rate,
                'num_samples': len(signal),
                'num_pulses': len(pulses),
            }
        }

    def to_flipper_ibtn(self, rom_code: List[int], name: str = "Key") -> str:
        """Generate Flipper .ibtn file format

        Args:
            rom_code: 8-byte ROM code
            name: Key name

        Returns:
            Flipper .ibtn file content
        """
        # Format as space-separated hex bytes
        rom_hex = ' '.join([f"{b:02X}" for b in rom_code])

        output = f"""Filetype: Flipper iButton key
Version: 1
# Key type can be Cyfral, Dallas or Metakom
Key type: Dallas
# Data size for Dallas: 8 bytes
Data: {rom_hex}
"""
        return output


if __name__ == "__main__":
    # Example usage
    print("=== iButton (1-Wire DS1990A) Generator ===")
    config = iButtonConfig()
    generator = iButtonGenerator(config)

    # Generate ROM code
    rom_code = generator.generate_rom_code(family_code=0x01)
    print(f"ROM Code: {' '.join([f'{b:02X}' for b in rom_code])}")
    print(f"Family Code: 0x{rom_code[0]:02X}")
    print(f"Serial: {' '.join([f'{b:02X}' for b in rom_code[1:7]])}")
    print(f"CRC: 0x{rom_code[7]:02X}")

    # Verify CRC
    calculated_crc = generator.calculate_crc8(rom_code[:7])
    print(f"CRC Check: {'PASS' if calculated_crc == rom_code[7] else 'FAIL'}")

    # Generate signal
    result = generator.generate_signal(rom_code, command="read_rom")
    print(f"\nSignal Properties:")
    print(f"Duration: {result['metadata']['duration']*1000:.2f} ms")
    print(f"Samples: {result['metadata']['num_samples']}")
    print(f"Pulses: {result['metadata']['num_pulses']}")

    # Flipper format
    flipper_ibtn = generator.to_flipper_ibtn(rom_code, name="TestKey")
    print("\nFlipper .ibtn format:")
    print(flipper_ibtn)
