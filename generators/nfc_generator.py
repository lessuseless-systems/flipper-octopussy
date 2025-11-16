"""
NFC Signal Generator for Flipper Zero

Supports High Frequency (13.56 MHz) NFC protocols:
- ISO14443A (Mifare Classic, Ultralight, DESFire)
- Modified Miller encoding
- Load modulation for card responses

Generates raw signal data and Flipper .nfc file format.
"""

import numpy as np
from typing import Optional, List
from dataclasses import dataclass
import hashlib


@dataclass
class NFCConfig:
    """Configuration for NFC signal generation"""
    carrier_freq: float = 13.56e6  # 13.56 MHz
    sample_rate: float = 54.24e6  # 4x carrier for proper sampling
    bit_rate: int = 106000  # 106 kbps (ISO14443A)
    protocol: str = "iso14443a"  # iso14443a, mifare_classic, mifare_ultralight


class NFCGenerator:
    """Generate NFC signals for Flipper Zero training data"""

    def __init__(self, config: Optional[NFCConfig] = None):
        self.config = config or NFCConfig()

    def generate_uid(self, uid_length: int = 4) -> str:
        """Generate random NFC UID

        Args:
            uid_length: UID length in bytes (4, 7, or 10)

        Returns:
            Hex string UID
        """
        if uid_length not in [4, 7, 10]:
            raise ValueError("UID length must be 4, 7, or 10 bytes")

        uid_bytes = [np.random.randint(0, 256) for _ in range(uid_length)]
        return ''.join([f"{b:02X}" for b in uid_bytes])

    def calculate_bcc(self, uid_bytes: List[int]) -> int:
        """Calculate Block Check Character (BCC) for UID

        Args:
            uid_bytes: List of UID bytes

        Returns:
            BCC byte
        """
        bcc = 0
        for byte in uid_bytes:
            bcc ^= byte
        return bcc

    def modified_miller_encode(self, bits: str) -> str:
        """Modified Miller encoding for ISO14443A

        Rules:
        - Logic 1: pause at start of bit period
        - Logic 0: pause at middle of bit period
        - Sequence X: pause at start, then invert at middle

        Simplified implementation for training data.

        Args:
            bits: Binary string

        Returns:
            Encoded pulse sequence
        """
        encoded = []
        prev_bit = '0'

        for bit in bits:
            if bit == '1':
                # Pause at start, then high
                encoded.extend(['0', '1', '1', '1'])
            else:
                # High at start, pause at middle
                encoded.extend(['1', '1', '0', '1'])
            prev_bit = bit

        return ''.join(encoded)

    def manchester_encode(self, bits: str) -> str:
        """Manchester encoding for card responses

        Args:
            bits: Binary string

        Returns:
            Manchester encoded string
        """
        encoded = []
        for bit in bits:
            if bit == '0':
                encoded.append('01')
            else:
                encoded.append('10')
        return ''.join(encoded)

    def generate_iso14443a_frame(self, data_bytes: List[int], include_crc: bool = True) -> str:
        """Generate ISO14443A frame

        Args:
            data_bytes: List of data bytes
            include_crc: If True, append CRC-A

        Returns:
            Binary string of complete frame
        """
        # Convert bytes to bits
        bits = ''.join([format(b, '08b') for b in data_bytes])

        if include_crc:
            # Calculate CRC-A (CRC-16 with polynomial 0x8408)
            crc = self.calculate_crc_a(data_bytes)
            crc_low = crc & 0xFF
            crc_high = (crc >> 8) & 0xFF
            bits += format(crc_low, '08b') + format(crc_high, '08b')

        return bits

    def calculate_crc_a(self, data: List[int]) -> int:
        """Calculate CRC-A (ISO14443 CRC)

        Args:
            data: List of bytes

        Returns:
            16-bit CRC value
        """
        crc = 0x6363  # Initial value for CRC-A
        for byte in data:
            byte = byte ^ (crc & 0xFF)
            byte = byte ^ ((byte << 4) & 0xFF)
            crc = ((crc >> 8) ^ (byte << 8) ^ (byte << 3) ^ (byte >> 4)) & 0xFFFF
        return crc

    def generate_atqa(self) -> Tuple[int, int]:
        """Generate Answer To Request Type A (ATQA)

        Returns:
            ATQA bytes (2 bytes)
        """
        # Common ATQA values:
        # 00 04: Mifare Classic 1K
        # 00 02: Mifare Classic 4K
        # 00 44: Mifare Ultralight
        atqa_values = [
            (0x00, 0x04),  # Mifare Classic 1K
            (0x00, 0x02),  # Mifare Classic 4K
            (0x00, 0x44),  # Mifare Ultralight
        ]
        return atqa_values[np.random.randint(0, len(atqa_values))]

    def generate_sak(self, uid_complete: bool = True) -> int:
        """Generate Select Acknowledge (SAK)

        Args:
            uid_complete: If True, UID is complete

        Returns:
            SAK byte
        """
        # Common SAK values:
        # 0x08: Mifare Classic 1K
        # 0x18: Mifare Classic 4K
        # 0x00: Mifare Ultralight
        # 0x20: Mifare DESFire
        # 0x04: UID not complete
        if not uid_complete:
            return 0x04

        sak_values = [0x08, 0x18, 0x00, 0x20]
        return sak_values[np.random.randint(0, len(sak_values))]

    def generate_signal(self, uid: Optional[str] = None, command: str = "reqa") -> dict:
        """Generate NFC signal

        Args:
            uid: Optional UID hex string
            command: NFC command to simulate (reqa, anticoll, select)

        Returns:
            Dictionary with signal and metadata
        """
        if uid is None:
            uid = self.generate_uid(4)

        # Parse UID
        uid_bytes = [int(uid[i:i+2], 16) for i in range(0, len(uid), 2)]

        # Generate appropriate response
        if command == "reqa":
            # REQA command: 0x26
            # Response: ATQA (2 bytes)
            atqa = self.generate_atqa()
            data_bytes = list(atqa)
            frame_bits = self.generate_iso14443a_frame(data_bytes, include_crc=False)

        elif command == "anticoll":
            # ANTICOLLISION
            # Response: UID + BCC
            bcc = self.calculate_bcc(uid_bytes)
            data_bytes = uid_bytes + [bcc]
            frame_bits = self.generate_iso14443a_frame(data_bytes, include_crc=False)

        elif command == "select":
            # SELECT response: SAK
            sak = self.generate_sak(uid_complete=True)
            data_bytes = [sak]
            frame_bits = self.generate_iso14443a_frame(data_bytes, include_crc=True)

        else:
            raise ValueError(f"Unknown command: {command}")

        # Encode using Modified Miller (reader) or Manchester (card)
        if command == "reqa":
            # Reader uses Modified Miller
            encoded = self.modified_miller_encode(format(0x26, '08b'))
        else:
            # Card responses use Manchester
            encoded = self.manchester_encode(frame_bits)

        # Generate carrier-modulated signal
        samples_per_bit = int(self.config.sample_rate / self.config.bit_rate)
        signal = []

        for bit in encoded:
            t = np.arange(samples_per_bit) / self.config.sample_rate
            carrier = np.sin(2 * np.pi * self.config.carrier_freq * t)

            if bit == '1':
                # Full amplitude carrier
                signal.extend(carrier)
            else:
                # Reduced amplitude (load modulation simulation)
                signal.extend(carrier * 0.1)

        return {
            'signal': np.array(signal),
            'uid': uid,
            'protocol': self.config.protocol,
            'command': command,
            'data_bytes': data_bytes if command != "reqa" else list(atqa),
            'frame_bits': frame_bits if command != "reqa" else format(0x26, '08b'),
            'encoded': encoded,
            'carrier_freq': self.config.carrier_freq,
            'sample_rate': self.config.sample_rate,
            'metadata': {
                'duration': len(signal) / self.config.sample_rate,
                'num_samples': len(signal),
            }
        }

    def generate_mifare_classic_data(self, uid: str) -> dict:
        """Generate Mifare Classic card data structure

        Args:
            uid: 4-byte UID hex string

        Returns:
            Dictionary with sector/block data
        """
        # Mifare Classic 1K: 16 sectors, 4 blocks each
        sectors = {}

        for sector in range(16):
            blocks = {}
            for block in range(4):
                if block == 3:
                    # Sector trailer (keys + access bits)
                    key_a = ''.join([f"{np.random.randint(0, 256):02X}" for _ in range(6)])
                    access_bits = "FF0780"  # Default access bits
                    key_b = ''.join([f"{np.random.randint(0, 256):02X}" for _ in range(6)])
                    blocks[block] = key_a + access_bits + key_b
                elif sector == 0 and block == 0:
                    # Manufacturer block (UID + BCC + SAK + ATQA + etc.)
                    uid_bytes = [int(uid[i:i+2], 16) for i in range(0, len(uid), 2)]
                    bcc = self.calculate_bcc(uid_bytes)
                    blocks[block] = uid + f"{bcc:02X}" + "08040000"
                else:
                    # Data block (random data)
                    blocks[block] = ''.join([f"{np.random.randint(0, 256):02X}" for _ in range(16)])

            sectors[sector] = blocks

        return sectors

    def to_flipper_nfc(self, uid: str, card_type: str = "Mifare Classic") -> str:
        """Generate Flipper .nfc file format

        Args:
            uid: UID hex string
            card_type: Card type

        Returns:
            Flipper .nfc file content
        """
        atqa = self.generate_atqa()
        sak = self.generate_sak()

        output = f"""Filetype: Flipper NFC device
Version: 4
Device type: {card_type}
UID: {' '.join([uid[i:i+2] for i in range(0, len(uid), 2)])}
ATQA: {atqa[0]:02X} {atqa[1]:02X}
SAK: {sak:02X}
"""

        if card_type == "Mifare Classic":
            output += "Mifare Classic type: 1K\n"
            output += "Data format version: 2\n"

            # Generate block data
            sectors_data = self.generate_mifare_classic_data(uid)

            for sector in range(16):
                for block in range(4):
                    block_num = sector * 4 + block
                    block_data = sectors_data[sector][block]
                    output += f"Block {block_num}: {' '.join([block_data[i:i+2] for i in range(0, len(block_data), 2)])}\n"

        return output


if __name__ == "__main__":
    # Example usage
    print("=== ISO14443A NFC Generator ===")
    config = NFCConfig(protocol="iso14443a")
    generator = NFCGenerator(config)

    # Generate UID
    uid = generator.generate_uid(4)
    print(f"Generated UID: {uid}")

    # Generate different command responses
    for command in ["anticoll", "select"]:
        result = generator.generate_signal(uid=uid, command=command)
        print(f"\nCommand: {command}")
        print(f"Data bytes: {[f'{b:02X}' for b in result['data_bytes']]}")
        print(f"Duration: {result['metadata']['duration']*1000:.3f} ms")
        print(f"Samples: {result['metadata']['num_samples']}")

    # Generate Flipper format
    print("\n=== Flipper .nfc format ===")
    flipper_nfc = generator.to_flipper_nfc(uid, "Mifare Classic")
    print(flipper_nfc[:500] + "...")
