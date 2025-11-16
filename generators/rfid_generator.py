"""
RFID Signal Generator for Flipper Zero

Supports Low Frequency (125 kHz) RFID protocols:
- EM4100/EM4102 (Manchester encoding)
- HID Prox (FSK modulation, Wiegand format)
- Indala

Generates raw signal data and Flipper .rfid file format.
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class RFIDConfig:
    """Configuration for RFID signal generation"""
    carrier_freq: float = 125e3  # 125 kHz
    sample_rate: float = 1e6  # 1 MHz
    protocol: str = "em4100"  # em4100, hid, indala


class RFIDGenerator:
    """Generate Low Frequency RFID signals for Flipper Zero training data"""

    def __init__(self, config: Optional[RFIDConfig] = None):
        self.config = config or RFIDConfig()

    def generate_card_id(self, protocol: str = "em4100") -> str:
        """Generate random card ID

        Args:
            protocol: RFID protocol type

        Returns:
            Hex string card ID
        """
        if protocol == "em4100":
            # EM4100: 40 bits (10 hex chars) - 8-bit customer ID + 32-bit unique ID
            return ''.join([f"{np.random.randint(0, 256):02X}" for _ in range(5)])
        elif protocol == "hid":
            # HID: 26-bit Wiegand (facility code + card number)
            facility = np.random.randint(0, 256)  # 8 bits
            card_num = np.random.randint(0, 65536)  # 16 bits
            return f"{facility:02X}{card_num:04X}"
        elif protocol == "indala":
            # Indala: 64 bits
            return ''.join([f"{np.random.randint(0, 256):02X}" for _ in range(8)])
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

    def manchester_encode(self, bits: str) -> str:
        """Manchester encoding: 0 -> 01, 1 -> 10

        Args:
            bits: Binary string

        Returns:
            Manchester encoded binary string
        """
        encoded = []
        for bit in bits:
            if bit == '0':
                encoded.append('01')
            elif bit == '1':
                encoded.append('10')
            else:
                raise ValueError(f"Invalid bit: {bit}")
        return ''.join(encoded)

    def calculate_parity(self, data: str, parity_type: str = "even") -> str:
        """Calculate parity bit

        Args:
            data: Binary string
            parity_type: 'even' or 'odd'

        Returns:
            '0' or '1'
        """
        count = data.count('1')
        if parity_type == "even":
            return '0' if count % 2 == 0 else '1'
        else:  # odd
            return '1' if count % 2 == 0 else '0'

    def generate_em4100_signal(self, card_id_hex: str) -> dict:
        """Generate EM4100 signal with Manchester encoding

        EM4100 format:
        - 9 header bits (all 1s)
        - 10 rows of 4 data bits + 1 row parity bit
        - 4 column parity bits
        - 1 stop bit (0)

        Args:
            card_id_hex: 10-character hex string (40 bits)

        Returns:
            Dictionary with signal and metadata
        """
        # Convert hex to 40-bit binary
        card_id_int = int(card_id_hex, 16)
        data_bits = format(card_id_int, '040b')

        # Header: 9 ones
        header = '1' * 9

        # Split into 10 rows of 4 bits
        rows = [data_bits[i:i+4] for i in range(0, 40, 4)]

        # Calculate row parity (even parity)
        row_parity = [self.calculate_parity(row, 'even') for row in rows]

        # Calculate column parity
        col_parity = []
        for col in range(4):
            col_bits = ''.join([rows[row][col] for row in range(10)])
            col_parity.append(self.calculate_parity(col_bits, 'even'))

        # Combine: header + (data + row parity) * 10 + column parity + stop
        frame = header
        for row, parity in zip(rows, row_parity):
            frame += row + parity
        frame += ''.join(col_parity)
        frame += '0'  # Stop bit

        # Manchester encode
        manchester = self.manchester_encode(frame)

        # Generate carrier modulated signal
        # EM4100 uses 64 RF cycles per bit
        rf_cycles_per_bit = 64
        samples_per_rf_cycle = int(self.config.sample_rate / self.config.carrier_freq)
        samples_per_manchester_bit = rf_cycles_per_bit * samples_per_rf_cycle // 2

        signal = []
        for bit in manchester:
            t = np.arange(samples_per_manchester_bit) / self.config.sample_rate
            if bit == '1':
                # Carrier on
                carrier = np.sin(2 * np.pi * self.config.carrier_freq * t)
            else:
                # Carrier off
                carrier = np.zeros(samples_per_manchester_bit)
            signal.extend(carrier)

        return {
            'signal': np.array(signal),
            'card_id': card_id_hex,
            'protocol': 'em4100',
            'raw_bits': data_bits,
            'encoded_frame': frame,
            'manchester': manchester,
            'carrier_freq': self.config.carrier_freq,
            'sample_rate': self.config.sample_rate,
            'metadata': {
                'duration': len(signal) / self.config.sample_rate,
                'num_samples': len(signal),
            }
        }

    def generate_hid_signal(self, card_id_hex: str) -> dict:
        """Generate HID Prox signal with FSK modulation

        HID uses FSK modulation with different frequencies for 0 and 1.

        Args:
            card_id_hex: Hex string (facility code + card number)

        Returns:
            Dictionary with signal and metadata
        """
        # Convert to Wiegand 26-bit format
        facility = int(card_id_hex[:2], 16) & 0xFF
        card_num = int(card_id_hex[2:], 16) & 0xFFFF

        # Build 26-bit Wiegand
        # Even parity (first 12 bits) + facility (8 bits) + card (16 bits) + odd parity (last bit)
        facility_card = format(facility, '08b') + format(card_num, '016b')

        # Even parity over first 12 data bits
        even_parity = self.calculate_parity(facility_card[:12], 'even')

        # Odd parity over last 12 data bits
        odd_parity = self.calculate_parity(facility_card[12:], 'odd')

        # Complete 26-bit code
        wiegand_bits = even_parity + facility_card + odd_parity

        # FSK modulation: 0 = low freq, 1 = high freq
        freq_low = self.config.carrier_freq - 10e3  # 115 kHz
        freq_high = self.config.carrier_freq + 10e3  # 135 kHz

        samples_per_bit = int(self.config.sample_rate / 1000)  # ~1ms per bit

        signal = []
        for bit in wiegand_bits:
            freq = freq_high if bit == '1' else freq_low
            t = np.arange(samples_per_bit) / self.config.sample_rate
            carrier = np.sin(2 * np.pi * freq * t)
            signal.extend(carrier)

        return {
            'signal': np.array(signal),
            'card_id': card_id_hex,
            'protocol': 'hid',
            'facility_code': facility,
            'card_number': card_num,
            'wiegand_bits': wiegand_bits,
            'carrier_freq': self.config.carrier_freq,
            'sample_rate': self.config.sample_rate,
            'metadata': {
                'duration': len(signal) / self.config.sample_rate,
                'num_samples': len(signal),
            }
        }

    def generate_signal(self, card_id: Optional[str] = None) -> dict:
        """Generate RFID signal based on configured protocol

        Args:
            card_id: Optional card ID (hex). If None, generates random ID.

        Returns:
            Dictionary with signal and metadata
        """
        if card_id is None:
            card_id = self.generate_card_id(self.config.protocol)

        if self.config.protocol == "em4100":
            return self.generate_em4100_signal(card_id)
        elif self.config.protocol == "hid":
            return self.generate_hid_signal(card_id)
        else:
            raise ValueError(f"Unsupported protocol: {self.config.protocol}")

    def to_flipper_rfid(self, card_id: str) -> str:
        """Generate Flipper .rfid file format

        Args:
            card_id: Card ID hex string

        Returns:
            Flipper .rfid file content
        """
        if self.config.protocol == "em4100":
            # Convert 40-bit ID to Flipper format
            card_id_int = int(card_id, 16)

            output = f"""Filetype: Flipper RFID key
Version: 1
Key type: EM4100
Data: {card_id_int:010X}
"""
            return output

        elif self.config.protocol == "hid":
            facility = int(card_id[:2], 16)
            card_num = int(card_id[2:], 16)

            output = f"""Filetype: Flipper RFID key
Version: 1
Key type: HIDProx
Data: {facility:02X} {card_num:04X}
"""
            return output

        else:
            raise ValueError(f"Unsupported protocol: {self.config.protocol}")


if __name__ == "__main__":
    # Example usage
    print("=== EM4100 RFID Generator ===")
    config_em = RFIDConfig(protocol="em4100")
    generator_em = RFIDGenerator(config_em)

    # Generate with random ID
    result = generator_em.generate_signal()
    print(f"Card ID: {result['card_id']}")
    print(f"Raw bits: {result['raw_bits']}")
    print(f"Duration: {result['metadata']['duration']*1000:.2f} ms")
    print(f"Samples: {result['metadata']['num_samples']}")

    # Flipper format
    flipper_file = generator_em.to_flipper_rfid(result['card_id'])
    print("\nFlipper .rfid format:")
    print(flipper_file)

    print("\n=== HID Prox Generator ===")
    config_hid = RFIDConfig(protocol="hid")
    generator_hid = RFIDGenerator(config_hid)

    result_hid = generator_hid.generate_signal()
    print(f"Card ID: {result_hid['card_id']}")
    print(f"Facility: {result_hid['facility_code']}")
    print(f"Card Number: {result_hid['card_number']}")
    print(f"Wiegand: {result_hid['wiegand_bits']}")

    flipper_hid = generator_hid.to_flipper_rfid(result_hid['card_id'])
    print("\nFlipper .rfid format:")
    print(flipper_hid)
