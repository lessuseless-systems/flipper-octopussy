#!/usr/bin/env python3
"""
Test script for individual protocol generators

Generates example signals and displays them.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from generators import (
    SubGhzGenerator, SubGhzConfig,
    RFIDGenerator, RFIDConfig,
    NFCGenerator, NFCConfig,
    InfraredGenerator, IRConfig,
    iButtonGenerator, iButtonConfig
)


def test_subghz():
    """Test Sub-GHz generator"""
    print("\n" + "="*60)
    print("Testing Sub-GHz Generator")
    print("="*60)

    for modulation in ['ook', 'fsk', 'gfsk', 'ask']:
        config = SubGhzConfig(
            frequency=433.92e6,
            modulation=modulation,
            bit_rate=2000
        )
        generator = SubGhzGenerator(config)

        result = generator.generate_signal(bitstream_length=64, pattern='preamble')

        print(f"\n{modulation.upper()} Modulation:")
        print(f"  Frequency: {result['frequency']/1e6:.2f} MHz")
        print(f"  Bit rate: {result['bit_rate']} bps")
        print(f"  Duration: {result['metadata']['duration']*1000:.2f} ms")
        print(f"  Samples: {result['metadata']['num_samples']}")
        print(f"  Bitstream: {result['bitstream'][:32]}...")

        # Test Flipper format generation
        flipper_file = generator.to_flipper_sub_raw(result['bitstream'][:32])
        print(f"  Flipper .sub format: {len(flipper_file)} chars")


def test_rfid():
    """Test RFID generator"""
    print("\n" + "="*60)
    print("Testing RFID Generator")
    print("="*60)

    for protocol in ['em4100', 'hid']:
        config = RFIDConfig(protocol=protocol)
        generator = RFIDGenerator(config)

        result = generator.generate_signal()

        print(f"\n{protocol.upper()} Protocol:")
        print(f"  Card ID: {result['card_id']}")
        print(f"  Duration: {result['metadata']['duration']*1000:.2f} ms")
        print(f"  Samples: {result['metadata']['num_samples']}")

        if protocol == 'em4100':
            print(f"  Raw bits: {result['raw_bits']}")
        elif protocol == 'hid':
            print(f"  Facility: {result['facility_code']}")
            print(f"  Card number: {result['card_number']}")

        # Test Flipper format
        flipper_file = generator.to_flipper_rfid(result['card_id'])
        print(f"  Flipper .rfid format: {len(flipper_file)} chars")


def test_nfc():
    """Test NFC generator"""
    print("\n" + "="*60)
    print("Testing NFC Generator")
    print("="*60)

    config = NFCConfig(protocol="iso14443a")
    generator = NFCGenerator(config)

    uid = generator.generate_uid(4)
    print(f"\nGenerated UID: {uid}")

    for command in ['anticoll', 'select']:
        result = generator.generate_signal(uid=uid, command=command)

        print(f"\n{command.upper()} Command:")
        print(f"  Duration: {result['metadata']['duration']*1000:.3f} ms")
        print(f"  Samples: {result['metadata']['num_samples']}")
        print(f"  Data bytes: {[f'{b:02X}' for b in result['data_bytes']]}")

    # Test Flipper format
    flipper_file = generator.to_flipper_nfc(uid, "Mifare Classic")
    print(f"\nFlipper .nfc format: {len(flipper_file)} chars")


def test_infrared():
    """Test Infrared generator"""
    print("\n" + "="*60)
    print("Testing Infrared Generator")
    print("="*60)

    for protocol in ['nec', 'rc5', 'samsung', 'sirc']:
        config = IRConfig(protocol=protocol)
        generator = InfraredGenerator(config)

        result = generator.generate_signal(address=0x40, command=0x1A)

        print(f"\n{protocol.upper()} Protocol:")
        print(f"  Address: 0x{result['address']:02X}")
        print(f"  Command: 0x{result['command']:02X}")
        print(f"  Carrier: {result['carrier_freq']/1000:.0f} kHz")
        print(f"  Duration: {result['metadata']['duration']*1000:.2f} ms")
        print(f"  Samples: {result['metadata']['num_samples']}")
        print(f"  Pulses: {result['metadata']['num_pulses']}")

        # Test Flipper format
        flipper_file = generator.to_flipper_ir(0x40, 0x1A, name="Test")
        print(f"  Flipper .ir format: {len(flipper_file)} chars")


def test_ibutton():
    """Test iButton generator"""
    print("\n" + "="*60)
    print("Testing iButton Generator")
    print("="*60)

    config = iButtonConfig()
    generator = iButtonGenerator(config)

    rom_code = generator.generate_rom_code(family_code=0x01)

    print(f"\nGenerated ROM Code:")
    print(f"  Bytes: {' '.join([f'{b:02X}' for b in rom_code])}")
    print(f"  Family: 0x{rom_code[0]:02X}")
    print(f"  Serial: {' '.join([f'{b:02X}' for b in rom_code[1:7]])}")
    print(f"  CRC: 0x{rom_code[7]:02X}")

    # Verify CRC
    calculated_crc = generator.calculate_crc8(rom_code[:7])
    print(f"  CRC Valid: {'✓' if calculated_crc == rom_code[7] else '✗'}")

    for command in ['read_rom', 'match_rom']:
        result = generator.generate_signal(rom_code, command=command)

        print(f"\n{command.upper()} Command:")
        print(f"  Duration: {result['metadata']['duration']*1000:.2f} ms")
        print(f"  Samples: {result['metadata']['num_samples']}")
        print(f"  Pulses: {result['metadata']['num_pulses']}")

    # Test Flipper format
    flipper_file = generator.to_flipper_ibtn(rom_code, name="TestKey")
    print(f"\nFlipper .ibtn format: {len(flipper_file)} chars")


def main():
    """Run all generator tests"""
    print("="*60)
    print("Flipper Zero Signal Generator Test Suite")
    print("="*60)

    try:
        test_subghz()
        test_rfid()
        test_nfc()
        test_infrared()
        test_ibutton()

        print("\n" + "="*60)
        print("✓ All generators tested successfully!")
        print("="*60)

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
