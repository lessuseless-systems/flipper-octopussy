"""
Flipper Zero Synthetic Data Generation Framework

This package provides comprehensive signal generation capabilities for:
- Sub-GHz (OOK, ASK, FSK modulations)
- RFID (EM4100, HID Prox, Indala)
- NFC (ISO14443A, Mifare)
- Infrared (NEC, RC5, RC6, Samsung, SIRC)
- iButton (1-Wire Dallas Semiconductor)
"""

from .subghz_generator import SubGhzGenerator
from .rfid_generator import RFIDGenerator
from .nfc_generator import NFCGenerator
from .infrared_generator import InfraredGenerator
from .ibutton_generator import iButtonGenerator
from .noise import *
from .augmentation import *
from .flipper_data_generator import FlipperDataGenerator

__version__ = "0.1.0"
__all__ = [
    "SubGhzGenerator",
    "RFIDGenerator",
    "NFCGenerator",
    "InfraredGenerator",
    "iButtonGenerator",
    "FlipperDataGenerator",
]
