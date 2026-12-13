import re
import time
from dataclasses import dataclass
from threading import Event
from typing import List, Optional

try:
    import serial
    from serial.tools import list_ports
except Exception:  # pragma: no cover - handled at runtime with explicit error
    serial = None
    list_ports = None


@dataclass
class Esp32ProbeResult:
    port: str
    protocol_detected: bool
    mode: str
    details: str = ""


@dataclass
class Esp32Packet:
    mode: str
    seq: int
    timestamp_ms: int
    payload_len: int
    raw_payload: bytes
    blink_period_ms: Optional[int] = None
    accX: Optional[int] = None
    accY: Optional[int] = None
    accZ: Optional[int] = None
    gyroX: Optional[int] = None
    gyroY: Optional[int] = None
    gyroZ: Optional[int] = None
    accel_config: Optional[int] = None
    gyro_config: Optional[int] = None
    accX_g: Optional[float] = None
    accY_g: Optional[float] = None
    accZ_g: Optional[float] = None
    gyroX_dps: Optional[float] = None
    gyroY_dps: Optional[float] = None
    gyroZ_dps: Optional[float] = None
    host_receive_timestamp_ns: Optional[int] = None
    host_receive_wall_timestamp_ns: Optional[int] = None
    timestamp_us: Optional[int] = None
    timestamp_version: Optional[int] = None


class ESP32PortScanner:
    """
    ==========================================
    Probe serial ports and detect the ESP32 binary packet protocol.
    ==========================================
    """

    _SYNC0 = 0xA5
    _SYNC1 = 0x5A
    _VERSION_MS = 0x01
    _VERSION_US = 0x02
    _MODE_LED = 0x01
    _MODE_IMU_6_AXIS = 0x02
    _HEADER_BYTES = 2
    _FIXED_BODY_BYTES = 1 + 1 + 2 + 4 + 1
    _CRC_BYTES = 2
    _LED_PAYLOAD_LEN = 2
    _IMU_6_AXIS_PAYLOAD_LEN = 14

    def __init__(self, baudrate: int = 115200, serial_timeout_s: float = 0.05, probe_window_s: float = 0.2) -> None:
        """
        ==========================================
        Initialize serial probe parameters for COM scanning.
        ==========================================
        """
        self.baudrate = int(baudrate)
        self.serial_timeout_s = float(serial_timeout_s)
        self.probe_window_s = float(probe_window_s)

    @staticmethod
    def _crc16_ccitt_false(data: bytes) -> int:
        """
        ==========================================
        Compute CRC-16-CCITT-FALSE for protocol frame validation.
        ==========================================
        """
        crc = 0xFFFF
        for value in data:
            crc ^= (int(value) << 8)
            for _ in range(8):
                if (crc & 0x8000) != 0:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    @staticmethod
    def _port_sort_key(port_name: str):
        """
        ==========================================
        Build deterministic sort key for COM port names.
        ==========================================
        """
        match = re.match(r"^COM(\d+)$", str(port_name).upper())
        if match is None:
            return (1, str(port_name).upper())
        return (0, int(match.group(1)))

    @classmethod
    def _mode_to_text(cls, mode_byte: int) -> str:
        """
        ==========================================
        Convert protocol mode byte to a human-readable mode label.
        ==========================================
        """
        if mode_byte == cls._MODE_LED:
            return "LED"
        if mode_byte == cls._MODE_IMU_6_AXIS:
            return "IMU_6_AXIS"
        return "UNKNOWN"

    @staticmethod
    def _u16_le(data: bytes, offset: int) -> int:
        """
        ==========================================
        Decode one unsigned 16-bit little-endian value from bytes.
        ==========================================
        """
        return int(data[offset]) | (int(data[offset + 1]) << 8)

    @staticmethod
    def _u32_le(data: bytes, offset: int) -> int:
        """
        ==========================================
        Decode one unsigned 32-bit little-endian value from bytes.
        ==========================================
        """
        return (
            int(data[offset])
            | (int(data[offset + 1]) << 8)
            | (int(data[offset + 2]) << 16)
            | (int(data[offset + 3]) << 24)
        )

    @staticmethod
    def _s16_from_u16(value: int) -> int:
        """
        ==========================================
        Convert unsigned 16-bit integer to signed 16-bit integer.
        ==========================================
        """
        return int(value - 0x10000) if (value & 0x8000) else int(value)

    @classmethod
    def _parse_packet_frame(cls, frame: bytes) -> Optional[Esp32Packet]:
        """
        ==========================================
        Validate one complete frame and return parsed packet details.
        ==========================================
        """
        min_frame_len = cls._HEADER_BYTES + cls._FIXED_BODY_BYTES + cls._CRC_BYTES
        if len(frame) < min_frame_len:
            return None
        if frame[0] != cls._SYNC0 or frame[1] != cls._SYNC1:
            return None

        payload_len = int(frame[10])
        expected_len = cls._HEADER_BYTES + cls._FIXED_BODY_BYTES + payload_len + cls._CRC_BYTES
        if len(frame) != expected_len:
            return None

        version = int(frame[2])
        mode_byte = int(frame[3])
        if version not in (cls._VERSION_MS, cls._VERSION_US):
            return None
        if mode_byte not in (cls._MODE_LED, cls._MODE_IMU_6_AXIS):
            return None

        if mode_byte == cls._MODE_LED and payload_len != cls._LED_PAYLOAD_LEN:
            return None
        if mode_byte == cls._MODE_IMU_6_AXIS and payload_len != cls._IMU_6_AXIS_PAYLOAD_LEN:
            return None

        crc_expected = cls._u16_le(frame, len(frame) - 2)
        crc_actual = cls._crc16_ccitt_false(frame[2: 2 + cls._FIXED_BODY_BYTES + payload_len])
        if crc_expected != crc_actual:
            return None

        seq = cls._u16_le(frame, 4)
        timestamp = cls._u32_le(frame, 6)
        timestamp_us = timestamp * 1000 if version == cls._VERSION_MS else timestamp
        raw_payload = bytes(frame[11: 11 + payload_len])
        mode_text = cls._mode_to_text(mode_byte)

        packet = Esp32Packet(
            mode=mode_text,
            seq=seq,
            timestamp_ms=timestamp_us // 1000,
            payload_len=payload_len,
            raw_payload=raw_payload,
            timestamp_us=timestamp_us,
            timestamp_version=version,
        )

        if mode_byte == cls._MODE_LED:
            packet.blink_period_ms = cls._u16_le(raw_payload, 0)
            return packet

        packet.accX = cls._s16_from_u16(cls._u16_le(raw_payload, 0))
        packet.accY = cls._s16_from_u16(cls._u16_le(raw_payload, 2))
        packet.accZ = cls._s16_from_u16(cls._u16_le(raw_payload, 4))
        packet.gyroX = cls._s16_from_u16(cls._u16_le(raw_payload, 6))
        packet.gyroY = cls._s16_from_u16(cls._u16_le(raw_payload, 8))
        packet.gyroZ = cls._s16_from_u16(cls._u16_le(raw_payload, 10))
        packet.accel_config = int(raw_payload[12])
        packet.gyro_config = int(raw_payload[13])
        return packet

    @classmethod
    def try_extract_packet(cls, buffer: bytearray) -> Optional[Esp32Packet]:
        """
        ==========================================
        Parse buffered serial bytes and return one validated packet when available.
        ==========================================
        """
        min_frame_len = cls._HEADER_BYTES + cls._FIXED_BODY_BYTES + cls._CRC_BYTES
        if len(buffer) < min_frame_len:
            return None

        scan_index = 0
        while scan_index <= len(buffer) - 2:
            if buffer[scan_index] != cls._SYNC0 or buffer[scan_index + 1] != cls._SYNC1:
                scan_index += 1
                continue

            if len(buffer) - scan_index < min_frame_len:
                del buffer[:scan_index]
                return None

            payload_len_offset = scan_index + 10
            payload_len = int(buffer[payload_len_offset])
            total_len = cls._HEADER_BYTES + cls._FIXED_BODY_BYTES + payload_len + cls._CRC_BYTES

            if len(buffer) - scan_index < total_len:
                del buffer[:scan_index]
                return None

            frame = bytes(buffer[scan_index: scan_index + total_len])
            packet = cls._parse_packet_frame(frame)
            if packet is not None:
                del buffer[: scan_index + total_len]
                return packet

            scan_index += 1

        if len(buffer) > 1:
            del buffer[:-1]
        return None

    @classmethod
    def _try_extract_valid_mode(cls, buffer: bytearray) -> Optional[str]:
        """
        ==========================================
        Parse buffered bytes and return mode when a valid frame is found.
        ==========================================
        """
        packet = cls.try_extract_packet(buffer)
        if packet is None:
            return None
        return packet.mode

    def probe_port(self, port_name: str, stop_event: Optional[Event] = None) -> Esp32ProbeResult:
        """
        ==========================================
        Open one COM port, probe for protocol frames, and report detection result.
        ==========================================
        """
        if serial is None:
            return Esp32ProbeResult(
                port=str(port_name),
                protocol_detected=False,
                mode="UNKNOWN",
                details="pyserial is not installed.",
            )

        start = time.monotonic()
        deadline = start + self.probe_window_s
        buffer = bytearray()

        try:
            with serial.Serial(port=port_name, baudrate=self.baudrate, timeout=self.serial_timeout_s) as ser:
                try:
                    ser.reset_input_buffer()
                except Exception:
                    pass

                while time.monotonic() < deadline:
                    if stop_event is not None and stop_event.is_set():
                        return Esp32ProbeResult(
                            port=str(port_name),
                            protocol_detected=False,
                            mode="UNKNOWN",
                            details="Scan cancelled.",
                        )

                    chunk = ser.read(64)
                    if chunk:
                        buffer.extend(chunk)
                        mode_text = self._try_extract_valid_mode(buffer)
                        if mode_text is not None:
                            return Esp32ProbeResult(
                                port=str(port_name),
                                protocol_detected=True,
                                mode=mode_text,
                                details="Protocol frame validated.",
                            )

            return Esp32ProbeResult(
                port=str(port_name),
                protocol_detected=False,
                mode="UNKNOWN",
                details="No valid ESP32 protocol frame received within probe window.",
            )
        except Exception as exc:
            return Esp32ProbeResult(
                port=str(port_name),
                protocol_detected=False,
                mode="UNKNOWN",
                details=f"Open/read failed: {exc}",
            )

    def scan_ports_once(self, stop_event: Optional[Event] = None) -> List[Esp32ProbeResult]:
        """
        ==========================================
        Scan all available COM ports once and collect probe results.
        ==========================================
        """
        if list_ports is None:
            raise RuntimeError("pyserial is required for COM discovery. Install with: pip install pyserial")

        detected_ports = [str(port.device) for port in list_ports.comports()]
        detected_ports.sort(key=self._port_sort_key)

        results: List[Esp32ProbeResult] = []
        for port_name in detected_ports:
            if stop_event is not None and stop_event.is_set():
                break
            results.append(self.probe_port(port_name, stop_event=stop_event))

        return results
