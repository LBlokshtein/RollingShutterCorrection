import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from image_processing.esp32_packet_reader import ESP32PacketReader
from image_processing.esp32_port_scanner import ESP32PortScanner


def packet(version, mode, sequence, timestamp, payload):
    body = struct.pack("<BBHIB", version, mode, sequence, timestamp, len(payload)) + payload
    crc = ESP32PortScanner._crc16_ccitt_false(body)
    return b"\xa5\x5a" + body + struct.pack("<H", crc)


def imu_packet(sequence, version=2):
    payload = struct.pack("<hhhhhhBB", 16384, 0, -8192, 131, 0, -131, 0, 0)
    return packet(version, 2, sequence, sequence * 10, payload)


class Scanner(ESP32PortScanner):
    def scan_ports_once(self, stop_event=None):
        return [SimpleNamespace(protocol_detected=True, port="COM1", mode="IMU_6_AXIS")]


class FakeSerial:
    def __init__(self, reader, batches):
        self.reader = reader
        self.batches = iter(batches)
        self.pending = bytearray()
        self.read_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset_input_buffer(self):
        pass

    def close(self):
        pass

    @property
    def in_waiting(self):
        return len(self.pending)

    def read(self, size):
        self.read_sizes.append(size)
        if not self.pending:
            batch = next(self.batches, None)
            if batch is None:
                self.reader._stop_event.set()
                return b""
            self.pending.extend(batch)
        data = bytes(self.pending[:size])
        del self.pending[:size]
        return data


class ESP32PacketReaderTests(unittest.TestCase):
    def run_reader(self, chunk_size):
        first = imu_packet(1)
        second = imu_packet(2)
        reader = ESP32PacketReader(scanner=Scanner(), read_chunk_size=chunk_size)
        port = FakeSerial(reader, [first[:8], first[8:] + second])
        with patch("image_processing.esp32_packet_reader.serial.Serial", return_value=port):
            reader._reader_loop()
        self.assertIsNone(reader.get_last_error())
        packets = [reader.get_packet(), reader.get_packet()]
        self.assertTrue(all(packet is not None for packet in packets))
        self.assertEqual([packet.seq for packet in packets], [1, 2])
        self.assertTrue(all(packet.host_receive_wall_timestamp_ns is not None for packet in packets))
        self.assertEqual(packets[0].accX_g, 1.0)
        self.assertEqual(packets[1].gyroZ_dps, -1.0)
        self.assertEqual(packets[0].timestamp_us, 10)
        self.assertIsNone(reader.get_packet())
        return port.read_sizes

    def test_waits_for_one_byte_and_drains_buffered_bytes(self):
        sizes = self.run_reader(16)
        self.assertEqual(sizes[:3], [1, 7, 1])
        self.assertTrue(any(size > 1 for size in sizes))
        self.assertTrue(all(size <= 16 for size in sizes))

    def test_one_byte_chunk_size_still_parses_packets(self):
        sizes = self.run_reader(1)
        self.assertTrue(all(size == 1 for size in sizes))

    def test_microsecond_timestamps_for_both_modes(self):
        for mode, payload in (
            (1, struct.pack("<H", 4)),
            (2, struct.pack("<hhhhhhBB", 0, 0, 0, 0, 0, 0, 0, 0)),
        ):
            with self.subTest(mode=mode):
                result = ESP32PortScanner._parse_packet_frame(packet(2, mode, 1, 1234567, payload))
                self.assertIsNotNone(result)
                self.assertEqual(result.timestamp_us, 1234567)
                self.assertEqual(result.timestamp_ms, 1234)
                self.assertEqual(result.timestamp_version, 2)

    def test_legacy_millisecond_timestamp(self):
        result = ESP32PortScanner._parse_packet_frame(imu_packet(3, version=1))
        self.assertIsNotNone(result)
        self.assertEqual(result.timestamp_ms, 30)
        self.assertEqual(result.timestamp_us, 30000)
        self.assertEqual(result.timestamp_version, 1)

    def test_unknown_timestamp_version_is_rejected(self):
        self.assertIsNone(ESP32PortScanner._parse_packet_frame(imu_packet(1, version=3)))


if __name__ == "__main__":
    unittest.main()
