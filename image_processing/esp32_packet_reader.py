import queue
import threading
import time
from typing import Optional

from image_processing.esp32_port_scanner import ESP32PortScanner, Esp32Packet, serial


class ESP32PacketReader:
    """
    ==========================================
    Discover ESP32, open its COM port, and continuously stream firmware packets.
    ==========================================
    """

    # ICM-20602 full-scale register values and their raw-count sensitivities.
    _ACCEL_LSB_PER_G = {0x00: 16384.0, 0x08: 8192.0, 0x10: 4096.0, 0x18: 2048.0}
    _GYRO_LSB_PER_DPS = {0x00: 131.0, 0x08: 65.5, 0x10: 32.8, 0x18: 16.4}

    def __init__(
        self,
        scanner: Optional[ESP32PortScanner] = None,
        baudrate: int = 115200,
        serial_timeout_s: float = 0.05,
        probe_window_s: float = 0.2,
        packet_queue_size: int = 256,
        read_chunk_size: int = 128,
    ) -> None:
        """
        ==========================================
        Initialize reader configuration and internal runtime state.
        ==========================================
        """
        self._scanner = scanner or ESP32PortScanner(
            baudrate=int(baudrate),
            serial_timeout_s=float(serial_timeout_s),
            probe_window_s=float(probe_window_s),
        )
        self._baudrate = int(baudrate)
        self._serial_timeout_s = float(serial_timeout_s)
        self._read_chunk_size = max(1, int(read_chunk_size))

        self._packet_queue: queue.Queue = queue.Queue(maxsize=max(1, int(packet_queue_size)))
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None

        self._latest_packet: Optional[Esp32Packet] = None
        self._connected_port: Optional[str] = None
        self._current_mode: str = "UNKNOWN"
        self._last_error: Optional[str] = None
        self._dropped_packet_count: int = 0

        self._serial_handle = None

    def start(self) -> None:
        """
        ==========================================
        Start reader worker thread if it is not already running.
        ==========================================
        """
        thread = self._reader_thread
        if thread is not None and thread.is_alive():
            return

        self._stop_event.clear()
        with self._state_lock:
            self._connected_port = None
            self._current_mode = "UNKNOWN"
            self._last_error = None
            self._latest_packet = None

        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        """
        ==========================================
        Stop reader worker thread and close serial connection safely.
        ==========================================
        """
        self._stop_event.set()

        serial_handle = self._serial_handle
        if serial_handle is not None:
            try:
                serial_handle.close()
            except Exception:
                pass

        thread = self._reader_thread
        if thread is not None and threading.current_thread() is not thread:
            thread.join(timeout=max(0.0, float(timeout_s)))

        if thread is not None and not thread.is_alive():
            self._reader_thread = None

    def is_running(self) -> bool:
        """
        ==========================================
        Return True when the background reader thread is active.
        ==========================================
        """
        thread = self._reader_thread
        return bool(thread is not None and thread.is_alive())

    def get_packet(self, timeout_s: float = 0.0) -> Optional[Esp32Packet]:
        """
        ==========================================
        Return one parsed packet from queue or None when no packet is available.
        ==========================================
        """
        try:
            if float(timeout_s) <= 0:
                return self._packet_queue.get_nowait()
            return self._packet_queue.get(timeout=float(timeout_s))
        except queue.Empty:
            return None

    def get_latest_packet(self) -> Optional[Esp32Packet]:
        """
        ==========================================
        Return the most recent parsed packet observed by the reader.
        ==========================================
        """
        with self._state_lock:
            return self._latest_packet

    def get_connected_port(self) -> Optional[str]:
        """
        ==========================================
        Return currently connected COM port, if available.
        ==========================================
        """
        with self._state_lock:
            return self._connected_port

    def get_current_mode(self) -> str:
        """
        ==========================================
        Return latest protocol mode inferred from incoming packets.
        ==========================================
        """
        with self._state_lock:
            return str(self._current_mode)

    def get_last_error(self) -> Optional[str]:
        """
        ==========================================
        Return last runtime error text produced by reader worker.
        ==========================================
        """
        with self._state_lock:
            return self._last_error

    def get_dropped_packet_count(self) -> int:
        """
        ==========================================
        Return number of packets dropped due to full queue.
        ==========================================
        """
        with self._state_lock:
            return int(self._dropped_packet_count)

    def _set_last_error(self, error_text: str) -> None:
        """
        ==========================================
        Store worker error text for external status reporting.
        ==========================================
        """
        with self._state_lock:
            self._last_error = str(error_text)

    def _update_latest_packet(self, packet: Esp32Packet) -> None:
        """
        ==========================================
        Update latest packet cache and currently observed mode.
        ==========================================
        """
        with self._state_lock:
            self._latest_packet = packet
            self._current_mode = str(packet.mode)

    @classmethod
    def _convert_imu_packet_units(cls, packet: Esp32Packet) -> None:
        """
        ==========================================
        Convert ICM-20602 raw counts to g and degrees-per-second units.
        ==========================================
        """
        if packet.mode != "IMU_6_AXIS":
            return

        accel_lsb_per_g = (
            cls._ACCEL_LSB_PER_G.get(int(packet.accel_config) & 0x18)
            if packet.accel_config is not None
            else None
        )
        gyro_lsb_per_dps = (
            cls._GYRO_LSB_PER_DPS.get(int(packet.gyro_config) & 0x18)
            if packet.gyro_config is not None
            else None
        )
        if accel_lsb_per_g is not None:
            packet.accX_g = float(packet.accX) / accel_lsb_per_g
            packet.accY_g = float(packet.accY) / accel_lsb_per_g
            packet.accZ_g = float(packet.accZ) / accel_lsb_per_g
        if gyro_lsb_per_dps is not None:
            packet.gyroX_dps = float(packet.gyroX) / gyro_lsb_per_dps
            packet.gyroY_dps = float(packet.gyroY) / gyro_lsb_per_dps
            packet.gyroZ_dps = float(packet.gyroZ) / gyro_lsb_per_dps

    def _enqueue_packet(self, packet: Esp32Packet) -> None:
        """
        ==========================================
        Push packet into bounded queue and drop oldest packet on overflow.
        ==========================================
        """
        try:
            self._packet_queue.put_nowait(packet)
            return
        except queue.Full:
            pass

        try:
            self._packet_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            self._packet_queue.put_nowait(packet)
        except queue.Full:
            pass

        with self._state_lock:
            self._dropped_packet_count += 1

    def _reader_loop(self) -> None:
        """
        ==========================================
        Discover ESP32 and continuously parse packets from open serial port.
        ==========================================
        """
        if serial is None:
            self._set_last_error("pyserial is required for continuous ESP32 reading.")
            return

        try:
            discovery_results = self._scanner.scan_ports_once(stop_event=self._stop_event)
            hits = [result for result in discovery_results if bool(result.protocol_detected)]
            if not hits:
                self._set_last_error("No ESP32 protocol device found.")
                return

            selected = hits[0]
            with self._state_lock:
                self._connected_port = str(selected.port)
                self._current_mode = str(selected.mode)

            buffer = bytearray()
            with serial.Serial(
                port=str(selected.port),
                baudrate=self._baudrate,
                timeout=self._serial_timeout_s,
            ) as serial_handle:
                self._serial_handle = serial_handle
                try:
                    serial_handle.reset_input_buffer()
                except Exception:
                    pass

                while not self._stop_event.is_set():
                    chunk = serial_handle.read(1)
                    if not chunk:
                        continue

                    available = min(serial_handle.in_waiting, self._read_chunk_size - 1)
                    if available:
                        chunk += serial_handle.read(available)

                    buffer.extend(chunk)
                    while True:
                        packet = self._scanner.try_extract_packet(buffer)
                        if packet is None:
                            break
                        packet.host_receive_wall_timestamp_ns = time.time_ns()
                        packet.host_receive_timestamp_ns = time.perf_counter_ns()
                        self._convert_imu_packet_units(packet)
                        self._update_latest_packet(packet)
                        self._enqueue_packet(packet)

        except Exception as exc:
            self._set_last_error(f"ESP32 COM disconnected or read failed: {exc}")
        finally:
            serial_handle = self._serial_handle
            self._serial_handle = None
            if serial_handle is not None:
                try:
                    serial_handle.close()
                except Exception:
                    pass
