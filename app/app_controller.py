import queue
import threading
from typing import Optional

from image_processing.esp32_packet_reader import ESP32PacketReader
from image_processing.esp32_port_scanner import ESP32PortScanner

from .app_events import (
    AppEvent,
    Esp32DiscoveryCompletedEvent,
    Esp32DiscoveryErrorEvent,
    Esp32DiscoveryStartedEvent,
    Esp32ReaderErrorEvent,
    Esp32ReaderPacketTelemetryEvent,
    Esp32ReaderModeChangedEvent,
    Esp32ReaderStartedEvent,
    Esp32ReaderStartingEvent,
    Esp32ReaderStoppedEvent,
)


class AppController:
    """
    ==========================================
    Application orchestration layer for non-UI workflows.
    ==========================================
    """

    def __init__(self, esp32_scanner: Optional[ESP32PortScanner] = None):
        """
        ==========================================
        Initialize controller runtime state and infrastructure dependencies.
        ==========================================
        """
        self._esp32_scanner = esp32_scanner or ESP32PortScanner(
            baudrate=115200,
            serial_timeout_s=0.05,
            probe_window_s=0.2,
        )
        self._events: queue.Queue[AppEvent] = queue.Queue()
        self._shutdown_event = threading.Event()

        self._esp32_scan_stop_event = threading.Event()
        self._esp32_scan_thread: Optional[threading.Thread] = None

        self._esp32_reader: Optional[ESP32PacketReader] = None
        self._esp32_reader_poll_thread: Optional[threading.Thread] = None

        self._esp32_last_reported_mode = "UNKNOWN"
        self._esp32_connected_port: Optional[str] = None
        self._esp32_reader_started_announced = False

    def pop_event(self, timeout_s: float = 0.0) -> Optional[AppEvent]:
        """
        ==========================================
        Return one queued app event or None when queue is empty.
        ==========================================
        """
        try:
            if float(timeout_s) <= 0:
                return self._events.get_nowait()
            return self._events.get(timeout=float(timeout_s))
        except queue.Empty:
            return None

    def start_startup_sequence(self) -> None:
        """
        ==========================================
        Trigger startup orchestration policies from composition root.
        ==========================================
        """
        self.request_esp32_discovery(origin="Startup", auto_start_reader=True)

    def request_esp32_discovery(self, origin: str, auto_start_reader: bool) -> None:
        """
        ==========================================
        Start one background ESP32 discovery pass.
        ==========================================
        """
        thread = self._esp32_scan_thread
        if thread is not None and thread.is_alive():
            return

        self._esp32_scan_stop_event.clear()
        self._emit(Esp32DiscoveryStartedEvent(origin=str(origin)))
        self._esp32_scan_thread = threading.Thread(
            target=self._esp32_discovery_worker,
            args=(str(origin), bool(auto_start_reader)),
            daemon=True,
        )
        self._esp32_scan_thread.start()

    def start_esp32_reader(self) -> None:
        """
        ==========================================
        Start continuous ESP32 reader and begin controller polling loop.
        ==========================================
        """
        if self._shutdown_event.is_set():
            return

        scan_thread = self._esp32_scan_thread
        if (
            scan_thread is not None
            and scan_thread.is_alive()
            and threading.current_thread() is not scan_thread
        ):
            return

        if self._esp32_reader is not None and self._esp32_reader.is_running():
            return

        self._emit(Esp32ReaderStartingEvent())

        self._esp32_reader = ESP32PacketReader(
            scanner=self._esp32_scanner,
            baudrate=115200,
            serial_timeout_s=0.05,
            probe_window_s=0.2,
            packet_queue_size=256,
            read_chunk_size=128,
        )
        self._esp32_reader_started_announced = False
        self._esp32_last_reported_mode = "UNKNOWN"
        self._esp32_connected_port = None
        self._esp32_reader.start()

        self._esp32_reader_poll_thread = threading.Thread(
            target=self._esp32_reader_poll_loop,
            daemon=True,
        )
        self._esp32_reader_poll_thread.start()

    def stop_esp32_reader(self) -> None:
        """
        ==========================================
        Stop continuous ESP32 reader and emit terminal state.
        ==========================================
        """
        reader = self._esp32_reader
        if reader is None:
            self._emit(Esp32ReaderStoppedEvent(message_text="ESP32 reader stopped."))
            return

        reader.stop(timeout_s=1.0)
        self._esp32_connected_port = None
        self._emit(Esp32ReaderStoppedEvent(message_text="ESP32 reader stopped."))

    def shutdown(self) -> None:
        """
        ==========================================
        Stop all active workers and release runtime resources.
        ==========================================
        """
        self._shutdown_event.set()
        self._esp32_scan_stop_event.set()

        scan_thread = self._esp32_scan_thread
        if scan_thread is not None and scan_thread.is_alive() and threading.current_thread() is not scan_thread:
            scan_thread.join(timeout=0.5)

        self.stop_esp32_reader()

        poll_thread = self._esp32_reader_poll_thread
        if poll_thread is not None and poll_thread.is_alive() and threading.current_thread() is not poll_thread:
            poll_thread.join(timeout=0.5)

    def _emit(self, event: AppEvent) -> None:
        """
        ==========================================
        Push one app event into the outbound event queue.
        ==========================================
        """
        try:
            self._events.put_nowait(event)
        except queue.Full:
            pass

    def _esp32_discovery_worker(self, origin: str, auto_start_reader: bool) -> None:
        """
        ==========================================
        Execute discovery and emit results back through app events.
        ==========================================
        """
        try:
            results = self._esp32_scanner.scan_ports_once(stop_event=self._esp32_scan_stop_event)
            hits = [item for item in results if bool(item.protocol_detected)]
            first_port = str(hits[0].port) if hits else None
            first_mode = str(hits[0].mode) if hits else None
            self._emit(
                Esp32DiscoveryCompletedEvent(
                    origin=str(origin),
                    hit_count=len(hits),
                    first_port=first_port,
                    first_mode=first_mode,
                )
            )
            if hits and bool(auto_start_reader) and not self._shutdown_event.is_set():
                self.start_esp32_reader()
        except Exception as exc:
            self._emit(Esp32DiscoveryErrorEvent(error_text=f"ESP32 discovery failed: {exc}"))
        finally:
            self._esp32_scan_thread = None

    def _esp32_reader_poll_loop(self) -> None:
        """
        ==========================================
        Poll reader packets and publish controller events for UI consumption.
        ==========================================
        """
        reader = self._esp32_reader
        if reader is None:
            return

        while not self._shutdown_event.is_set():
            if not self._esp32_reader_started_announced:
                connected_port = reader.get_connected_port()
                if connected_port is not None:
                    self._esp32_reader_started_announced = True
                    self._esp32_connected_port = str(connected_port)
                    mode_text = str(reader.get_current_mode())
                    self._esp32_last_reported_mode = mode_text
                    self._emit(
                        Esp32ReaderStartedEvent(
                            port_name=str(connected_port),
                            mode_text=mode_text,
                        )
                    )

            packet = reader.get_packet(timeout_s=0.05)
            if packet is not None:
                packet_mode = str(packet.mode)
                self._emit(
                    Esp32ReaderPacketTelemetryEvent(
                        mode_text=packet_mode,
                        blink_period_ms=int(packet.blink_period_ms) if packet.blink_period_ms is not None else None,
                        accX=packet.accX_g,
                        accY=packet.accY_g,
                        accZ=packet.accZ_g,
                        gyroX=packet.gyroX_dps,
                        gyroY=packet.gyroY_dps,
                        gyroZ=packet.gyroZ_dps,
                        host_receive_timestamp_ns=packet.host_receive_timestamp_ns,
                        host_receive_wall_timestamp_ns=packet.host_receive_wall_timestamp_ns,
                        device_timestamp_us=packet.timestamp_us,
                        device_timestamp_version=packet.timestamp_version,
                    )
                )
                if packet_mode != self._esp32_last_reported_mode:
                    self._esp32_last_reported_mode = packet_mode
                    self._emit(
                        Esp32ReaderModeChangedEvent(
                            port_name=self._esp32_connected_port,
                            mode_text=packet_mode,
                        )
                    )

            if reader.is_running():
                continue

            error_text = reader.get_last_error()
            self._esp32_connected_port = None
            if error_text:
                self._emit(Esp32ReaderErrorEvent(error_text=str(error_text)))
            else:
                self._emit(Esp32ReaderStoppedEvent(message_text="ESP32 reader stopped."))
            return
