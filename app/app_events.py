from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AppEvent:
    """
    ==========================================
    Base event type emitted by the application controller.
    ==========================================
    """


@dataclass(frozen=True)
class Esp32DiscoveryStartedEvent(AppEvent):
    """
    ==========================================
    Discovery run started with a caller origin label.
    ==========================================
    """
    origin: str


@dataclass(frozen=True)
class Esp32DiscoveryCompletedEvent(AppEvent):
    """
    ==========================================
    Discovery completed with optional first detected ESP32 summary.
    ==========================================
    """
    origin: str
    hit_count: int
    first_port: Optional[str]
    first_mode: Optional[str]


@dataclass(frozen=True)
class Esp32DiscoveryErrorEvent(AppEvent):
    """
    ==========================================
    Discovery failed with an error description.
    ==========================================
    """
    error_text: str


@dataclass(frozen=True)
class Esp32ReaderStartingEvent(AppEvent):
    """
    ==========================================
    Reader start requested and startup is in progress.
    ==========================================
    """


@dataclass(frozen=True)
class Esp32ReaderStartedEvent(AppEvent):
    """
    ==========================================
    Reader connected to a port and observed an initial mode.
    ==========================================
    """
    port_name: str
    mode_text: str


@dataclass(frozen=True)
class Esp32ReaderModeChangedEvent(AppEvent):
    """
    ==========================================
    Reader observed a mode transition in incoming packets.
    ==========================================
    """
    port_name: Optional[str]
    mode_text: str


@dataclass(frozen=True)
class Esp32ReaderPacketTelemetryEvent(AppEvent):
    """
    ==========================================
    Reader packet telemetry carrying mode, LED blink period, and converted IMU axes.
    ==========================================
    """
    mode_text: str
    blink_period_ms: Optional[int]
    accX: Optional[float] = None
    accY: Optional[float] = None
    accZ: Optional[float] = None
    gyroX: Optional[float] = None
    gyroY: Optional[float] = None
    gyroZ: Optional[float] = None
    host_receive_timestamp_ns: Optional[int] = None
    host_receive_wall_timestamp_ns: Optional[int] = None
    device_timestamp_us: Optional[int] = None
    device_timestamp_version: Optional[int] = None


@dataclass(frozen=True)
class Esp32ReaderErrorEvent(AppEvent):
    """
    ==========================================
    Reader failed or disconnected.
    ==========================================
    """
    error_text: str


@dataclass(frozen=True)
class Esp32ReaderStoppedEvent(AppEvent):
    """
    ==========================================
    Reader stopped cleanly.
    ==========================================
    """
    message_text: str
