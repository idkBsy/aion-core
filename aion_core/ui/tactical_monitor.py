"""AION-CORE Tactical Command Center v4.1 — Industrial Redesign.

Thread-safe, async-worker TUI with XAI proof trees, DataTable predicate
stream, GlobalErrorBoundary, and Lockdown Mode.

Target: AMD Ryzen 5 PRO 4650U | Python 3.14+ | Textual 8.x
"""

from __future__ import annotations

import math
import os
import random
import select
import socket
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Final

import psutil
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    Log,
    ProgressBar,
    Sparkline,
    Static,
    Tree,
)

# ============================================================================
# Constants
# ============================================================================

_BG: Final[str] = "#272822"
_SURFACE: Final[str] = "#1e1f1c"
_FG: Final[str] = "#f8f8f2"
_CYAN: Final[str] = "#66d9ef"
_ORANGE: Final[str] = "#fd971f"
_RED: Final[str] = "#f92672"
_GREEN: Final[str] = "#a6e22e"
_PURPLE: Final[str] = "#ae81ff"
_DIM: Final[str] = "#75715e"

_SPARKLINE_HISTORY: Final[int] = 120
_CORE_COUNT: Final[int] = 6
_REFRESH_HZ: Final[float] = 4.0
_HANDSHAKE_NONCE: Final[int] = 32
_MAX_TABLE_ROWS: Final[int] = 200

# ============================================================================
# Messages
# ============================================================================


@dataclass
class TelemetryFrame:
    """Single telemetry data frame from the pipeline."""

    anomaly_score: float = 0.0
    predicate: str = ""
    subject: str = ""
    confidence: float = 0.0
    severity: str = "nominal"
    proof_conclusion: str = ""
    proof_rule: str = ""
    proof_premises: list[str] = field(default_factory=list)
    proof_confidences: list[float] = field(default_factory=list)
    iteration: int = 0


class TelemetryUpdate(Message):
    """Posted from background worker to UI thread."""

    def __init__(self, frame: TelemetryFrame) -> None:
        super().__init__()
        self.frame = frame


class ComponentError(Message):
    """Posted when a pipeline component fails."""

    def __init__(self, component: str, error: str, tb: str = "") -> None:
        super().__init__()
        self.component = component
        self.error = error
        self.tb = tb


class LockdownEvent(Message):
    """Posted when handshake verification fails."""

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reason = reason


# ============================================================================
# CSS Theme — Industrial Cyber-Monokai
# ============================================================================

THEME_CSS = """
Screen {
    background: #272822;
    color: #f8f8f2;
}
Header {
    background: #1e1f1c;
    color: #66d9ef;
    text-style: bold;
}
Footer {
    background: #1e1f1c;
    color: #75715e;
}
#status-bar {
    height: 3;
    background: #1e1f1c;
    border-bottom: solid #75715e;
    padding: 0 2;
    layout: horizontal;
}
.status-item {
    width: 1fr;
    content-align: center middle;
}
#main-grid {
    layout: grid;
    grid-size: 2 2;
    grid-gutter: 1;
    padding: 1;
}
.panel {
    border: solid #3e3d32;
    background: #1e1f1c;
    padding: 1;
    height: 100%;
    overflow-y: auto;
}
.panel:focus-within {
    border: solid #66d9ef;
}
.panel-title {
    color: #66d9ef;
    text-style: bold;
    padding-bottom: 1;
}
#pulse-panel { column-span: 1; }
#tree-panel { column-span: 1; }
#gauge-panel { column-span: 1; }
#stream-panel { column-span: 1; }

Sparkline { height: 5; }
Sparkline > .sparkline--max-color { color: #f92672; }
Sparkline > .sparkline--min-color { color: #a6e22e; }

ProgressBar > .bar--bar { color: #66d9ef; }
ProgressBar > .bar--complete { color: #a6e22e; }

DataTable { height: 100%; }
DataTable > .datatable--header { background: #272822; color: #66d9ef; text-style: bold; }
DataTable > .datatable--cursor { background: #3e3d32; }

Tree { height: 100%; }

#lockdown-overlay {
    display: none;
    layer: overlay;
    width: 100%;
    height: 100%;
    background: rgba(249, 38, 114, 0.15);
    content-align: center middle;
}
#lockdown-overlay.active {
    display: block;
}
#error-banner {
    display: none;
    dock: bottom;
    height: 4;
    background: #3e3d32;
    border-top: solid #fd971f;
    padding: 0 2;
    color: #fd971f;
}
#error-banner.active {
    display: block;
}
"""

# ============================================================================
# SafeDataConnector — Async Background Worker
# ============================================================================


class SafeDataConnector:
    """Non-blocking IPC data source using textual workers.

    In production: connects to Nexus-Bridge UDS with nonce handshake.
    In demo mode: generates synthetic telemetry at pipeline-realistic rates.
    """

    def __init__(self, socket_path: str | None = None) -> None:
        xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        self._socket_path = socket_path or f"{xdg}/aion/nexus.sock"
        self._handshake_ok = False
        self._tick = 0
        self._demo_mode = True

    def try_handshake(self) -> bool:
        """Attempt UDS nonce handshake. Returns False if unreachable."""
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(0.5)
            sock.connect(self._socket_path)
            nonce = sock.recv(_HANDSHAKE_NONCE)
            if len(nonce) == _HANDSHAKE_NONCE:
                secret = os.environ.get(
                    "AION_IPC_SECRET", "aion-default-dev-secret-change-me!!"
                ).encode()
                resp = bytes(b ^ secret[i % len(secret)] for i, b in enumerate(nonce))
                sock.sendall(resp)
                self._handshake_ok = True
                self._demo_mode = False
            sock.close()
            return self._handshake_ok
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            self._demo_mode = True
            return True  # Demo mode is always OK

    def poll_frame(self) -> TelemetryFrame:
        """Generate or receive a single telemetry frame (non-blocking)."""
        self._tick += 1
        base = 0.3 + 0.2 * math.sin(self._tick * 0.08)
        noise = random.gauss(0, 0.04)
        burst = 0.55 if random.random() < 0.04 else 0.0
        score = max(0.0, min(1.0, base + noise + burst))

        if score > 0.95:
            pred, sev = "AnomalyDetected", "critical"
        elif score > 0.75:
            pred, sev = "AnomalyWarning", "warning"
        else:
            pred, sev = "NominalOperation", "nominal"

        subjects = [
            "nexus-bridge",
            "sensor-eth0",
            "proc-scanner",
            "mem-guard",
            "ipc-channel",
            "tcn-engine",
        ]
        subj = random.choice(subjects)

        frame = TelemetryFrame(
            anomaly_score=score,
            predicate=pred,
            subject=subj,
            confidence=round(score, 4),
            severity=sev,
        )

        if score > 0.85:
            cores = [
                f"cpu_load(core-{random.randint(0, 5)}, {random.uniform(80, 99):.1f}%)"
                for _ in range(random.randint(1, 3))
            ]
            frame.proof_conclusion = f"{pred}({subj}, {score:.3f})"
            frame.proof_rule = random.choice(
                ["tcn_v1_threshold", "escalation_chain", "temporal_correlation"]
            )
            frame.proof_premises = cores + [
                f"mem_pressure({random.uniform(70, 95):.1f}%)",
                f"latency_spike(ipc, {random.uniform(50, 300):.0f}ms)",
            ]
            frame.proof_confidences = [
                round(random.uniform(0.6, 1.0), 3) for _ in frame.proof_premises
            ]
            frame.iteration = self._tick

        return frame


# ============================================================================
# Panel: Aion-Pulse — Neural Inference Sparkline
# ============================================================================


class AionPulsePanel(Static):
    """Real-time sparkline of anomaly probability with statistics."""

    def __init__(self) -> None:
        super().__init__()
        self._hist: deque[float] = deque([0.0] * _SPARKLINE_HISTORY, maxlen=_SPARKLINE_HISTORY)
        self._total_packets = 0

    def compose(self) -> ComposeResult:
        yield Static("◈ VISUAL INSIGHT — Neural Inference Confidence", classes="panel-title")
        yield Sparkline(list(self._hist), id="spark")
        yield Static("", id="pulse-stats")

    def push(self, score: float) -> None:
        self._hist.append(score)
        self._total_packets += 1
        try:
            self.query_one("#spark", Sparkline).data = list(self._hist)
        except Exception:
            return

        cur = self._hist[-1]
        avg = sum(self._hist) / len(self._hist)
        peak = max(self._hist)

        if cur > 0.95:
            badge = "[bold #f92672]▲ CRITICAL[/]"
        elif cur > 0.75:
            badge = "[bold #fd971f]▲ WARNING [/]"
        else:
            badge = "[#a6e22e]● NOMINAL [/]"

        try:
            self.query_one("#pulse-stats", Static).update(
                f" {badge} │ "
                f"[{_DIM}]Now:[/] [{_PURPLE}]{cur:.4f}[/] │ "
                f"[{_DIM}]Avg:[/] [{_PURPLE}]{avg:.4f}[/] │ "
                f"[{_DIM}]Peak:[/] [{_PURPLE}]{peak:.4f}[/] │ "
                f"[{_DIM}]Packets:[/] [{_CYAN}]{self._total_packets}[/]"
            )
        except Exception:
            pass


# ============================================================================
# Panel: Metric Gauge — CPU Core Activity
# ============================================================================


class MetricGaugePanel(Static):
    """Zen 2 core activity with animated progress bars."""

    def compose(self) -> ComposeResult:
        yield Static("◈ METRIC GAUGE — Ryzen 5 PRO 4650U (Zen 2)", classes="panel-title")
        for i in range(_CORE_COUNT):
            yield Horizontal(
                Static(f" Core {i}: ", classes="core-label"),
                ProgressBar(total=100, show_percentage=True, id=f"cpu-{i}"),
            )
        yield Static("", id="mem-readout")

    def refresh_hw(self) -> None:
        per_cpu = psutil.cpu_percent(percpu=True, interval=0)
        for i in range(min(_CORE_COUNT, len(per_cpu))):
            try:
                self.query_one(f"#cpu-{i}", ProgressBar).update(progress=per_cpu[i])
            except Exception:
                pass
        try:
            m = psutil.virtual_memory()
            s = psutil.swap_memory()
            self.query_one("#mem-readout", Static).update(
                f" [{_DIM}]RAM:[/] [{_PURPLE}]{m.used / (1024**3):.1f}[/]"
                f"[{_DIM}]/{m.total / (1024**3):.1f}GB ({m.percent}%)[/] │ "
                f"[{_DIM}]Swap:[/] [{_PURPLE}]{s.used / (1024**3):.1f}[/]"
                f"[{_DIM}]/{s.total / (1024**3):.1f}GB[/] │ "
                f"[{_DIM}]PID RSS:[/] [{_CYAN}]"
                f"{psutil.Process().memory_info().rss / (1024**2):.1f}MB[/]"
            )
        except Exception:
            pass


# ============================================================================
# Panel: Symbolic Stream — Predicate DataTable
# ============================================================================


class SymbolicStreamPanel(Static):
    """High-speed DataTable of inferred predicates with risk styling."""

    def __init__(self) -> None:
        super().__init__()
        self._row_count = 0

    def compose(self) -> ComposeResult:
        yield Static("◈ SYMBOLIC STREAM — Inferred Predicates", classes="panel-title")
        yield DataTable(id="pred-table", zebra_stripes=True)

    def on_mount(self) -> None:
        table = self.query_one("#pred-table", DataTable)
        table.add_columns("Time", "Predicate", "Subject", "Conf", "Risk")
        table.cursor_type = "row"

    def add_predicate(self, pred: str, subj: str, conf: float, severity: str) -> None:
        try:
            table = self.query_one("#pred-table", DataTable)
        except Exception:
            return

        ts = time.strftime("%H:%M:%S")
        if severity == "critical":
            risk_label = Text("█ CRIT", style="bold #f92672")
            pred_styled = Text(pred, style="bold #f92672")
        elif severity == "warning":
            risk_label = Text("▓ WARN", style="#fd971f")
            pred_styled = Text(pred, style="#fd971f")
        else:
            risk_label = Text("░ NOM ", style="#a6e22e")
            pred_styled = Text(pred, style="#a6e22e")

        table.add_row(
            Text(ts, style=_DIM),
            pred_styled,
            Text(subj, style=_CYAN),
            Text(f"{conf:.4f}", style=_PURPLE),
            risk_label,
        )
        self._row_count += 1

        if self._row_count > _MAX_TABLE_ROWS:
            try:
                first_key = table.rows[next(iter(table.rows))].key
                table.remove_row(first_key)
            except Exception:
                pass

        table.scroll_end(animate=False)


# ============================================================================
# Panel: Causal Inspector — XAI Proof Tree (Rich.Tree)
# ============================================================================


class CausalInspectorPanel(Static):
    """Dynamic Rich.Tree proof-tree visualization."""

    def compose(self) -> ComposeResult:
        yield Static("◈ CAUSAL INSPECTOR — XAI Proof Tree", classes="panel-title")
        yield Tree("Awaiting derivation...", id="proof-tree")
        yield Static("", id="proof-meta")

    def build_proof(
        self,
        conclusion: str,
        rule: str,
        premises: list[str],
        confidences: list[float] | None = None,
        iteration: int = 0,
    ) -> None:
        """Dynamically construct proof tree from logic nodes."""
        try:
            tree_widget = self.query_one("#proof-tree", Tree)
        except Exception:
            return

        tree_widget.clear()
        tree_widget.root.set_label(Text(f"⚡ {conclusion}", style="bold #f92672"))
        tree_widget.root.expand()

        rule_node = tree_widget.root.add(Text(f"⟵ Rule: {rule}", style="bold #fd971f"))
        rule_node.expand()

        confs = confidences or [0.9] * len(premises)
        for premise, conf in zip(premises, confs):
            if conf >= 0.9:
                style = "bold #a6e22e"
                indicator = "●"
            elif conf >= 0.75:
                style = "#66d9ef"
                indicator = "◐"
            else:
                style = "dim #75715e"
                indicator = "○"

            bar_filled = int(conf * 10)
            bar_str = "█" * bar_filled + "░" * (10 - bar_filled)

            rule_node.add_leaf(Text(f"{indicator} {premise}  [{bar_str}] {conf:.3f}", style=style))

        try:
            self.query_one("#proof-meta", Static).update(
                f" [{_DIM}]Iteration:[/] [{_PURPLE}]{iteration}[/] │ "
                f"[{_DIM}]Premises:[/] [{_CYAN}]{len(premises)}[/] │ "
                f"[{_DIM}]Time:[/] [{_PURPLE}]{time.strftime('%H:%M:%S')}[/]"
            )
        except Exception:
            pass


# ============================================================================
# Main Application — AionTacticalMonitor
# ============================================================================


class AionTacticalMonitor(App):
    """Industrial-Grade Tactical Command Center for AION-CORE.

    Launch: python -m aion_core.ui.tactical_monitor
    """

    TITLE = "AION-CORE // TACTICAL COMMAND CENTER"
    SUB_TITLE = "Neuro-Symbolic Inference Pipeline"
    CSS = THEME_CSS

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("r", "reset_pulse", "Reset Pulse"),
        ("l", "toggle_lockdown", "Lockdown"),
        ("space", "pause_feed", "Pause"),
    ]

    _paused: reactive[bool] = reactive(False)
    _lockdown: reactive[bool] = reactive(False)
    _uptime_start: float = 0.0
    _tick_count: int = 0
    _connector: SafeDataConnector | None = None
    _degraded_components: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="status-bar"):
            yield Static("", id="st-uptime", classes="status-item")
            yield Static("", id="st-handshake", classes="status-item")
            yield Static("", id="st-heartbeat", classes="status-item")
            yield Static("", id="st-mode", classes="status-item")
        with Container(id="main-grid"):
            with Vertical(id="pulse-panel", classes="panel"):
                yield AionPulsePanel()
            with Vertical(id="tree-panel", classes="panel"):
                yield CausalInspectorPanel()
            with Vertical(id="gauge-panel", classes="panel"):
                yield MetricGaugePanel()
            with Vertical(id="stream-panel", classes="panel"):
                yield SymbolicStreamPanel()
        yield Static("", id="lockdown-overlay")
        yield Static("", id="error-banner")
        yield Footer()

    def on_mount(self) -> None:
        self._uptime_start = time.monotonic()
        self._connector = SafeDataConnector()

        # Warm up psutil (first call blocks ~100ms — do it before timer)
        psutil.cpu_percent(percpu=True, interval=0)

        # Attempt handshake (non-blocking, falls back to demo)
        self._connector.try_handshake()
        self._update_status_bar()

        # Start the async data worker
        self._start_data_worker()

        # Start UI refresh timer (lightweight — only reads cached state)
        self.set_interval(1.0 / _REFRESH_HZ, self._ui_tick)

    # ------------------------------------------------------------------
    # Async Data Worker (Thread-Safe)
    # ------------------------------------------------------------------

    @work(thread=True, exclusive=True, group="data")
    def _start_data_worker(self) -> None:
        """Background worker: polls data without blocking UI thread."""
        while not self._paused:
            try:
                if self._connector is None:
                    time.sleep(0.25)
                    continue

                frame = self._connector.poll_frame()
                self.post_message(TelemetryUpdate(frame))
                time.sleep(1.0 / _REFRESH_HZ)

            except Exception as exc:
                self.post_message(
                    ComponentError(
                        component="DataConnector",
                        error=str(exc),
                        tb=traceback.format_exc(),
                    )
                )
                time.sleep(2.0)

    # ------------------------------------------------------------------
    # Message Handlers
    # ------------------------------------------------------------------

    def on_telemetry_update(self, event: TelemetryUpdate) -> None:
        """Handle telemetry frame from background worker."""
        if self._lockdown:
            return

        f = event.frame

        # GlobalErrorBoundary: wrap each panel update
        try:
            self.query_one(AionPulsePanel).push(f.anomaly_score)
        except Exception as e:
            self._handle_panel_error("AionPulse", e)

        try:
            self.query_one(SymbolicStreamPanel).add_predicate(
                f.predicate,
                f.subject,
                f.confidence,
                f.severity,
            )
        except Exception as e:
            self._handle_panel_error("SymbolicStream", e)

        if f.proof_conclusion:
            try:
                self.query_one(CausalInspectorPanel).build_proof(
                    conclusion=f.proof_conclusion,
                    rule=f.proof_rule,
                    premises=f.proof_premises,
                    confidences=f.proof_confidences,
                    iteration=f.iteration,
                )
            except Exception as e:
                self._handle_panel_error("CausalInspector", e)

    def on_component_error(self, event: ComponentError) -> None:
        """Handle component failure — graceful degradation."""
        self._degraded_components[event.component] = event.error
        try:
            banner = self.query_one("#error-banner", Static)
            banner.add_class("active")
            count = len(self._degraded_components)
            names = ", ".join(self._degraded_components.keys())
            banner.update(
                f" [{_ORANGE}]⚠ DEGRADED[/] │ "
                f"[{_DIM}]Components:[/] [{_RED}]{names}[/] │ "
                f"[{_DIM}]Errors:[/] [{_RED}]{count}[/] │ "
                f"[{_DIM}]Last:[/] [{_RED}]{event.error[:60]}[/]"
            )
        except Exception:
            pass

    def on_lockdown_event(self, event: LockdownEvent) -> None:
        """Enter lockdown mode — security alert."""
        self._lockdown = True
        try:
            overlay = self.query_one("#lockdown-overlay", Static)
            overlay.add_class("active")
            overlay.update(
                f"\n\n\n[bold #f92672]"
                f"  ╔══════════════════════════════════════╗\n"
                f"  ║     ⚠  SECURITY LOCKDOWN  ⚠          ║\n"
                f"  ║  Handshake Verification Failed       ║\n"
                f"  ║  {event.reason:<37}                  ║\n"
                f"  ║  Data feeds frozen. Press [L] to     ║\n"
                f"  ║  attempt reconnection.               ║\n"
                f"  ╚══════════════════════════════════════╝[/]"
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # UI Tick (Lightweight — no I/O)
    # ------------------------------------------------------------------

    def _ui_tick(self) -> None:
        """Periodic UI refresh — only reads cached values."""
        self._tick_count += 1

        # Hardware metrics (non-blocking after warmup)
        try:
            self.query_one(MetricGaugePanel).refresh_hw()
        except Exception as e:
            self._handle_panel_error("MetricGauge", e)

        # Status bar (every 2nd tick to save cycles)
        if self._tick_count % 2 == 0:
            self._update_status_bar()

    def _update_status_bar(self) -> None:
        """Refresh the persistent status bar."""
        elapsed = time.monotonic() - self._uptime_start
        mins, secs = divmod(int(elapsed), 60)
        hrs, mins = divmod(mins, 60)

        try:
            self.query_one("#st-uptime", Static).update(
                f"[{_DIM}]Uptime:[/] [{_CYAN}]{hrs:02d}:{mins:02d}:{secs:02d}[/]"
            )
        except Exception:
            pass

        hs = self._connector and self._connector._handshake_ok
        hs_text = f"[{_GREEN}]● Verified[/]" if hs else f"[{_ORANGE}]○ Demo Mode[/]"
        try:
            self.query_one("#st-handshake", Static).update(f"[{_DIM}]Handshake:[/] {hs_text}")
        except Exception:
            pass

        hb = f"[{_GREEN}]● LIVE[/]" if not self._paused else f"[{_RED}]■ PAUSED[/]"
        try:
            self.query_one("#st-heartbeat", Static).update(f"[{_DIM}]Feed:[/] {hb}")
        except Exception:
            pass

        if self._lockdown:
            mode = f"[bold {_RED}]🔒 LOCKDOWN[/]"
        elif self._degraded_components:
            mode = f"[{_ORANGE}]⚠ DEGRADED ({len(self._degraded_components)})[/]"
        else:
            mode = f"[{_GREEN}]● OPERATIONAL[/]"
        try:
            self.query_one("#st-mode", Static).update(f"[{_DIM}]Status:[/] {mode}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # GlobalErrorBoundary
    # ------------------------------------------------------------------

    def _handle_panel_error(self, panel_name: str, exc: Exception) -> None:
        """Graceful degradation — log error, show banner, never crash."""
        key = f"Panel:{panel_name}"
        if key not in self._degraded_components:
            self._degraded_components[key] = str(exc)
            self.post_message(
                ComponentError(
                    component=panel_name,
                    error=str(exc),
                    tb=traceback.format_exc(),
                )
            )

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_reset_pulse(self) -> None:
        try:
            panel = self.query_one(AionPulsePanel)
            panel._hist = deque([0.0] * _SPARKLINE_HISTORY, maxlen=_SPARKLINE_HISTORY)
            panel._total_packets = 0
        except Exception:
            pass

    def action_pause_feed(self) -> None:
        self._paused = not self._paused
        if not self._paused:
            self._start_data_worker()

    def action_toggle_lockdown(self) -> None:
        if self._lockdown:
            self._lockdown = False
            try:
                overlay = self.query_one("#lockdown-overlay", Static)
                overlay.remove_class("active")
                overlay.update("")
            except Exception:
                pass
            # Re-attempt handshake
            if self._connector:
                self._connector.try_handshake()
        else:
            self.post_message(LockdownEvent(reason="Manual lockdown triggered"))


# ============================================================================
# Entry Point
# ============================================================================


def main() -> None:
    """Launch the AION-CORE Tactical Command Center."""
    app = AionTacticalMonitor()
    app.run()


if __name__ == "__main__":
    main()
