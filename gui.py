"""Tkinter GUI for Shor's Algorithm — properly structured UI.

Rather than dumping the algorithm's terminal output into a textbox, this UI
consumes the structured-event stream from shor_algorithm.shor_factor and
renders each piece of information in a dedicated widget:

# flake8: noqa

    Header           : title / subtitle (purple banner)
    Input row        : N entry, max attempts, shots, Factor button
    Status banner    : live progress with phase indicator
    Result card      : final factorisation, prominently displayed
    Notebook tabs:
        Overview     : N's properties (composite, odd, …) and a compact
                       summary of attempts
        Attempts     : full Treeview of every attempt with selectable rows
                       and a detail panel for the focused row
        Circuit      : per-attempt Cirq circuit diagram
        Measurements : per-attempt histogram of top measured k values plus
                       the list of valid / rejected period candidates
        Log          : raw textual algorithm output (for completeness)

Threading model:
    The algorithm runs on a daemon worker thread. It produces two channels:
        1. structured events  → posted to an event queue
        2. stdout text        → captured into a separate text queue
    The UI polls both queues every 60 ms via root.after() and dispatches them
    to widget handlers on the main thread (Tk requires UI updates on main).
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from src.classical_math import (
    continued_fraction_convergents,
    factorization_product_details,
)
from src.shor_algorithm import fully_factor

logger = logging.getLogger(__name__)

# ───────────────────────────────────────────────────────────────────────────
#  Colour palette (modern futuristic theme with blue, purple, green)
# ───────────────────────────────────────────────────────────────────────────

COLORS = {
    # ── Base (clean white family) ──────────────────────────────────
    "bg": "#f5f3ff",  # very pale lavender-white
    "bg_secondary": "#ede9fe",  # subtle lavender tint
    "card_bg": "#ffffff",  # pure white cards
    "card_border": "#d8d0e8",  # soft purple-gray border
    # ── Primary: Purple ────────────────────────────────────────────
    "primary": "#7c3aed",  # vivid purple
    "primary_light": "#ede9fe",  # purple-tinted background
    "primary_bright": "#a78bfa",  # medium purple
    "primary_dark": "#5b21b6",  # deep purple
    # ── Secondary: Blue ────────────────────────────────────────────
    "secondary": "#3b82f6",  # clean blue
    "secondary_light": "#dbeafe",  # light blue bg
    "secondary_dark": "#1d4ed8",  # deep blue
    # ── Green (success) ────────────────────────────────────────────
    "success_bg": "#d1fae5",  # soft mint
    "success_fg": "#047857",  # emerald text
    "success_accent": "#10b981",  # medium green
    # ── Red (failure) ──────────────────────────────────────────────
    "failure_bg": "#fee2e2",  # soft pink
    "failure_fg": "#b91c1c",  # dark red text
    "failure_dark": "#991b1b",  # deeper red
    # ── Blue (info) ────────────────────────────────────────────────
    "info_bg": "#dbeafe",  # sky blue
    "info_fg": "#1e40af",  # navy text
    "info_light": "#bfdbfe",  # medium blue
    # ── Accent ─────────────────────────────────────────────────────
    "accent_bg": "#ede9fe",  # lavender
    "accent_fg": "#6d28d9",  # purple
    "accent_green": "#10b981",  # emerald (not neon)
    # ── Misc ───────────────────────────────────────────────────────
    "muted": "#6b7280",  # neutral gray
    "text_primary": "#1f2937",  # near-black for body text
    "text_secondary": "#4b5563",  # dark gray
    "border": "#e5e7eb",  # light gray border
    "code_bg": "#1e1b2e",  # dark purple-tinted
    "code_fg": "#d4d4d4",  # light gray code text
    # ── Histogram ──────────────────────────────────────────────────
    "histogram": "#7c3aed",  # purple bars
    "histogram_alt": "#a78bfa",  # lighter purple bars
    "histogram_green": "#10b981",  # emerald accent
    # ── Header ─────────────────────────────────────────────────────
    "header_bg": "#7c3aed",  # solid purple header
    "header_fg": "#ffffff",  # white title
    "header_sub": "#c4b5fd",  # muted lavender subtitle
    "header_accent": "#a78bfa",  # purple accent
}


# ───────────────────────────────────────────────────────────────────────────
#  stdout capture for the Log tab
# ───────────────────────────────────────────────────────────────────────────


class QueueWriter:
    """File-like object that pushes everything written to a queue."""

    def __init__(self, q: queue.Queue[str]) -> None:
        self._q = q

    def write(self, s: str) -> int:
        """Push text chunks into the queue for the GUI log tab."""
        if s:
            self._q.put(s)
        return len(s)

    def flush(self) -> None:
        """No-op flush for compatibility with sys.stdout redirection."""
        return None


# ───────────────────────────────────────────────────────────────────────────
#  Main application
# ───────────────────────────────────────────────────────────────────────────


class ShorGUI:
    """Tkinter interface for observing and driving the Shor factorization flow."""

    POLL_INTERVAL_MS = 60

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Shor's Algorithm — Quantum Integer Factorization")
        self.root.geometry("1200x820")
        self.root.minsize(960, 700)
        self.root.configure(bg=COLORS["bg"])

        # ── State ───────────────────────────────────────────────────────
        self._event_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._attempts: list[dict[str, Any]] = []  # accumulated attempt info
        self._current_N: int = 0
        self._original_N: int = 0  # Store original N to check final result
        self._loading_frame = 0  # For animation
        self._is_loading = False  # Loading state flag

        # ── Build ───────────────────────────────────────────────────────
        self._configure_styles()
        self._build_widgets()
        self._poll_queues()

    # =================================================================
    #  ttk styling
    # =================================================================

    def _configure_styles(self) -> None:
        style = ttk.Style()
        # Try a clean theme; fall back if unavailable.
        for theme in ("vista", "clam", "default"):
            try:
                style.theme_use(theme)
                break
            except tk.TclError:
                continue

        style.configure("TFrame", background=COLORS["bg"])
        style.configure(
            "TLabel",
            background=COLORS["bg"],
            foreground=COLORS["text_primary"],
        )
        style.configure(
            "Card.TFrame",
            background=COLORS["card_bg"],
            relief="flat",
            borderwidth=0,
        )
        style.configure(
            "Card.TLabel",
            background=COLORS["card_bg"],
            foreground=COLORS["text_primary"],
        )
        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 18, "bold"),
            background=COLORS["bg"],
            foreground=COLORS["header_fg"],
        )
        style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 11),
            foreground=COLORS["header_sub"],
            background=COLORS["bg"],
        )
        style.configure(
            "Section.TLabel",
            font=("Segoe UI", 11, "bold"),
            background=COLORS["bg"],
            foreground=COLORS["secondary"],
        )
        style.configure(
            "Big.TLabel",
            font=("Consolas", 28, "bold"),
            background=COLORS["card_bg"],
            foreground=COLORS["success_fg"],
        )
        style.configure("Pill.TLabel", font=("Segoe UI", 9), padding=(8, 3))
        style.configure(
            "Status.TLabel",
            font=("Segoe UI", 10),
            foreground=COLORS["muted"],
            background=COLORS["bg"],
        )
        style.configure(
            "Accent.TButton",
            font=("Segoe UI", 11, "bold"),
            foreground="#ffffff",
            background=COLORS["primary"],
            padding=(16, 8),
            borderwidth=0,
        )
        style.map(
            "Accent.TButton",
            background=[
                ("active", COLORS["primary_dark"]),
                ("!disabled", COLORS["primary"]),
            ],
            foreground=[("!disabled", "#ffffff")],
        )
        style.configure("TNotebook.Tab", font=("Segoe UI", 10), padding=(12, 8))
        style.map(
            "TNotebook.Tab",
            foreground=[("selected", COLORS["primary"])],
            background=[
                ("selected", COLORS["bg"]),
                ("!selected", COLORS["bg_secondary"]),
            ],
        )
        style.configure(
            "Treeview",
            rowheight=28,
            font=("Segoe UI", 9),
            background=COLORS["card_bg"],
            foreground=COLORS["text_primary"],
            fieldbackground=COLORS["card_bg"],
            borderwidth=0,
        )
        style.map(
            "Treeview",
            background=[("selected", COLORS["primary"])],
            foreground=[("selected", "#ffffff")],
        )
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
            background=COLORS["bg_secondary"],
            foreground=COLORS["secondary"],
        )

    # =================================================================
    #  Widget construction
    # =================================================================

    def _build_widgets(self) -> None:
        # ── Header (modern gradient effect with neon) ──────────────────────────────
        header = tk.Frame(
            self.root,
            bg=COLORS["header_bg"],
            padx=20,
            pady=16,
            highlightbackground=COLORS["primary"],
            highlightthickness=2,
        )
        header.pack(fill="x")

        # Title with neon green
        title_frame = tk.Frame(header, bg=COLORS["header_bg"])
        title_frame.pack(anchor="w", pady=(0, 4))
        tk.Label(
            title_frame,
            text="⟡",
            bg=COLORS["header_bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left", padx=(0, 8))
        tk.Label(
            title_frame,
            text="Quantum Integer Factorization",
            bg=COLORS["header_bg"],
            fg=COLORS["header_fg"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")

        # Subtitle with cyan
        tk.Label(
            header,
            text="Shor's algorithm — implemented with Google Cirq  •  Powered by Quantum Computing",
            bg=COLORS["header_bg"],
            fg=COLORS["header_sub"],
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=(24, 0))

        # ── Input panel (modern card with border) ──────────────────────────────────────
        input_card = ttk.Frame(self.root, padding=(16, 10, 16, 6))
        input_card.pack(fill="x")
        inner = tk.Frame(
            input_card,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["primary"],
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        inner.pack(fill="x")

        row1 = tk.Frame(inner, bg=COLORS["card_bg"])
        row1.pack(fill="x")

        tk.Label(
            row1,
            text="Number to factor (N):",
            bg=COLORS["card_bg"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")
        self.entry_N = tk.Entry(
            row1,
            width=16,
            font=("Segoe UI", 11, "bold"),
            bg="#ffffff",
            fg=COLORS["text_primary"],
            insertbackground=COLORS["primary"],
            border=1,
            relief="solid",
        )
        self.entry_N.pack(side="left", padx=(8, 16))
        self.entry_N.bind("<Return>", lambda _e: self._on_factor_clicked())

        tk.Label(
            row1,
            text="Max attempts:",
            bg=COLORS["card_bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 10),
        ).pack(side="left")
        self.spin_attempts = tk.Spinbox(
            row1,
            from_=1,
            to=50,
            width=5,
            font=("Segoe UI", 10),
            bg="#ffffff",
            fg=COLORS["text_primary"],
            buttonbackground=COLORS["bg_secondary"],
            activebackground=COLORS["primary_light"],
            relief="solid",
            border=1,
        )
        self.spin_attempts.delete(0, tk.END)
        self.spin_attempts.insert(0, "15")
        self.spin_attempts.pack(side="left", padx=(6, 16))

        tk.Label(
            row1,
            text="Shots:",
            bg=COLORS["card_bg"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 10),
        ).pack(side="left")
        self.spin_shots = tk.Spinbox(
            row1,
            from_=128,
            to=8192,
            increment=128,
            width=7,
            font=("Segoe UI", 10),
            bg="#ffffff",
            fg=COLORS["text_primary"],
            buttonbackground=COLORS["bg_secondary"],
            activebackground=COLORS["primary_light"],
            relief="solid",
            border=1,
        )
        self.spin_shots.delete(0, tk.END)
        self.spin_shots.insert(0, "2048")
        self.spin_shots.pack(side="left", padx=(6, 16))

        self.btn_factor = tk.Button(
            row1,
            text="▶  Factor",
            command=self._on_factor_clicked,
            bg=COLORS["primary"],
            fg="#ffffff",
            font=("Segoe UI", 11, "bold"),
            padx=16,
            pady=6,
            activebackground=COLORS["primary_dark"],
            activeforeground="#ffffff",
            border=0,
            cursor="hand2",
            relief="flat",
        )
        self.btn_factor.pack(side="right")

        # ── Status banner (shows live status AND final result) ───────────────
        status_card = ttk.Frame(self.root, padding=(16, 6, 16, 6))
        status_card.pack(fill="x")
        self._s_inner = tk.Frame(
            status_card,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["secondary"],
            highlightthickness=2,
            padx=16,
            pady=12,
        )
        self._s_inner.pack(fill="x")

        self.status_var = tk.StringVar(
            value="▸ Ready. Enter an integer N and press Factor."
        )
        self._status_label = tk.Label(
            self._s_inner,
            textvariable=self.status_var,
            bg=COLORS["card_bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 11),
            anchor="w",
        )
        self._status_label.pack(side="left", fill="x", expand=True)

        self.progress = ttk.Progressbar(
            self._s_inner, mode="indeterminate", length=200, style="TFrame"
        )
        self.progress.pack(side="right", padx=(12, 0))

        # ── Notebook ────────────────────────────────────────────────────
        self._nb_container = ttk.Frame(self.root, padding=(16, 6, 16, 4))
        self._nb_container.pack(fill="both", expand=True)
        self.notebook = ttk.Notebook(self._nb_container)
        self.notebook.pack(fill="both", expand=True)

        self._build_overview_tab()
        self._build_attempts_tab()
        self._build_circuit_tab()
        self._build_measurements_tab()
        self._build_log_tab()

        # ── Bottom bar (modern styling) ──────────────────────────────────
        bottom = tk.Frame(self.root, bg=COLORS["bg"], padx=16, pady=12)
        bottom.pack(fill="x")

        # Left buttons
        btn_clear = tk.Button(
            bottom,
            text="🗑  Clear",
            bg=COLORS["primary"],
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=6,
            activebackground=COLORS["primary_bright"],
            activeforeground="#ffffff",
            border=0,
            relief="flat",
            cursor="hand2",
            command=self._clear_all,
        )
        btn_clear.pack(side="left", padx=(0, 6))

        btn_save = tk.Button(
            bottom,
            text="💾  Save Log",
            bg=COLORS["secondary"],
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=6,
            activebackground=COLORS["secondary_dark"],
            activeforeground="#ffffff",
            border=0,
            relief="flat",
            cursor="hand2",
            command=self._save_log,
        )
        btn_save.pack(side="left")

        # Right tip label
        tk.Label(
            bottom,
            text="💡 Tip: type N and press Enter to factor instantly.",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="right")

    # ---------- individual tabs ----------------------------------------

    def _build_overview_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Overview  ")

        # Two columns: left = properties, right = attempts summary
        left = ttk.Frame(tab)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        # Left: Properties
        ttk.Label(left, text="⚡ Properties of N", style="Section.TLabel").pack(
            anchor="w", pady=(0, 8)
        )
        self._props_frame = tk.Frame(
            left,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["primary"],
            highlightthickness=1,
            padx=10,
            pady=10,
        )
        self._props_frame.pack(fill="both", expand=True, pady=(4, 0))
        self._props_empty = tk.Label(
            self._props_frame,
            text="(properties shown after a run starts)",
            bg=COLORS["card_bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self._props_empty.pack(anchor="w")

        # Right: Attempt summary list
        ttk.Label(right, text="✓ Attempt summary", style="Section.TLabel").pack(
            anchor="w", pady=(0, 8)
        )
        self._summary_frame = tk.Frame(
            right,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["success_bg"],
            highlightthickness=1,
            padx=10,
            pady=10,
        )
        self._summary_frame.pack(fill="both", expand=True, pady=(4, 0))
        self._summary_empty = tk.Label(
            self._summary_frame,
            text="(attempts will appear here as they complete)",
            bg=COLORS["card_bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self._summary_empty.pack(anchor="w")

    def _build_attempts_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Attempts  ")

        cols = ("a", "gcd", "path", "r", "result")
        self.tree = ttk.Treeview(
            tab,
            columns=cols,
            show="tree headings",
            height=8,
        )
        self.tree.heading("#0", text="#")
        self.tree.heading("a", text="a")
        self.tree.heading("gcd", text="gcd(a, N)")
        self.tree.heading("path", text="Path")
        self.tree.heading("r", text="Period r")
        self.tree.heading("result", text="Result")

        self.tree.column("#0", width=80, anchor="center", stretch=False)
        self.tree.column("a", width=80, anchor="center", stretch=False)
        self.tree.column("gcd", width=90, anchor="center", stretch=False)
        self.tree.column("path", width=110, anchor="center", stretch=False)
        self.tree.column("r", width=90, anchor="center", stretch=False)
        self.tree.column("result", width=320, anchor="w")

        self.tree.tag_configure(
            "success",
            background=COLORS["success_bg"],
            foreground=COLORS["success_fg"],
        )
        self.tree.tag_configure(
            "failure",
            background=COLORS["failure_bg"],
            foreground=COLORS["failure_fg"],
        )
        self.tree.tag_configure(
            "info", background=COLORS["info_bg"], foreground=COLORS["info_fg"]
        )
        self.tree.tag_configure(
            "running", background=COLORS["primary"], foreground="#ffffff"
        )

        sb = ttk.Scrollbar(tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)

        # Detail panel below
        detail = tk.Frame(tab, bg=COLORS["bg"], padx=0, pady=10)
        detail.grid(row=1, column=0, columnspan=2, sticky="ew")

        detail_label = tk.Label(
            detail,
            text="📋 Selected attempt details:",
            bg=COLORS["bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 10, "bold"),
        )
        detail_label.pack(anchor="w", padx=0, pady=(0, 6))

        self.attempt_detail = tk.Text(
            detail,
            height=8,
            wrap="word",
            font=("Consolas", 9),
            bg=COLORS["code_bg"],
            fg=COLORS["code_fg"],
            relief="solid",
            borderwidth=1,
            state="disabled",
            insertbackground=COLORS["secondary"],
        )
        self.attempt_detail.pack(fill="x", pady=(4, 0))

        self.tree.bind("<<TreeviewSelect>>", self._on_attempt_selected)

    def _build_circuit_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Circuit  ")

        topbar = tk.Frame(tab, bg=COLORS["bg"])
        topbar.pack(fill="x", pady=(0, 8))
        tk.Label(
            topbar,
            text="🔌 Showing circuit for: ",
            bg=COLORS["bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")
        self.circuit_attempt_var = tk.StringVar()
        self.circuit_combo = ttk.Combobox(
            topbar,
            textvariable=self.circuit_attempt_var,
            state="readonly",
            width=30,
        )
        self.circuit_combo.pack(side="left", padx=4)
        self.circuit_combo.bind("<<ComboboxSelected>>", self._on_circuit_selected)

        # ── Qubit info panel (packed at bottom BEFORE body so it's visible) ─
        self._circuit_info_frame = tk.Frame(
            tab,
            bg=COLORS["primary"],
            highlightbackground=COLORS["secondary"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        self._circuit_info_frame.pack(fill="x", side="bottom", pady=(8, 0))

        info_title = tk.Label(
            self._circuit_info_frame,
            text="⚙️ Circuit Statistics",
            bg=COLORS["primary"],
            fg=COLORS["header_fg"],
            font=("Segoe UI", 11, "bold"),
        )
        info_title.pack(anchor="w")

        pills_row = tk.Frame(self._circuit_info_frame, bg=COLORS["primary"])
        pills_row.pack(fill="x", pady=(6, 0))

        # Control qubits pill - using secondary color (cyan/blue)
        self._ctrl_pill = tk.Label(
            pills_row,
            text="Register A (Control):  —",
            bg=COLORS["secondary"],
            fg=COLORS["info_fg"],
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self._ctrl_pill.pack(side="left", padx=(0, 8))

        # Target qubits pill - using accent green
        self._tgt_pill = tk.Label(
            pills_row,
            text="Register B (Target):  —",
            bg=COLORS["accent_green"],
            fg=COLORS["success_fg"],
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self._tgt_pill.pack(side="left", padx=(0, 8))

        # Total pill - using primary bright
        self._total_pill = tk.Label(
            pills_row,
            text="Total Qubits:  —",
            bg=COLORS["primary_bright"],
            fg="#000000",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self._total_pill.pack(side="left", padx=(0, 8))

        # Description label
        self._circuit_desc = tk.Label(
            self._circuit_info_frame,
            text="",
            bg=COLORS["primary"],
            fg="#ffffff",
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
        )
        self._circuit_desc.pack(anchor="w", pady=(6, 0))

        # Text widget for circuit (fills remaining space above info panel)
        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=(8, 0))
        self.circuit_text = tk.Text(
            body,
            wrap="none",
            font=("Consolas", 10),
            bg=COLORS["code_bg"],
            fg=COLORS["code_fg"],
            state="disabled",
            insertbackground=COLORS["secondary"],
            relief="solid",
            borderwidth=1,
            height=18,
        )
        ys = ttk.Scrollbar(body, orient="vertical", command=self.circuit_text.yview)
        xs = ttk.Scrollbar(body, orient="horizontal", command=self.circuit_text.xview)
        self.circuit_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.circuit_text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

    def _build_measurements_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Measurements  ")

        topbar = tk.Frame(tab, bg=COLORS["bg"])
        topbar.pack(fill="x", pady=(0, 8))
        tk.Label(
            topbar,
            text="📊 Showing measurements for: ",
            bg=COLORS["bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")
        self.meas_attempt_var = tk.StringVar()
        self.meas_combo = ttk.Combobox(
            topbar,
            textvariable=self.meas_attempt_var,
            state="readonly",
            width=30,
        )
        self.meas_combo.pack(side="left", padx=4)
        self.meas_combo.bind("<<ComboboxSelected>>", self._on_measurement_selected)

        # Histogram canvas + side panel
        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=(8, 0))

        canvas_wrap = tk.Frame(
            body,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["secondary"],
            highlightthickness=1,
            padx=8,
            pady=8,
        )
        canvas_wrap.pack(side="left", fill="both", expand=True, padx=(0, 8))

        canvas_title = tk.Label(
            canvas_wrap,
            text="📈 Top measured k values (count of shots)",
            bg=COLORS["card_bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 10, "bold"),
        )
        canvas_title.pack(anchor="w", pady=(0, 4))

        self.histogram_canvas = tk.Canvas(
            canvas_wrap,
            bg=COLORS["card_bg"],
            highlightthickness=0,
            height=320,
        )
        self.histogram_canvas.pack(fill="both", expand=True)
        self.histogram_canvas.bind("<Configure>", lambda _e: self._redraw_histogram())

        side = tk.Frame(body, bg=COLORS["bg"], width=320)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        candidates_title = tk.Label(
            side,
            text="🎯 Period candidates",
            bg=COLORS["bg"],
            fg=COLORS["accent_green"],
            font=("Segoe UI", 10, "bold"),
        )
        candidates_title.pack(anchor="w", padx=(0, 0), pady=(0, 4))

        self.candidates_text = tk.Text(
            side,
            height=10,
            wrap="word",
            font=("Consolas", 9),
            bg=COLORS["code_bg"],
            fg=COLORS["code_fg"],
            relief="solid",
            borderwidth=1,
            state="disabled",
            insertbackground=COLORS["secondary"],
        )
        self.candidates_text.pack(fill="both", expand=True, pady=(0, 8))

        convergents_title = tk.Label(
            side,
            text="∑ Continued fractions for top k",
            bg=COLORS["bg"],
            fg=COLORS["accent_green"],
            font=("Segoe UI", 10, "bold"),
        )
        convergents_title.pack(anchor="w", pady=(0, 4))

        self.convergents_text = tk.Text(
            side,
            height=10,
            wrap="none",
            font=("Consolas", 9),
            bg=COLORS["code_bg"],
            fg=COLORS["code_fg"],
            relief="solid",
            borderwidth=1,
            state="disabled",
            insertbackground=COLORS["secondary"],
        )
        self.convergents_text.pack(fill="both", expand=True, pady=(0, 0))

        # Internal state for redrawing on resize
        self._current_meas: dict[str, Any] | None = None

    def _build_log_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="  Log  ")

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            body,
            wrap="none",
            font=("Consolas", 9),
            bg=COLORS["code_bg"],
            fg=COLORS["code_fg"],
            state="disabled",
            insertbackground=COLORS["secondary"],
            relief="solid",
            borderwidth=1,
        )
        ys = ttk.Scrollbar(body, orient="vertical", command=self.log_text.yview)
        xs = ttk.Scrollbar(body, orient="horizontal", command=self.log_text.xview)
        self.log_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

        self.log_text.tag_configure("success", foreground=COLORS["success_accent"])
        self.log_text.tag_configure("failure", foreground=COLORS["failure_bg"])

    # =================================================================
    #  Event-driven UI updates
    # =================================================================

    def _start_loading_animation(self) -> None:
        """Start the animated loading spinner."""
        self._is_loading = True
        self._loading_frame = 0
        self._animate_loading()

    def _animate_loading(self) -> None:
        """Animate the loading spinner in status bar."""
        if not self._is_loading:
            return

        spinners = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        frame = self._loading_frame % len(spinners)
        spinner = spinners[frame]

        current_text = self.status_var.get()
        # Update only the prefix with spinner
        if (
            "Attempt" in current_text
            or "simulating" in current_text
            or "built" in current_text
        ):
            # Extract the base text without spinner animation
            base_text = (
                current_text.split(" ", 1)[1] if " " in current_text else current_text
            )
            self.status_var.set(f"{spinner} {base_text}")

        self._loading_frame += 1
        # Update animation every 100ms
        self.root.after(100, self._animate_loading)

    def _stop_loading_animation(self) -> None:
        """Stop the loading animation."""
        self._is_loading = False
        self._loading_frame = 0

    def _post_event(self, event: str, data: dict[str, Any]) -> None:
        """Called from the worker thread — must be thread-safe."""
        self._event_queue.put((event, data))

    def _poll_queues(self) -> None:
        """Drain both queues from the main thread."""
        # Log queue first (so the Log tab stays in order)
        try:
            while True:
                chunk = self._log_queue.get_nowait()
                self._append_log(chunk)
        except queue.Empty:
            # No more log entries, continue polling the event queue.
            pass
        # Event queue
        try:
            while True:
                event, data = self._event_queue.get_nowait()
                self._handle_event(event, data)
        except queue.Empty:
            # No more events pending for this polling cycle.
            pass
        self.root.after(self.POLL_INTERVAL_MS, self._poll_queues)

    def _handle_event(self, event: str, data: dict[str, Any]) -> None:
        """Dispatch a structured event to the right widget handler."""
        if event == "factoring_start":
            self._on_factoring_start(data)
        elif event == "validation_passed":
            if self._current_N == self._original_N:
                self._set_property("Composite", "yes", "info")
                self._set_property("Odd", "yes", "info")
                self._set_property("Perfect power", "no", "info")
            self.status_var.set("Validation passed — entering quantum loop")
        elif event == "validation_shortcut":
            self._on_validation_shortcut(data)
        elif event == "validation_failed":
            if self._current_N == self._original_N:
                self._set_property("Status", data.get("reason", "?"), "failure")
        elif event == "attempt_start":
            self._on_attempt_start(data)
        elif event == "attempt_classical":
            self._on_attempt_classical(data)
        elif event == "circuit_built":
            self._on_circuit_built(data)
        elif event == "simulation_start":
            n = data.get("attempt", "?")
            self.status_var.set(f"Attempt {n}: simulating quantum circuit…")
        elif event == "measurements":
            self._on_measurements(data)
        elif event == "period_tried":
            self._on_period_tried(data)
        elif event == "attempt_failed":
            self._on_attempt_failed(data)
        elif event == "factoring_done":
            self._on_factoring_done(data)
        elif event == "fully_factored":
            self._on_fully_factored(data)

    # ---------- handlers --------------------------------------------------

    def _on_factoring_start(self, data: dict[str, Any]) -> None:
        N = data["N"]
        self._current_N = N

        is_new_run = self._original_N == 0

        # Store original N only on first call
        if is_new_run:
            self._original_N = N

            # Clear attempts and UI for this new top-level N being factored
            self._attempts.clear()
            self.tree.delete(*self.tree.get_children())
            self._reset_properties()
            self._reset_summary()
            self._reset_circuit_view()
            self._reset_measurement_view()
            self._hide_result()

        self.status_var.set(
            f"Factoring N = {N}  (max attempts: {data['max_attempts']}, "
            f"shots: {data['repetitions']})"
        )
        self.progress.start(12)
        self._start_loading_animation()
        if is_new_run:
            self._set_property("N", str(N), "info")
            self._set_property("Bit length", str(N.bit_length()), "info")

    def _on_validation_shortcut(self, data: dict[str, Any]) -> None:
        if self._current_N != self._original_N:
            return
        kind = data.get("kind", "?")
        if kind == "even":
            self._set_property("Even", "yes", "info")
            self._set_property("Odd", "no", "info")
            self._set_property("Composite", "yes", "info")
        elif kind == "perfect_power":
            base = data.get("base")
            exp = data.get("exp")
            self._set_property("Perfect power", f"{base}^{exp}", "info")
            self._set_property("Composite", "yes", "info")

    def _on_attempt_start(self, data: dict[str, Any]) -> None:
        # Show attempts for current N being factored (whether top-level or recursive)
        if self._current_N == 0:
            return

        attempt = data["attempt"]
        a = data["a"]
        g = data["gcd_with_N"]
        info: dict[str, Any] = {
            "attempt": attempt,
            "N": self._current_N,
            "iid": f"a_{len(self._attempts)}",
            "a": a,
            "gcd": g,
            "path": "—",
            "r": "—",
            "result": "running…",
            "circuit_str": None,
            "n_count": None,
            "n_target": None,
            "top_values": None,
            "shots": None,
            "valid": None,
            "rejected": None,
            "trials": [],
            "outcome": "running",
        }
        self._attempts.append(info)
        iid = info["iid"]
        self.tree.insert(
            "",
            "end",
            iid=iid,
            text=f"N={self._current_N} #{attempt}",
            values=(a, g, "…", "—", "running…"),
            tags=("running",),
        )
        self.status_var.set(
            f"Attempt {attempt}/{data['max_attempts']}: a = {a}, gcd = {g}"
        )
        self._refresh_summary()

    def _on_attempt_classical(self, data: dict[str, Any]) -> None:
        # Only process if we have attempts (means factoring_start was called for top-level)
        if not self._attempts:
            return
        info = self._attempts[-1]
        p, q = data["p"], data["q"]
        info["path"] = "classical (gcd)"
        info["result"] = f"{p} × {q}"
        info["outcome"] = "success_classical"
        iid = info["iid"]
        self.tree.item(
            iid,
            values=(
                info["a"],
                info["gcd"],
                "classical",
                "—",
                f"✓ {p} × {q} (via gcd)",
            ),
            tags=("success",),
        )
        self._refresh_summary()

    def _on_circuit_built(self, data: dict[str, Any]) -> None:
        # Only process if we have attempts (means factoring_start was called for top-level)
        if not self._attempts:
            return
        info = self._attempts[-1]
        info["circuit_str"] = data["circuit_str"]
        info["n_count"] = data["n_count"]
        info["n_target"] = data["n_target"]
        info["path"] = "quantum"
        iid = info["iid"]
        self.tree.item(
            iid,
            values=(
                info["a"],
                info["gcd"],
                "quantum",
                "—",
                "running circuit…",
            ),
        )
        self.status_var.set(
            f"Attempt {info['attempt']}: built circuit with "
            f"{data['n_count']} + {data['n_target']} = "
            f"{data['n_count'] + data['n_target']} qubits"
        )
        self._refresh_circuit_combo()

    def _on_measurements(self, data: dict[str, Any]) -> None:
        # Only process if we have attempts (means factoring_start was called for top-level)
        if not self._attempts:
            return
        info = self._attempts[-1]
        info["top_values"] = data["top_values"]
        info["shots"] = data["shots"]
        info["valid"] = data["valid"]
        info["rejected"] = data["rejected"]
        self._refresh_measurement_combo()
        # If currently viewing this attempt, redraw
        self._on_measurement_selected()

    def _on_period_tried(self, data: dict[str, Any]) -> None:
        # Only process if we have attempts (means factoring_start was called for top-level)
        if not self._attempts:
            return
        info = self._attempts[-1]
        info["trials"].append(data.copy())
        if data.get("outcome") == "success":
            r = data["r"]
            p = data["p"]
            q = data["q"]
            info["r"] = r
            info["result"] = f"{p} × {q}"
            info["outcome"] = "success_quantum"
            iid = info["iid"]
            self.tree.item(
                iid,
                values=(
                    info["a"],
                    info["gcd"],
                    "quantum",
                    str(r),
                    f"✓ {p} × {q}",
                ),
                tags=("success",),
            )
            self._refresh_summary()

    def _on_attempt_failed(self, data: dict[str, Any]) -> None:
        # Only process if we have attempts (means factoring_start was called for top-level)
        if not self._attempts:
            return
        info = self._attempts[-1]
        if info["outcome"].startswith("success"):
            return  # Already marked successful; ignore
        reason = data.get("reason", "failed")
        info["outcome"] = "failed"
        info["result"] = reason.replace("_", " ")
        iid = info["iid"]
        # Show the smallest tried r if any (useful info)
        r_str = "—"
        if info["trials"]:
            r_str = ", ".join(str(t["r"]) for t in info["trials"][:3])
            if len(info["trials"]) > 3:
                r_str += "…"
        self.tree.item(
            iid,
            values=(
                info["a"],
                info["gcd"],
                info["path"],
                r_str,
                f"✗ {reason.replace('_', ' ')}",
            ),
            tags=("failure",),
        )
        self._refresh_summary()

    def _on_factoring_done(self, data: dict[str, Any]) -> None:
        # Stop progress chrome; result display is deferred to _on_fully_factored
        # which fires once after ALL recursive factoring is complete.
        self.progress.stop()
        self._stop_loading_animation()
        self.btn_factor.configure(state="normal")

        # If the algorithm failed at this level (and there is no fully_factored
        # event coming) show a failure result now.
        if not data.get("success", False):
            N = self._current_N
            self.status_var.set(f"✗ Failed to factor {N} ({data.get('reason', '?')})")
            self._show_result(N, None, partial=False)

    def _on_fully_factored(self, data: dict[str, Any]) -> None:
        """Handle the fully_factored event — shows the complete prime factorisation."""
        self.progress.stop()
        self._stop_loading_animation()
        self.btn_factor.configure(state="normal")  # Re-enable button

        N = data.get("N", self._current_N)
        factors: list[int] = data.get("factors", [])
        success: bool = data.get("success", False)

        if success and factors:
            factor_str = " × ".join(str(f) for f in factors)
            self.status_var.set(f"✓ Done — {N} = {factor_str}")
            self._show_result(N, factors, partial=False)
        else:
            self.status_var.set(f"✗ Failed to factor {N}")
            self._show_result(N, None, partial=False)

        # Reset state for next factorization
        self._original_N = 0

    # =================================================================
    #  Properties / summary helpers
    # =================================================================

    def _reset_properties(self) -> None:
        for child in self._props_frame.winfo_children():
            child.destroy()
        self._props_empty = tk.Label(
            self._props_frame,
            text="(populating…)",
            bg=COLORS["card_bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self._props_empty.pack(anchor="w")
        self._props_rows: dict[str, tk.Label] = {}

    def _set_property(self, key: str, value: str, kind: str) -> None:
        # Remove "populating" placeholder once any real prop arrives.
        if hasattr(self, "_props_empty") and self._props_empty.winfo_exists():
            self._props_empty.destroy()

        if not hasattr(self, "_props_rows"):
            self._props_rows = {}

        if key in self._props_rows:
            self._props_rows[key].configure(text=f"{key}:  {value}")
            return

        bg = {
            "info": COLORS["info_bg"],
            "success": COLORS["success_bg"],
            "failure": COLORS["failure_bg"],
        }.get(kind, COLORS["info_bg"])
        fg = {
            "info": COLORS["info_fg"],
            "success": COLORS["success_fg"],
            "failure": COLORS["failure_fg"],
        }.get(kind, COLORS["info_fg"])

        row = tk.Frame(self._props_frame, bg=COLORS["card_bg"])
        row.pack(anchor="w", fill="x", pady=2)
        pill = tk.Label(
            row,
            text=f"{key}:  {value}",
            bg=bg,
            fg=fg,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        pill.pack(anchor="w")
        self._props_rows[key] = pill

    def _reset_summary(self) -> None:
        for child in self._summary_frame.winfo_children():
            child.destroy()
        self._summary_empty = tk.Label(
            self._summary_frame,
            text="(attempts will appear here as they complete)",
            bg=COLORS["card_bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self._summary_empty.pack(anchor="w")

    def _refresh_summary(self) -> None:
        for child in self._summary_frame.winfo_children():
            child.destroy()
        if not self._attempts:
            tk.Label(
                self._summary_frame,
                text="(no attempts yet)",
                bg=COLORS["card_bg"],
                fg=COLORS["muted"],
                font=("Segoe UI", 9),
            ).pack(anchor="w")
            return
        for info in self._attempts:
            self._add_summary_row(info)

    def _add_summary_row(self, info: dict[str, Any]) -> None:
        outcome = info["outcome"]
        if outcome.startswith("success"):
            sym, fg = "✓", COLORS["success_fg"]
        elif outcome == "failed":
            sym, fg = "✗", COLORS["failure_bg"]
        else:
            sym, fg = "•", COLORS["muted"]

        row = tk.Frame(self._summary_frame, bg=COLORS["card_bg"])
        row.pack(anchor="w", fill="x", pady=2)
        tk.Label(
            row,
            text=sym,
            bg=COLORS["card_bg"],
            fg=fg,
            font=("Segoe UI", 12, "bold"),
            width=2,
        ).pack(side="left")
        text = (
            f"N={info.get('N', '?')} #{info['attempt']:<2}  a = {info['a']:<5}  "
            f"path: {info['path']:<10}  →  {info['result']}"
        )
        tk.Label(
            row,
            text=text,
            bg=COLORS["card_bg"],
            fg=COLORS["text_primary"],
            font=("Consolas", 9),
        ).pack(side="left", anchor="w")

    # =================================================================
    #  Circuit tab helpers
    # =================================================================

    def _refresh_circuit_combo(self) -> None:
        labels = [
            f"N={info.get('N', '?')} Attempt {info['attempt']} (a = {info['a']})"
            for info in self._attempts
            if info["circuit_str"]
        ]
        self.circuit_combo["values"] = labels
        if labels:
            # Auto-select the latest
            self.circuit_combo.current(len(labels) - 1)
            self._on_circuit_selected()

    def _on_circuit_selected(self, _e: object = None) -> None:
        idx = self.circuit_combo.current()
        if idx < 0:
            return
        # Map combo index to actual attempt with circuit
        circuit_attempts = [info for info in self._attempts if info["circuit_str"]]
        if idx >= len(circuit_attempts):
            return
        info = circuit_attempts[idx]
        self.circuit_text.configure(state="normal")
        self.circuit_text.delete("1.0", "end")
        self.circuit_text.insert("end", info["circuit_str"])
        self.circuit_text.configure(state="disabled")

        nc = info["n_count"]
        nt = info["n_target"]
        total = nc + nt
        self._ctrl_pill.configure(text=f"Register A (Control):  {nc} qubits")
        self._tgt_pill.configure(text=f"Register B (Target):  {nt} qubits")
        self._total_pill.configure(text=f"Total Qubits:  {total}")
        self._circuit_desc.configure(
            text=(
                f"Control register holds the superposition for QPE  "
                f"(2n = 2×{nt} = {nc} qubits).  "
                f"Target register stores modular exponentiation results  "
                f"(n = {nt} qubits for values 0..{2**nt - 1})."
            )
        )

    def _reset_circuit_view(self) -> None:
        self.circuit_combo["values"] = []
        self.circuit_combo.set("")
        self.circuit_text.configure(state="normal")
        self.circuit_text.delete("1.0", "end")
        self.circuit_text.configure(state="disabled")
        self._ctrl_pill.configure(text="Register A (Control):  —")
        self._tgt_pill.configure(text="Register B (Target):  —")
        self._total_pill.configure(text="Total Qubits:  —")
        self._circuit_desc.configure(text="")

    # =================================================================
    #  Measurement tab helpers
    # =================================================================

    def _refresh_measurement_combo(self) -> None:
        labels = [
            f"N={info.get('N', '?')} Attempt {info['attempt']} (a = {info['a']})"
            for info in self._attempts
            if info["top_values"]
        ]
        self.meas_combo["values"] = labels
        if labels:
            self.meas_combo.current(len(labels) - 1)
            self._on_measurement_selected()

    def _on_measurement_selected(self, _e: object = None) -> None:
        idx = self.meas_combo.current()
        if idx < 0:
            self._current_meas = None
            return
        meas_attempts = [info for info in self._attempts if info["top_values"]]
        if idx >= len(meas_attempts):
            self._current_meas = None
            return
        info = meas_attempts[idx]
        self._current_meas = info
        self._redraw_histogram()
        self._refresh_candidates_text(info)
        self._refresh_convergents_text(info)

    def _redraw_histogram(self) -> None:
        canvas = self.histogram_canvas
        canvas.delete("all")
        info = self._current_meas
        if info is None or not info.get("top_values"):
            return
        top = info["top_values"]
        n_count = info["n_count"]
        Q = 1 << n_count

        w = max(canvas.winfo_width(), 100)
        h = max(canvas.winfo_height(), 100)
        m_left, m_right = 50, 20
        m_top, m_bottom = 12, 56
        plot_w = w - m_left - m_right
        plot_h = h - m_top - m_bottom

        if plot_w <= 0 or plot_h <= 0:
            return

        n = len(top)
        gap = 6
        bar_w = max((plot_w - (n - 1) * gap) / n, 4)
        max_count = max((c for _, c in top), default=1)

        # Y axis ticks
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = m_top + plot_h * (1 - frac)
            canvas.create_line(
                m_left, y, m_left + plot_w, y, fill="#e5e7eb", dash=(2, 2)
            )
            canvas.create_text(
                m_left - 6,
                y,
                anchor="e",
                text=str(int(max_count * frac)),
                font=("Segoe UI", 8),
                fill=COLORS["muted"],
            )

        # Bars
        for i, (k, count) in enumerate(top):
            x = m_left + i * (bar_w + gap)
            bar_h = (count / max_count) * plot_h if max_count else 0
            y = m_top + plot_h - bar_h
            colour = COLORS["histogram"]
            canvas.create_rectangle(
                x, y, x + bar_w, m_top + plot_h, fill=colour, outline=""
            )
            canvas.create_text(
                x + bar_w / 2,
                y - 4,
                anchor="s",
                text=str(count),
                font=("Segoe UI", 8, "bold"),
                fill=COLORS["text_primary"],
            )
            phase = k / Q
            canvas.create_text(
                x + bar_w / 2,
                m_top + plot_h + 6,
                anchor="n",
                text=f"k={k}",
                font=("Segoe UI", 8, "bold"),
                fill="#6b7280",
            )
            canvas.create_text(
                x + bar_w / 2,
                m_top + plot_h + 22,
                anchor="n",
                text=f"≈{phase:.3f}",
                font=("Segoe UI", 7),
                fill=COLORS["muted"],
            )

        # X-axis line
        canvas.create_line(
            m_left,
            m_top + plot_h,
            m_left + plot_w,
            m_top + plot_h,
            fill="#6b7280",
            width=2,
        )

    def _refresh_candidates_text(self, info: dict[str, Any]) -> None:
        valid = info.get("valid") or []
        rejected = info.get("rejected") or []
        self.candidates_text.configure(state="normal")
        self.candidates_text.delete("1.0", "end")
        self.candidates_text.insert(
            "end", f"Valid (a^r ≡ 1 mod N):\n  {valid or '—'}\n\n"
        )
        shown = rejected[:10]
        more = "" if len(rejected) <= 10 else (f"  (+{len(rejected) - 10} more)")
        self.candidates_text.insert("end", f"Rejected:\n  {shown or '—'}{more}\n")
        self.candidates_text.configure(state="disabled")

    def _refresh_convergents_text(self, info: dict[str, Any]) -> None:
        top = info.get("top_values") or []
        n_count = info.get("n_count")
        if not top or n_count is None:
            return
        Q = 1 << n_count
        self.convergents_text.configure(state="normal")
        self.convergents_text.delete("1.0", "end")
        for k, _ in top[:5]:
            if k == 0:
                self.convergents_text.insert("end", "k = 0  →  (skip)\n")
                continue
            convs = continued_fraction_convergents(k, Q)
            shown = "  ".join(f"{c.numerator}/{c.denominator}" for c in convs[-5:])
            self.convergents_text.insert("end", f"k = {k}:\n  {shown}\n")
        self.convergents_text.configure(state="disabled")

    def _reset_measurement_view(self) -> None:
        self.meas_combo["values"] = []
        self.meas_combo.set("")
        self._current_meas = None
        self.histogram_canvas.delete("all")
        for w in (self.candidates_text, self.convergents_text):
            w.configure(state="normal")
            w.delete("1.0", "end")
            w.configure(state="disabled")

    # =================================================================
    #  Treeview detail panel
    # =================================================================

    def _on_attempt_selected(self, _e: object = None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        info = next((x for x in self._attempts if x.get("iid") == iid), None)
        if info is None:
            return

        lines: list[str] = []
        lines.extend(
            (
                "Factoring "
                f"N={info.get('N', '?')}     Attempt #{info['attempt']}     "
                f"a = {info['a']}     gcd(a, N) = {info['gcd']}",
                f"Path: {info['path']}",
            )
        )
        if info["circuit_str"]:
            lines.append(
                f"Qubits: {info['n_count']} control + "
                f"{info['n_target']} target  "
                f"= {info['n_count'] + info['n_target']} total"
            )
        if info["valid"] is not None:
            lines.append(f"Valid period candidates: {info['valid'] or '—'}")
        if info["trials"]:
            lines.append("Period trials:")
            for t in info["trials"]:
                r = t["r"]
                oc = t["outcome"]
                if oc == "odd":
                    lines.append(f"  r = {r}: odd")
                elif oc == "trivial_minus_one":
                    lines.append(f"  r = {r}: a^(r/2) = {t['x']} ≡ -1 mod N (trivial)")
                elif oc == "trivial_gcd":
                    lines.append(
                        f"  r = {r}: gcd(x-1, N) = {t['gcd_minus']},  "
                        f"gcd(x+1, N) = {t['gcd_plus']} (both trivial)"
                    )
                elif oc == "success":
                    lines.append(
                        f"  r = {r}: ✓  x = {t['x']},  factors = {t['p']} × {t['q']}"
                    )
        lines.append(f"Outcome: {info['outcome']}    Result: {info['result']}")

        self.attempt_detail.configure(state="normal")
        self.attempt_detail.delete("1.0", "end")
        self.attempt_detail.insert("end", "\n".join(lines))
        self.attempt_detail.configure(state="disabled")

    # =================================================================
    #  Result display (via status banner)
    # =================================================================

    def _show_result(
        self,
        N: int,
        factors: list[int] | None,
        partial: bool,  # pylint: disable=unused-argument
    ) -> None:
        """Update the status banner to display the final factorisation result."""
        if factors:
            ok, product = factorization_product_details(factors, N)
            factor_str = " × ".join(str(f) for f in factors)
            if ok:
                self.status_var.set(f"✓  {N}  =  {factor_str}")
                self._s_inner.configure(
                    bg=COLORS["success_bg"],
                    highlightbackground=COLORS["success_accent"],
                    highlightthickness=3,
                )
                self._status_label.configure(
                    bg=COLORS["success_bg"],
                    fg=COLORS["success_fg"],
                    font=("Consolas", 14, "bold"),
                )
            else:
                self.status_var.set(
                    f"⚠  {N}  =  {factor_str}  (product = {product}  ≠  {N})"
                )
                self._s_inner.configure(
                    bg=COLORS["failure_bg"],
                    highlightbackground=COLORS["failure_fg"],
                    highlightthickness=3,
                )
                self._status_label.configure(
                    bg=COLORS["failure_bg"],
                    fg=COLORS["failure_fg"],
                    font=("Consolas", 13, "bold"),
                )
        else:
            self.status_var.set(
                f"✗  Failed to factor {N} — no valid factorization found"
            )
            self._s_inner.configure(
                bg=COLORS["failure_bg"],
                highlightbackground=COLORS["failure_fg"],
                highlightthickness=3,
            )
            self._status_label.configure(
                bg=COLORS["failure_bg"],
                fg=COLORS["failure_fg"],
                font=("Segoe UI", 11, "bold"),
            )

    def _hide_result(self) -> None:
        """Reset the status banner back to its default blue idle style."""
        self._s_inner.configure(
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["secondary"],
            highlightthickness=2,
        )
        self._status_label.configure(
            bg=COLORS["card_bg"],
            fg=COLORS["secondary"],
            font=("Segoe UI", 11),
        )

    # =================================================================
    #  Worker / button handlers
    # =================================================================

    def _worker_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _on_factor_clicked(self) -> None:
        if self._worker_running():
            return
        raw = self.entry_N.get().strip()
        if not raw:
            messagebox.showwarning("Input needed", "Please enter an integer N.")
            return
        try:
            N = int(raw)
        except ValueError:
            messagebox.showerror("Invalid input", f"'{raw}' is not an integer.")
            return
        if N < 2:
            messagebox.showerror("Invalid input", "N must be at least 2.")
            return
        try:
            max_attempts = int(self.spin_attempts.get())
            repetitions = int(self.spin_shots.get())
        except ValueError:
            messagebox.showerror(
                "Invalid input", "Max attempts and shots must be integers."
            )
            return

        self.btn_factor.configure(state="disabled")
        # Clear log between runs
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

        self._worker = threading.Thread(
            target=self._run_algorithm,
            args=(N, max_attempts, repetitions),
            daemon=True,
        )
        self._worker.start()

    def _run_algorithm(self, N: int, max_attempts: int, repetitions: int) -> None:
        # Emit factoring_start to initialize UI state
        self._post_event(
            "factoring_start",
            {"N": N, "max_attempts": max_attempts, "repetitions": repetitions},
        )

        old_stdout = sys.stdout
        sys.stdout = QueueWriter(self._log_queue)
        try:
            factors = fully_factor(
                N,
                max_attempts=max_attempts,
                repetitions=repetitions,
                on_event=self._post_event,
            )
            # Send final fully_factored event with all prime factors
            if factors:
                success, _ = factorization_product_details(factors, N)
                self._post_event(
                    "fully_factored",
                    {"success": success, "N": N, "factors": factors},
                )
            else:
                self._post_event(
                    "fully_factored", {"success": False, "N": N, "factors": []}
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Worker errors are surfaced to the user via the GUI and should
            # not terminate the thread.
            logger.exception("Unexpected error in factorization worker")
            err = repr(exc)
            self.root.after(0, self._on_worker_error, err)
        finally:
            sys.stdout = old_stdout

    def _on_worker_error(self, err: str) -> None:
        self.btn_factor.configure(state="normal")
        self.progress.stop()
        messagebox.showerror("Algorithm error", err)
        self.status_var.set("Error during execution")

    # =================================================================
    #  Misc helpers
    # =================================================================

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        if "✓ SUCCESS" in text:
            self.log_text.insert("end", text, "success")
        elif "✗" in text or "FAILED" in text:
            self.log_text.insert("end", text, "failure")
        else:
            self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_all(self) -> None:
        self._attempts.clear()
        self.tree.delete(*self.tree.get_children())
        self._reset_properties()
        self._reset_summary()
        self._reset_circuit_view()
        self._reset_measurement_view()
        self.attempt_detail.configure(state="normal")
        self.attempt_detail.delete("1.0", "end")
        self.attempt_detail.configure(state="disabled")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._hide_result()
        self.status_var.set("Cleared. Ready.")
        self._original_N = 0

    def _save_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save log",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            content = self.log_text.get("1.0", "end-1c")
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self.status_var.set(f"Log saved to {path}")
        except OSError as e:
            messagebox.showerror("Save failed", str(e))


# ───────────────────────────────────────────────────────────────────────────
#  Entry point
# ───────────────────────────────────────────────────────────────────────────


def launch_gui() -> None:
    """Create the root window and start the Tkinter event loop."""
    root = tk.Tk()
    ShorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
