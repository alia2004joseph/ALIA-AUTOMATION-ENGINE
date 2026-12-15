"""Interactive CustomTkinter studio for reviewing, auto-annotating, and exporting Qwen2.5-VL-3B datasets."""
from __future__ import annotations

from collections import OrderedDict
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk

from ..core.annotation_geometry_assist import (
    apply_geometry_handle_move,
    detect_view_geometry_candidates,
    get_geometry_handles,
    get_handle_ortho_anchor,
    hit_test_geometry_handle,
    resolve_snapped_crop_point,
)
from ..core.annotation_schema_v2 import (
    SCHEMA_VERSION_V2,
    VALID_ASSOCIATION_STATUSES,
    VALID_DIMENSION_TYPES,
    VALID_LINE_ROLES,
    VALID_PRIMITIVE_TYPES,
    VALID_RELATIONSHIP_TYPES,
    VALID_VERIFICATION_STATUSES,
    build_v2_envelope_from_record,
    crop_to_page_bbox,
    crop_to_page_point,
    extract_coordinate_context,
    geometry_anchor_crop_point,
    geometry_to_crop_space,
    geometry_to_page_space,
    hit_test_geometry_entity,
    make_geometry_entity,
    make_relationship,
    move_geometry_entity,
    page_to_crop_bbox,
    page_to_crop_point,
    parse_structured_dimension,
    sync_legacy_target_from_v2,
)
from ..core.cad_symbol_recovery import (
    CAD_QUICK_SYMBOLS,
    toggle_symbol_on_dimension_text,
)
from ..core.qwen_dataset import (
    ACTIVE_PROJECTION_STANDARDS,
    COMMON_SKETCH_ENTITY_TAGS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    VALID_PROJECTION_STANDARDS,
    canvas_bbox_to_image,
    compute_canvas_fit_transform,
    filter_qwen_records,
    hit_test_bbox_handle,
    image_bbox_to_canvas,
    parse_tag_input,
    smart_resize_dimensions,
    summarize_qwen_records,
)
from ..services.qwen_annotation_service import (
    DEFAULT_QWEN_DATASET_DIR,
    auto_annotate_dataset,
    auto_annotate_record,
    export_dataset_for_colab,
    load_cached_token_info,
    load_source_page_reference,
    open_qwen_dataset_folder,
    regenerate_single_draft_from_metadata,
    save_annotation_record,
    save_source_input_dir,
)

ORANGE = "#FF8C00"
ORANGE_HOVER = "#E67E00"
CARD_BG = "#232323"
PANEL_BG = "#1B1B1B"
VIEW_COLORS = (
    "#00D4FF",
    "#FFB000",
    "#7CFF6B",
    "#FF6BD6",
    "#A78BFA",
    "#FF5C5C",
    "#38BDF8",
    "#FACC15",
)
LINE_ROLE_STYLE = {
    "visible": {"color": "#38BDF8", "dash": (), "width": 2},
    "hidden": {"color": "#FBBF24", "dash": (6, 4), "width": 2},
    "centre": {"color": "#E879F9", "dash": (10, 3, 2, 3), "width": 2},
    "construction": {"color": "#94A3B8", "dash": (3, 3), "width": 1},
    "unknown": {"color": "#D4D4D8", "dash": (), "width": 2},
}
STATUS_COLORS = {
    "verified": "#1F7A3E",
    "draft": "#B45309",
    "auto_seeded": "#0E7490",
}
BADGE_STATUS_COLORS = {
    "verified": "#166534",
    "explicit": "#1D4ED8",
    "reviewed": "#0369A1",
    "suggested": "#B45309",
    "detected": "#92400E",
    "unresolved": "#52525B",
    "rejected": "#7F1D1D",
    "unverified": "#52525B",
    "ambiguous": "#A16207",
}
STATUS_FILTER_MAP = {
    "All Statuses": "all",
    "Needs Review (Draft)": "needs_review",
    "Draft Only": "draft",
    "Auto-seeded (ISO)": "auto_seeded",
    "Verified Only": "verified",
}
TASK_FILTER_MAP = {
    "All Tasks": "all",
    "Orthographic Sheets": "orthographic_sheet",
    "Section Views": "section",
    "Detail Views": "detail",
    "Isometric Guards": "isometric",
}
WORKSPACE_MODES = ("Views", "Geometry", "Measurements", "Relationships")
GEOMETRY_TOOLS = ("Select / Edit", "Line", "Circle", "Arc", "Polyline", "Rectangle", "Ellipse")
MEASUREMENT_TOOLS = ("Select / Toggle", "Link Geometry", "Draw Dim Box")
VIEW_TOOLS = ("Select / Resize", "Draw New Box")
GEOMETRY_ASSIST_ACTIONS = ("Detect View Geom", "Verify Suggested", "Clear Suggested")
UNDO_EXCLUDED_KEYS = frozenset({"_is_legacy_v1", "_legacy_schema_version"})


class QwenAnnotationWindow(ctk.CTkToplevel):
    """3-pane Qwen2.5-VL-3B review & spatial engineering studio."""

    def __init__(
        self,
        master: ctk.CTk,
        *,
        initial_dataset_dir: str | Path | None = None,
        on_log: Callable[[str], None] | None = None,
        on_open_folder: Callable[[Path], None] | None = None,
        on_dataset_changed: Callable[[Path], None] | None = None,
    ):
        super().__init__(master)
        self._log_cb = on_log
        self._open_folder_cb = on_open_folder
        self._dataset_changed_cb = on_dataset_changed

        self.title("ALIA Annotation Studio — Engineering Drawing & Qwen Dataset Workbench")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{min(1640, sw - 24)}x{min(940, sh - 46)}")
        self.minsize(1220, 740)

        default_dir = (
            str(Path(initial_dataset_dir).expanduser())
            if initial_dataset_dir
            else str(DEFAULT_QWEN_DATASET_DIR)
        )
        self.dataset_dir_var = ctk.StringVar(value=default_dir)
        self.status_filter_var = ctk.StringVar(value="All Statuses")
        self.task_filter_var = ctk.StringVar(value="All Tasks")
        self.search_var = ctk.StringVar(value="")
        self.editor_tab_var = ctk.StringVar(value="Editor")
        self.workspace_mode_var = ctk.StringVar(value="Views")
        self.show_boxes_var = ctk.BooleanVar(value=True)
        self.show_dim_tags_var = ctk.BooleanVar(value=True)
        self.show_geometry_var = ctk.BooleanVar(value=True)
        self.show_pdf_panel_var = ctk.BooleanVar(value=True)
        self.canvas_mode_var = ctk.StringVar(value="Select / Resize")
        self.geo_tool_var = ctk.StringVar(value="Select / Edit")
        self.meas_tool_var = ctk.StringVar(value="Select / Toggle")
        self.active_line_role_var = ctk.StringVar(value="visible")
        self.snap_enabled_var = ctk.BooleanVar(value=True)
        self.ortho_enabled_var = ctk.BooleanVar(value=False)
        self.geo_assist_var = ctk.StringVar(value="Assist ▾")
        self._can_draw_view_box: bool = True
        self._overlays_popover: ctk.CTkFrame | None = None
        self._snap_preview: dict[str, Any] | None = None

        self._dataset_dir: Path | None = None
        self._annotations_dir: Path | None = None
        self._export_dir: Path | None = None
        self._source_input_dir: Path | None = None
        self._all_records: list[dict[str, Any]] = []
        self._filtered_records: list[dict[str, Any]] = []
        self._current_index: int = -1
        self._selected_view_idx: int = 0
        self._selected_geo_id: str | None = None
        self._selected_dim_id: str | None = None
        self._dirty: bool = False
        self._bg_busy: bool = False
        self._wrap_labels: list[tuple[ctk.CTkLabel, int]] = []

        # Undo/Redo snapshots per active record
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []

        # Clickable OCR / native-PDF dimension tokens and feature evidence cached for active crop
        self._active_tokens: list[dict[str, Any]] = []
        self._active_feature_evidence: dict[str, dict[str, str]] = {}
        self._focused_dim_idx: int | None = None
        self._dim_tag_hit_boxes: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []

        # Crop canvas state
        self._pil_image: Any = None
        self._canvas_photo: Any = None
        self._canvas_img_size: tuple[int, int] = (1, 1)
        self._canvas_transform: tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._drag_state: dict[str, Any] | None = None
        self._pan_state: dict[str, Any] | None = None
        # Multi-click CAD builder state (arc: center -> start -> end; polyline: vertices)
        self._poly_points_crop: list[list[float]] = []
        self._arc_points_crop: list[list[float]] = []

        # Side-by-side Original PDF / source page state & LRU cache
        self._source_page_cache: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._source_load_gen: int = 0
        self._source_pil_image: Any = None
        self._source_photo: Any = None
        self._source_img_size: tuple[int, int] = (1, 1)
        self._source_crop_box: list[int] | None = None
        self._source_file_path: Path | None = None
        self._source_transform: tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._source_zoom: float = 1.0
        self._source_pan_x: float = 0.0
        self._source_pan_y: float = 0.0
        self._source_pan_state: dict[str, Any] | None = None

        self._build_ui()
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._on_window_close)

        initial_path = Path(default_dir).expanduser()
        if (initial_path / "metadata").is_dir() or (
            initial_path / "qwen_annotations" / "drafts"
        ).is_dir():
            self.after(150, lambda: self.load_dataset_folder(initial_path, silent_if_empty=True))

    def _emit_log(self, message: str) -> None:
        if self._log_cb is not None:
            self._log_cb(f"[QWEN STUDIO] {message}")

    # ================================================================ layout
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Row 0: Folder selector + progress banner
        top = ctk.CTkFrame(self, fg_color=PANEL_BG, corner_radius=0)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            top,
            text="Dataset Folder:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=0, padx=(12, 6), pady=(10, 6), sticky="w")
        ctk.CTkEntry(top, textvariable=self.dataset_dir_var).grid(
            row=0, column=1, padx=4, pady=(10, 6), sticky="ew"
        )
        ctk.CTkButton(
            top,
            text="Browse Dataset...",
            width=130,
            fg_color="#3A3A3A",
            command=self._on_browse_folder,
        ).grid(row=0, column=2, padx=4, pady=(10, 6))
        ctk.CTkButton(
            top,
            text="Source PDFs...",
            width=115,
            fg_color="#3A3A3A",
            command=self._on_browse_source_pdfs,
        ).grid(row=0, column=3, padx=4, pady=(10, 6))
        self.btn_load_folder = ctk.CTkButton(
            top,
            text="Load & Auto-Annotate",
            width=165,
            fg_color=ORANGE,
            hover_color=ORANGE_HOVER,
            text_color="black",
            font=ctk.CTkFont(weight="bold"),
            command=self._on_load_clicked,
        )
        self.btn_load_folder.grid(row=0, column=4, padx=(4, 12), pady=(10, 6))

        progress_row = ctk.CTkFrame(top, fg_color="transparent")
        progress_row.grid(row=1, column=0, columnspan=5, sticky="ew", padx=12, pady=(0, 8))
        progress_row.grid_columnconfigure(0, weight=1)
        self.progress_label = ctk.CTkLabel(
            progress_row,
            text="Select your orthographic_v1 folder — ALIA will auto-fill roles, PDF/OCR dimensions, and features for quick review.",
            anchor="w",
            text_color="#CCCCCC",
        )
        self.progress_label.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.progress_bar = ctk.CTkProgressBar(progress_row, width=220)
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=0, column=1, sticky="e")

        # Row 1: Filter & navigation bar
        nav = ctk.CTkFrame(self, fg_color="#222222", corner_radius=0)
        nav.grid(row=1, column=0, sticky="ew")

        ctk.CTkLabel(nav, text="Filter:").pack(side="left", padx=(12, 4), pady=7)
        ctk.CTkOptionMenu(
            nav,
            values=list(STATUS_FILTER_MAP.keys()),
            variable=self.status_filter_var,
            width=160,
            command=lambda _v: self._apply_filters(preserve_current=True),
        ).pack(side="left", padx=4, pady=7)
        ctk.CTkOptionMenu(
            nav,
            values=list(TASK_FILTER_MAP.keys()),
            variable=self.task_filter_var,
            width=160,
            command=lambda _v: self._apply_filters(preserve_current=True),
        ).pack(side="left", padx=4, pady=7)

        search_entry = ctk.CTkEntry(
            nav,
            textvariable=self.search_var,
            placeholder_text="Search image_id or PDF name...",
            width=195,
        )
        search_entry.pack(side="left", padx=(8, 4), pady=7)
        self.search_var.trace_add("write", lambda *_: self._apply_filters(preserve_current=True))

        ctk.CTkCheckBox(
            nav,
            text="Side-by-Side Original PDF",
            variable=self.show_pdf_panel_var,
            command=self._toggle_pdf_panel,
        ).pack(side="left", padx=(12, 4), pady=7)

        self.btn_next = ctk.CTkButton(
            nav,
            text="Next →",
            width=85,
            fg_color="#3A3A3A",
            command=self._go_next,
        )
        self.btn_next.pack(side="right", padx=(4, 12), pady=7)
        self.nav_counter_label = ctk.CTkLabel(
            nav,
            text="0 / 0",
            font=ctk.CTkFont(weight="bold"),
            width=90,
        )
        self.nav_counter_label.pack(side="right", padx=6, pady=7)
        self.btn_prev = ctk.CTkButton(
            nav,
            text="← Prev",
            width=85,
            fg_color="#3A3A3A",
            command=self._go_prev,
        )
        self.btn_prev.pack(side="right", padx=4, pady=7)

        # Row 2: 3-Pane Split Workspace (Original PDF | Annotated Crop | Review Form)
        self.body_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.body_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=6)
        self.body_frame.grid_rowconfigure(0, weight=1)
        self._configure_body_columns()

        # Pane 0: Original Full PDF / Drawing Reference
        self.pdf_panel = ctk.CTkFrame(self.body_frame, fg_color=CARD_BG)
        self.pdf_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.pdf_panel.grid_columnconfigure(0, weight=1)
        self.pdf_panel.grid_rowconfigure(1, weight=1)

        pdf_header = ctk.CTkFrame(self.pdf_panel, fg_color="transparent")
        pdf_header.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        self.pdf_title_label = ctk.CTkLabel(
            pdf_header,
            text="Original PDF / Sheet",
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        )
        self.pdf_title_label.pack(fill="x", anchor="w")

        pdf_tools = ctk.CTkFrame(pdf_header, fg_color="transparent")
        pdf_tools.pack(fill="x", pady=(4, 0))
        ctk.CTkButton(
            pdf_tools, text="Fit", width=36, height=24, fg_color="#3A3A3A", command=self._reset_source_zoom
        ).pack(side="left", padx=(0, 2))
        ctk.CTkButton(
            pdf_tools, text="+", width=26, height=24, fg_color="#3A3A3A",
            command=lambda: self._adjust_source_zoom(1.25),
        ).pack(side="left", padx=2)
        ctk.CTkButton(
            pdf_tools, text="-", width=26, height=24, fg_color="#3A3A3A",
            command=lambda: self._adjust_source_zoom(0.8),
        ).pack(side="left", padx=2)
        self.btn_open_external_pdf = ctk.CTkButton(
            pdf_tools,
            text="Open File",
            width=72,
            height=24,
            fg_color="#3A3A3A",
            command=self._on_open_external_pdf,
        )
        self.btn_open_external_pdf.pack(side="right")

        pdf_canvas_box = ctk.CTkFrame(self.pdf_panel, fg_color="#141414")
        pdf_canvas_box.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
        pdf_canvas_box.grid_columnconfigure(0, weight=1)
        pdf_canvas_box.grid_rowconfigure(0, weight=1)
        self.source_canvas = tk.Canvas(
            pdf_canvas_box,
            bg="#141414",
            highlightthickness=0,
            cursor="arrow",
        )
        self.source_canvas.grid(row=0, column=0, sticky="nsew")
        self.source_canvas.bind("<Configure>", lambda _e: self._render_source_canvas())
        self.source_canvas.bind("<ButtonPress-1>", self._on_source_pan_start)
        self.source_canvas.bind("<B1-Motion>", self._on_source_pan_drag)
        self.source_canvas.bind("<MouseWheel>", self._on_source_wheel)
        self.source_canvas.bind("<Button-4>", lambda _e: self._adjust_source_zoom(1.12))
        self.source_canvas.bind("<Button-5>", lambda _e: self._adjust_source_zoom(0.9))
        self.source_canvas.bind("<Double-Button-1>", lambda _e: self._reset_source_zoom())

        self.pdf_info_label = ctk.CTkLabel(
            self.pdf_panel,
            text="Orange box shows where the current crop came from on the full sheet.",
            text_color="#A8A8A8",
            anchor="w",
            justify="left",
            wraplength=260,
        )
        self.pdf_info_label.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 8))
        self.pdf_panel.bind(
            "<Configure>",
            lambda e: self.pdf_info_label.configure(wraplength=max(180, int(e.width) - 24)),
        )

        # Pane 1: Interactive Crop Canvas + Clickable OCR Dim Tags
        self.crop_panel = ctk.CTkFrame(self.body_frame, fg_color=CARD_BG)
        self.crop_panel.grid(row=0, column=1, sticky="nsew", padx=5)
        self.crop_panel.grid_columnconfigure(0, weight=1)
        self.crop_panel.grid_rowconfigure(1, weight=1)

        left_header = ctk.CTkFrame(self.crop_panel, fg_color="transparent")
        left_header.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))

        # Header Row 1: Sheet Identity + Review/Schema Badges (clean separation from action buttons)
        left_top_row = ctk.CTkFrame(left_header, fg_color="transparent")
        left_top_row.pack(fill="x")
        left_top_row.grid_columnconfigure(0, weight=1)
        self.image_title_label = ctk.CTkLabel(
            left_top_row,
            text="No image loaded",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        self.image_title_label.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        badges_box = ctk.CTkFrame(left_top_row, fg_color="transparent")
        badges_box.grid(row=0, column=1, sticky="e")
        self.status_badge = ctk.CTkLabel(
            badges_box,
            text="EMPTY",
            corner_radius=6,
            fg_color="#444444",
            text_color="white",
            padx=8,
            pady=2,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.status_badge.pack(side="left", padx=(0, 4))

        self.schema_badge = ctk.CTkLabel(
            badges_box,
            text="v2.0",
            corner_radius=6,
            fg_color="#334155",
            text_color="#E2E8F0",
            padx=6,
            pady=2,
            font=ctk.CTkFont(size=10, weight="bold"),
        )
        self.schema_badge.pack(side="left")

        # Header Row 2: Dedicated Action Row (Undo/Redo | Overlays Dropdown | Zoom Controls)
        action_row = ctk.CTkFrame(left_header, fg_color="#1D1D1D", corner_radius=6)
        action_row.pack(fill="x", pady=(6, 4))
        self.btn_undo = ctk.CTkButton(
            action_row, text="↶ Undo", width=72, height=26, fg_color="#333333",
            command=self._undo_edit, state="disabled",
        )
        self.btn_undo.pack(side="left", padx=(4, 2), pady=4)
        self.btn_redo = ctk.CTkButton(
            action_row, text="↷ Redo", width=72, height=26, fg_color="#333333",
            command=self._redo_edit, state="disabled",
        )
        self.btn_redo.pack(side="left", padx=2, pady=4)

        self.btn_overlays = ctk.CTkButton(
            action_row,
            text=self._overlays_button_label(),
            width=126,
            height=26,
            fg_color="#2D3748",
            hover_color="#374151",
            command=self._toggle_overlays_popover,
        )
        self.btn_overlays.pack(side="left", padx=(8, 4), pady=4)

        zoom_tools = ctk.CTkFrame(action_row, fg_color="transparent")
        zoom_tools.pack(side="right", padx=4, pady=4)
        ctk.CTkButton(
            zoom_tools, text="-", width=30, height=26, fg_color="#3A3A3A",
            command=lambda: self._adjust_zoom(0.8),
        ).pack(side="right", padx=2)
        ctk.CTkButton(
            zoom_tools, text="+", width=30, height=26, fg_color="#3A3A3A",
            command=lambda: self._adjust_zoom(1.25),
        ).pack(side="right", padx=2)
        ctk.CTkButton(
            zoom_tools, text="Fit", width=42, height=26, fg_color="#3A3A3A", command=self._reset_zoom
        ).pack(side="right", padx=2)

        # Header Row 3: Workspace Mode Tabs (Views | Geometry | Measurements | Relationships)
        mode_tab_row = ctk.CTkFrame(left_header, fg_color="transparent")
        mode_tab_row.pack(fill="x", pady=(2, 2))
        self.workspace_mode_tabs = ctk.CTkSegmentedButton(
            mode_tab_row,
            values=list(WORKSPACE_MODES),
            variable=self.workspace_mode_var,
            command=self._on_workspace_mode_changed,
        )
        self.workspace_mode_tabs.pack(side="left", fill="x", expand=True)

        # Header Row 4: Compact Contextual Tool & Role Dropdown Palette
        self.left_tool_row = ctk.CTkFrame(left_header, fg_color="transparent")
        self.left_tool_row.pack(fill="x", pady=(4, 0))
        self.mode_palette_holder = ctk.CTkFrame(self.left_tool_row, fg_color="transparent")
        self.mode_palette_holder.pack(fill="x", expand=True)

        # Reference updated inside _rebuild_mode_palette()
        self.canvas_mode_switch: ctk.CTkOptionMenu | None = None
        self._rebuild_mode_palette()

        canvas_container = ctk.CTkFrame(self.crop_panel, fg_color="#141414")
        canvas_container.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
        canvas_container.grid_columnconfigure(0, weight=1)
        canvas_container.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_container,
            bg="#141414",
            highlightthickness=0,
            cursor="arrow",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._render_canvas_image())
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Motion>", self._on_canvas_hover)
        self.canvas.bind("<ButtonPress-2>", self._on_pan_start)
        self.canvas.bind("<B2-Motion>", self._on_pan_drag)
        self.canvas.bind("<ButtonPress-3>", self._on_pan_start)
        self.canvas.bind("<B3-Motion>", self._on_pan_drag)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)
        self.canvas.bind("<Button-4>", lambda _e: self._adjust_zoom(1.12))
        self.canvas.bind("<Button-5>", lambda _e: self._adjust_zoom(0.9))
        self.canvas.bind("<Double-Button-1>", self._on_canvas_double_click)

        self.image_meta_label = ctk.CTkLabel(
            self.crop_panel,
            text="Click green/amber dimension tags on the drawing to toggle them ON or OFF for the active view.",
            text_color="#A8A8A8",
            anchor="w",
            justify="left",
            wraplength=320,
        )
        self.image_meta_label.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 8))
        self.crop_panel.bind(
            "<Configure>",
            self._on_crop_panel_configure,
        )

        # Pane 2: Review & Fix Structured Form + Raw JSON
        self.right_panel = ctk.CTkFrame(self.body_frame, fg_color=CARD_BG)
        self.right_panel.grid(row=0, column=2, sticky="nsew", padx=(5, 0))
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(1, weight=1)

        right_header = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        right_header.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
        right_header.grid_columnconfigure(0, weight=1)
        ctk.CTkSegmentedButton(
            right_header,
            values=["Editor", "Raw JSON"],
            variable=self.editor_tab_var,
            command=self._on_editor_tab_changed,
        ).grid(row=0, column=0, sticky="w")
        self.dirty_label = ctk.CTkLabel(
            right_header,
            text="",
            text_color="#FBBF24",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.dirty_label.grid(row=0, column=1, sticky="e", padx=(8, 0))

        self.structured_scroll = ctk.CTkScrollableFrame(self.right_panel, fg_color="transparent")
        self.structured_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
        self.structured_scroll.grid_columnconfigure(0, weight=1)
        self.structured_scroll.bind("<Configure>", self._on_right_scroll_configure)

        self.raw_json_frame = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        self.raw_json_frame.grid_columnconfigure(0, weight=1)
        self.raw_json_frame.grid_rowconfigure(0, weight=1)
        self.raw_json_box = ctk.CTkTextbox(
            self.raw_json_frame,
            wrap="none",
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.raw_json_box.grid(row=0, column=0, sticky="nsew", padx=8, pady=6)
        ctk.CTkButton(
            self.raw_json_frame,
            text="Apply Raw JSON Edits",
            fg_color="#3A3A3A",
            command=self._apply_raw_json_box,
        ).grid(row=1, column=0, sticky="e", padx=8, pady=(0, 8))

        # Row 3: Footer action bar
        footer = ctk.CTkFrame(self, fg_color=PANEL_BG, corner_radius=0)
        footer.grid(row=3, column=0, sticky="ew")
        footer.grid_columnconfigure(3, weight=1)

        self.btn_auto_one = ctk.CTkButton(
            footer,
            text="Auto-Annotate Current",
            width=155,
            fg_color="#3A3A3A",
            command=self._on_auto_current_click,
        )
        self.btn_auto_one.grid(row=0, column=0, padx=(12, 4), pady=10)

        self.btn_auto_all = ctk.CTkButton(
            footer,
            text="Auto-Annotate All Drafts",
            width=175,
            fg_color="#3A3A3A",
            command=self._on_auto_all_click,
        )
        self.btn_auto_all.grid(row=0, column=1, padx=4, pady=10)

        self.btn_reset_draft = ctk.CTkButton(
            footer,
            text="Reset Draft",
            width=100,
            fg_color="#3A3A3A",
            command=self._on_reset_draft_click,
        )
        self.btn_reset_draft.grid(row=0, column=2, padx=4, pady=10)

        self.footer_status_label = ctk.CTkLabel(
            footer,
            text="Ready",
            anchor="w",
            text_color="#CCCCCC",
            wraplength=360,
        )
        self.footer_status_label.grid(row=0, column=3, sticky="ew", padx=10, pady=10)

        self.btn_save_draft = ctk.CTkButton(
            footer,
            text="Save Draft",
            width=105,
            fg_color="#3A3A3A",
            command=lambda: self._save_current(mark_verified=False, advance=False),
        )
        self.btn_save_draft.grid(row=0, column=4, padx=4, pady=10)

        self.btn_verify_next = ctk.CTkButton(
            footer,
            text="Save & Verify →",
            width=145,
            fg_color=ORANGE,
            hover_color=ORANGE_HOVER,
            text_color="black",
            font=ctk.CTkFont(weight="bold"),
            command=lambda: self._save_current(mark_verified=True, advance=True),
        )
        self.btn_verify_next.grid(row=0, column=5, padx=4, pady=10)

        self.btn_export = ctk.CTkButton(
            footer,
            text="Export Colab Dataset...",
            width=175,
            fg_color="#1F7A3E",
            hover_color="#196332",
            font=ctk.CTkFont(weight="bold"),
            command=self._on_export_click,
        )
        self.btn_export.grid(row=0, column=6, padx=(4, 12), pady=10)

    def _configure_body_columns(self) -> None:
        if self.show_pdf_panel_var.get():
            self.body_frame.grid_columnconfigure(0, weight=18, minsize=180)
            self.body_frame.grid_columnconfigure(1, weight=48, minsize=460)
            self.body_frame.grid_columnconfigure(2, weight=34, minsize=350)
        else:
            self.body_frame.grid_columnconfigure(0, weight=0, minsize=0)
            self.body_frame.grid_columnconfigure(1, weight=60, minsize=480)
            self.body_frame.grid_columnconfigure(2, weight=40, minsize=360)

    def _toggle_pdf_panel(self) -> None:
        self._configure_body_columns()
        if self.show_pdf_panel_var.get():
            self.pdf_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
            self._load_source_pdf_preview()
        else:
            self.pdf_panel.grid_remove()

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-s>", lambda _e: self._save_current(mark_verified=False, advance=False))
        self.bind("<Control-Return>", lambda _e: self._save_current(mark_verified=True, advance=True))
        self.bind("<Control-Left>", lambda _e: self._go_prev())
        self.bind("<Control-Right>", lambda _e: self._go_next())
        self.bind("<Control-z>", lambda _e: self._undo_edit())
        self.bind("<Control-y>", lambda _e: self._redo_edit())
        self.bind("<Control-Shift-Z>", lambda _e: self._redo_edit())
        self.bind("<Escape>", self._on_escape_pressed)

    def _on_window_close(self) -> None:
        if self._dirty:
            ans = messagebox.askyesnocancel(
                "Unsaved Changes",
                "You have unsaved annotation edits. Save draft before closing?",
                parent=self,
            )
            if ans is None:
                return
            if ans is True:
                self._save_current(mark_verified=False, advance=False)
                if self._dirty:
                    return
        self.destroy()

    # ================================================================ undo/redo & mode switching
    def _record_snapshot(self, rec: dict[str, Any]) -> dict[str, Any]:
        return {
            k: copy.deepcopy(v)
            for k, v in rec.items()
            if k not in UNDO_EXCLUDED_KEYS
        }

    def _push_undo_state(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        self._undo_stack.append(self._record_snapshot(rec))
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._refresh_undo_redo_buttons()

    def _refresh_undo_redo_buttons(self) -> None:
        if hasattr(self, "btn_undo"):
            self.btn_undo.configure(state="normal" if self._undo_stack else "disabled")
        if hasattr(self, "btn_redo"):
            self.btn_redo.configure(state="normal" if self._redo_stack else "disabled")

    def _undo_edit(self) -> None:
        rec = self._current_record()
        if rec is None or not self._undo_stack:
            return
        self._redo_stack.append(self._record_snapshot(rec))
        snap = self._undo_stack.pop()
        legacy_flag = rec.get("_is_legacy_v1")
        legacy_ver = rec.get("_legacy_schema_version")
        rec.clear()
        rec.update(snap)
        if legacy_flag is not None:
            rec["_is_legacy_v1"] = legacy_flag
        if legacy_ver is not None:
            rec["_legacy_schema_version"] = legacy_ver
        self._mark_dirty(True)
        self._refresh_undo_redo_buttons()
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status("Undid last annotation change.", "#93C5FD")

    def _redo_edit(self) -> None:
        rec = self._current_record()
        if rec is None or not self._redo_stack:
            return
        self._undo_stack.append(self._record_snapshot(rec))
        snap = self._redo_stack.pop()
        legacy_flag = rec.get("_is_legacy_v1")
        legacy_ver = rec.get("_legacy_schema_version")
        rec.clear()
        rec.update(snap)
        if legacy_flag is not None:
            rec["_is_legacy_v1"] = legacy_flag
        if legacy_ver is not None:
            rec["_legacy_schema_version"] = legacy_ver
        self._mark_dirty(True)
        self._refresh_undo_redo_buttons()
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status("Redid annotation change.", "#93C5FD")

    def _on_crop_panel_configure(self, event: Any = None) -> None:
        width = getattr(event, "width", 0) or self.crop_panel.winfo_width()
        if width < 140:
            return
        self.image_meta_label.configure(wraplength=max(220, int(width) - 24))
        self.image_title_label.configure(wraplength=max(160, int(width) - 185))

    def _overlays_button_label(self) -> str:
        active = sum(
            1
            for var in (self.show_dim_tags_var, self.show_boxes_var, self.show_geometry_var)
            if var.get()
        )
        return f"Overlays ({active}/3) ▾"

    def _on_overlay_toggled(self) -> None:
        if hasattr(self, "btn_overlays") and self.btn_overlays.winfo_exists():
            self.btn_overlays.configure(text=self._overlays_button_label())
        self._redraw_overlays()

    def _close_overlays_popover(self) -> None:
        if self._overlays_popover is not None:
            try:
                if self._overlays_popover.winfo_exists():
                    self._overlays_popover.destroy()
            except Exception:
                pass
            self._overlays_popover = None

    def _toggle_overlays_popover(self) -> None:
        if self._overlays_popover is not None and self._overlays_popover.winfo_exists():
            self._close_overlays_popover()
            return
        pop = ctk.CTkFrame(
            self,
            fg_color="#1F2937",
            border_width=1,
            border_color="#475569",
            corner_radius=8,
        )
        self._overlays_popover = pop
        ctk.CTkLabel(
            pop,
            text="Canvas Layers",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#E2E8F0",
        ).pack(anchor="w", padx=12, pady=(8, 4))
        ctk.CTkCheckBox(
            pop,
            text="Dimension Tags",
            variable=self.show_dim_tags_var,
            command=self._on_overlay_toggled,
        ).pack(anchor="w", padx=12, pady=3)
        ctk.CTkCheckBox(
            pop,
            text="View Boxes",
            variable=self.show_boxes_var,
            command=self._on_overlay_toggled,
        ).pack(anchor="w", padx=12, pady=3)
        ctk.CTkCheckBox(
            pop,
            text="Geometry Primitives",
            variable=self.show_geometry_var,
            command=self._on_overlay_toggled,
        ).pack(anchor="w", padx=12, pady=3)
        ctk.CTkButton(
            pop,
            text="Close",
            height=24,
            width=70,
            fg_color="#334155",
            command=self._close_overlays_popover,
        ).pack(anchor="e", padx=12, pady=(4, 8))

        self.update_idletasks()
        px = max(12, self.btn_overlays.winfo_rootx() - self.winfo_rootx())
        py = max(12, self.btn_overlays.winfo_rooty() - self.winfo_rooty() + self.btn_overlays.winfo_height() + 4)
        pop.place(x=px, y=py)
        pop.lift()

    def _on_escape_pressed(self, _event: Any = None) -> None:
        self._close_overlays_popover()
        self._drag_state = None
        self._poly_points_crop = []
        self._arc_points_crop = []
        self._snap_preview = None
        self.canvas.delete("draw_preview")
        self.canvas.delete("snap_preview")
        self._set_footer_status("Cleared active drawing step.", "#93C5FD")

    def _on_workspace_mode_changed(self, mode_name: str) -> None:
        self._close_overlays_popover()
        self._drag_state = None
        self._poly_points_crop = []
        self._arc_points_crop = []
        self._snap_preview = None
        self.canvas.delete("draw_preview")
        self.canvas.delete("snap_preview")
        self._rebuild_mode_palette()
        self._update_canvas_cursor()
        self._redraw_overlays()
        self._build_structured_form()
        self._set_footer_status(f"Switched to {mode_name} mode (all edits preserved).", "#93C5FD")

    def _rebuild_mode_palette(self) -> None:
        for child in self.mode_palette_holder.winfo_children():
            child.destroy()
        self.canvas_mode_switch = None

        mode = self.workspace_mode_var.get()
        if mode == "Views":
            row = ctk.CTkFrame(self.mode_palette_holder, fg_color="transparent")
            row.pack(fill="x")
            ctk.CTkLabel(
                row, text="Tool:", font=ctk.CTkFont(size=11, weight="bold"), text_color="#CBD5E1"
            ).pack(side="left", padx=(0, 6))
            self.canvas_mode_switch = ctk.CTkOptionMenu(
                row,
                values=list(VIEW_TOOLS),
                variable=self.canvas_mode_var,
                width=160,
                height=26,
                state="normal" if self._can_draw_view_box else "disabled",
                command=lambda _v: self._update_canvas_cursor(),
            )
            self.canvas_mode_switch.pack(side="left")
            ctk.CTkLabel(
                row,
                text="Drag view handles or click green/amber dimension tags.",
                text_color="#9CA3AF",
                font=ctk.CTkFont(size=11),
                anchor="w",
            ).pack(side="left", padx=(10, 0), fill="x", expand=True)
        elif mode == "Geometry":
            top_g = ctk.CTkFrame(self.mode_palette_holder, fg_color="transparent")
            top_g.pack(fill="x")
            ctk.CTkLabel(
                top_g, text="Tool:", font=ctk.CTkFont(size=11, weight="bold"), text_color="#CBD5E1"
            ).pack(side="left", padx=(0, 4))
            ctk.CTkOptionMenu(
                top_g,
                values=list(GEOMETRY_TOOLS),
                variable=self.geo_tool_var,
                width=132,
                height=26,
                command=lambda _v: self._on_geo_tool_selected(),
            ).pack(side="left", padx=(0, 8))

            ctk.CTkLabel(
                top_g, text="Role:", font=ctk.CTkFont(size=11, weight="bold"), text_color="#CBD5E1"
            ).pack(side="left", padx=(0, 4))
            ctk.CTkOptionMenu(
                top_g,
                values=sorted(VALID_LINE_ROLES),
                variable=self.active_line_role_var,
                width=108,
                height=26,
            ).pack(side="left", padx=(0, 8))

            self.geo_assist_var.set("Assist ▾")
            ctk.CTkOptionMenu(
                top_g,
                values=list(GEOMETRY_ASSIST_ACTIONS),
                variable=self.geo_assist_var,
                width=138,
                height=26,
                fg_color="#1E3A8A",
                button_color="#1D4ED8",
                command=self._on_geo_assist_action,
            ).pack(side="left")

            sub_g = ctk.CTkFrame(self.mode_palette_holder, fg_color="transparent")
            sub_g.pack(fill="x", pady=(4, 0))
            ctk.CTkCheckBox(
                sub_g,
                text="CAD Snap",
                variable=self.snap_enabled_var,
                width=84,
                font=ctk.CTkFont(size=11),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkCheckBox(
                sub_g,
                text="Ortho 0/45/90°",
                variable=self.ortho_enabled_var,
                width=116,
                font=ctk.CTkFont(size=11),
            ).pack(side="left", padx=(0, 8))
            if self.geo_tool_var.get() == "Polyline":
                ctk.CTkButton(
                    sub_g,
                    text="Close Poly",
                    width=80,
                    height=24,
                    fg_color="#1E40AF",
                    command=lambda: self._finish_polyline(closed=True),
                ).pack(side="right", padx=2)
                ctk.CTkButton(
                    sub_g,
                    text="Finish",
                    width=60,
                    height=24,
                    fg_color="#1F7A3E",
                    command=lambda: self._finish_polyline(closed=False),
                ).pack(side="right", padx=2)
        elif mode == "Measurements":
            row = ctk.CTkFrame(self.mode_palette_holder, fg_color="transparent")
            row.pack(fill="x")
            ctk.CTkLabel(
                row, text="Tool:", font=ctk.CTkFont(size=11, weight="bold"), text_color="#CBD5E1"
            ).pack(side="left", padx=(0, 6))
            ctk.CTkOptionMenu(
                row,
                values=list(MEASUREMENT_TOOLS),
                variable=self.meas_tool_var,
                width=165,
                height=26,
                command=lambda _v: self._update_canvas_cursor(),
            ).pack(side="left")
            ctk.CTkLabel(
                row,
                text="Link dimensions to geometry or draw missed dimension boxes.",
                text_color="#9CA3AF",
                font=ctk.CTkFont(size=11),
                anchor="w",
            ).pack(side="left", padx=(10, 0), fill="x", expand=True)
        else:
            row = ctk.CTkFrame(self.mode_palette_holder, fg_color="transparent")
            row.pack(fill="x")
            ctk.CTkLabel(
                row,
                text="Cross-view & feature relationship inspector on right →",
                text_color="#93C5FD",
                font=ctk.CTkFont(size=11),
                anchor="w",
            ).pack(side="left", fill="x", expand=True)

    def _on_geo_tool_selected(self) -> None:
        self._poly_points_crop = []
        self._arc_points_crop = []
        self._snap_preview = None
        self.canvas.delete("draw_preview")
        self.canvas.delete("snap_preview")
        self._rebuild_mode_palette()
        self._update_canvas_cursor()

    def _on_geo_assist_action(self, action: str) -> None:
        self.geo_assist_var.set("Assist ▾")
        rec = self._current_record()
        if rec is None:
            return
        if action == "Detect View Geom":
            self._run_detect_view_geometry(rec)
        elif action == "Verify Suggested":
            self._verify_suggested_geometry(rec)
        elif action == "Clear Suggested":
            self._clear_suggested_geometry(rec)

    # ================================================================ folder loading & auto-annotation
    def _set_footer_status(self, text: str, color: str = "#CCCCCC") -> None:
        self.footer_status_label.configure(text=text, text_color=color)

    def _mark_dirty(self, dirty: bool = True) -> None:
        self._dirty = dirty
        self.dirty_label.configure(text="● Unsaved edits" if dirty else "")

    def _confirm_save_or_discard_dirty(self) -> bool:
        if not self._dirty:
            return True
        ans = messagebox.askyesnocancel(
            "Unsaved Changes",
            "You have unsaved annotation edits. Save current draft before continuing?",
            parent=self,
        )
        if ans is None:
            return False
        if ans is True:
            self._save_current(mark_verified=False, advance=False)
            if self._dirty:
                return False
        return True

    def _on_browse_folder(self) -> None:
        if not self._confirm_save_or_discard_dirty():
            return
        initial = self.dataset_dir_var.get().strip()
        kwargs: dict[str, Any] = {
            "parent": self,
            "title": "Select orthographic_v1 Dataset Folder",
        }
        if initial and Path(initial).is_dir():
            kwargs["initialdir"] = initial
        chosen = filedialog.askdirectory(**kwargs)
        self.lift()
        self.focus_force()
        if chosen:
            self.dataset_dir_var.set(chosen)
            self.load_dataset_folder(Path(chosen))

    def _on_browse_source_pdfs(self) -> None:
        if self._dataset_dir is None:
            messagebox.showinfo(
                "Source PDFs Folder",
                "Load a dataset folder first, then select the folder containing your original PDFs/drawings.",
                parent=self,
            )
            return
        initial = str(self._source_input_dir) if self._source_input_dir else str(self._dataset_dir.parent)
        kwargs: dict[str, Any] = {
            "parent": self,
            "title": "Select Folder Containing Original PDF / Drawing Files",
        }
        if Path(initial).is_dir():
            kwargs["initialdir"] = initial
        chosen = filedialog.askdirectory(**kwargs)
        self.lift()
        self.focus_force()
        if chosen:
            self._source_input_dir = save_source_input_dir(self._dataset_dir, chosen)
            self._source_page_cache.clear()
            self._set_footer_status(f"Source drawings folder set to: {self._source_input_dir}", "#6EE7B7")
            self._load_source_pdf_preview()

    def _on_load_clicked(self) -> None:
        if not self._confirm_save_or_discard_dirty():
            return
        raw = self.dataset_dir_var.get().strip()
        if not raw:
            messagebox.showerror(
                "Dataset Folder",
                "Please enter or browse to an orthographic_v1 dataset folder.",
                parent=self,
            )
            return
        self.load_dataset_folder(Path(raw))

    def load_dataset_folder(self, folder_path: Path, *, silent_if_empty: bool = False) -> None:
        if self._bg_busy:
            return
        self._bg_busy = True
        self.btn_load_folder.configure(state="disabled", text="Loading...")
        self._set_footer_status(f"Loading & seeding drafts from {folder_path}...", "#93C5FD")

        def worker():
            try:
                session = open_qwen_dataset_folder(folder_path, auto_seed=True)
                error = None
            except Exception as exc:
                session = None
                error = exc
            self.after(0, lambda: self._on_folder_loaded(folder_path, session, error, silent_if_empty))

        threading.Thread(target=worker, daemon=True).start()

    def _on_folder_loaded(
        self,
        folder_path: Path,
        session: dict[str, Any] | None,
        error: Exception | None,
        silent_if_empty: bool,
    ) -> None:
        self._bg_busy = False
        self.btn_load_folder.configure(state="normal", text="Load & Auto-Annotate")
        if error is not None or session is None:
            self._set_footer_status(f"Load failed: {error}", "#F87171")
            if not silent_if_empty:
                messagebox.showerror("Dataset Load Failed", str(error), parent=self)
            return

        self._dataset_dir = session["dataset_dir"]
        self._annotations_dir = session["annotations_dir"]
        self._export_dir = session["export_dir"]
        self._source_input_dir = session.get("source_input_dir")
        self._all_records = session["records"]
        self._source_page_cache.clear()
        self.dataset_dir_var.set(str(self._dataset_dir))
        if self._dataset_changed_cb is not None:
            self._dataset_changed_cb(self._dataset_dir)

        seed_summary = session.get("seed_summary") or {}
        newly_seeded = int(seed_summary.get("total_generated", 0))
        self._emit_log(
            f"Loaded {len(self._all_records)} record(s) from '{self._dataset_dir}' "
            f"(newly seeded: {newly_seeded})."
        )
        self._mark_dirty(False)
        self._refresh_summary()
        self._apply_filters(preserve_current=False)

        # Automatically pre-annotate any un-processed drafts on load so user reviews instead of typing!
        self._run_batch_auto_annotate(only_unprocessed=True, quiet_if_zero=True)

    def _run_batch_auto_annotate(
        self,
        *,
        only_unprocessed: bool,
        overwrite_existing: bool = False,
        quiet_if_zero: bool = False,
    ) -> None:
        if not self._all_records or self._dataset_dir is None or self._bg_busy:
            return
        self._bg_busy = True
        self.btn_auto_all.configure(state="disabled", text="Auto-Annotating...")

        def worker():
            res = auto_annotate_dataset(
                self._all_records,
                self._dataset_dir,
                annotations_dir=self._annotations_dir,
                source_root=self._source_input_dir,
                only_unprocessed=only_unprocessed,
                overwrite_existing=overwrite_existing,
                progress_callback=lambda msg: self.after(
                    0, lambda m=msg: self._set_footer_status(m, "#93C5FD")
                ),
            )
            self.after(0, lambda: self._on_batch_auto_done(res, quiet_if_zero))

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_auto_done(self, res: dict[str, Any], quiet_if_zero: bool) -> None:
        self._bg_busy = False
        self.btn_auto_all.configure(state="normal", text="Auto-Annotate All Drafts")
        processed = int(res.get("processed", 0))
        updated = int(res.get("updated_records", 0))
        if processed == 0 and quiet_if_zero:
            self._set_footer_status(
                f"Loaded {len(self._all_records)} record(s) — auto-annotations ready to review.",
                "#6EE7B7",
            )
            return

        self._refresh_summary()
        self._load_current_record()
        msg = (
            f"Auto-annotated {processed} draft(s): pre-filled roles, dimensions & geometry tags "
            f"across {updated} file(s). Review and click Save & Verify!"
        )
        self._set_footer_status(msg, "#6EE7B7")
        self._emit_log(msg)

    def _refresh_summary(self) -> None:
        summary = summarize_qwen_records(self._all_records)
        total = summary["total"]
        if total == 0:
            self.progress_label.configure(text="No annotation drafts loaded.")
            self.progress_bar.set(0.0)
            return
        src_note = (
            f" | Source PDFs: {self._source_input_dir.name}"
            if self._source_input_dir
            else " | Source PDFs: click 'Source PDFs...' to attach"
        )
        self.progress_label.configure(
            text=(
                f"{summary['verified']} verified · {summary['draft']} draft (review) · "
                f"{summary['auto_seeded']} auto-seeded (ISO) · {total} total{src_note}"
            )
        )
        self.progress_bar.set(float(summary["ready_ratio"]))

    def _current_record(self) -> dict[str, Any] | None:
        if 0 <= self._current_index < len(self._filtered_records):
            return self._filtered_records[self._current_index]
        return None

    def _apply_filters(self, *, preserve_current: bool = True) -> None:
        current_id = self._current_record().get("image_id") if (preserve_current and self._current_record()) else None
        status_code = STATUS_FILTER_MAP.get(self.status_filter_var.get(), "all")
        task_code = TASK_FILTER_MAP.get(self.task_filter_var.get(), "all")
        query = self.search_var.get().strip()

        self._filtered_records = filter_qwen_records(
            self._all_records,
            status_filter=status_code,
            task_filter=task_code,
            search_query=query,
        )
        if not self._filtered_records:
            self._current_index = -1
            self._show_empty_state()
            return

        if current_id:
            match_idx = next(
                (i for i, rec in enumerate(self._filtered_records) if rec.get("image_id") == current_id),
                None,
            )
            self._current_index = match_idx if match_idx is not None else 0
        else:
            first_draft = next(
                (i for i, rec in enumerate(self._filtered_records) if rec.get("review_status") == "draft"),
                0,
            )
            self._current_index = first_draft
        self._load_current_record()

    def _auto_save_draft_if_dirty(self) -> None:
        rec = self._current_record()
        if not self._dirty or rec is None or self._dataset_dir is None:
            return
        keep_verified = rec.get("review_status") == "verified"
        ok, errs, _ = save_annotation_record(
            rec,
            self._dataset_dir,
            annotations_dir=self._annotations_dir,
            mark_verified=keep_verified,
        )
        if not ok and keep_verified:
            rec["review_status"] = "draft"
            ok, errs, _ = save_annotation_record(
                rec,
                self._dataset_dir,
                annotations_dir=self._annotations_dir,
                mark_verified=False,
            )
        if ok:
            self._mark_dirty(False)
            self._refresh_summary()
        else:
            self._set_footer_status(f"Auto-save skipped: {errs[0]}", "#FBBF24")

    def _go_prev(self) -> None:
        if not self._filtered_records or self._current_index <= 0:
            return
        self._auto_save_draft_if_dirty()
        self._current_index -= 1
        self._load_current_record()

    def _go_next(self) -> None:
        if not self._filtered_records or self._current_index >= len(self._filtered_records) - 1:
            return
        self._auto_save_draft_if_dirty()
        self._current_index += 1
        self._load_current_record()

    # ================================================================ record & PDF side-by-side loading
    def _show_empty_state(self) -> None:
        self.nav_counter_label.configure(text="0 / 0")
        self.image_title_label.configure(text="No matching records")
        self.status_badge.configure(text="NONE", fg_color="#444444")
        self.image_meta_label.configure(text="Adjust filters or load a dataset folder.")
        self._pil_image = None
        self._canvas_photo = None
        self._active_tokens = []
        self._active_feature_evidence = {}
        self._focused_dim_idx = None
        self._dim_tag_hit_boxes = []
        self.canvas.delete("all")
        self._source_pil_image = None
        self._source_photo = None
        self.source_canvas.delete("all")
        for w in self.structured_scroll.winfo_children():
            w.destroy()
        self.raw_json_box.delete("1.0", "end")

    def _load_current_record(self) -> None:
        rec = self._current_record()
        if rec is None or self._dataset_dir is None:
            self._show_empty_state()
            return

        self._selected_view_idx = 0
        self._selected_geo_id = None
        self._selected_dim_id = None
        self._focused_dim_idx = None
        self._poly_points_crop = []
        self._arc_points_crop = []
        self._snap_preview = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._refresh_undo_redo_buttons()
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._mark_dirty(False)

        total = len(self._filtered_records)
        self.nav_counter_label.configure(text=f"{self._current_index + 1} / {total}")
        task = str(rec.get("task") or "")
        image_id = str(rec.get("image_id") or "")
        review_status = str(rec.get("review_status") or "draft")

        cached = load_cached_token_info(image_id, self._dataset_dir)
        self._active_tokens = list(cached.get("tokens") or [])
        self._active_feature_evidence = dict(rec.get("feature_evidence") or cached.get("feature_evidence") or {})

        self.image_title_label.configure(text=f"{image_id} ({task})")
        self.status_badge.configure(
            text=review_status.upper(),
            fg_color=STATUS_COLORS.get(review_status, "#444444"),
        )
        if rec.get("_is_legacy_v1"):
            self.schema_badge.configure(text="LEGACY v1", fg_color="#7C2D12", text_color="#FED7AA")
        else:
            self.schema_badge.configure(text=f"v{rec.get('schema_version', SCHEMA_VERSION_V2)}", fg_color="#1E3A8A", text_color="#DBEAFE")

        self._can_draw_view_box = task == "orthographic_sheet"
        if not self._can_draw_view_box:
            self.canvas_mode_var.set("Select / Resize")
        if self.canvas_mode_switch is not None and self.canvas_mode_switch.winfo_exists():
            self.canvas_mode_switch.configure(state="normal" if self._can_draw_view_box else "disabled")

        img_path = self._dataset_dir / str(rec.get("image_rel_path") or "")
        if img_path.is_file():
            from PIL import Image

            with Image.open(img_path) as src:
                self._pil_image = src.convert("RGB")
            self._canvas_img_size = self._pil_image.size
            qwen_w, qwen_h = smart_resize_dimensions(
                self._canvas_img_size[0],
                self._canvas_img_size[1],
                min_pixels=DEFAULT_MIN_PIXELS,
                max_pixels=DEFAULT_MAX_PIXELS,
            )
            source_name = str(rec.get("source_filename") or rec.get("source_drawing_id") or "")
            if self._active_tokens:
                tok_note = f" · {len(self._active_tokens)} clickable dim tag(s)"
            elif cached.get("word_source") == "none":
                tok_note = " · OCR unavailable (install Tesseract for auto dims)"
            else:
                tok_note = " · 0 dim tags detected"
            self.image_meta_label.configure(
                text=(
                    f"{source_name} ({self._canvas_img_size[0]}×{self._canvas_img_size[1]} → "
                    f"Qwen {qwen_w}×{qwen_h} px){tok_note}"
                )
            )
        else:
            self._pil_image = None
            self._canvas_img_size = (1, 1)
            self.image_meta_label.configure(text=f"Missing image file: {img_path}")

        self._render_canvas_image()
        self._build_structured_form()
        self._refresh_raw_json_box()
        if self.show_pdf_panel_var.get():
            self._load_source_pdf_preview()

    @staticmethod
    def _short_pdf_title(filename: str, page_number: int | None = None) -> str:
        name = str(filename or "Source")
        if len(name) > 28:
            name = f"{name[:14]}...{name[-11:]}"
        return f"Original: {name} (p.{page_number})" if page_number is not None else f"Original: {name}"

    def _load_source_pdf_preview(self) -> None:
        rec = self._current_record()
        if rec is None or self._dataset_dir is None or not self.show_pdf_panel_var.get():
            return

        image_id = str(rec.get("image_id") or "")
        source_filename = str(rec.get("source_filename") or image_id)
        self._source_load_gen += 1
        gen = self._source_load_gen

        self._source_zoom = 1.0
        self._source_pan_x = 0.0
        self._source_pan_y = 0.0
        self.pdf_title_label.configure(text=self._short_pdf_title(source_filename))

        cache_key = (str(self._source_input_dir or ""), image_id)
        if cache_key in self._source_page_cache:
            cached_ref = self._source_page_cache.pop(cache_key)
            self._source_page_cache[cache_key] = cached_ref
            self._on_source_pdf_loaded(gen, cached_ref, cache_key=None)
            return

        self.source_canvas.delete("all")
        self.source_canvas.create_text(
            max(80, self.source_canvas.winfo_width() // 2),
            max(80, self.source_canvas.winfo_height() // 2),
            text="Loading original drawing page...",
            fill="#AAAAAA",
            font=("Segoe UI", 11),
        )

        dataset_dir = self._dataset_dir
        source_root = self._source_input_dir

        def worker():
            ref = load_source_page_reference(
                image_id,
                dataset_dir,
                source_root=source_root,
                render_dpi=140,
                include_image=True,
            )
            self.after(0, lambda: self._on_source_pdf_loaded(gen, ref, cache_key=cache_key))

        threading.Thread(target=worker, daemon=True).start()

    def _on_source_pdf_loaded(
        self,
        gen: int,
        ref: dict[str, Any],
        *,
        cache_key: tuple[str, str] | None = None,
    ) -> None:
        if cache_key is not None and ref.get("status") == "ok" and ref.get("image") is not None:
            self._source_page_cache[cache_key] = ref
            while len(self._source_page_cache) > 16:
                self._source_page_cache.popitem(last=False)
        if gen != self._source_load_gen:
            return
        status = ref.get("status")
        if status != "ok" or ref.get("image") is None:
            self._source_pil_image = None
            self._source_crop_box = None
            self._source_file_path = ref.get("source_path")
            self.source_canvas.delete("all")
            msg = ref.get("error") or "Original PDF/drawing could not be displayed."
            self.source_canvas.create_text(
                max(80, self.source_canvas.winfo_width() // 2),
                max(80, self.source_canvas.winfo_height() // 2),
                text=msg,
                fill="#FBBF24",
                width=max(200, self.source_canvas.winfo_width() - 40),
                justify="center",
                font=("Segoe UI", 11),
            )
            self.pdf_info_label.configure(text=msg)
            self.btn_open_external_pdf.configure(state="disabled")
            return

        self._source_pil_image = ref["image"]
        self._source_img_size = self._source_pil_image.size
        self._source_crop_box = ref.get("crop_bbox_on_page")
        self._source_file_path = ref.get("source_path")
        self.btn_open_external_pdf.configure(state="normal")
        self.pdf_title_label.configure(
            text=self._short_pdf_title(
                str(ref.get("source_filename") or ""),
                int(ref.get("page_number") or 1),
            )
        )
        self.pdf_info_label.configure(
            text="Orange dashed box highlights where this crop came from on the original drawing."
        )
        self._render_source_canvas()

    def _on_open_external_pdf(self) -> None:
        if self._source_file_path is None or not self._source_file_path.is_file():
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(self._source_file_path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self._source_file_path)])
            else:
                subprocess.Popen(["xdg-open", str(self._source_file_path)])
        except OSError as exc:
            messagebox.showerror("Open Original Drawing", str(exc), parent=self)

    def _reset_source_zoom(self) -> None:
        self._source_zoom = 1.0
        self._source_pan_x = 0.0
        self._source_pan_y = 0.0
        self._render_source_canvas()

    def _adjust_source_zoom(self, factor: float) -> None:
        self._source_zoom = max(0.4, min(6.0, self._source_zoom * factor))
        self._render_source_canvas()

    def _on_source_wheel(self, event: Any) -> None:
        if getattr(event, "delta", 0) > 0:
            self._adjust_source_zoom(1.12)
        elif getattr(event, "delta", 0) < 0:
            self._adjust_source_zoom(0.89)

    def _on_source_pan_start(self, event: Any) -> None:
        self._source_pan_state = {
            "x": event.x,
            "y": event.y,
            "pan_x": self._source_pan_x,
            "pan_y": self._source_pan_y,
        }

    def _on_source_pan_drag(self, event: Any) -> None:
        if self._source_pan_state is None:
            return
        self._source_pan_x = self._source_pan_state["pan_x"] + (event.x - self._source_pan_state["x"])
        self._source_pan_y = self._source_pan_state["pan_y"] + (event.y - self._source_pan_state["y"])
        self._render_source_canvas()

    def _render_source_canvas(self) -> None:
        if self._source_pil_image is None:
            return
        self.source_canvas.delete("all")
        cw = max(80, int(self.source_canvas.winfo_width()))
        ch = max(80, int(self.source_canvas.winfo_height()))

        from PIL import Image, ImageTk

        img_w, img_h = self._source_img_size
        transform = compute_canvas_fit_transform(
            img_w,
            img_h,
            cw,
            ch,
            zoom=self._source_zoom,
            pan_x=self._source_pan_x,
            pan_y=self._source_pan_y,
        )
        self._source_transform = transform
        scale, off_x, off_y = transform
        disp_w = max(1, int(round(img_w * scale)))
        disp_h = max(1, int(round(img_h * scale)))

        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
        resized = self._source_pil_image.resize((disp_w, disp_h), resample)
        self._source_photo = ImageTk.PhotoImage(resized)
        self.source_canvas.create_image(off_x, off_y, image=self._source_photo, anchor="nw")

        if self._source_crop_box and len(self._source_crop_box) == 4:
            cx1, cy1, cx2, cy2 = image_bbox_to_canvas(self._source_crop_box, transform)
            self.source_canvas.create_rectangle(
                cx1,
                cy1,
                cx2,
                cy2,
                outline=ORANGE,
                width=3,
                dash=(7, 4),
            )
            self.source_canvas.create_rectangle(
                cx1,
                max(2, cy1 - 18),
                cx1 + 82,
                max(20, cy1),
                fill=ORANGE,
                outline=ORANGE,
            )
            self.source_canvas.create_text(
                cx1 + 5,
                max(11, cy1 - 9),
                text="THIS CROP",
                fill="#111111",
                anchor="w",
                font=("Segoe UI", 8, "bold"),
            )

    # ================================================================ crop canvas & clickable dim tags
    def _active_dimension_target(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        task = str(rec.get("task") or "")
        target = rec.get("target") or {}
        if task == "orthographic_sheet":
            views = target.get("views") or []
            if 0 <= self._selected_view_idx < len(views):
                return views[self._selected_view_idx]
            return None
        if task in {"section", "detail"}:
            return target
        return None

    def _reset_zoom(self) -> None:
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._render_canvas_image()

    def _adjust_zoom(self, factor: float) -> None:
        self._zoom = max(0.35, min(6.0, self._zoom * factor))
        self._render_canvas_image()

    def _on_canvas_wheel(self, event: Any) -> None:
        if getattr(event, "delta", 0) > 0:
            self._adjust_zoom(1.12)
        elif getattr(event, "delta", 0) < 0:
            self._adjust_zoom(0.89)

    def _on_pan_start(self, event: Any) -> None:
        self._pan_state = {"x": event.x, "y": event.y, "pan_x": self._pan_x, "pan_y": self._pan_y}

    def _on_pan_drag(self, event: Any) -> None:
        if self._pan_state is None:
            return
        self._pan_x = self._pan_state["pan_x"] + (event.x - self._pan_state["x"])
        self._pan_y = self._pan_state["pan_y"] + (event.y - self._pan_state["y"])
        self._render_canvas_image()

    def _canvas_to_crop_pt(self, cx: float, cy: float) -> tuple[float, float]:
        scale, off_x, off_y = self._canvas_transform
        if scale <= 0:
            return 0.0, 0.0
        img_w, img_h = self._canvas_img_size
        x = max(0.0, min(float(img_w), (float(cx) - off_x) / scale))
        y = max(0.0, min(float(img_h), (float(cy) - off_y) / scale))
        return round(x, 2), round(y, 2)

    def _crop_to_canvas_pt(self, x: float, y: float) -> tuple[float, float]:
        scale, off_x, off_y = self._canvas_transform
        return float(x) * scale + off_x, float(y) * scale + off_y

    def _active_source_view_id(self, rec: dict[str, Any]) -> str | None:
        if rec.get("task") == "orthographic_sheet":
            views = (rec.get("target") or {}).get("views") or []
            if 0 <= self._selected_view_idx < len(views):
                return str(views[self._selected_view_idx].get("view_id") or "")
        views_v2 = rec.get("views") or []
        return str(views_v2[0].get("view_id") or "view-01") if views_v2 else "view-01"

    def _next_geometry_id(self, rec: dict[str, Any]) -> str:
        existing = {str(g.get("entity_id") or "") for g in (rec.get("geometry") or []) if isinstance(g, dict)}
        idx = len(existing) + 1
        while f"GEO_{idx:03d}" in existing:
            idx += 1
        return f"GEO_{idx:03d}"

    def _update_canvas_cursor(self) -> None:
        mode = self.workspace_mode_var.get()
        if mode == "Views":
            if self.canvas_mode_var.get() == "Draw New Box":
                self.canvas.configure(cursor="crosshair")
                return
        elif mode == "Geometry":
            if self.geo_tool_var.get() not in {"Select / Edit", "Select / Move"}:
                self.canvas.configure(cursor="crosshair")
                return
        elif mode == "Measurements":
            if self.meas_tool_var.get() in {"Link Geometry", "Draw Dim Box"}:
                self.canvas.configure(cursor="crosshair")
                return
        self.canvas.configure(cursor="arrow")

    def _snap_crop_pt(
        self,
        raw_crop_pt: tuple[float, float],
        rec: dict[str, Any],
        coord_ctx: dict[str, Any],
        *,
        anchor_pt: tuple[float, float] | None = None,
        allow_ortho: bool = True,
        exclude_entity_id: str | None = None,
    ) -> dict[str, Any]:
        scale = max(0.2, float(self._canvas_transform[0] or 1.0))
        snap_rad_crop = max(4.0, min(16.0, 10.0 / scale))
        return resolve_snapped_crop_point(
            raw_crop_pt[0],
            raw_crop_pt[1],
            geometry_entities=rec.get("geometry") or [],
            coord_ctx=coord_ctx,
            pil_image=self._pil_image,
            anchor_pt=anchor_pt,
            snap_enabled=bool(self.snap_enabled_var.get()),
            ortho_enabled=bool(allow_ortho and self.ortho_enabled_var.get()),
            snap_radius_crop=snap_rad_crop,
            exclude_entity_id=exclude_entity_id,
        )

    def _draw_snap_reticle(self, snap_res: dict[str, Any] | None) -> None:
        self.canvas.delete("snap_preview")
        if not snap_res or snap_res.get("snap_kind") in (None, "none"):
            return
        pt = snap_res.get("point")
        if not pt or len(pt) < 2:
            return
        cx, cy = self._crop_to_canvas_pt(pt[0], pt[1])
        kind = str(snap_res.get("snap_kind") or "")
        color = "#22D3EE" if kind in {"vertex", "corner", "midpoint", "quadrant", "center"} else (
            "#4ADE80" if kind == "ink" else "#FBBF24"
        )
        if kind == "center":
            self.canvas.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, outline=color, width=2, tags=("snap_preview",))
        else:
            self.canvas.create_rectangle(cx - 5, cy - 5, cx + 5, cy + 5, outline=color, width=2, tags=("snap_preview",))
        self.canvas.create_line(cx - 9, cy, cx + 9, cy, fill=color, width=1, tags=("snap_preview",))
        self.canvas.create_line(cx, cy - 9, cx, cy + 9, fill=color, width=1, tags=("snap_preview",))
        lbl = str(snap_res.get("label") or "")
        if lbl:
            self.canvas.create_text(
                cx + 10, cy - 10, text=lbl, fill=color, anchor="sw",
                font=("Segoe UI", 8, "bold"), tags=("snap_preview",),
            )

    def _run_detect_view_geometry(self, rec: dict[str, Any]) -> None:
        if self._pil_image is None:
            self._set_footer_status("No drawing image loaded for geometry detection.", "#FBBF24")
            return
        coord_ctx = extract_coordinate_context(rec)
        view_id = self._active_source_view_id(rec)
        if rec.get("task") == "orthographic_sheet":
            views = (rec.get("target") or {}).get("views") or []
            if 0 <= self._selected_view_idx < len(views):
                v = views[self._selected_view_idx]
                bbox_crop = v.get("bbox_2d") or [0, 0, self._canvas_img_size[0], self._canvas_img_size[1]]
                view_id = str(v.get("view_id") or view_id)
            else:
                bbox_crop = [0, 0, self._canvas_img_size[0], self._canvas_img_size[1]]
        else:
            bbox_crop = [0, 0, self._canvas_img_size[0], self._canvas_img_size[1]]

        res = detect_view_geometry_candidates(
            self._pil_image,
            bbox_crop,
            view_id=view_id,
            coord_ctx=coord_ctx,
            ocr_tokens=self._active_tokens,
            existing_geometry=rec.get("geometry") or [],
        )
        if res.get("status") != "ok":
            self._set_footer_status(str(res.get("message") or "Geometry detection unavailable."), "#FBBF24")
            return
        entities = res.get("entities") or []
        if not entities:
            self._set_footer_status(f"No strong straight edges or circles detected in {view_id}.", "#FBBF24")
            return

        self._push_undo_state()
        rec.setdefault("geometry", []).extend(entities)
        self._selected_geo_id = str(entities[0].get("entity_id") or "")
        self.geo_tool_var.set("Select / Edit")
        self._rebuild_mode_palette()
        self._update_canvas_cursor()
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status(str(res.get("message") or ""), "#67E8F9")

    def _verify_suggested_geometry(self, rec: dict[str, Any]) -> None:
        geoms = rec.get("geometry") or []
        targets = [g for g in geoms if str(g.get("verification_status") or "") in {"suggested", "detected"}]
        if not targets:
            self._set_footer_status("No suggested geometry entities waiting for confirmation.", "#93C5FD")
            return
        self._push_undo_state()
        for g in targets:
            g["verification_status"] = "reviewed"
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status(f"Promoted {len(targets)} suggested primitive(s) to reviewed.", "#6EE7B7")

    def _clear_suggested_geometry(self, rec: dict[str, Any]) -> None:
        geoms = rec.get("geometry") or []
        kept = [g for g in geoms if str(g.get("verification_status") or "") not in {"suggested", "detected"}]
        removed_ids = {
            str(g.get("entity_id") or "")
            for g in geoms
            if str(g.get("verification_status") or "") in {"suggested", "detected"}
        }
        if not removed_ids:
            self._set_footer_status("No suggested geometry entities to clear.", "#93C5FD")
            return
        self._push_undo_state()
        rec["geometry"] = kept
        for d in rec.get("dimensions") or []:
            if d.get("target_geometry_id") in removed_ids:
                d["target_geometry_id"] = None
                d["association_status"] = "unresolved"
        if self._selected_geo_id in removed_ids:
            self._selected_geo_id = None
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status(f"Cleared {len(removed_ids)} unverified suggested primitive(s).", "#93C5FD")

    def _render_canvas_image(self) -> None:
        self.canvas.delete("all")
        cw = max(80, int(self.canvas.winfo_width()))
        ch = max(80, int(self.canvas.winfo_height()))

        if self._pil_image is None:
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text="Image unavailable",
                fill="#AAAAAA",
                font=("Segoe UI", 13),
            )
            return

        from PIL import Image, ImageTk

        img_w, img_h = self._canvas_img_size
        transform = compute_canvas_fit_transform(
            img_w,
            img_h,
            cw,
            ch,
            zoom=self._zoom,
            pan_x=self._pan_x,
            pan_y=self._pan_y,
        )
        self._canvas_transform = transform
        scale, off_x, off_y = transform
        disp_w = max(1, int(round(img_w * scale)))
        disp_h = max(1, int(round(img_h * scale)))

        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
        resized = self._pil_image.resize((disp_w, disp_h), resample)
        self._canvas_photo = ImageTk.PhotoImage(resized)
        self.canvas.create_image(off_x, off_y, image=self._canvas_photo, anchor="nw", tags=("bg",))
        self._redraw_overlays()

    def _redraw_overlays(self) -> None:
        self.canvas.delete("overlay")
        self._dim_tag_hit_boxes = []
        rec = self._current_record()
        if rec is None:
            return
        coord_ctx = extract_coordinate_context(rec)
        scale, _, _ = self._canvas_transform

        # 1. Orthographic view bounding boxes
        if rec.get("task") == "orthographic_sheet" and self.show_boxes_var.get():
            views = rec.get("target", {}).get("views") or []
            for idx, view in enumerate(views):
                bbox = view.get("bbox_2d")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                cx1, cy1, cx2, cy2 = image_bbox_to_canvas(bbox, self._canvas_transform)
                color = VIEW_COLORS[idx % len(VIEW_COLORS)]
                is_selected = idx == self._selected_view_idx and self.workspace_mode_var.get() == "Views"
                width = 3 if is_selected else 2

                self.canvas.create_rectangle(
                    cx1, cy1, cx2, cy2, outline=color, width=width, tags=("overlay",)
                )
                label_text = f"{view.get('view_id', f'view-{idx+1:02d}')} · {view.get('role', 'unknown')}"
                self.canvas.create_rectangle(
                    cx1,
                    max(2, cy1 - 20),
                    cx1 + max(90, len(label_text) * 7 + 12),
                    max(22, cy1),
                    fill=color,
                    outline=color,
                    tags=("overlay",),
                )
                self.canvas.create_text(
                    cx1 + 6,
                    max(12, cy1 - 10),
                    text=label_text,
                    fill="#111111",
                    anchor="w",
                    font=("Segoe UI", 9, "bold"),
                    tags=("overlay",),
                )

                if is_selected:
                    mx, my = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
                    for hx, hy in (
                        (cx1, cy1), (cx2, cy1), (cx1, cy2), (cx2, cy2),
                        (mx, cy1), (mx, cy2), (cx1, my), (cx2, my),
                    ):
                        self.canvas.create_rectangle(
                            hx - 4, hy - 4, hx + 4, hy + 4,
                            fill="#FFFFFF", outline=color, width=2, tags=("overlay",),
                        )

        # 2. Geometric primitive annotations (Schema v2.0 canonical page coords -> crop -> canvas)
        if self.show_geometry_var.get():
            for ent in rec.get("geometry") or []:
                if not isinstance(ent, dict):
                    continue
                eid = str(ent.get("entity_id") or "")
                is_sel_geo = eid == self._selected_geo_id
                vstat = str(ent.get("verification_status") or "reviewed")
                is_suggested = vstat in {"suggested", "detected"}
                style = LINE_ROLE_STYLE.get(str(ent.get("line_role") or "unknown"), LINE_ROLE_STYLE["unknown"])
                color = ORANGE if is_sel_geo else ("#22D3EE" if is_suggested else style["color"])
                lwidth = 3 if is_sel_geo else style["width"]
                dash = () if is_sel_geo else ((5, 3) if is_suggested else style["dash"])

                crop_ent = geometry_to_crop_space(ent, coord_ctx)
                coords = crop_ent.get("coordinates") or {}
                params = crop_ent.get("parameters") or {}
                ptype = str(crop_ent.get("primitive_type") or "")

                try:
                    if ptype == "line":
                        sx, sy = self._crop_to_canvas_pt(*coords["start"])
                        ex, ey = self._crop_to_canvas_pt(*coords["end"])
                        kw = {"dash": dash} if dash else {}
                        self.canvas.create_line(sx, sy, ex, ey, fill=color, width=lwidth, tags=("overlay",), **kw)
                    elif ptype == "circle":
                        cx, cy = self._crop_to_canvas_pt(*coords["center"])
                        rc = float(params.get("radius", 10.0)) * scale
                        kw = {"dash": dash} if dash else {}
                        self.canvas.create_oval(cx - rc, cy - rc, cx + rc, cy + rc, outline=color, width=lwidth, tags=("overlay",), **kw)
                        self.canvas.create_oval(cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5, fill=color, outline=color, tags=("overlay",))
                    elif ptype == "arc":
                        cx, cy = self._crop_to_canvas_pt(*coords["center"])
                        rc = float(params.get("radius", 10.0)) * scale
                        a0 = float(params.get("start_angle_deg", 0.0))
                        a1 = float(params.get("end_angle_deg", 90.0))
                        extent = (a1 - a0) % 360.0
                        if extent < 1.0:
                            extent = 90.0
                        kw = {"dash": dash} if dash else {}
                        self.canvas.create_arc(
                            cx - rc, cy - rc, cx + rc, cy + rc,
                            start=-a0, extent=-extent, style="arc",
                            outline=color, width=lwidth, tags=("overlay",), **kw
                        )
                    elif ptype == "rectangle":
                        x1, y1 = self._crop_to_canvas_pt(*coords["p1"])
                        x2, y2 = self._crop_to_canvas_pt(*coords["p2"])
                        kw = {"dash": dash} if dash else {}
                        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=lwidth, tags=("overlay",), **kw)
                    elif ptype == "ellipse":
                        cx, cy = self._crop_to_canvas_pt(*coords["center"])
                        rx = float(params.get("rx", 10.0)) * scale
                        ry = float(params.get("ry", 10.0)) * scale
                        kw = {"dash": dash} if dash else {}
                        self.canvas.create_oval(cx - rx, cy - ry, cx + rx, cy + ry, outline=color, width=lwidth, tags=("overlay",), **kw)
                    elif ptype == "polyline":
                        pts = [self._crop_to_canvas_pt(p[0], p[1]) for p in (coords.get("points") or []) if len(p) >= 2]
                        if params.get("closed") and len(pts) >= 3:
                            pts.append(pts[0])
                        if len(pts) >= 2:
                            flat = [c for pt in pts for c in pt]
                            kw = {"dash": dash} if dash else {}
                            self.canvas.create_line(*flat, fill=color, width=lwidth, tags=("overlay",), **kw)
                            for px, py in pts:
                                self.canvas.create_rectangle(px - 2.5, py - 2.5, px + 2.5, py + 2.5, fill=color, outline="#111111", tags=("overlay",))

                    if is_sel_geo:
                        for h in get_geometry_handles(ent, coord_ctx):
                            hx, hy = self._crop_to_canvas_pt(h["x"], h["y"])
                            if h["kind"] == "center":
                                self.canvas.create_oval(hx - 4.5, hy - 4.5, hx + 4.5, hy + 4.5, fill="#FFFFFF", outline=ORANGE, width=2, tags=("overlay",))
                            else:
                                self.canvas.create_rectangle(hx - 4.5, hy - 4.5, hx + 4.5, hy + 4.5, fill="#FFFFFF", outline=ORANGE, width=2, tags=("overlay",))

                    anchor = geometry_anchor_crop_point(ent, coord_ctx)
                    if anchor:
                        ax, ay = self._crop_to_canvas_pt(*anchor)
                        tag_lbl = f"{eid}?" if is_suggested else eid
                        self.canvas.create_text(
                            ax + 8, ay - 8, text=tag_lbl, fill=color, anchor="w",
                            font=("Segoe UI", 8, "bold"), tags=("overlay",),
                        )
                except (KeyError, TypeError, ValueError):
                    continue

        # 2b. Leader lines for verified / selected dimension-to-geometry associations
        geo_by_id = {str(g.get("entity_id") or ""): g for g in (rec.get("geometry") or []) if isinstance(g, dict)}
        for dim in rec.get("dimensions") or []:
            if not isinstance(dim, dict):
                continue
            tgid = dim.get("target_geometry_id")
            bbox_page = dim.get("bbox")
            if not tgid or not bbox_page:
                continue
            tid = tgid[0] if isinstance(tgid, list) else str(tgid)
            target_geo = geo_by_id.get(tid)
            crop_dbox = page_to_crop_bbox(bbox_page, coord_ctx)
            anchor = geometry_anchor_crop_point(target_geo, coord_ctx) if target_geo else None
            if crop_dbox and anchor:
                dx = (crop_dbox[0] + crop_dbox[2]) / 2.0
                dy = (crop_dbox[1] + crop_dbox[3]) / 2.0
                cdx, cdy = self._crop_to_canvas_pt(dx, dy)
                cax, cay = self._crop_to_canvas_pt(*anchor)
                assoc = str(dim.get("association_status") or "unresolved")
                lcol = "#22C55E" if assoc == "verified" else "#FBBF24"
                self.canvas.create_line(cdx, cdy, cax, cay, fill=lcol, width=1.5, dash=(4, 3), tags=("overlay",))

        # 3. Clickable OCR / PDF dimension callout tags on the crop image
        if self.show_dim_tags_var.get() and self._active_tokens:
            active_target = self._active_dimension_target(rec)
            active_dims = (
                set(str(d) for d in (active_target.get("dimensions") or []))
                if active_target is not None
                else set()
            )
            all_view_dims: set[str] = set()
            if rec.get("task") == "orthographic_sheet":
                for v in rec.get("target", {}).get("views") or []:
                    for d in v.get("dimensions") or []:
                        all_view_dims.add(str(d))
            else:
                all_view_dims = set(active_dims)

            for tok in self._active_tokens:
                tb = tok.get("bbox_2d")
                text = str(tok.get("text") or "").strip()
                if not tb or len(tb) != 4 or not text:
                    continue
                tx1, ty1, tx2, ty2 = image_bbox_to_canvas(tb, self._canvas_transform)
                in_active = text in active_dims
                in_other = (not in_active) and (text in all_view_dims)

                outline = "#22C55E" if in_active else ("#38BDF8" if in_other else "#F59E0B")
                pill_bg = "#14532D" if in_active else ("#0C4A6E" if in_other else "#78350F")
                prefix = "✓ " if in_active else ("• " if in_other else "+ ")
                pill_label = f"{prefix}{text}"

                self.canvas.create_rectangle(
                    tx1, ty1, tx2, ty2, outline=outline, width=1, dash=(3, 2), tags=("overlay",)
                )
                px1 = tx1
                py2 = max(18.0, ty1 - 2.0)
                py1 = py2 - 16.0
                px2 = px1 + max(36.0, len(pill_label) * 7.2 + 10.0)
                self.canvas.create_rectangle(
                    px1, py1, px2, py2,
                    fill=pill_bg, outline=outline, width=1, tags=("overlay",),
                )
                self.canvas.create_text(
                    px1 + 5,
                    (py1 + py2) / 2.0,
                    text=pill_label,
                    fill="#FFFFFF",
                    anchor="w",
                    font=("Segoe UI", 8, "bold"),
                    tags=("overlay",),
                )
                self._dim_tag_hit_boxes.append(((px1, py1, px2, py2), tok))
                self._dim_tag_hit_boxes.append(((tx1, ty1, tx2, ty2), tok))

    def _hit_test_dim_tag(self, x: float, y: float) -> dict[str, Any] | None:
        if not self.show_dim_tags_var.get():
            return None
        for (x1, y1, x2, y2), tok in reversed(self._dim_tag_hit_boxes):
            if x1 <= x <= x2 and y1 <= y <= y2:
                return tok
        return None

    def _toggle_dimension_token(self, tok: dict[str, Any]) -> None:
        rec = self._current_record()
        if rec is None:
            return
        dim_text = str(tok.get("text") or "").strip()
        if not dim_text:
            return
        active_target = self._active_dimension_target(rec)
        if active_target is None:
            return

        self._push_undo_state()
        dims = [str(d) for d in (active_target.get("dimensions") or [])]
        coord_ctx = extract_coordinate_context(rec)
        view_id = active_target.get("view_id") if rec.get("task") == "orthographic_sheet" else "view-01"
        struct_dims = rec.setdefault("dimensions", [])

        if dim_text in dims:
            dims = [d for d in dims if d != dim_text]
            rec["dimensions"] = [d for d in struct_dims if str(d.get("raw_text") or "") != dim_text]
            action = f"Removed '{dim_text}'"
        else:
            dims.append(dim_text)
            if not any(str(d.get("raw_text") or "") == dim_text for d in struct_dims):
                did = f"DIM_{len(struct_dims) + 1:03d}"
                new_d = parse_structured_dimension(
                    dim_text,
                    dimension_id=did,
                    dimension_type=tok.get("kind"),
                    bbox=tok.get("bbox_2d"),
                    bbox_is_page_coords=False,
                    coord_ctx=coord_ctx,
                    source_view_id=view_id,
                    association_status="unresolved",
                    evidence="canvas_tag_click",
                    verification_status="reviewed",
                )
                struct_dims.append(new_d)
                self._selected_dim_id = did
            action = f"Added '{dim_text}'"
        active_target["dimensions"] = dims
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status(action, "#6EE7B7")

    def _finish_polyline(self, *, closed: bool) -> None:
        rec = self._current_record()
        min_pts = 3 if closed else 2
        if rec is None or len(self._poly_points_crop) < min_pts:
            self._set_footer_status(f"Polyline needs at least {min_pts} vertices.", "#FBBF24")
            return
        self._push_undo_state()
        coord_ctx = extract_coordinate_context(rec)
        eid = self._next_geometry_id(rec)
        ent = make_geometry_entity(
            eid,
            "polyline",
            {"points": list(self._poly_points_crop)},
            parameters={"closed": closed},
            source_view_id=self._active_source_view_id(rec),
            line_role=self.active_line_role_var.get(),
            semantic_class="outer_profile" if closed else "unspecified",
            verification_status="reviewed",
            in_page_coords=False,
            coord_ctx=coord_ctx,
        )
        rec.setdefault("geometry", []).append(ent)
        self._selected_geo_id = eid
        self._poly_points_crop = []
        self.canvas.delete("draw_preview")
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status(f"Added {'closed ' if closed else ''}polyline {eid}.", "#6EE7B7")

    def _on_canvas_double_click(self, _event: Any) -> None:
        if self.workspace_mode_var.get() == "Geometry" and self.geo_tool_var.get() == "Polyline":
            if len(self._poly_points_crop) >= 2:
                self._finish_polyline(closed=False)
                return
        self._reset_zoom()

    def _on_canvas_hover(self, event: Any) -> None:
        mode = self.workspace_mode_var.get()
        if mode != "Geometry":
            self.canvas.delete("snap_preview")
        if mode in {"Views", "Measurements"} and self._hit_test_dim_tag(event.x, event.y) is not None:
            self.canvas.configure(cursor="hand2")
            return
        if mode == "Geometry":
            rec = self._current_record()
            tool = self.geo_tool_var.get()
            if rec is None:
                self.canvas.configure(cursor="arrow")
                return
            coord_ctx = extract_coordinate_context(rec)
            raw_pt = self._canvas_to_crop_pt(event.x, event.y)
            if tool in {"Select / Edit", "Select / Move"}:
                self.canvas.delete("snap_preview")
                if self._selected_geo_id:
                    sel_ent = next(
                        (g for g in (rec.get("geometry") or []) if str(g.get("entity_id") or "") == self._selected_geo_id),
                        None,
                    )
                    if sel_ent and hit_test_geometry_handle(raw_pt[0], raw_pt[1], sel_ent, coord_ctx, tol_px=10.0):
                        self.canvas.configure(cursor="hand2")
                        return
                for ent in reversed(rec.get("geometry") or []):
                    if hit_test_geometry_entity(raw_pt[0], raw_pt[1], ent, coord_ctx, tol_px=9.0):
                        self.canvas.configure(cursor="fleur")
                        return
                self.canvas.configure(cursor="arrow")
                return

            self.canvas.configure(cursor="crosshair")
            anchor = tuple(self._poly_points_crop[-1]) if (tool == "Polyline" and self._poly_points_crop) else (
                tuple(self._arc_points_crop[0]) if (tool == "Arc" and self._arc_points_crop) else None
            )
            snap_res = self._snap_crop_pt(
                raw_pt, rec, coord_ctx, anchor_pt=anchor, allow_ortho=(tool in {"Line", "Polyline"})
            )
            self._snap_preview = snap_res
            self._draw_snap_reticle(snap_res)
            if tool == "Polyline" and self._poly_points_crop:
                self.canvas.delete("draw_preview")
                pts = [self._crop_to_canvas_pt(p[0], p[1]) for p in self._poly_points_crop]
                for px, py in pts:
                    self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=ORANGE, outline=ORANGE, tags=("draw_preview",))
                if len(pts) >= 2:
                    self.canvas.create_line(*[c for p in pts for c in p], fill=ORANGE, width=2, tags=("draw_preview",))
                sx, sy = self._crop_to_canvas_pt(*snap_res["point"])
                lx, ly = pts[-1]
                self.canvas.create_line(lx, ly, sx, sy, fill=ORANGE, width=2, dash=(4, 3), tags=("draw_preview",))
            return
        if mode == "Measurements" and self.meas_tool_var.get() in {"Link Geometry", "Draw Dim Box"}:
            self.canvas.configure(cursor="crosshair")
            return
        if mode == "Views" and self.canvas_mode_var.get() == "Draw New Box":
            self.canvas.configure(cursor="crosshair")
            return
        rec = self._current_record()
        if rec is None or mode != "Views" or rec.get("task") != "orthographic_sheet" or not self.show_boxes_var.get():
            self.canvas.configure(cursor="arrow")
            return
        views = rec.get("target", {}).get("views") or []
        if 0 <= self._selected_view_idx < len(views):
            cbox = image_bbox_to_canvas(views[self._selected_view_idx]["bbox_2d"], self._canvas_transform)
            hit = hit_test_bbox_handle(event.x, event.y, cbox)
            cursor_map = {
                "nw": "top_left_corner",
                "se": "bottom_right_corner",
                "ne": "top_right_corner",
                "sw": "bottom_left_corner",
                "n": "sb_v_double_arrow",
                "s": "sb_v_double_arrow",
                "e": "sb_h_double_arrow",
                "w": "sb_h_double_arrow",
                "move": "fleur",
            }
            if hit in cursor_map:
                self.canvas.configure(cursor=cursor_map[hit])
                return
        self.canvas.configure(cursor="arrow")

    def _on_canvas_press(self, event: Any) -> None:
        self._close_overlays_popover()
        rec = self._current_record()
        if rec is None:
            return
        mode = self.workspace_mode_var.get()
        coord_ctx = extract_coordinate_context(rec)
        crop_pt = self._canvas_to_crop_pt(event.x, event.y)

        # ---- Mode A: GEOMETRY ----
        if mode == "Geometry":
            tool = self.geo_tool_var.get()
            if tool in {"Select / Edit", "Select / Move"}:
                geoms = rec.get("geometry") or []
                if self._selected_geo_id:
                    sel_ent = next((g for g in geoms if str(g.get("entity_id") or "") == self._selected_geo_id), None)
                    if sel_ent is not None:
                        h = hit_test_geometry_handle(crop_pt[0], crop_pt[1], sel_ent, coord_ctx, tol_px=10.0)
                        if h is not None:
                            self._push_undo_state()
                            self._drag_state = {
                                "kind": "edit_geo_handle",
                                "entity_id": self._selected_geo_id,
                                "handle_id": h["id"],
                                "anchor": get_handle_ortho_anchor(sel_ent, h["id"], coord_ctx),
                                "moved": False,
                            }
                            return
                for ent in reversed(geoms):
                    if hit_test_geometry_entity(crop_pt[0], crop_pt[1], ent, coord_ctx, tol_px=9.0):
                        self._push_undo_state()
                        self._selected_geo_id = str(ent.get("entity_id") or "")
                        self._drag_state = {
                            "kind": "move_geo",
                            "entity_id": self._selected_geo_id,
                            "last_crop": crop_pt,
                            "moved": False,
                        }
                        self._redraw_overlays()
                        self._build_structured_form()
                        return
                self._selected_geo_id = None
                self._redraw_overlays()
                self._build_structured_form()
                return

            if tool == "Polyline":
                anchor = tuple(self._poly_points_crop[-1]) if self._poly_points_crop else None
                snap_res = self._snap_crop_pt(crop_pt, rec, coord_ctx, anchor_pt=anchor, allow_ortho=True)
                pt = snap_res["point"]
                if (
                    len(self._poly_points_crop) >= 3
                    and math.hypot(pt[0] - self._poly_points_crop[0][0], pt[1] - self._poly_points_crop[0][1]) <= 9.0
                ):
                    self._finish_polyline(closed=True)
                    return
                self._poly_points_crop.append([pt[0], pt[1]])
                self.canvas.delete("draw_preview")
                pts = [self._crop_to_canvas_pt(p[0], p[1]) for p in self._poly_points_crop]
                for px, py in pts:
                    self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=ORANGE, outline=ORANGE, tags=("draw_preview",))
                if len(pts) >= 2:
                    self.canvas.create_line(*[c for p in pts for c in p], fill=ORANGE, width=2, dash=(4, 3), tags=("draw_preview",))
                snap_tag = f" [{snap_res['label']}]" if snap_res.get("label") else ""
                self._set_footer_status(
                    f"Polyline vertex {len(self._poly_points_crop)} placed{snap_tag}. Click start point or 'Close Poly'/'Finish'.",
                    "#93C5FD",
                )
                return

            if tool == "Arc":
                anchor = tuple(self._arc_points_crop[0]) if self._arc_points_crop else None
                snap_res = self._snap_crop_pt(crop_pt, rec, coord_ctx, anchor_pt=anchor, allow_ortho=False)
                pt = snap_res["point"]
                self._arc_points_crop.append([pt[0], pt[1]])
                if len(self._arc_points_crop) == 1:
                    self._set_footer_status("Arc (1/3): Center set. Click radius start point.", "#93C5FD")
                    return
                if len(self._arc_points_crop) == 2:
                    self._set_footer_status("Arc (2/3): Radius/start angle set. Click arc end direction.", "#93C5FD")
                    return
                if len(self._arc_points_crop) >= 3:
                    c_pt, s_pt, e_pt = self._arc_points_crop[:3]
                    self._arc_points_crop = []
                    radius = round(math.hypot(s_pt[0] - c_pt[0], s_pt[1] - c_pt[1]), 2)
                    if radius >= 2.0:
                        a0 = round(math.degrees(math.atan2(s_pt[1] - c_pt[1], s_pt[0] - c_pt[0])) % 360.0, 1)
                        a1 = round(math.degrees(math.atan2(e_pt[1] - c_pt[1], e_pt[0] - c_pt[0])) % 360.0, 1)
                        if abs(a1 - a0) < 1.0:
                            a1 = (a0 + 90.0) % 360.0
                        self._push_undo_state()
                        eid = self._next_geometry_id(rec)
                        ent = make_geometry_entity(
                            eid,
                            "arc",
                            {"center": c_pt},
                            parameters={"radius": radius, "start_angle_deg": a0, "end_angle_deg": a1},
                            source_view_id=self._active_source_view_id(rec),
                            line_role=self.active_line_role_var.get(),
                            semantic_class="fillet",
                            verification_status="reviewed",
                            in_page_coords=False,
                            coord_ctx=coord_ctx,
                        )
                        rec.setdefault("geometry", []).append(ent)
                        self._selected_geo_id = eid
                        self._mark_dirty(True)
                        self._redraw_overlays()
                        self._build_structured_form()
                        self._refresh_raw_json_box()
                        self._set_footer_status(f"Added Arc {eid} (r={radius}).", "#6EE7B7")
                    return

            # Line / Circle / Rectangle / Ellipse drag-creation (snap start point!)
            snap_res = self._snap_crop_pt(crop_pt, rec, coord_ctx, anchor_pt=None, allow_ortho=False)
            start_pt = tuple(snap_res["point"])
            self._drag_state = {
                "kind": f"draw_geo_{tool.lower()}",
                "start_canvas": self._crop_to_canvas_pt(start_pt[0], start_pt[1]),
                "start_crop": start_pt,
                "end_crop": start_pt,
            }
            return

        # ---- Mode B: MEASUREMENTS ----
        if mode == "Measurements":
            mtool = self.meas_tool_var.get()
            if mtool == "Link Geometry":
                if not self._selected_dim_id:
                    self._set_footer_status("Select a dimension on the right first, then click a geometry entity.", "#FBBF24")
                    return
                for ent in reversed(rec.get("geometry") or []):
                    if hit_test_geometry_entity(crop_pt[0], crop_pt[1], ent, coord_ctx, tol_px=10.0):
                        gid = str(ent.get("entity_id") or "")
                        for dim in rec.get("dimensions") or []:
                            if str(dim.get("dimension_id") or "") == self._selected_dim_id:
                                self._push_undo_state()
                                dim["target_geometry_id"] = gid
                                dim["association_status"] = "verified"
                                dim["verification_status"] = "reviewed"
                                self.meas_tool_var.set("Select / Toggle")
                                self._update_canvas_cursor()
                                self._mark_dirty(True)
                                self._redraw_overlays()
                                self._build_structured_form()
                                self._refresh_raw_json_box()
                                self._set_footer_status(f"Linked {self._selected_dim_id} -> {gid}.", "#6EE7B7")
                                return
                self._set_footer_status("No geometry entity hit near click. Switch to Geometry mode to draw it first.", "#FBBF24")
                return
            if mtool == "Draw Dim Box":
                self._drag_state = {"kind": "draw_dim_box", "start_x": event.x, "start_y": event.y}
                return
            clicked_tok = self._hit_test_dim_tag(event.x, event.y)
            if clicked_tok is not None:
                self._toggle_dimension_token(clicked_tok)
                return
            return

        # ---- VIEWS / RELATIONSHIPS ----
        if mode == "Views" and self.canvas_mode_var.get() != "Draw New Box":
            clicked_tok = self._hit_test_dim_tag(event.x, event.y)
            if clicked_tok is not None:
                self._toggle_dimension_token(clicked_tok)
                return

        if rec.get("task") != "orthographic_sheet":
            return
        views = rec.get("target", {}).get("views") or []

        if mode == "Views" and self.canvas_mode_var.get() == "Draw New Box":
            self._drag_state = {
                "kind": "draw",
                "start_x": event.x,
                "start_y": event.y,
                "curr_x": event.x,
                "curr_y": event.y,
            }
            return

        ordered_indices = (
            [self._selected_view_idx] + [i for i in range(len(views)) if i != self._selected_view_idx]
            if 0 <= self._selected_view_idx < len(views)
            else list(range(len(views)))
        )
        for idx in ordered_indices:
            cbox = image_bbox_to_canvas(views[idx]["bbox_2d"], self._canvas_transform)
            hit = hit_test_bbox_handle(event.x, event.y, cbox)
            if hit is not None:
                if idx != self._selected_view_idx:
                    self._selected_view_idx = idx
                    self._build_structured_form()
                    self._redraw_overlays()
                self._push_undo_state()
                self._drag_state = {
                    "kind": "edit",
                    "view_idx": idx,
                    "handle": hit,
                    "orig_cbox": cbox,
                    "start_x": event.x,
                    "start_y": event.y,
                    "moved": False,
                }
                return

    def _on_canvas_drag(self, event: Any) -> None:
        if self._drag_state is None:
            return
        rec = self._current_record()
        if rec is None:
            return
        kind = self._drag_state["kind"]

        if kind == "edit_geo_handle":
            coord_ctx = extract_coordinate_context(rec)
            raw_pt = self._canvas_to_crop_pt(event.x, event.y)
            snap_res = self._snap_crop_pt(
                raw_pt,
                rec,
                coord_ctx,
                anchor_pt=self._drag_state.get("anchor"),
                allow_ortho=self._drag_state.get("anchor") is not None,
                exclude_entity_id=self._drag_state.get("entity_id"),
            )
            pt = snap_res["point"]
            self._drag_state["moved"] = True
            for ent in rec.get("geometry") or []:
                if str(ent.get("entity_id") or "") == self._drag_state["entity_id"]:
                    apply_geometry_handle_move(ent, self._drag_state["handle_id"], pt[0], pt[1], coord_ctx)
                    if str(ent.get("verification_status") or "") in {"suggested", "detected"}:
                        ent["verification_status"] = "reviewed"
                    break
            self._mark_dirty(True)
            self._redraw_overlays()
            self._draw_snap_reticle(snap_res)
            return

        if kind == "move_geo":
            cur_crop = self._canvas_to_crop_pt(event.x, event.y)
            lx, ly = self._drag_state["last_crop"]
            dx, dy = cur_crop[0] - lx, cur_crop[1] - ly
            if not self._drag_state["moved"] and abs(dx) < 1.5 and abs(dy) < 1.5:
                return
            self._drag_state["moved"] = True
            self._drag_state["last_crop"] = cur_crop
            for ent in rec.get("geometry") or []:
                if str(ent.get("entity_id") or "") == self._drag_state["entity_id"]:
                    move_geometry_entity(ent, dx, dy)
                    break
            self._mark_dirty(True)
            self._redraw_overlays()
            return

        if kind.startswith("draw_geo_"):
            coord_ctx = extract_coordinate_context(rec)
            sx_crop, sy_crop = self._drag_state["start_crop"]
            raw_pt = self._canvas_to_crop_pt(event.x, event.y)
            snap_res = self._snap_crop_pt(
                raw_pt,
                rec,
                coord_ctx,
                anchor_pt=(sx_crop, sy_crop),
                allow_ortho=(kind == "draw_geo_line"),
            )
            ex_crop, ey_crop = snap_res["point"]
            self._drag_state["end_crop"] = (ex_crop, ey_crop)
            sx, sy = self._crop_to_canvas_pt(sx_crop, sy_crop)
            ex, ey = self._crop_to_canvas_pt(ex_crop, ey_crop)
            self.canvas.delete("draw_preview")
            if kind == "draw_geo_line":
                self.canvas.create_line(sx, sy, ex, ey, fill=ORANGE, width=2, dash=(4, 3), tags=("draw_preview",))
            elif kind in {"draw_geo_circle", "draw_geo_ellipse"}:
                r = max(4.0, math.hypot(ex - sx, ey - sy))
                if kind == "draw_geo_circle":
                    self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, outline=ORANGE, width=2, dash=(4, 3), tags=("draw_preview",))
                else:
                    rx = max(4.0, abs(ex - sx))
                    ry = max(4.0, abs(ey - sy))
                    self.canvas.create_oval(sx - rx, sy - ry, sx + rx, sy + ry, outline=ORANGE, width=2, dash=(4, 3), tags=("draw_preview",))
            else:
                self.canvas.create_rectangle(sx, sy, ex, ey, outline=ORANGE, width=2, dash=(4, 3), tags=("draw_preview",))
            self._draw_snap_reticle(snap_res)
            return

        if kind in {"draw", "draw_dim_box"}:
            self._drag_state["curr_x"] = event.x
            self._drag_state["curr_y"] = event.y
            self.canvas.delete("draw_preview")
            self.canvas.create_rectangle(
                self._drag_state["start_x"],
                self._drag_state["start_y"],
                event.x,
                event.y,
                outline=ORANGE,
                width=2,
                dash=(5, 4),
                tags=("draw_preview",),
            )
            return

        dx = event.x - self._drag_state["start_x"]
        dy = event.y - self._drag_state["start_y"]
        if not self._drag_state.get("moved"):
            if abs(dx) < 4 and abs(dy) < 4:
                return
            self._drag_state["moved"] = True
        x1, y1, x2, y2 = self._drag_state["orig_cbox"]
        handle = self._drag_state["handle"]
        min_px = 10.0

        if handle == "move":
            nx1, ny1, nx2, ny2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
        else:
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
            if "w" in handle:
                nx1 = min(x2 - min_px, x1 + dx)
            if "e" in handle:
                nx2 = max(x1 + min_px, x2 + dx)
            if "n" in handle:
                ny1 = min(y2 - min_px, y1 + dy)
            if "s" in handle:
                ny2 = max(y1 + min_px, y2 + dy)

        img_w, img_h = self._canvas_img_size
        new_bbox = canvas_bbox_to_image((nx1, ny1, nx2, ny2), self._canvas_transform, img_w, img_h)
        views = rec.get("target", {}).get("views") or []
        v_idx = self._drag_state["view_idx"]
        if 0 <= v_idx < len(views):
            views[v_idx]["bbox_2d"] = new_bbox
            coord_ctx = extract_coordinate_context(rec)
            for v2 in rec.get("views") or []:
                if v2.get("view_id") == views[v_idx].get("view_id"):
                    v2["bbox_crop_2d"] = list(new_bbox)
                    v2["bbox"] = {
                        "x1": int(round(new_bbox[0] + coord_ctx["crop_x"])),
                        "y1": int(round(new_bbox[1] + coord_ctx["crop_y"])),
                        "x2": int(round(new_bbox[2] + coord_ctx["crop_x"])),
                        "y2": int(round(new_bbox[3] + coord_ctx["crop_y"])),
                    }
                    break
            self._mark_dirty(True)
            self._redraw_overlays()
            if hasattr(self, "_active_bbox_label") and self._active_bbox_label.winfo_exists():
                self._active_bbox_label.configure(text=f"bbox_2d: {new_bbox}")

    def _on_canvas_release(self, event: Any) -> None:
        if self._drag_state is None:
            return
        state = self._drag_state
        self._drag_state = None
        self.canvas.delete("draw_preview")
        self.canvas.delete("snap_preview")
        rec = self._current_record()
        if rec is None:
            return
        coord_ctx = extract_coordinate_context(rec)
        kind = state["kind"]

        if kind in {"move_geo", "edit_geo_handle"}:
            if state.get("moved"):
                self._build_structured_form()
                self._refresh_raw_json_box()
                if kind == "edit_geo_handle":
                    self._set_footer_status(f"Updated {state['entity_id']} handle '{state['handle_id']}'.", "#6EE7B7")
            return

        if kind.startswith("draw_geo_"):
            sx, sy = state["start_crop"]
            ex, ey = state.get("end_crop") or self._canvas_to_crop_pt(event.x, event.y)
            if math.hypot(ex - sx, ey - sy) < 3.0:
                return
            ptype = kind.replace("draw_geo_", "")
            self._push_undo_state()
            eid = self._next_geometry_id(rec)
            coords: dict[str, Any] = {}
            params: dict[str, Any] = {}
            if ptype == "line":
                coords = {"start": [sx, sy], "end": [ex, ey]}
            elif ptype == "circle":
                coords = {"center": [sx, sy]}
                params = {"radius": round(math.hypot(ex - sx, ey - sy), 2)}
            elif ptype == "rectangle":
                coords = {"p1": [min(sx, ex), min(sy, ey)], "p2": [max(sx, ex), max(sy, ey)]}
            elif ptype == "ellipse":
                coords = {"center": [sx, sy]}
                params = {"rx": round(max(2.0, abs(ex - sx)), 2), "ry": round(max(2.0, abs(ey - sy)), 2), "rotation_deg": 0.0}
            ent = make_geometry_entity(
                eid,
                ptype,
                coords,
                parameters=params,
                source_view_id=self._active_source_view_id(rec),
                line_role=self.active_line_role_var.get(),
                semantic_class="unspecified",
                verification_status="reviewed",
                in_page_coords=False,
                coord_ctx=coord_ctx,
            )
            rec.setdefault("geometry", []).append(ent)
            self._selected_geo_id = eid
            self._mark_dirty(True)
            self._redraw_overlays()
            self._build_structured_form()
            self._refresh_raw_json_box()
            self._set_footer_status(f"Added {ptype} {eid} (canonical page coords).", "#6EE7B7")
            return

        if kind == "draw_dim_box":
            sx, sy = state["start_x"], state["start_y"]
            ex, ey = event.x, event.y
            if abs(ex - sx) < 8 or abs(ey - sy) < 8:
                return
            img_w, img_h = self._canvas_img_size
            bbox = canvas_bbox_to_image((sx, sy, ex, ey), self._canvas_transform, img_w, img_h)
            dlg_text = ctk.CTkInputDialog(text="Enter written dimension / callout text (e.g. Ø20 THRU):", title="Add Spatially Grounded Dimension")
            raw_val = (dlg_text.get_input() or "").strip()
            if not raw_val:
                return
            self._push_undo_state()
            did = f"DIM_{len(rec.get('dimensions') or []) + 1:03d}"
            dim_obj = parse_structured_dimension(
                raw_val,
                dimension_id=did,
                bbox=bbox,
                bbox_is_page_coords=False,
                coord_ctx=coord_ctx,
                source_view_id=self._active_source_view_id(rec),
                association_status="unresolved",
                evidence="manual_dim_box",
                verification_status="reviewed",
            )
            rec.setdefault("dimensions", []).append(dim_obj)
            active_t = self._active_dimension_target(rec)
            if active_t is not None and raw_val not in (active_t.get("dimensions") or []):
                active_t.setdefault("dimensions", []).append(raw_val)
            self._selected_dim_id = did
            self.meas_tool_var.set("Select / Toggle")
            self._update_canvas_cursor()
            self._mark_dirty(True)
            self._redraw_overlays()
            self._build_structured_form()
            self._refresh_raw_json_box()
            self._set_footer_status(f"Added dimension {did} ('{raw_val}').", "#6EE7B7")
            return

        if kind == "draw":
            sx, sy = state["start_x"], state["start_y"]
            ex, ey = event.x, event.y
            if abs(ex - sx) < 12 or abs(ey - sy) < 12:
                self.canvas_mode_var.set("Select / Resize")
                self._update_canvas_cursor()
                return
            self._push_undo_state()
            img_w, img_h = self._canvas_img_size
            bbox = canvas_bbox_to_image((sx, sy, ex, ey), self._canvas_transform, img_w, img_h)
            views = rec.setdefault("target", {}).setdefault("views", [])
            next_num = len(views) + 1
            existing_ids = {str(v.get("view_id") or "") for v in views}
            while f"view-{next_num:02d}" in existing_ids:
                next_num += 1
            new_vid = f"view-{next_num:02d}"
            views.append({
                "view_id": new_vid,
                "role": "unknown",
                "suggested_role": "unknown",
                "bbox_2d": bbox,
                "dimensions": [],
                "sketch_entities": [],
            })
            pbox = crop_to_page_bbox(bbox, coord_ctx)
            rec.setdefault("views", []).append({
                "view_id": new_vid,
                "view_type": "orthographic",
                "view_role": "unknown",
                "suggested_role": "unknown",
                "role_status": "unresolved",
                "bbox": {"x1": pbox[0], "y1": pbox[1], "x2": pbox[2], "y2": pbox[3]} if pbox else {},
                "bbox_crop_2d": list(bbox),
                "verification_status": "unverified",
            })
            self._selected_view_idx = len(views) - 1
            self.canvas_mode_var.set("Select / Resize")
            self._update_canvas_cursor()
            self._mark_dirty(True)
            self._redraw_overlays()
            self._build_structured_form()
            self._refresh_raw_json_box()
        elif kind == "edit" and state.get("moved"):
            self._build_structured_form()
            self._refresh_raw_json_box()

    # ================================================================ structured task form
    def _on_editor_tab_changed(self, tab_name: str) -> None:
        if tab_name == "Raw JSON":
            self._refresh_raw_json_box()
            self.structured_scroll.grid_remove()
            self.raw_json_frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
        else:
            self.raw_json_frame.grid_remove()
            self.structured_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
            self._build_structured_form()

    def _refresh_raw_json_box(self) -> None:
        rec = self._current_record()
        self.raw_json_box.delete("1.0", "end")
        if rec is None:
            return
        clean = {k: v for k, v in rec.items() if not str(k).startswith("_")}
        self.raw_json_box.insert("1.0", json.dumps(clean, indent=2, ensure_ascii=False))

    def _apply_raw_json_box(self) -> None:
        rec = self._current_record()
        if rec is None:
            return
        raw = self.raw_json_box.get("1.0", "end").strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            messagebox.showerror("Invalid JSON", f"Could not parse JSON:\n{exc}", parent=self)
            return
        if not isinstance(parsed, dict) or not isinstance(parsed.get("target"), dict):
            messagebox.showerror(
                "Invalid Record",
                "JSON must be an object containing a valid 'target' object.",
                parent=self,
            )
            return
        rec.clear()
        rec.update(parsed)
        self._selected_view_idx = 0
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._set_footer_status("Applied raw JSON edits.", "#93C5FD")

    def _on_right_scroll_configure(self, event: Any = None) -> None:
        width = getattr(event, "width", 0) or self.structured_scroll.winfo_width()
        if width < 140:
            return
        for entry in list(self._wrap_labels):
            lbl, pad = entry if isinstance(entry, tuple) else (entry, 48)
            target_wrap = max(140, int(width) - int(pad))
            try:
                if lbl.winfo_exists():
                    lbl.configure(wraplength=target_wrap)
            except Exception:
                pass

    def _register_wrap_label(self, label: ctk.CTkLabel, pad: int = 48) -> ctk.CTkLabel:
        self._wrap_labels.append((label, pad))
        return label

    def _build_structured_form(self) -> None:
        self._wrap_labels = []
        for child in self.structured_scroll.winfo_children():
            child.destroy()

        rec = self._current_record()
        if rec is None:
            return
        mode = self.workspace_mode_var.get()
        task = str(rec.get("task") or "")
        target = rec.setdefault("target", {})

        if mode == "Geometry":
            self._build_geometry_inspector(rec)
        elif mode == "Measurements":
            self._build_measurements_inspector(rec, target)
        elif mode == "Relationships":
            self._build_relationships_inspector(rec)
        elif task == "orthographic_sheet":
            self._build_orthographic_form(rec, target)
        elif task == "section":
            self._build_section_form(rec, target)
        elif task == "detail":
            self._build_detail_form(rec, target)
        elif task == "isometric":
            self._build_isometric_form(rec, target)
        else:
            ctk.CTkLabel(
                self.structured_scroll,
                text=f"Unsupported task '{task}'. Edit via Raw JSON.",
            ).pack(anchor="w", padx=10, pady=10)
        self.after_idle(self._on_right_scroll_configure)

    def _build_editable_dimension_list(
        self,
        parent: ctk.CTkFrame,
        *,
        title: str,
        items: list[str],
        on_change: Callable[[list[str]], None],
    ) -> None:
        """Easy-to-understand dimension reviewer: click tags on image OR edit/delete inline here."""
        box = ctk.CTkFrame(parent, fg_color="#2B2B2B")
        box.pack(fill="x", padx=6, pady=6)

        hdr = ctk.CTkFrame(box, fg_color="transparent")
        hdr.pack(fill="x", padx=10, pady=(8, 2))
        title_lbl = ctk.CTkLabel(
            hdr,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=220,
        )
        title_lbl.pack(side="left", fill="x", expand=True)
        self._register_wrap_label(title_lbl, pad=125 if items else 48)
        if items:
            ctk.CTkButton(
                hdr,
                text="Clear All",
                width=70,
                height=22,
                fg_color="#4B1D1D",
                hover_color="#7F1D1D",
                font=ctk.CTkFont(size=11),
                command=lambda: on_change([]),
            ).pack(side="right")

        tip_lbl = ctk.CTkLabel(
            box,
            text=(
                "Tip: Click green/amber tags on the drawing, fix misread text inline below, "
                "or click a CAD symbol button to toggle Ø, R, M, °, ±, CBORE, CSK, C, ↧."
            ),
            text_color="#A8A8A8",
            font=ctk.CTkFont(size=11),
            wraplength=300,
            anchor="w",
            justify="left",
        )
        tip_lbl.pack(fill="x", anchor="w", padx=10, pady=(0, 6))
        self._register_wrap_label(tip_lbl)

        row_handlers: list[tuple[ctk.StringVar, Callable[[], None]]] = []
        new_var = ctk.StringVar()
        new_entry_ref: list[Any] = []

        sym_bar = ctk.CTkFrame(box, fg_color="#232323")
        sym_bar.pack(fill="x", padx=10, pady=(0, 6))
        for col_i in range(5):
            sym_bar.grid_columnconfigure(col_i, weight=1)

        def apply_quick_symbol(symbol: str) -> None:
            idx = self._focused_dim_idx
            if idx is not None and 0 <= idx < len(row_handlers):
                target_var, commit_fn = row_handlers[idx]
                updated_text = toggle_symbol_on_dimension_text(target_var.get(), symbol)
                target_var.set(updated_text)
                commit_fn()
                return
            updated_new = toggle_symbol_on_dimension_text(new_var.get(), symbol)
            new_var.set(updated_new)
            if new_entry_ref:
                try:
                    new_entry_ref[0].focus_set()
                    new_entry_ref[0].icursor("end")
                except Exception:
                    pass

        for s_idx, sym in enumerate(CAD_QUICK_SYMBOLS):
            r_i, c_i = divmod(s_idx, 5)
            ctk.CTkButton(
                sym_bar,
                text=sym,
                height=24,
                fg_color="#333333",
                hover_color="#4B5563",
                font=ctk.CTkFont(size=11, weight="bold"),
                command=lambda s=sym: apply_quick_symbol(s),
            ).grid(row=r_i, column=c_i, sticky="ew", padx=2, pady=2)

        if not items:
            empty_lbl = ctk.CTkLabel(
                box,
                text="No dimensions assigned yet — click amber tags on drawing or add below.",
                text_color="#9CA3AF",
                font=ctk.CTkFont(size=11),
                wraplength=300,
                anchor="w",
                justify="left",
            )
            empty_lbl.pack(fill="x", anchor="w", padx=10, pady=(0, 6))
            self._register_wrap_label(empty_lbl)
        else:
            for idx, val in enumerate(items):
                row = ctk.CTkFrame(box, fg_color="transparent")
                row.pack(fill="x", padx=10, pady=2)
                row.grid_columnconfigure(0, weight=1)
                dim_var = ctk.StringVar(value=val)
                entry = ctk.CTkEntry(row, textvariable=dim_var, height=28)
                entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))

                def commit_edit(_event=None, i=idx, var=dim_var):
                    new_val = " ".join(var.get().strip().split())
                    updated = list(items)
                    if not new_val:
                        del updated[i]
                        if self._focused_dim_idx == i:
                            self._focused_dim_idx = None
                    elif updated[i] == new_val:
                        return
                    else:
                        updated[i] = new_val
                    on_change(updated)

                def on_row_focus(_event=None, i=idx):
                    self._focused_dim_idx = i

                row_handlers.append((dim_var, commit_edit))
                entry.bind("<FocusIn>", on_row_focus)
                entry.bind("<Return>", commit_edit)
                entry.bind("<FocusOut>", commit_edit)

                def remove_at(i=idx):
                    if self._focused_dim_idx == i:
                        self._focused_dim_idx = None
                    updated = list(items)
                    del updated[i]
                    on_change(updated)

                ctk.CTkButton(
                    row,
                    text="✕",
                    width=30,
                    height=28,
                    fg_color="#3F3F46",
                    hover_color="#991B1B",
                    command=remove_at,
                ).grid(row=0, column=1)

        add_row = ctk.CTkFrame(box, fg_color="transparent")
        add_row.pack(fill="x", padx=10, pady=(6, 8))
        add_row.grid_columnconfigure(0, weight=1)
        new_entry = ctk.CTkEntry(
            add_row,
            textvariable=new_var,
            placeholder_text="Add missed dimension (e.g. Ø12, 50)...",
            height=28,
        )
        new_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        new_entry_ref.append(new_entry)
        new_entry.bind("<FocusIn>", lambda _e: setattr(self, "_focused_dim_idx", -1))

        def add_manual(_event=None):
            tags = parse_tag_input(new_var.get())
            if not tags:
                return
            updated = list(items)
            for t in tags:
                if t not in updated:
                    updated.append(t)
            new_var.set("")
            on_change(updated)

        new_entry.bind("<Return>", add_manual)
        ctk.CTkButton(
            add_row,
            text="+ Add",
            width=60,
            height=28,
            fg_color="#3A3A3A",
            command=add_manual,
        ).grid(row=0, column=1)

    def _build_chip_list_editor(
        self,
        parent: ctk.CTkFrame,
        *,
        title: str,
        subtitle: str,
        items: list[str],
        placeholder: str,
        on_change: Callable[[list[str]], None],
        preset_tags: tuple[str, ...] = (),
        evidence: dict[str, str] | None = None,
    ) -> None:
        box = ctk.CTkFrame(parent, fg_color="#2B2B2B")
        box.pack(fill="x", padx=6, pady=6)

        chip_title = ctk.CTkLabel(
            box,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        chip_title.pack(fill="x", anchor="w", padx=10, pady=(8, 0))
        self._register_wrap_label(chip_title, pad=48)
        if subtitle:
            sub_lbl = ctk.CTkLabel(
                box,
                text=subtitle,
                text_color="#A8A8A8",
                font=ctk.CTkFont(size=11),
                wraplength=300,
                anchor="w",
                justify="left",
            )
            sub_lbl.pack(fill="x", anchor="w", padx=10, pady=(2, 6))
            self._register_wrap_label(sub_lbl)

        preset_set = set(preset_tags)
        active_set = set(items)

        if preset_tags:
            preset_wrap = ctk.CTkFrame(box, fg_color="transparent")
            preset_wrap.pack(fill="x", padx=10, pady=(0, 6))
            preset_wrap.grid_columnconfigure(0, weight=1)
            preset_wrap.grid_columnconfigure(1, weight=1)
            for idx, tag in enumerate(preset_tags):
                row_i, col_i = divmod(idx, 2)
                is_on = tag in active_set

                def toggle_tag(tag_name=tag):
                    updated = list(items)
                    if tag_name in updated:
                        updated.remove(tag_name)
                    else:
                        updated.append(tag_name)
                    on_change(updated)

                ctk.CTkButton(
                    preset_wrap,
                    text=f"✓ {tag}" if is_on else f"+ {tag}",
                    height=26,
                    fg_color="#1E40AF" if is_on else "#333333",
                    hover_color="#1D4ED8" if is_on else "#444444",
                    font=ctk.CTkFont(size=11, weight="bold" if is_on else "normal"),
                    anchor="w",
                    command=toggle_tag,
                ).grid(row=row_i, column=col_i, sticky="ew", padx=2, pady=2)

            if evidence:
                matched_ev = [
                    f"{tag} ({evidence[tag]})"
                    for tag in items
                    if evidence.get(tag)
                ]
                if matched_ev:
                    ev_lbl = ctk.CTkLabel(
                        box,
                        text="Detected evidence: " + " · ".join(matched_ev),
                        text_color="#7DD3FC",
                        font=ctk.CTkFont(size=11),
                        wraplength=300,
                        anchor="w",
                        justify="left",
                    )
                    ev_lbl.pack(fill="x", anchor="w", padx=10, pady=(0, 6))
                    self._register_wrap_label(ev_lbl)

            custom_items = [x for x in items if x not in preset_set]
            if custom_items:
                ctk.CTkLabel(
                    box,
                    text="Custom tags:",
                    text_color="#9CA3AF",
                    font=ctk.CTkFont(size=11),
                    anchor="w",
                ).pack(fill="x", anchor="w", padx=10, pady=(2, 2))
                chips_wrap = ctk.CTkFrame(box, fg_color="transparent")
                chips_wrap.pack(fill="x", padx=10, pady=(0, 4))
                chips_wrap.grid_columnconfigure(0, weight=1)
                chips_wrap.grid_columnconfigure(1, weight=1)
                for idx, val in enumerate(custom_items):
                    row_i, col_i = divmod(idx, 2)

                    def remove_item(target_val=val):
                        on_change([x for x in items if x != target_val])

                    ctk.CTkButton(
                        chips_wrap,
                        text=f"{val}  ✕",
                        height=26,
                        fg_color="#3F3F46",
                        hover_color="#991B1B",
                        font=ctk.CTkFont(size=11),
                        command=remove_item,
                    ).grid(row=row_i, column=col_i, sticky="ew", padx=2, pady=2)
        else:
            chips_wrap = ctk.CTkFrame(box, fg_color="transparent")
            chips_wrap.pack(fill="x", padx=10, pady=(2, 6))
            if not items:
                ctk.CTkLabel(chips_wrap, text="(none added yet)", text_color="#888888", anchor="w").pack(anchor="w")
            else:
                chips_wrap.grid_columnconfigure(0, weight=1)
                chips_wrap.grid_columnconfigure(1, weight=1)
                for idx, val in enumerate(items):
                    row_i, col_i = divmod(idx, 2)

                    def remove_item(target_val=val):
                        on_change([x for x in items if x != target_val])

                    ctk.CTkButton(
                        chips_wrap,
                        text=f"{val}  ✕",
                        height=26,
                        fg_color="#3F3F46",
                        hover_color="#991B1B",
                        font=ctk.CTkFont(size=11),
                        command=remove_item,
                    ).grid(row=row_i, column=col_i, sticky="ew", padx=2, pady=2)

        entry_row = ctk.CTkFrame(box, fg_color="transparent")
        entry_row.pack(fill="x", padx=10, pady=(4, 8))
        entry_row.grid_columnconfigure(0, weight=1)
        entry_var = ctk.StringVar()
        entry = ctk.CTkEntry(entry_row, textvariable=entry_var, placeholder_text=placeholder, height=28)
        entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        def add_from_entry(_event=None):
            new_tags = parse_tag_input(entry_var.get())
            if not new_tags:
                return
            updated = list(items)
            for tag in new_tags:
                if tag not in updated:
                    updated.append(tag)
            entry_var.set("")
            on_change(updated)

        entry.bind("<Return>", add_from_entry)
        ctk.CTkButton(
            entry_row,
            text="+ Add",
            width=60,
            height=28,
            fg_color="#3A3A3A",
            command=add_from_entry,
        ).grid(row=0, column=1)

    def _build_geometry_inspector(self, rec: dict[str, Any]) -> None:
        """Mode A Inspector: inspect/edit primitive geometry coordinates, line_role, class, and status."""
        geoms: list[dict[str, Any]] = rec.setdefault("geometry", [])
        coord_ctx = extract_coordinate_context(rec)
        sugg_cnt = sum(1 for g in geoms if str(g.get("verification_status") or "") in {"suggested", "detected"})
        ver_cnt = sum(1 for g in geoms if str(g.get("verification_status") or "") in {"reviewed", "verified"})
        hdr_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        hdr_card.pack(fill="x", padx=6, pady=(4, 6))
        geo_title = ctk.CTkLabel(
            hdr_card,
            text=f"Geometric Primitives ({len(geoms)}) · Canonical Page Coords",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        geo_title.pack(fill="x", anchor="w", padx=10, pady=(8, 2))
        self._register_wrap_label(geo_title, pad=48)
        hint = ctk.CTkLabel(
            hdr_card,
            text=(
                f"Suggested: {sugg_cnt} · Reviewed/Verified: {ver_cnt}. "
                "Use Tool & Assist dropdowns above canvas, or drag endpoint/radius handles in Select / Edit."
            ),
            text_color="#A8A8A8",
            font=ctk.CTkFont(size=11),
            wraplength=280,
            anchor="w",
            justify="left",
        )
        hint.pack(fill="x", anchor="w", padx=10, pady=(0, 6))
        self._register_wrap_label(hint, pad=48)

        assist_bar = ctk.CTkFrame(hdr_card, fg_color="transparent")
        assist_bar.pack(fill="x", padx=10, pady=(0, 8))
        ctk.CTkButton(
            assist_bar,
            text="Detect View Geom",
            height=24,
            width=126,
            fg_color="#1E3A8A",
            hover_color="#1D4ED8",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: self._run_detect_view_geometry(rec),
        ).pack(side="left", padx=(0, 4))
        if sugg_cnt > 0:
            ctk.CTkButton(
                assist_bar,
                text=f"Verify ({sugg_cnt})",
                height=24,
                width=82,
                fg_color="#1F7A3E",
                font=ctk.CTkFont(size=11, weight="bold"),
                command=lambda: self._verify_suggested_geometry(rec),
            ).pack(side="left", padx=(0, 4))
            ctk.CTkButton(
                assist_bar,
                text="Clear Sug",
                height=24,
                width=74,
                fg_color="#7F1D1D",
                font=ctk.CTkFont(size=11),
                command=lambda: self._clear_suggested_geometry(rec),
            ).pack(side="left")

        if not geoms:
            empty_geo = ctk.CTkLabel(
                self.structured_scroll,
                text="No geometric primitives yet — click 'Detect View Geom' above or pick a CAD Tool.",
                text_color="#9CA3AF",
                anchor="w",
                justify="left",
                wraplength=280,
            )
            empty_geo.pack(fill="x", anchor="w", padx=14, pady=10)
            self._register_wrap_label(empty_geo, pad=48)
            return

        if not self._selected_geo_id or not any(str(g.get("entity_id") or "") == self._selected_geo_id for g in geoms):
            self._selected_geo_id = str(geoms[0].get("entity_id") or "")

        for ent in geoms:
            eid = str(ent.get("entity_id") or "")
            is_sel = eid == self._selected_geo_id
            ptype = str(ent.get("primitive_type") or "")
            lrole = str(ent.get("line_role") or "unknown")
            vstat = str(ent.get("verification_status") or "reviewed")
            ctk.CTkButton(
                self.structured_scroll,
                text=f"{eid} · {ptype} ({lrole}) [{vstat}]",
                anchor="w",
                fg_color="#1E3A5F" if is_sel else "#343434",
                border_color=ORANGE if is_sel else "#444444",
                border_width=2 if is_sel else 1,
                command=lambda gid=eid: self._select_geometry_entity(gid),
            ).pack(fill="x", padx=6, pady=2)

        active = next((g for g in geoms if str(g.get("entity_id") or "") == self._selected_geo_id), None)
        if active is None:
            return

        edit_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        edit_card.pack(fill="x", padx=6, pady=6)
        top_r = ctk.CTkFrame(edit_card, fg_color="transparent")
        top_r.pack(fill="x", padx=10, pady=(8, 4))
        edit_hdr = ctk.CTkLabel(
            top_r,
            text=f"Editing {active.get('entity_id')} ({active.get('primitive_type')})",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=200,
        )
        edit_hdr.pack(side="left", fill="x", expand=True)
        self._register_wrap_label(edit_hdr, pad=125)

        def delete_geo():
            eid = str(active.get("entity_id") or "")
            if not messagebox.askyesno("Delete Geometry", f"Delete geometry entity '{eid}'?", parent=self):
                return
            self._push_undo_state()
            rec["geometry"] = [g for g in geoms if str(g.get("entity_id") or "") != eid]
            for d in rec.get("dimensions") or []:
                if d.get("target_geometry_id") == eid:
                    d["target_geometry_id"] = None
                    d["association_status"] = "unresolved"
            self._selected_geo_id = None
            self._mark_dirty(True)
            self._redraw_overlays()
            self._build_structured_form()
            self._refresh_raw_json_box()

        ctk.CTkButton(
            top_r, text="Delete", width=66, height=24, fg_color="#7F1D1D", hover_color="#991B1B", command=delete_geo
        ).pack(side="right")

        form_grid = ctk.CTkFrame(edit_card, fg_color="transparent")
        form_grid.pack(fill="x", padx=10, pady=4)
        form_grid.grid_columnconfigure(1, weight=1)

        view_ids = [str(v.get("view_id") or "") for v in (rec.get("views") or []) if v.get("view_id")] or ["view-01"]
        sv_var = ctk.StringVar(value=str(active.get("source_view_id") or view_ids[0]))
        ctk.CTkLabel(form_grid, text="View ID:").grid(row=0, column=0, sticky="w", pady=3)
        ctk.CTkOptionMenu(
            form_grid,
            values=view_ids,
            variable=sv_var,
            command=lambda val: self._mutate_geo_field(active, "source_view_id", val),
        ).grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=3)

        lr_var = ctk.StringVar(value=str(active.get("line_role") or "visible"))
        ctk.CTkLabel(form_grid, text="Line Role:").grid(row=1, column=0, sticky="w", pady=3)
        ctk.CTkOptionMenu(
            form_grid,
            values=sorted(VALID_LINE_ROLES),
            variable=lr_var,
            command=lambda val: self._mutate_geo_field(active, "line_role", val),
        ).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=3)

        sc_var = ctk.StringVar(value=str(active.get("semantic_class") or "unspecified"))
        ctk.CTkLabel(form_grid, text="Class:").grid(row=2, column=0, sticky="w", pady=3)
        ctk.CTkEntry(form_grid, textvariable=sc_var, height=26).grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=3)

        vs_var = ctk.StringVar(value=str(active.get("verification_status") or "reviewed"))
        ctk.CTkLabel(form_grid, text="Status:").grid(row=3, column=0, sticky="w", pady=3)
        ctk.CTkOptionMenu(
            form_grid,
            values=["detected", "suggested", "reviewed", "verified", "unresolved"],
            variable=vs_var,
            command=lambda val: self._mutate_geo_field(active, "verification_status", val),
        ).grid(row=3, column=1, sticky="ew", padx=(6, 0), pady=3)

        coords_var = ctk.StringVar(value=json.dumps({"coordinates": active.get("coordinates"), "parameters": active.get("parameters")}))
        ctk.CTkLabel(edit_card, text="Page Coords / Params (JSON):", anchor="w").pack(fill="x", padx=10, pady=(4, 2))
        ctk.CTkEntry(edit_card, textvariable=coords_var, font=ctk.CTkFont(family="Consolas", size=11)).pack(fill="x", padx=10, pady=(0, 4))

        notes_var = ctk.StringVar(value=str(active.get("notes") or ""))
        ctk.CTkEntry(edit_card, textvariable=notes_var, placeholder_text="Optional engineering note...").pack(fill="x", padx=10, pady=(0, 6))

        def apply_geo_edits():
            try:
                parsed = json.loads(coords_var.get())
                if not isinstance(parsed.get("coordinates"), dict):
                    raise ValueError("'coordinates' must be a JSON object.")
            except Exception as exc:
                messagebox.showerror("Invalid Geometry Coordinates", str(exc), parent=self)
                return
            self._push_undo_state()
            active["semantic_class"] = sc_var.get().strip() or "unspecified"
            active["notes"] = notes_var.get().strip()
            active["coordinates"] = parsed["coordinates"]
            if isinstance(parsed.get("parameters"), dict):
                active["parameters"] = parsed["parameters"]
            self._mark_dirty(True)
            self._redraw_overlays()
            self._build_structured_form()
            self._refresh_raw_json_box()
            self._set_footer_status(f"Updated {active.get('entity_id')} coordinates ({coord_ctx['canonical_space']}).", "#6EE7B7")

        ctk.CTkButton(edit_card, text="Apply Coords & Notes", fg_color="#1F7A3E", command=apply_geo_edits).pack(anchor="e", padx=10, pady=(0, 8))

    def _select_geometry_entity(self, gid: str) -> None:
        self._selected_geo_id = gid
        self._redraw_overlays()
        self._build_structured_form()

    def _mutate_geo_field(self, active: dict[str, Any], key: str, value: Any) -> None:
        self._push_undo_state()
        active[key] = value
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()

    def _build_measurements_inspector(self, rec: dict[str, Any], target: dict[str, Any]) -> None:
        """Mode B Inspector: structured dimensions, geometry associations, and suggested vs verified features."""
        dims: list[dict[str, Any]] = rec.setdefault("dimensions", [])
        geoms: list[dict[str, Any]] = rec.get("geometry") or []
        geo_ids = [str(g.get("entity_id") or "") for g in geoms if isinstance(g, dict) and g.get("entity_id")]

        box = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        box.pack(fill="x", padx=6, pady=(4, 6))
        dims_title = ctk.CTkLabel(
            box,
            text=f"Structured Dimensions ({len(dims)})",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        dims_title.pack(fill="x", anchor="w", padx=10, pady=(8, 2))
        self._register_wrap_label(dims_title, pad=48)
        hint = ctk.CTkLabel(
            box,
            text="Dimensions are spatially grounded in canonical page coordinates. Link a dimension to drawn geometry or mark unresolved.",
            text_color="#A8A8A8",
            font=ctk.CTkFont(size=11),
            wraplength=280,
            anchor="w",
            justify="left",
        )
        hint.pack(fill="x", anchor="w", padx=10, pady=(0, 6))
        self._register_wrap_label(hint, pad=48)

        if not dims:
            empty_dim = ctk.CTkLabel(
                box,
                text="No structured dimensions yet. Click green/amber tags or draw a dim box.",
                text_color="#9CA3AF",
                anchor="w",
                justify="left",
                wraplength=280,
            )
            empty_dim.pack(fill="x", anchor="w", padx=10, pady=(0, 8))
            self._register_wrap_label(empty_dim, pad=48)
        else:
            if not self._selected_dim_id or not any(str(d.get("dimension_id") or "") == self._selected_dim_id for d in dims):
                self._selected_dim_id = str(dims[0].get("dimension_id") or "")
            for dim in dims:
                did = str(dim.get("dimension_id") or "")
                is_sel = did == self._selected_dim_id
                assoc = str(dim.get("association_status") or "unresolved")
                tgt_g = dim.get("target_geometry_id") or "—"
                ctk.CTkButton(
                    box,
                    text=f"{did}: {dim.get('raw_text')} [{dim.get('dimension_type')}] -> {tgt_g} ({assoc})",
                    anchor="w",
                    fg_color="#1E3A5F" if is_sel else "#343434",
                    border_color=ORANGE if is_sel else "#444444",
                    border_width=2 if is_sel else 1,
                    command=lambda d_id=did: self._select_dim_record(d_id),
                ).pack(fill="x", padx=10, pady=2)

            active_dim = next((d for d in dims if str(d.get("dimension_id") or "") == self._selected_dim_id), None)
            if active_dim is not None:
                det = ctk.CTkFrame(box, fg_color="#232323")
                det.pack(fill="x", padx=10, pady=(6, 8))
                det.grid_columnconfigure(1, weight=1)
                ctk.CTkLabel(det, text=f"Editing {active_dim.get('dimension_id')}", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, sticky="w", padx=8, pady=6)
                dim_act_row = ctk.CTkFrame(det, fg_color="transparent")
                dim_act_row.grid(row=0, column=1, sticky="e", padx=8, pady=6)

                def delete_active_dim(target_d=active_dim):
                    did_del = str(target_d.get("dimension_id") or "")
                    if not messagebox.askyesno("Delete Dimension", f"Delete structured dimension '{did_del}'?", parent=self):
                        return
                    self._push_undo_state()
                    rec["dimensions"] = [d for d in dims if str(d.get("dimension_id") or "") != did_del]
                    sync_legacy_target_from_v2(rec)
                    self._selected_dim_id = None
                    self._mark_dirty(True)
                    self._redraw_overlays()
                    self._build_structured_form()
                    self._refresh_raw_json_box()

                ctk.CTkButton(
                    dim_act_row,
                    text="Delete",
                    width=56,
                    height=24,
                    fg_color="#7F1D1D",
                    hover_color="#991B1B",
                    command=delete_active_dim,
                ).pack(side="right", padx=(4, 0))
                ctk.CTkButton(
                    dim_act_row,
                    text="Pick on Canvas",
                    width=100,
                    height=24,
                    fg_color="#1E40AF",
                    command=self._start_canvas_dim_link,
                ).pack(side="right")

                raw_var = ctk.StringVar(value=str(active_dim.get("raw_text") or ""))
                ctk.CTkLabel(det, text="Raw Text:").grid(row=1, column=0, sticky="w", padx=8, pady=2)
                ctk.CTkEntry(det, textvariable=raw_var, height=26).grid(row=1, column=1, sticky="ew", padx=8, pady=2)

                dt_var = ctk.StringVar(value=str(active_dim.get("dimension_type") or "unknown"))
                ctk.CTkLabel(det, text="Type:").grid(row=2, column=0, sticky="w", padx=8, pady=2)
                ctk.CTkOptionMenu(
                    det, values=sorted(VALID_DIMENSION_TYPES), variable=dt_var,
                    command=lambda val: self._mutate_dim_field(active_dim, "dimension_type", val),
                ).grid(row=2, column=1, sticky="ew", padx=8, pady=2)

                tg_opts = ["<none>"] + geo_ids
                cur_tg = str(active_dim.get("target_geometry_id") or "<none>")
                tg_var = ctk.StringVar(value=cur_tg if cur_tg in tg_opts else "<none>")
                ctk.CTkLabel(det, text="Target Geo:").grid(row=3, column=0, sticky="w", padx=8, pady=2)
                ctk.CTkOptionMenu(
                    det, values=tg_opts, variable=tg_var,
                    command=lambda val: self._mutate_dim_target_geo(active_dim, val),
                ).grid(row=3, column=1, sticky="ew", padx=8, pady=2)

                as_var = ctk.StringVar(value=str(active_dim.get("association_status") or "unresolved"))
                ctk.CTkLabel(det, text="Assoc Status:").grid(row=4, column=0, sticky="w", padx=8, pady=2)
                ctk.CTkOptionMenu(
                    det, values=sorted(VALID_ASSOCIATION_STATUSES), variable=as_var,
                    command=lambda val: self._mutate_dim_field(active_dim, "association_status", val),
                ).grid(row=4, column=1, sticky="ew", padx=8, pady=2)

                dv_var = ctk.StringVar(value=str(active_dim.get("verification_status") or "detected"))
                ctk.CTkLabel(det, text="Verify Status:").grid(row=5, column=0, sticky="w", padx=8, pady=2)
                ctk.CTkOptionMenu(
                    det, values=["detected", "suggested", "reviewed", "verified", "unresolved"], variable=dv_var,
                    command=lambda val: self._mutate_dim_field(active_dim, "verification_status", val),
                ).grid(row=5, column=1, sticky="ew", padx=8, pady=2)

                def save_raw_text():
                    txt = raw_var.get().strip()
                    if not txt:
                        return
                    self._push_undo_state()
                    reparsed = parse_structured_dimension(
                        txt,
                        dimension_id=active_dim.get("dimension_id"),
                        dimension_type=dt_var.get(),
                        bbox=active_dim.get("bbox"),
                        bbox_is_page_coords=True,
                        source_view_id=active_dim.get("source_view_id"),
                        target_geometry_id=active_dim.get("target_geometry_id"),
                        association_status=active_dim.get("association_status"),
                        evidence=active_dim.get("evidence"),
                        verification_status="reviewed",
                    )
                    active_dim.update(reparsed)
                    sync_legacy_target_from_v2(rec)
                    self._mark_dirty(True)
                    self._redraw_overlays()
                    self._build_structured_form()
                    self._refresh_raw_json_box()

                btn_r = ctk.CTkFrame(det, fg_color="transparent")
                btn_r.grid(row=6, column=0, columnspan=2, sticky="ew", padx=8, pady=6)
                ctk.CTkButton(btn_r, text="Apply Text", width=95, height=26, fg_color="#1F7A3E", command=save_raw_text).pack(side="right")

        # Feature Verification Separation card (Suggested vs Verified vs Rejected)
        self._build_feature_verification_card(rec)

    def _select_dim_record(self, did: str) -> None:
        self._selected_dim_id = did
        self._build_structured_form()
        self._redraw_overlays()

    def _start_canvas_dim_link(self) -> None:
        self.meas_tool_var.set("Link Geometry")
        self._rebuild_mode_palette()
        self._update_canvas_cursor()
        self._set_footer_status(f"Click a geometric entity on the canvas to link with {self._selected_dim_id}.", "#93C5FD")

    def _mutate_dim_field(self, active_dim: dict[str, Any], key: str, val: str) -> None:
        self._push_undo_state()
        active_dim[key] = val
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()

    def _mutate_dim_target_geo(self, active_dim: dict[str, Any], val: str) -> None:
        self._push_undo_state()
        if val == "<none>":
            active_dim["target_geometry_id"] = None
            active_dim["association_status"] = "unresolved"
        else:
            active_dim["target_geometry_id"] = val
            active_dim["association_status"] = "verified"
            active_dim["verification_status"] = "reviewed"
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()

    def _build_feature_verification_card(self, rec: dict[str, Any]) -> None:
        """Explicitly separate automated feature suggestions from verified features."""
        sugg: list[str] = list(rec.get("suggested_features") or [])
        ver: list[str] = list(rec.get("verified_features") or [])
        rej: list[str] = list(rec.get("rejected_features") or [])
        ev: dict[str, str] = dict(rec.get("feature_evidence") or {})

        card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        card.pack(fill="x", padx=6, pady=6)
        fv_title = ctk.CTkLabel(
            card,
            text="Suggested vs Verified Features",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        fv_title.pack(fill="x", anchor="w", padx=10, pady=(8, 2))
        self._register_wrap_label(fv_title, pad=48)
        sub = ctk.CTkLabel(
            card,
            text="Automated suggestions stay separate from verified features until explicitly accepted.",
            text_color="#A8A8A8",
            font=ctk.CTkFont(size=11),
            wraplength=290,
            anchor="w",
            justify="left",
        )
        sub.pack(fill="x", anchor="w", padx=10, pady=(0, 6))
        self._register_wrap_label(sub)

        def _accept_feat(tag: str):
            self._push_undo_state()
            if tag not in ver:
                ver.append(tag)
            if tag in rej:
                rej.remove(tag)
            rec["verified_features"] = ver
            rec["rejected_features"] = rej
            sync_legacy_target_from_v2(rec)
            self._mark_dirty(True)
            self._build_structured_form()
            self._refresh_raw_json_box()

        def _reject_feat(tag: str):
            self._push_undo_state()
            if tag not in rej:
                rej.append(tag)
            if tag in ver:
                ver.remove(tag)
            rec["verified_features"] = ver
            rec["rejected_features"] = rej
            sync_legacy_target_from_v2(rec)
            self._mark_dirty(True)
            self._build_structured_form()
            self._refresh_raw_json_box()

        ctk.CTkLabel(card, text=f"Verified ({len(ver)}):", font=ctk.CTkFont(size=12, weight="bold"), text_color="#6EE7B7").pack(anchor="w", padx=10, pady=(2, 2))
        if not ver:
            ctk.CTkLabel(card, text="  (none verified yet)", text_color="#9CA3AF", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10)
        else:
            for tg in ver:
                r = ctk.CTkFrame(card, fg_color="transparent")
                r.pack(fill="x", padx=10, pady=1)
                ctk.CTkLabel(r, text=f"✓ {tg}", text_color="#6EE7B7").pack(side="left")
                ctk.CTkButton(r, text="Reject", width=56, height=22, fg_color="#7F1D1D", command=lambda t=tg: _reject_feat(t)).pack(side="right")

        pending = [t for t in sugg if t not in ver and t not in rej]
        ctk.CTkLabel(card, text=f"Suggested / Unverified ({len(pending)}):", font=ctk.CTkFont(size=12, weight="bold"), text_color="#FCD34D").pack(anchor="w", padx=10, pady=(6, 2))
        if not pending:
            ctk.CTkLabel(card, text="  (none pending)", text_color="#9CA3AF", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10, pady=(0, 8))
        else:
            for tg in pending:
                r = ctk.CTkFrame(card, fg_color="#232323")
                r.pack(fill="x", padx=10, pady=2)
                why = ev.get(tg, "")
                lbl = ctk.CTkLabel(r, text=f"{tg}" + (f" — {why}" if why else ""), wraplength=180, justify="left", anchor="w", font=ctk.CTkFont(size=11))
                lbl.pack(side="left", padx=6, pady=4, fill="x", expand=True)
                self._register_wrap_label(lbl)
                ctk.CTkButton(r, text="✓", width=28, height=22, fg_color="#1F7A3E", command=lambda t=tg: _accept_feat(t)).pack(side="right", padx=2, pady=4)
                ctk.CTkButton(r, text="✕", width=28, height=22, fg_color="#7F1D1D", command=lambda t=tg: _reject_feat(t)).pack(side="right", padx=2, pady=4)

    def _build_relationships_inspector(self, rec: dict[str, Any]) -> None:
        """Cross-view correspondence & parent-view relationships editor."""
        rels: list[dict[str, Any]] = rec.setdefault("relationships", [])
        views = rec.get("views") or []
        geoms = rec.get("geometry") or []
        all_ids = [str(v.get("view_id") or "") for v in views if v.get("view_id")] + [str(g.get("entity_id") or "") for g in geoms if g.get("entity_id")]
        if not all_ids:
            all_ids = ["view-01"]

        card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        card.pack(fill="x", padx=6, pady=(4, 6))
        rel_title = ctk.CTkLabel(
            card,
            text=f"Cross-View Relationships ({len(rels)})",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        rel_title.pack(fill="x", anchor="w", padx=10, pady=(8, 4))
        self._register_wrap_label(rel_title, pad=48)

        for rel in rels:
            rid = str(rel.get("relationship_id") or "")
            r = ctk.CTkFrame(card, fg_color="#232323")
            r.pack(fill="x", padx=10, pady=3)
            txt = f"{rid}: {rel.get('source_id')} -> {rel.get('target_id')} [{rel.get('relationship_type')}] ({rel.get('verification_status')})"
            lbl = ctk.CTkLabel(r, text=txt, wraplength=210, justify="left", anchor="w", font=ctk.CTkFont(size=11))
            lbl.pack(side="left", padx=6, pady=4, fill="x", expand=True)
            self._register_wrap_label(lbl)

            def _del_rel(r_id=rid):
                if not messagebox.askyesno("Delete Relationship", f"Delete relationship '{r_id}'?", parent=self):
                    return
                self._push_undo_state()
                rec["relationships"] = [x for x in rels if str(x.get("relationship_id") or "") != r_id]
                self._mark_dirty(True)
                self._build_structured_form()
                self._refresh_raw_json_box()

            def _verify_rel(target_rel=rel):
                self._push_undo_state()
                target_rel["verification_status"] = "verified"
                self._mark_dirty(True)
                self._build_structured_form()
                self._refresh_raw_json_box()

            ctk.CTkButton(r, text="✕", width=26, height=22, fg_color="#7F1D1D", command=_del_rel).pack(side="right", padx=2, pady=4)
            ctk.CTkButton(r, text="✓", width=26, height=22, fg_color="#1F7A3E", command=_verify_rel).pack(side="right", padx=2, pady=4)

        add_box = ctk.CTkFrame(card, fg_color="#232323")
        add_box.pack(fill="x", padx=10, pady=(6, 8))
        add_box.grid_columnconfigure(1, weight=1)
        rt_var = ctk.StringVar(value="orthographic_correspondence")
        s_var = ctk.StringVar(value=all_ids[0])
        t_var = ctk.StringVar(value=all_ids[min(1, len(all_ids) - 1)])
        desc_var = ctk.StringVar()

        ctk.CTkLabel(add_box, text="Rel Type:").grid(row=0, column=0, sticky="w", padx=6, pady=2)
        ctk.CTkOptionMenu(add_box, values=sorted(VALID_RELATIONSHIP_TYPES), variable=rt_var).grid(row=0, column=1, sticky="ew", padx=6, pady=2)
        ctk.CTkLabel(add_box, text="Source ID:").grid(row=1, column=0, sticky="w", padx=6, pady=2)
        ctk.CTkOptionMenu(add_box, values=all_ids, variable=s_var).grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        ctk.CTkLabel(add_box, text="Target ID:").grid(row=2, column=0, sticky="w", padx=6, pady=2)
        ctk.CTkOptionMenu(add_box, values=all_ids, variable=t_var).grid(row=2, column=1, sticky="ew", padx=6, pady=2)
        ctk.CTkEntry(add_box, textvariable=desc_var, placeholder_text="Description (e.g. projected right view)").grid(row=3, column=0, columnspan=2, sticky="ew", padx=6, pady=4)

        def add_rel():
            self._push_undo_state()
            rid = f"REL_{len(rels) + 1:03d}"
            rels.append(make_relationship(
                rid,
                rt_var.get(),
                s_var.get(),
                t_var.get(),
                description=desc_var.get().strip(),
                verification_status="reviewed",
                evidence="annotator_link",
            ))
            self._mark_dirty(True)
            self._build_structured_form()
            self._refresh_raw_json_box()

        ctk.CTkButton(add_box, text="+ Add Relationship", fg_color="#1F7A3E", command=add_rel).grid(row=4, column=0, columnspan=2, sticky="e", padx=6, pady=(2, 6))

    def _build_orthographic_form(self, rec: dict[str, Any], target: dict[str, Any]) -> None:
        drawing_blk = rec.setdefault("drawing", {})
        cur_proj = str(drawing_blk.get("projection_standard") or target.get("projection_standard") or "unknown")
        if cur_proj == "single_view":
            cur_proj = "unknown"
        proj_status = str(drawing_blk.get("projection_status") or ("unresolved" if cur_proj == "unknown" else "suggested"))
        proj_ev = list(drawing_blk.get("projection_evidence") or [])

        proj_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        proj_card.pack(fill="x", padx=6, pady=(4, 6))
        proj_top = ctk.CTkFrame(proj_card, fg_color="transparent")
        proj_top.pack(fill="x", padx=10, pady=(8, 4))
        proj_lbl = ctk.CTkLabel(
            proj_top,
            text="Projection Standard",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
            justify="left",
        )
        proj_lbl.pack(side="left")
        ctk.CTkLabel(
            proj_top,
            text=proj_status.upper(),
            corner_radius=4,
            fg_color=BADGE_STATUS_COLORS.get(proj_status, "#52525B"),
            text_color="white",
            padx=6,
            pady=1,
            font=ctk.CTkFont(size=10, weight="bold"),
        ).pack(side="left", padx=6)

        proj_opts = list(ACTIVE_PROJECTION_STANDARDS)
        proj_var = ctk.StringVar(value=cur_proj if cur_proj in proj_opts else "unknown")

        def on_proj_change(val: str):
            self._push_undo_state()
            target["projection_standard"] = val
            drawing_blk["projection_standard"] = val
            drawing_blk["projection_status"] = "verified" if val != "unknown" else "unresolved"
            self._mark_dirty(True)
            self._build_structured_form()
            self._refresh_raw_json_box()

        ctk.CTkOptionMenu(
            proj_card,
            values=proj_opts,
            variable=proj_var,
            height=26,
            command=on_proj_change,
        ).pack(fill="x", padx=10, pady=(0, 6))

        ev_text = (
            "Evidence: " + ", ".join(str(e.get("raw_text") or e.get("source") or "") for e in proj_ev)
            if proj_ev
            else "No explicit projection symbol/note detected; 'unknown' is preserved safely without blocking save/verify."
        )
        proj_ev_lbl = ctk.CTkLabel(
            proj_card,
            text=ev_text,
            text_color="#93C5FD" if proj_ev else "#A8A8A8",
            font=ctk.CTkFont(size=11),
            wraplength=290,
            anchor="w",
            justify="left",
        )
        proj_ev_lbl.pack(fill="x", anchor="w", padx=10, pady=(0, 8))
        self._register_wrap_label(proj_ev_lbl)

        views: list[dict[str, Any]] = target.setdefault("views", [])
        if views and self._selected_view_idx >= len(views):
            self._selected_view_idx = 0

        views_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        views_card.pack(fill="x", padx=6, pady=6)
        vh = ctk.CTkFrame(views_card, fg_color="transparent")
        vh.pack(fill="x", padx=10, pady=(8, 2))
        ctk.CTkLabel(
            vh,
            text=f"Views ({len(views)})",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left")

        def trigger_draw_box():
            self.canvas_mode_var.set("Draw New Box")
            self._update_canvas_cursor()
            self._set_footer_status("Drag a rectangle on the crop canvas to add a new view box.", "#93C5FD")

        ctk.CTkButton(
            vh,
            text="+ Draw Box",
            width=92,
            height=26,
            fg_color="#3A3A3A",
            command=trigger_draw_box,
        ).pack(side="right")

        views_hint = ctk.CTkLabel(
            views_card,
            text="Select a view to verify or change its suggested role, dimensions & features.",
            text_color="#A8A8A8",
            font=ctk.CTkFont(size=11),
            wraplength=280,
            anchor="w",
            justify="left",
        )
        views_hint.pack(fill="x", anchor="w", padx=10, pady=(0, 4))
        self._register_wrap_label(views_hint)

        v2_views_by_id = {str(v.get("view_id") or ""): v for v in (rec.get("views") or []) if isinstance(v, dict)}
        for idx, view in enumerate(views):
            is_sel = idx == self._selected_view_idx
            color = VIEW_COLORS[idx % len(VIEW_COLORS)]
            bbox = view.get("bbox_2d") or [0, 0, 0, 0]
            bw = max(0, int(bbox[2]) - int(bbox[0]))
            bh = max(0, int(bbox[3]) - int(bbox[1]))
            role = str(view.get("role") or "unknown")
            vid = str(view.get("view_id") or f"view-{idx + 1:02d}")
            dim_cnt = len(view.get("dimensions") or [])
            v2v = v2_views_by_id.get(vid) or {}
            rstatus = str(v2v.get("role_status") or ("unresolved" if role == "unknown" else "suggested")).upper()

            def select_view(v_index=idx):
                self._selected_view_idx = v_index
                self._focused_dim_idx = None
                self._redraw_overlays()
                self._build_structured_form()

            ctk.CTkButton(
                views_card,
                text=f"●  {vid} · {role.upper()} [{rstatus}] ({bw}×{bh}, {dim_cnt} dims)",
                anchor="w",
                fg_color="#1E3A5F" if is_sel else "#343434",
                border_color=color if is_sel else "#444444",
                border_width=2 if is_sel else 1,
                command=select_view,
            ).pack(fill="x", padx=10, pady=3)

        if not views:
            return
        active = views[self._selected_view_idx]
        active_vid = str(active.get("view_id") or "")
        active_v2 = v2_views_by_id.get(active_vid)
        active_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        active_card.pack(fill="x", padx=6, pady=6)

        ah = ctk.CTkFrame(active_card, fg_color="transparent")
        ah.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(
            ah,
            text=f"Editing {active_vid}",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left")

        if len(views) > 1:
            def delete_active_view():
                if not messagebox.askyesno("Delete View", f"Delete view '{active_vid}'?", parent=self):
                    return
                self._push_undo_state()
                del views[self._selected_view_idx]
                rec["views"] = [v for v in (rec.get("views") or []) if str(v.get("view_id") or "") != active_vid]
                self._selected_view_idx = max(0, self._selected_view_idx - 1)
                self._mark_dirty(True)
                self._redraw_overlays()
                self._build_structured_form()
                self._refresh_raw_json_box()

            ctk.CTkButton(
                ah,
                text="Delete",
                width=70,
                height=24,
                fg_color="#7F1D1D",
                hover_color="#991B1B",
                command=delete_active_view,
            ).pack(side="right")

        self._active_bbox_label = ctk.CTkLabel(
            active_card,
            text=f"bbox_2d: {active.get('bbox_2d')}",
            text_color="#A8A8A8",
            font=ctk.CTkFont(family="Consolas", size=11),
            anchor="w",
            justify="left",
            wraplength=280,
        )
        self._active_bbox_label.pack(fill="x", anchor="w", padx=10, pady=(0, 4))
        self._register_wrap_label(self._active_bbox_label, pad=48)

        sugg_role = str(active.get("suggested_role") or (active_v2 or {}).get("suggested_role") or "unknown")
        role_stat = str((active_v2 or {}).get("role_status") or "suggested")
        role_hdr = ctk.CTkFrame(active_card, fg_color="transparent")
        role_hdr.pack(fill="x", padx=10, pady=(2, 4))
        role_lbl = ctk.CTkLabel(
            role_hdr,
            text=f"View Role (suggested: {sugg_role})",
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
            justify="left",
            wraplength=200,
        )
        role_lbl.pack(side="left", fill="x", expand=True)
        self._register_wrap_label(role_lbl, pad=140 if (sugg_role != "unknown" and role_stat != "verified") else 48)
        if sugg_role != "unknown" and role_stat != "verified":
            def accept_suggested():
                self._push_undo_state()
                active["role"] = sugg_role
                if active_v2 is not None:
                    active_v2["view_role"] = sugg_role
                    active_v2["role_status"] = "verified"
                self._mark_dirty(True)
                self._redraw_overlays()
                self._build_structured_form()
                self._refresh_raw_json_box()

            ctk.CTkButton(
                role_hdr,
                text=f"Accept '{sugg_role}'",
                width=92,
                height=22,
                fg_color="#1F7A3E",
                font=ctk.CTkFont(size=11, weight="bold"),
                command=accept_suggested,
            ).pack(side="right")

        role_grid = ctk.CTkFrame(active_card, fg_color="transparent")
        role_grid.pack(fill="x", padx=10, pady=(0, 8))
        ordered_roles = ("front", "top", "right", "left", "bottom", "back", "auxiliary", "unknown")
        current_role = str(active.get("role") or "unknown")
        for r_idx, role_name in enumerate(ordered_roles):
            row_i, col_i = divmod(r_idx, 4)
            role_grid.grid_columnconfigure(col_i, weight=1)
            is_cur = role_name == current_role

            def set_role(new_role=role_name):
                self._push_undo_state()
                active["role"] = new_role
                if active_v2 is not None:
                    active_v2["view_role"] = new_role
                    active_v2["role_status"] = "verified" if new_role != "unknown" else "unresolved"
                self._mark_dirty(True)
                self._redraw_overlays()
                self._build_structured_form()
                self._refresh_raw_json_box()

            ctk.CTkButton(
                role_grid,
                text=role_name,
                height=28,
                fg_color=ORANGE if is_cur else "#3A3A3A",
                hover_color=ORANGE_HOVER if is_cur else "#4B4B4B",
                text_color="black" if is_cur else "white",
                font=ctk.CTkFont(weight="bold" if is_cur else "normal"),
                command=set_role,
            ).grid(row=row_i, column=col_i, sticky="ew", padx=3, pady=3)

        def on_dims_change(new_list: list[str]):
            self._push_undo_state()
            active["dimensions"] = new_list
            # Sync structured dimensions in v2 without discarding existing bboxes/links
            coord_ctx = extract_coordinate_context(rec)
            keep = [d for d in (rec.get("dimensions") or []) if d.get("source_view_id") != active_vid or str(d.get("raw_text") or "") in new_list]
            existing_txts = {str(d.get("raw_text") or "") for d in keep if d.get("source_view_id") == active_vid}
            for t in new_list:
                if t not in existing_txts:
                    did = f"DIM_{len(keep) + 1:03d}"
                    keep.append(parse_structured_dimension(t, dimension_id=did, source_view_id=active_vid, coord_ctx=coord_ctx, verification_status="reviewed"))
            rec["dimensions"] = keep
            self._mark_dirty(True)
            self._redraw_overlays()
            self._build_structured_form()
            self._refresh_raw_json_box()

        self._build_editable_dimension_list(
            self.structured_scroll,
            title=f"Written Dimensions ({active_vid})",
            items=[str(v) for v in active.get("dimensions") or []],
            on_change=on_dims_change,
        )

        def on_entities_change(new_list: list[str]):
            self._push_undo_state()
            active["sketch_entities"] = new_list
            rec["verified_features"] = list(new_list)
            self._mark_dirty(True)
            self._build_structured_form()
            self._refresh_raw_json_box()

        self._build_chip_list_editor(
            self.structured_scroll,
            title=f"2D Sketch Features ({active_vid})",
            subtitle="Safe CAD feature labels (use Geometry & Measurements tabs above for vectors and dim links).",
            items=[str(v) for v in active.get("sketch_entities") or []],
            placeholder="Add geometry feature tag...",
            on_change=on_entities_change,
            preset_tags=COMMON_SKETCH_ENTITY_TAGS["orthographic_sheet"],
            evidence=self._active_feature_evidence.get(active_vid),
        )
        if rec.get("suggested_features") or rec.get("verified_features"):
            self._build_feature_verification_card(rec)

    def _build_section_form(self, rec: dict[str, Any], target: dict[str, Any]) -> None:
        meta_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        meta_card.pack(fill="x", padx=6, pady=(4, 6))
        meta_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(meta_card, text="Section ID:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=10, pady=(10, 4), sticky="w"
        )
        sec_var = ctk.StringVar(value=str(target.get("section_id") or ""))

        def on_sec_edit(*_args):
            target["section_id"] = sec_var.get().strip() or "unknown"
            self._mark_dirty(True)

        sec_var.trace_add("write", on_sec_edit)
        ctk.CTkEntry(meta_card, textvariable=sec_var, placeholder_text="e.g. A-A").grid(
            row=0, column=1, padx=10, pady=(10, 4), sticky="ew"
        )

        ctk.CTkLabel(meta_card, text="Scale:", font=ctk.CTkFont(weight="bold")).grid(
            row=1, column=0, padx=10, pady=4, sticky="w"
        )
        scale_var = ctk.StringVar(value=str(target.get("scale") or ""))

        def on_scale_edit(*_args):
            val = scale_var.get().strip()
            target["scale"] = val if val else None
            self._mark_dirty(True)

        scale_var.trace_add("write", on_scale_edit)
        ctk.CTkEntry(meta_card, textvariable=scale_var, placeholder_text="e.g. 2:1 (optional)").grid(
            row=1, column=1, padx=10, pady=4, sticky="ew"
        )

        target["ignore_hatching"] = True
        hatch_lbl = ctk.CTkLabel(
            meta_card,
            text="ignore_hatching = true (locked: hatching must not be parsed as part geometry)",
            text_color="#6EE7B7",
            font=ctk.CTkFont(size=11),
            wraplength=300,
            anchor="w",
            justify="left",
        )
        hatch_lbl.grid(row=2, column=0, columnspan=2, padx=10, pady=(4, 10), sticky="ew")
        self._register_wrap_label(hatch_lbl)

        self._build_editable_dimension_list(
            self.structured_scroll,
            title="Written Dimensions (Section)",
            items=[str(v) for v in target.get("dimensions") or []],
            on_change=lambda lst: self._update_target_list(target, "dimensions", lst),
        )
        self._build_chip_list_editor(
            self.structured_scroll,
            title="Internal Features",
            subtitle="Bores, steps, wall thicknesses, keyways revealed by the cut.",
            items=[str(v) for v in target.get("internal_features") or []],
            placeholder="Add internal feature...",
            on_change=lambda lst: self._update_target_list(target, "internal_features", lst),
            preset_tags=COMMON_SKETCH_ENTITY_TAGS["section"],
            evidence=self._active_feature_evidence.get("_root"),
        )
        if rec.get("suggested_features") or rec.get("verified_features"):
            self._build_feature_verification_card(rec)

    def _build_detail_form(self, rec: dict[str, Any], target: dict[str, Any]) -> None:
        meta_card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        meta_card.pack(fill="x", padx=6, pady=(4, 6))
        meta_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(meta_card, text="Detail ID:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=10, pady=(10, 4), sticky="w"
        )
        det_var = ctk.StringVar(value=str(target.get("detail_id") or ""))

        def on_det_edit(*_args):
            target["detail_id"] = det_var.get().strip() or "unknown"
            self._mark_dirty(True)

        det_var.trace_add("write", on_det_edit)
        ctk.CTkEntry(meta_card, textvariable=det_var, placeholder_text="e.g. B").grid(
            row=0, column=1, padx=10, pady=(10, 4), sticky="ew"
        )

        ctk.CTkLabel(meta_card, text="Scale:", font=ctk.CTkFont(weight="bold")).grid(
            row=1, column=0, padx=10, pady=(4, 10), sticky="w"
        )
        scale_var = ctk.StringVar(value=str(target.get("scale") or ""))

        def on_scale_edit(*_args):
            val = scale_var.get().strip()
            target["scale"] = val if val else None
            self._mark_dirty(True)

        scale_var.trace_add("write", on_scale_edit)
        ctk.CTkEntry(meta_card, textvariable=scale_var, placeholder_text="e.g. 4:1 (optional)").grid(
            row=1, column=1, padx=10, pady=(4, 10), sticky="ew"
        )

        self._build_editable_dimension_list(
            self.structured_scroll,
            title="Written Dimensions (Detail)",
            items=[str(v) for v in target.get("dimensions") or []],
            on_change=lambda lst: self._update_target_list(target, "dimensions", lst),
        )
        self._build_chip_list_editor(
            self.structured_scroll,
            title="Local Features",
            subtitle="Magnified detail features (fillets, chamfers, grooves).",
            items=[str(v) for v in target.get("local_features") or []],
            placeholder="Add local feature...",
            on_change=lambda lst: self._update_target_list(target, "local_features", lst),
            preset_tags=COMMON_SKETCH_ENTITY_TAGS["detail"],
            evidence=self._active_feature_evidence.get("_root"),
        )
        if rec.get("suggested_features") or rec.get("verified_features"):
            self._build_feature_verification_card(rec)

    def _build_isometric_form(self, rec: dict[str, Any], target: dict[str, Any]) -> None:
        card = ctk.CTkFrame(self.structured_scroll, fg_color="#2B2B2B")
        card.pack(fill="x", padx=6, pady=(4, 6))
        iso_title = ctk.CTkLabel(
            card,
            text="Isometric Negative Guard (is_2d_sketch_source = false)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#67E8F9",
            wraplength=300,
            anchor="w",
            justify="left",
        )
        iso_title.pack(fill="x", anchor="w", padx=10, pady=(10, 4))
        self._register_wrap_label(iso_title)

        iso_desc = ctk.CTkLabel(
            card,
            text=(
                "Already ready for training (`auto_seeded`). Qwen learns not to generate 2D "
                "sketches from 3D isometric views."
            ),
            wraplength=300,
            anchor="w",
            justify="left",
            text_color="#CCCCCC",
        )
        iso_desc.pack(fill="x", anchor="w", padx=10, pady=(0, 8))
        self._register_wrap_label(iso_desc)

        ctk.CTkLabel(card, text="Topology summary (optional):", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=10, pady=(2, 2)
        )
        topo_var = ctk.StringVar(value=str(target.get("topology_summary") or ""))

        def on_topo_edit(*_args):
            target["topology_summary"] = topo_var.get().strip()
            self._mark_dirty(True)

        topo_var.trace_add("write", on_topo_edit)
        ctk.CTkEntry(
            card,
            textvariable=topo_var,
            placeholder_text="e.g. L-bracket with 4 holes",
        ).pack(fill="x", padx=10, pady=(0, 8))

        tag_row = ctk.CTkFrame(card, fg_color="transparent")
        tag_row.pack(fill="x", padx=10, pady=(0, 10))
        for tag in COMMON_SKETCH_ENTITY_TAGS["isometric"][:3]:
            ctk.CTkButton(
                tag_row,
                text=tag,
                height=24,
                width=10,
                fg_color="#3A3A3A",
                font=ctk.CTkFont(size=11),
                command=lambda t=tag: topo_var.set(t),
            ).pack(side="left", padx=(0, 4))

    def _update_target_list(self, target: dict[str, Any], key: str, new_list: list[str]) -> None:
        target[key] = new_list
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()

    # ================================================================ footer actions
    def _save_current(self, *, mark_verified: bool, advance: bool) -> None:
        rec = self._current_record()
        if rec is None or self._dataset_dir is None:
            return
        if self.editor_tab_var.get() == "Raw JSON":
            self._apply_raw_json_box()

        ok, errors, saved_path = save_annotation_record(
            rec,
            self._dataset_dir,
            annotations_dir=self._annotations_dir,
            mark_verified=mark_verified,
        )
        if not ok:
            self._set_footer_status(errors[0], "#F87171")
            messagebox.showwarning(
                "Validation Needed",
                "Please fix the following before verifying:\n\n• " + "\n• ".join(errors),
                parent=self,
            )
            return

        self._mark_dirty(False)
        self._refresh_summary()
        status = str(rec.get("review_status") or "draft")
        self.status_badge.configure(
            text=status.upper(),
            fg_color=STATUS_COLORS.get(status, "#444444"),
        )
        self._set_footer_status(
            f"Saved {rec['image_id']} ({status}) -> {saved_path.name if saved_path else ''}",
            "#6EE7B7",
        )
        self._emit_log(f"Saved {rec['image_id']} ({status}).")

        if advance:
            status_code = STATUS_FILTER_MAP.get(self.status_filter_var.get(), "all")
            if status_code in {"needs_review", "draft"}:
                self._apply_filters(preserve_current=False)
            elif self._current_index < len(self._filtered_records) - 1:
                self._current_index += 1
                self._load_current_record()

    def _on_reset_draft_click(self) -> None:
        rec = self._current_record()
        if rec is None or self._dataset_dir is None:
            return
        image_id = str(rec.get("image_id") or "")
        if not messagebox.askyesno(
            "Reset Draft",
            f"Rebuild '{image_id}' from its original extraction metadata?",
            parent=self,
        ):
            return
        try:
            rebuilt = regenerate_single_draft_from_metadata(
                image_id,
                self._dataset_dir,
                annotations_dir=self._annotations_dir,
            )
        except Exception as exc:
            messagebox.showerror("Reset Draft Failed", str(exc), parent=self)
            return
        rec.clear()
        rec.update(rebuilt)
        self._mark_dirty(False)
        self._refresh_summary()
        self._load_current_record()
        self._set_footer_status(f"Reset {image_id} from metadata.", "#93C5FD")

    def _on_auto_current_click(self) -> None:
        rec = self._current_record()
        if rec is None or self._dataset_dir is None or self._bg_busy:
            return
        self._bg_busy = True
        self.btn_auto_one.configure(state="disabled", text="Auto-Annotating...")

        def worker():
            res = auto_annotate_record(
                rec,
                self._dataset_dir,
                source_root=self._source_input_dir,
                overwrite_existing=True,
            )
            self.after(0, lambda: self._on_auto_current_done(rec, res))

        threading.Thread(target=worker, daemon=True).start()

    def _on_auto_current_done(self, rec: dict[str, Any], res: dict[str, Any]) -> None:
        self._bg_busy = False
        self.btn_auto_one.configure(state="normal", text="Auto-Annotate Current")
        if res.get("status") == "skipped":
            self._set_footer_status("Isometric view already auto-seeded.", "#93C5FD")
            return
        self._active_tokens = list(res.get("tokens") or [])
        self._active_feature_evidence = dict(res.get("feature_evidence") or {})
        self._focused_dim_idx = None
        self._mark_dirty(True)
        self._redraw_overlays()
        self._build_structured_form()
        self._refresh_raw_json_box()
        self._set_footer_status(
            f"Auto-annotated {rec['image_id']} ({res.get('word_source', 'ocr')}): "
            f"{len(self._active_tokens)} dim tag(s) ready to check.",
            "#6EE7B7",
        )

    def _on_auto_all_click(self) -> None:
        if not self._all_records or self._dataset_dir is None or self._bg_busy:
            return
        self._run_batch_auto_annotate(
            only_unprocessed=False,
            overwrite_existing=False,
            quiet_if_zero=False,
        )

    def _on_export_click(self) -> None:
        if not self._all_records or self._dataset_dir is None or self._annotations_dir is None:
            messagebox.showinfo(
                "Export Colab Dataset",
                "Load an orthographic_v1 dataset folder first.",
                parent=self,
            )
            return
        self._auto_save_draft_if_dirty()
        summary = summarize_qwen_records(self._all_records)
        total_views = sum(len(r.get("views") or []) for r in self._all_records)
        total_geoms = sum(len(r.get("geometry") or []) for r in self._all_records)
        total_dims = sum(len(r.get("dimensions") or []) for r in self._all_records)
        total_rels = sum(len(r.get("relationships") or []) for r in self._all_records)
        unique_drawings = len({str(r.get("source_drawing_id") or r.get("image_id") or "") for r in self._all_records})

        dlg = ctk.CTkToplevel(self)
        dlg.title("Export Qwen2.5-VL-3B Dataset (Schema v2.0 + Full-Sheet + QA)")
        dlg.geometry("640x400")
        dlg.minsize(560, 360)
        dlg.transient(self)
        dlg.grab_set()
        dlg.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            dlg,
            text="Export Validated Unified JSONL + Factor-28 Crop & Full-Sheet Images",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(14, 6))

        ctk.CTkLabel(
            dlg,
            text=(
                f"Drawings: {unique_drawings}  |  Records: {summary['total']}  |  Views: {total_views}  |  "
                f"Geometry: {total_geoms}  |  Dimensions: {total_dims}  |  Links: {total_rels}\n"
                f"Verified: {summary['verified']}  |  Auto-seeded ISO: {summary['auto_seeded']}  |  "
                f"Remaining drafts: {summary['draft']}\n"
                f"Crop max_pixels={DEFAULT_MAX_PIXELS} (~784×784) · Full-sheet max_pixels={1280*1280}"
            ),
            justify="left",
            wraplength=600,
            text_color="#CCCCCC",
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 10))

        out_var = ctk.StringVar(value=str(self._export_dir or (self._dataset_dir / "qwen_export")))
        allow_drafts_var = ctk.BooleanVar(value=False)
        include_full_sheet_var = ctk.BooleanVar(value=True)
        include_qa_var = ctk.BooleanVar(value=True)

        def browse_out():
            chosen = filedialog.askdirectory(parent=dlg, title="Select Colab Export Folder")
            dlg.lift()
            dlg.focus_force()
            if chosen:
                out_var.set(chosen)

        ctk.CTkLabel(dlg, text="Export folder:").grid(row=2, column=0, sticky="w", padx=(16, 8), pady=6)
        ctk.CTkEntry(dlg, textvariable=out_var).grid(row=2, column=1, sticky="ew", padx=4, pady=6)
        ctk.CTkButton(dlg, text="Browse...", width=90, command=browse_out).grid(
            row=2, column=2, sticky="e", padx=(4, 16), pady=6
        )

        ctk.CTkCheckBox(
            dlg,
            text="Include multi-image full-sheet drawing context samples (when source PDF/PNG attached)",
            variable=include_full_sheet_var,
        ).grid(row=3, column=0, columnspan=3, sticky="w", padx=16, pady=4)
        ctk.CTkCheckBox(
            dlg,
            text="Include grounded QA instruction tasks (view roles, projection, geometry, dims, uncertainty)",
            variable=include_qa_var,
        ).grid(row=4, column=0, columnspan=3, sticky="w", padx=16, pady=4)
        ctk.CTkCheckBox(
            dlg,
            text="Allow unverified drafts & 'unknown' view roles (smoke test export only)",
            variable=allow_drafts_var,
        ).grid(row=5, column=0, columnspan=3, sticky="w", padx=16, pady=6)

        btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_row.grid(row=6, column=0, columnspan=3, sticky="e", padx=16, pady=(14, 12))

        def start_export():
            out_path = Path(out_var.get().strip())
            req_verified = not bool(allow_drafts_var.get())
            inc_fs = bool(include_full_sheet_var.get())
            inc_qa = bool(include_qa_var.get())
            dlg.destroy()
            self._run_export(
                out_path,
                require_verified=req_verified,
                include_full_sheet=inc_fs,
                include_qa_tasks=inc_qa,
            )

        ctk.CTkButton(btn_row, text="Cancel", width=95, fg_color="#3A3A3A", command=dlg.destroy).pack(
            side="right", padx=(8, 0)
        )
        ctk.CTkButton(
            btn_row,
            text="Export Dataset",
            width=145,
            fg_color=ORANGE,
            hover_color=ORANGE_HOVER,
            text_color="black",
            font=ctk.CTkFont(weight="bold"),
            command=start_export,
        ).pack(side="right")

    def _run_export(
        self,
        output_dir: Path,
        *,
        require_verified: bool,
        include_full_sheet: bool = True,
        include_qa_tasks: bool = True,
    ) -> None:
        if self._bg_busy or self._dataset_dir is None or self._annotations_dir is None:
            return
        self._bg_busy = True
        self.btn_export.configure(state="disabled", text="Exporting...")
        self._set_footer_status(f"Exporting Qwen JSONL dataset to {output_dir}...", "#93C5FD")

        def worker():
            try:
                summary = export_dataset_for_colab(
                    self._annotations_dir,
                    self._dataset_dir,
                    output_dir,
                    require_verified=require_verified,
                    include_full_sheet=include_full_sheet,
                    include_qa_tasks=include_qa_tasks,
                    source_root=self._source_input_dir,
                )
                error = None
            except Exception as exc:
                summary = None
                error = exc
            self.after(0, lambda: self._on_export_done(output_dir, summary, error))

        threading.Thread(target=worker, daemon=True).start()

    def _on_export_done(
        self,
        output_dir: Path,
        summary: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        self._bg_busy = False
        self.btn_export.configure(state="normal", text="Export Colab Dataset...")
        if error is not None or summary is None:
            self._set_footer_status(f"Export blocked: {error}", "#F87171")
            messagebox.showerror("Export Validation Failed", str(error), parent=self)
            return

        splits = summary["split_counts"]
        dup = summary.get("duplicates_detected") or {}
        dup_note = (
            f"\nSkipped duplicate crops: {dup.get('skipped_duplicate_crops_count', 0)}"
            if dup.get("skipped_duplicate_crops_count")
            else ""
        )
        msg = (
            f"Export complete: {summary['total_samples']} sample(s) across "
            f"{summary['unique_source_drawings']} unique source drawing(s).\n\n"
            f"train: {splits.get('train', 0)} | val: {splits.get('val', 0)} | test: {splits.get('test', 0)}"
            f"{dup_note}\n\n"
            f"Manifests: dataset_manifest.json & split_manifest.json\n"
            f"Folder:\n{output_dir}\n\nOpen export folder now?"
        )
        self._set_footer_status(
            f"Exported {summary['total_samples']} sample(s) -> {output_dir}",
            "#6EE7B7",
        )
        self._emit_log(f"Exported Qwen dataset ({splits}) -> '{output_dir}'.")
        if messagebox.askyesno("Colab Export Ready", msg, parent=self) and self._open_folder_cb:
            self._open_folder_cb(output_dir)
