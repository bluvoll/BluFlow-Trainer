"""PySide6 Simple Training Mode UI and first-boot / Expert-config dialogs.

All business logic, defaults, checkpoint header inspection, expert-setting
detection, and conflict reconciliation live in ``trainer.ui_core.simple_mode``.
This module only renders the view model and emits high-level Simple Mode patches.
"""

from __future__ import annotations

import copy
import math
import threading
from typing import Any

from PySide6 import QtCore, QtWidgets

from ..data.caption import MIX_DEFAULTS
from ..training.resolution_schedule import MAX_STAGE_LR_MUL, ResolutionSchedule
from ..ui_core.simple_mode import (
    ANIMA_DEFAULT_SUMMARY,
    CAPTION_WEIGHT_LABELS,
    SIMPLE_DEFAULT_SUMMARY,
    SIMPLE_MIXED_MODES,
)
from .theme import THEME, set_role
from .widgets import (
    DANGER,
    WARN,
    NoScrollComboBox,
    NoScrollDoubleSpinBox,
    NoScrollSpinBox,
    group_box,
    make_btn,
    make_label,
    usable_dialog_start,
)

__all__ = [
    "ExpertConfigPromptDialog",
    "SimpleModeWidget",
    "WelcomeModeDialog",
]

_SUGGESTED_TIERS = (512, 768, 1024, 1280, 1536, 2048)
_RANK_PRESETS = (8, 16, 32, 64)


class WelcomeModeDialog(QtWidgets.QDialog):
    """First-boot chooser between Simple Mode and Expert Mode."""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Welcome to BluFlow-Trainer")
        self.setModal(True)
        self.setMinimumWidth(680)
        self.chosen_mode: str | None = None

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        title = make_label("Choose Your Training Workspace", color=THEME.accent, bold=True, size=14)
        subtitle = make_label(
            "Pick how you want to configure runs. You can switch between Simple Mode and Expert "
            "Mode anytime from the top bar or Preferences.",
            color=THEME.text_muted,
        )
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        cards = QtWidgets.QHBoxLayout()
        cards.setSpacing(12)

        # Simple Mode card
        simple_card, simple_lay = group_box("Simple Mode  (Recommended)", QtWidgets.QVBoxLayout, role="section")
        simple_lay.setSpacing(8)
        simple_desc = QtWidgets.QLabel(
            "Guided MOSS-Image and Anima LoRA setup on one clean page with proven defaults. Ideal for fast, "
            "reliable character, style, and concept LoRA training."
        )
        simple_desc.setWordWrap(True)
        simple_lay.addWidget(simple_desc)
        simple_bullets = make_label(
            "• Choose a Model Directory or Single Files (with ConvRot pre-quant guard)\n"
            "• One unified Resolution & Batching table (Single, Multi-Res, or Staged)\n"
            "• Auto-manages Standard UINT8/BF16, AdamW8bit + Kahan, ReREX, and caching\n"
            "• Keeps Run Queue, Live Metrics, Console, and LoRA Utils accessible",
            color=THEME.text_muted,
        )
        simple_bullets.setWordWrap(True)
        simple_lay.addWidget(simple_bullets)
        simple_lay.addStretch(1)
        self.simple_btn = make_btn("Start in Simple Mode", lambda: self.choose("simple"))
        set_role(self.simple_btn, "accent")
        self.simple_btn.setObjectName("welcome_simple_btn")
        simple_lay.addWidget(self.simple_btn)
        cards.addWidget(simple_card, 1)

        # Expert Mode card
        expert_card, expert_lay = group_box("Expert Mode", QtWidgets.QVBoxLayout, role="section")
        expert_lay.setSpacing(8)
        expert_desc = QtWidgets.QLabel(
            "Full access to every trainer parameter across all tabs for custom recipes, "
            "architecture research, and fine-grained control."
        )
        expert_desc.setWordWrap(True)
        expert_lay.addWidget(expert_desc)
        expert_bullets = make_label(
            "• All Dataset, Training, Optimizer & LoRA, and Experimental tabs\n"
            "• Full Finetuning, LyCORIS (LoCon / LoKr / DoRA), and non-MOSS families\n"
            "• Block LR, Component LR, HF/Perceptual losses, Curricula, and ConvRot\n"
            "• Direct TOML preset workflow with every knob exposed",
            color=THEME.text_muted,
        )
        expert_bullets.setWordWrap(True)
        expert_lay.addWidget(expert_bullets)
        expert_lay.addStretch(1)
        self.expert_btn = make_btn("Start in Expert Mode", lambda: self.choose("expert"))
        self.expert_btn.setObjectName("welcome_expert_btn")
        expert_lay.addWidget(self.expert_btn)
        cards.addWidget(expert_card, 1)

        root.addLayout(cards, 1)

    def choose(self, mode: str) -> None:
        if mode not in ("simple", "expert"):
            raise ValueError(f"Unsupported UI mode: {mode!r}")
        self.chosen_mode = mode
        self.accept()


class ExpertConfigPromptDialog(QtWidgets.QDialog):
    """Prompt shown when loading an Expert TOML while in Simple Mode."""

    def __init__(
        self,
        reasons: list[str],
        config_name: str = "",
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Expert settings detected")
        self.setModal(True)
        self.setMinimumWidth(520)
        self.reasons = list(reasons)
        self.choice = "stay"
        self.switch_to_expert = False

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        heading_text = (
            f"'{config_name}' contains settings outside Simple Mode:"
            if config_name
            else "This configuration contains settings outside Simple Mode:"
        )
        heading = make_label(heading_text, color=THEME.accent, bold=True, size=11)
        heading.setWordWrap(True)
        root.addWidget(heading)

        self.reasons_list = QtWidgets.QListWidget()
        self.reasons_list.setObjectName("expert_reasons_list")
        self.reasons_list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.reasons_list.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.reasons_list.setMaximumHeight(220)
        for reason in self.reasons:
            self.reasons_list.addItem(f"• {reason}")
        root.addWidget(self.reasons_list)

        note = make_label(
            "Switch to Expert Mode to view and edit every setting, or stay in Simple Mode — "
            "untouched expert settings will be preserved underneath and only conflicting fields "
            "are adjusted if you edit them.",
            color=THEME.text_muted,
        )
        note.setWordWrap(True)
        root.addWidget(note)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        self.stay_btn = make_btn("Stay in Simple Mode", self._stay)
        self.stay_btn.setObjectName("expert_prompt_stay_btn")
        self.switch_btn = make_btn("Switch to Expert Mode", self._switch)
        set_role(self.switch_btn, "accent")
        self.switch_btn.setObjectName("expert_prompt_switch_btn")
        buttons.addWidget(self.stay_btn)
        buttons.addWidget(self.switch_btn)
        root.addLayout(buttons)

    def _stay(self) -> None:
        self.choice = "stay"
        self.switch_to_expert = False
        self.reject()

    def _switch(self) -> None:
        self.choice = "switch"
        self.switch_to_expert = True
        self.accept()


class SimpleModeWidget(QtWidgets.QWidget):
    """Single-page MOSS-Image LoRA Simple Mode form backed by ``ui_core.simple_mode``."""

    patchRequested = QtCore.Signal(dict)
    newConfigRequested = QtCore.Signal()
    switchToExpertRequested = QtCore.Signal()
    autosaveToggled = QtCore.Signal(bool)
    _exposure_ready = QtCore.Signal(str, str)

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._applying = False
        self._view: dict[str, Any] = {}
        self._table_res_mode: str | None = None
        self._table_stage_unit: str | None = None
        self._exposure_context: tuple[dict[str, Any], int, str] | None = None
        self._exposure_key: str | None = None
        self._build_ui()
        self._exposure_ready.connect(self._show_exposure)

    # ---------------------------------------------------------------- build

    def _build_ui(self) -> None:
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # Header bar
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(8)
        self.header_title_label = make_label(
            "SIMPLE TRAINING — MOSS-IMAGE LoRA", color=THEME.accent, bold=True, size=11
        )
        self.header_title_label.setObjectName("simple_header_title")
        header.addWidget(self.header_title_label)
        header.addStretch(1)
        self.new_config_btn = make_btn("New Simple Config", self.newConfigRequested.emit)
        self.new_config_btn.setObjectName("simple_new_config_btn")
        self.new_config_btn.setToolTip(
            "Reset the form to clean MOSS-Image LoRA Simple Mode defaults."
        )
        self.switch_expert_btn = make_btn(
            "Switch to Expert Mode", self.switchToExpertRequested.emit
        )
        self.switch_expert_btn.setObjectName("simple_switch_expert_btn")
        header.addWidget(self.new_config_btn)
        header.addWidget(self.switch_expert_btn)
        outer.addLayout(header)

        # Inline status banners
        self.compat_banner = self._make_banner(DANGER)
        self.compat_banner.setObjectName("simple_compat_banner")
        outer.addWidget(self.compat_banner)

        self.auto_notes_banner = self._make_banner(WARN)
        self.auto_notes_banner.setObjectName("simple_auto_notes_banner")
        outer.addWidget(self.auto_notes_banner)

        self.expert_banner_frame = QtWidgets.QFrame()
        self.expert_banner_frame.setObjectName("simple_expert_banner")
        self.expert_banner_frame.setStyleSheet(
            f"QFrame#simple_expert_banner {{ background: {THEME.surface}; "
            f"border: 1px solid {THEME.border}; border-radius: 6px; padding: 6px; }}"
        )
        eb_lay = QtWidgets.QHBoxLayout(self.expert_banner_frame)
        eb_lay.setContentsMargins(8, 6, 8, 6)
        eb_lay.setSpacing(8)
        self.expert_banner_label = make_label("", color=THEME.text_muted)
        self.expert_banner_label.setWordWrap(True)
        self.expert_banner_btn = make_btn(
            "Switch to Expert Mode", self.switchToExpertRequested.emit
        )
        eb_lay.addWidget(self.expert_banner_label, 1)
        eb_lay.addWidget(self.expert_banner_btn)
        self.expert_banner_frame.hide()
        outer.addWidget(self.expert_banner_frame)

        # Scrollable 2-column 5-card body (matching Expert Mode's 2-column pages)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        body = QtWidgets.QWidget()
        self.columns_layout = QtWidgets.QHBoxLayout(body)
        self.columns_layout.setContentsMargins(4, 4, 8, 8)
        self.columns_layout.setSpacing(10)

        self.left_column = QtWidgets.QVBoxLayout()
        self.left_column.setSpacing(10)
        self.left_column.addWidget(self._build_model_card())
        self.left_column.addWidget(self._build_run_datasets_card())
        self.left_column.addWidget(self._build_captions_card())
        self.left_column.addStretch(1)

        self.right_column = QtWidgets.QVBoxLayout()
        self.right_column.setSpacing(10)
        self.right_column.addWidget(self._build_resolution_card())
        self.right_column.addWidget(self._build_length_lora_card())
        self.right_column.addStretch(1)

        self.columns_layout.addLayout(self.left_column, 1)
        self.columns_layout.addLayout(self.right_column, 1)

        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

    @staticmethod
    def _make_banner(color: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel("")
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            f"QLabel {{ background: {THEME.surface}; color: {color}; "
            f"border: 1px solid {color}; border-radius: 6px; padding: 8px 10px; }}"
        )
        lbl.hide()
        return lbl

    def _build_model_card(self) -> QtWidgets.QGroupBox:
        gb, lay = group_box("1. Model (MOSS-Image)", QtWidgets.QVBoxLayout, role="section")
        self.model_card_box = gb
        lay.setSpacing(8)

        # Model Type selector (MOSS-Image vs Anima)
        family_row = QtWidgets.QHBoxLayout()
        family_row.setSpacing(6)
        family_row.addWidget(make_label("Model Type:", color=THEME.text_muted))
        self.model_family_moss_btn = QtWidgets.QPushButton("MOSS-Image")
        self.model_family_moss_btn.setCheckable(True)
        self.model_family_moss_btn.setObjectName("simple_model_family_moss_btn")
        self.model_family_anima_btn = QtWidgets.QPushButton("Anima")
        self.model_family_anima_btn.setCheckable(True)
        self.model_family_anima_btn.setObjectName("simple_model_family_anima_btn")
        self._model_family_group = QtWidgets.QButtonGroup(self)
        self._model_family_group.setExclusive(True)
        self._model_family_group.addButton(self.model_family_moss_btn)
        self._model_family_group.addButton(self.model_family_anima_btn)
        self.model_family_moss_btn.clicked.connect(
            lambda: self._emit_patch({"modelFamily": "moss_image"})
        )
        self.model_family_anima_btn.clicked.connect(
            lambda: self._emit_patch({"modelFamily": "anima"})
        )
        family_row.addWidget(self.model_family_moss_btn)
        family_row.addWidget(self.model_family_anima_btn)
        family_row.addStretch(1)
        lay.addLayout(family_row)

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.setSpacing(6)
        self.model_dir_btn = QtWidgets.QPushButton("Model Directory")
        self.model_dir_btn.setCheckable(True)
        self.model_dir_btn.setObjectName("simple_model_dir_btn")
        self.model_files_btn = QtWidgets.QPushButton(
            "Single Files (Transformer + Text Encoder + VAE)"
        )
        self.model_files_btn.setCheckable(True)
        self.model_files_btn.setObjectName("simple_model_files_btn")
        self._model_mode_group = QtWidgets.QButtonGroup(self)
        self._model_mode_group.setExclusive(True)
        self._model_mode_group.addButton(self.model_dir_btn)
        self._model_mode_group.addButton(self.model_files_btn)
        self.model_dir_btn.clicked.connect(
            lambda: self._emit_patch({"modelSourceMode": "directory"})
        )
        self.model_files_btn.clicked.connect(
            lambda: self._emit_patch({"modelSourceMode": "single_files"})
        )
        mode_row.addWidget(self.model_dir_btn)
        mode_row.addWidget(self.model_files_btn)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)

        # Directory container
        self.dir_container = QtWidgets.QWidget()
        dir_form = QtWidgets.QFormLayout(self.dir_container)
        dir_form.setContentsMargins(0, 0, 0, 0)
        dir_form.setHorizontalSpacing(8)
        dir_form.setVerticalSpacing(6)
        self.model_path_edit, dir_row = self._make_path_row(
            kind="folder",
            placeholder="e.g. moss-image or /path/to/MOSS-Image",
            on_change=lambda text: self._emit_patch({"modelPath": text}),
        )
        self.model_path_edit.setObjectName("simple_model_path_edit")
        dir_form.addRow("Model Directory", dir_row)
        self.dir_hint_label = make_label(
            "Local Diffusers directory or Hugging Face ID containing transformer, text_encoder, and vae.",
            color=THEME.text_muted,
        )
        self.dir_hint_label.setWordWrap(True)
        dir_form.addRow("", self.dir_hint_label)
        lay.addWidget(self.dir_container)

        # Single Files container
        self.files_container = QtWidgets.QWidget()
        files_form = QtWidgets.QFormLayout(self.files_container)
        files_form.setContentsMargins(0, 0, 0, 0)
        files_form.setHorizontalSpacing(8)
        files_form.setVerticalSpacing(6)

        self.transformer_edit, tf_row = self._make_path_row(
            kind="file",
            placeholder="Select unquantized BF16/FP16 MOSS transformer .safetensors",
            on_change=lambda text: self._emit_patch({"transformerPath": text}),
        )
        self.transformer_edit.setObjectName("simple_transformer_edit")
        files_form.addRow("Transformer", tf_row)
        self.transformer_error_label = make_label("", color=DANGER)
        self.transformer_error_label.setObjectName("simple_transformer_error_label")
        self.transformer_error_label.setWordWrap(True)
        self.transformer_error_label.hide()
        files_form.addRow("", self.transformer_error_label)

        self.text_encoder_edit, te_row = self._make_path_row(
            kind="file",
            placeholder="Select unquantized BF16/FP16 Qwen3.5 text encoder .safetensors",
            on_change=lambda text: self._emit_patch({"textEncoderPath": text}),
        )
        self.text_encoder_edit.setObjectName("simple_text_encoder_edit")
        files_form.addRow("Text Encoder", te_row)
        self.text_encoder_error_label = make_label("", color=DANGER)
        self.text_encoder_error_label.setObjectName("simple_text_encoder_error_label")
        self.text_encoder_error_label.setWordWrap(True)
        self.text_encoder_error_label.hide()
        files_form.addRow("", self.text_encoder_error_label)

        self.vae_edit, vae_row = self._make_path_row(
            kind="file",
            placeholder="Select MOSS VAE .safetensors",
            on_change=lambda text: self._emit_patch({"vaePath": text}),
        )
        self.vae_edit.setObjectName("simple_vae_edit")
        files_form.addRow("VAE", vae_row)

        self.files_hint_label = make_label(
            "Uses bundled MOSS-Image configs and Qwen3.5 tokenizer automatically. "
            "Pre-quantized / int8_convrot transformer and text encoder checkpoints are blocked.",
            color=THEME.text_muted,
        )
        self.files_hint_label.setWordWrap(True)
        files_form.addRow("", self.files_hint_label)
        self.files_container.hide()
        lay.addWidget(self.files_container)

        return gb

    def _build_run_datasets_card(self) -> QtWidgets.QGroupBox:
        gb, lay = group_box("2. Run & Datasets", QtWidgets.QVBoxLayout, role="section")
        lay.setSpacing(8)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        run_row_w = QtWidgets.QWidget()
        run_row = QtWidgets.QHBoxLayout(run_row_w)
        run_row.setContentsMargins(0, 0, 0, 0)
        run_row.setSpacing(8)
        self.run_name_edit = QtWidgets.QLineEdit()
        self.run_name_edit.setObjectName("simple_run_name_edit")
        self.run_name_edit.setPlaceholderText("moss-lora")
        self.run_name_edit.textChanged.connect(
            lambda text: self._emit_patch({"runName": text})
        )
        self.autosave_chk = QtWidgets.QCheckBox("Autosave")
        self.autosave_chk.setObjectName("simple_autosave_chk")
        self.autosave_chk.setToolTip(
            "Save the current settings when starting training. When off, Save and Save As "
            "still work; Start uses a temporary TOML."
        )
        self.autosave_chk.toggled.connect(self._on_autosave_toggled)
        run_row.addWidget(self.run_name_edit, 1)
        run_row.addWidget(self.autosave_chk)
        form.addRow("Run Name", run_row_w)

        self.output_dir_edit, out_row = self._make_path_row(
            kind="folder",
            placeholder="output",
            on_change=lambda text: self._emit_patch({"outputDir": text}),
        )
        self.output_dir_edit.setObjectName("simple_output_dir_edit")
        form.addRow("Output Directory", out_row)
        lay.addLayout(form)

        ds_header = QtWidgets.QHBoxLayout()
        ds_header.addWidget(make_label("Dataset Folders", bold=True))
        ds_header.addStretch(1)
        self.add_subfolders_btn = make_btn("+ Add Subfolders", self._add_subfolders_dialog)
        self.add_subfolders_btn.setObjectName("simple_add_subfolders_btn")
        self.add_subfolders_btn.setToolTip(
            "Pick a parent folder and add every direct subfolder containing training images "
            "(or cached latents). Empty and non-image folders are skipped."
        )
        self.add_dataset_btn = make_btn("+ Add Dataset", self._add_dataset_row)
        self.add_dataset_btn.setObjectName("simple_add_dataset_btn")
        ds_header.addWidget(self.add_subfolders_btn)
        ds_header.addWidget(self.add_dataset_btn)
        lay.addLayout(ds_header)

        self.datasets_scan_status = make_label("", color=THEME.text_muted)
        self.datasets_scan_status.setObjectName("simple_datasets_scan_status")
        self.datasets_scan_status.setWordWrap(True)
        self.datasets_scan_status.hide()
        lay.addWidget(self.datasets_scan_status)

        self.datasets_table = QtWidgets.QTableWidget(0, 3)
        self.datasets_table.setObjectName("simple_datasets_table")
        self.datasets_table.setHorizontalHeaderLabels(["Dataset Folder", "Repeats", ""])
        self.datasets_table.verticalHeader().setVisible(False)
        self.datasets_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.datasets_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        ds_head = self.datasets_table.horizontalHeader()
        ds_head.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        ds_head.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Fixed)
        ds_head.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Fixed)
        ds_head.resizeSection(1, 110)
        ds_head.resizeSection(2, 86)
        self.datasets_table.setMinimumHeight(86)
        self.datasets_table.setMaximumHeight(220)
        lay.addWidget(self.datasets_table)

        return gb

    def _build_resolution_card(self) -> QtWidgets.QGroupBox:
        gb, lay = group_box("3. Resolution & Batching", QtWidgets.QVBoxLayout, role="section")
        lay.setSpacing(8)

        # Batching row
        batch_row = QtWidgets.QHBoxLayout()
        batch_row.setSpacing(6)
        batch_row.addWidget(make_label("Batching:", color=THEME.text_muted))
        self.batching_bucketing_btn = QtWidgets.QPushButton("Bucketing")
        self.batching_bucketing_btn.setCheckable(True)
        self.batching_bucketing_btn.setObjectName("simple_batching_bucketing_btn")
        self.batching_packed_btn = QtWidgets.QPushButton("Packed Native")
        self.batching_packed_btn.setCheckable(True)
        self.batching_packed_btn.setObjectName("simple_batching_packed_btn")
        self._batching_group = QtWidgets.QButtonGroup(self)
        self._batching_group.setExclusive(True)
        self._batching_group.addButton(self.batching_bucketing_btn)
        self._batching_group.addButton(self.batching_packed_btn)
        self.batching_bucketing_btn.clicked.connect(
            lambda: self._emit_patch({"batchingMode": "bucketing"})
        )
        self.batching_packed_btn.clicked.connect(
            lambda: self._emit_patch({"batchingMode": "packed"})
        )
        batch_row.addWidget(self.batching_bucketing_btn)
        batch_row.addWidget(self.batching_packed_btn)
        self.attention_badge = make_label("", color=THEME.text_muted)
        self.attention_badge.setObjectName("simple_attention_badge")
        batch_row.addSpacing(8)
        batch_row.addWidget(self.attention_badge)
        batch_row.addStretch(1)
        lay.addLayout(batch_row)

        # Resolution mode row
        res_row = QtWidgets.QHBoxLayout()
        res_row.setSpacing(6)
        res_row.addWidget(make_label("Resolution Mode:", color=THEME.text_muted))
        self.res_single_btn = QtWidgets.QPushButton("Single")
        self.res_single_btn.setCheckable(True)
        self.res_single_btn.setObjectName("simple_res_single_btn")
        self.res_multires_btn = QtWidgets.QPushButton("Multi-Res")
        self.res_multires_btn.setCheckable(True)
        self.res_multires_btn.setObjectName("simple_res_multires_btn")
        self.res_staged_btn = QtWidgets.QPushButton("Staged")
        self.res_staged_btn.setCheckable(True)
        self.res_staged_btn.setObjectName("simple_res_staged_btn")
        self._res_mode_group = QtWidgets.QButtonGroup(self)
        self._res_mode_group.setExclusive(True)
        self._res_mode_group.addButton(self.res_single_btn)
        self._res_mode_group.addButton(self.res_multires_btn)
        self._res_mode_group.addButton(self.res_staged_btn)
        self.res_single_btn.clicked.connect(
            lambda: self._emit_patch({"resolutionMode": "single"})
        )
        self.res_multires_btn.clicked.connect(
            lambda: self._emit_patch({"resolutionMode": "multires"})
        )
        self.res_staged_btn.clicked.connect(
            lambda: self._emit_patch({"resolutionMode": "staged"})
        )
        res_row.addWidget(self.res_single_btn)
        res_row.addWidget(self.res_multires_btn)
        res_row.addWidget(self.res_staged_btn)

        res_row.addSpacing(12)
        self.stage_unit_label = make_label("Stage Unit:", color=THEME.text_muted)
        self.stage_unit_combo = NoScrollComboBox()
        self.stage_unit_combo.setObjectName("simple_stage_unit_combo")
        self.stage_unit_combo.addItem("Steps (Share %)", "steps")
        self.stage_unit_combo.addItem("Total Epochs (Share %)", "epochs")
        self.stage_unit_combo.addItem("Explicit Epochs per Stage", "stage_epochs")
        self.stage_unit_combo.currentIndexChanged.connect(self._on_stage_unit_changed)
        res_row.addWidget(self.stage_unit_label)
        res_row.addWidget(self.stage_unit_combo)
        res_row.addStretch(1)
        lay.addLayout(res_row)

        # Unified resolution table
        self.res_table = QtWidgets.QTableWidget(0, 5)
        self.res_table.setObjectName("simple_res_table")
        self.res_table.setHorizontalHeaderLabels(
            ["Resolution (px)", "Batch Size", "Share %", "LR %", ""]
        )
        self.res_table.verticalHeader().setVisible(False)
        self.res_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.res_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        r_head = self.res_table.horizontalHeader()
        for col in range(4):
            r_head.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.Stretch)
        r_head.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.Fixed)
        r_head.resizeSection(4, 86)
        self.res_table.setMinimumHeight(86)
        self.res_table.setMaximumHeight(240)
        lay.addWidget(self.res_table)

        table_actions = QtWidgets.QHBoxLayout()
        self.add_res_btn = make_btn("+ Add Resolution", self._add_resolution_row)
        self.add_res_btn.setObjectName("simple_add_res_btn")
        table_actions.addWidget(self.add_res_btn)
        table_actions.addStretch(1)
        lay.addLayout(table_actions)

        # Staged exposure preview
        self.exposure_container = QtWidgets.QWidget()
        exp_lay = QtWidgets.QVBoxLayout(self.exposure_container)
        exp_lay.setContentsMargins(0, 4, 0, 0)
        exp_lay.setSpacing(6)
        exp_bar = QtWidgets.QHBoxLayout()
        self.stage_summary_label = make_label("", color=THEME.text_muted)
        self.stage_summary_label.setWordWrap(True)
        self.exposure_btn = make_btn("Calculate dataset exposure", self._scan_exposure)
        self.exposure_btn.setObjectName("simple_exposure_btn")
        exp_bar.addWidget(self.stage_summary_label, 1)
        exp_bar.addWidget(self.exposure_btn)
        exp_lay.addLayout(exp_bar)

        self.exposure_text = QtWidgets.QPlainTextEdit()
        self.exposure_text.setObjectName("simple_exposure_text")
        self.exposure_text.setReadOnly(True)
        self.exposure_text.setMaximumHeight(160)
        self.exposure_text.setPlaceholderText(
            "Click 'Calculate dataset exposure' to preview cached dataset presentations per stage."
        )
        self.exposure_text.hide()
        exp_lay.addWidget(self.exposure_text)
        self.exposure_container.hide()
        lay.addWidget(self.exposure_container)

        return gb

    def _build_length_lora_card(self) -> QtWidgets.QGroupBox:
        gb, lay = group_box("4. Training Length & LoRA", QtWidgets.QVBoxLayout, role="section")
        lay.setSpacing(8)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        # Duration row
        dur_w = QtWidgets.QWidget()
        dur_lay = QtWidgets.QHBoxLayout(dur_w)
        dur_lay.setContentsMargins(0, 0, 0, 0)
        dur_lay.setSpacing(6)
        self.length_epochs_btn = QtWidgets.QPushButton("Epochs")
        self.length_epochs_btn.setCheckable(True)
        self.length_epochs_btn.setObjectName("simple_length_epochs_btn")
        self.length_steps_btn = QtWidgets.QPushButton("Steps")
        self.length_steps_btn.setCheckable(True)
        self.length_steps_btn.setObjectName("simple_length_steps_btn")
        self._length_group = QtWidgets.QButtonGroup(self)
        self._length_group.setExclusive(True)
        self._length_group.addButton(self.length_epochs_btn)
        self._length_group.addButton(self.length_steps_btn)
        self.length_epochs_btn.clicked.connect(
            lambda: self._emit_patch({"lengthUnit": "epochs"})
        )
        self.length_steps_btn.clicked.connect(
            lambda: self._emit_patch({"lengthUnit": "steps"})
        )
        self.length_spin = NoScrollSpinBox()
        self.length_spin.setObjectName("simple_length_spin")
        self.length_spin.setLocale(QtCore.QLocale.c())
        self.length_spin.setRange(1, 10_000_000)
        self.length_spin.setMinimumWidth(110)
        self.length_spin.valueChanged.connect(
            lambda val: self._emit_patch({"lengthValue": int(val)})
        )
        self.stage_epochs_length_note = make_label(
            "Durations are set per stage in the Resolution & Batching table above.",
            color=THEME.text_muted,
        )
        self.stage_epochs_length_note.setWordWrap(True)
        self.stage_epochs_length_note.hide()
        dur_lay.addWidget(self.length_epochs_btn)
        dur_lay.addWidget(self.length_steps_btn)
        dur_lay.addWidget(self.length_spin)
        dur_lay.addWidget(self.stage_epochs_length_note, 1)
        dur_lay.addStretch(1)
        form.addRow("Duration", dur_w)

        # Rank row
        rank_w = QtWidgets.QWidget()
        rank_lay = QtWidgets.QHBoxLayout(rank_w)
        rank_lay.setContentsMargins(0, 0, 0, 0)
        rank_lay.setSpacing(6)
        self.rank_preset_btns: dict[int, QtWidgets.QPushButton] = {}
        for r in _RANK_PRESETS:
            btn = QtWidgets.QPushButton(str(r))
            btn.setCheckable(True)
            btn.setFixedWidth(44)
            btn.clicked.connect(lambda _checked=False, rank=r: self._emit_patch({"rank": rank}))
            rank_lay.addWidget(btn)
            self.rank_preset_btns[r] = btn
        self.rank_spin = NoScrollSpinBox()
        self.rank_spin.setObjectName("simple_rank_spin")
        self.rank_spin.setLocale(QtCore.QLocale.c())
        self.rank_spin.setRange(1, 1024)
        self.rank_spin.setSingleStep(4)
        self.rank_spin.setMinimumWidth(88)
        self.rank_spin.valueChanged.connect(
            lambda val: self._emit_patch({"rank": int(val)})
        )
        self.alpha_note = make_label("alpha = rank (16)", color=THEME.text_muted)
        self.alpha_note.setObjectName("simple_alpha_note")
        rank_lay.addWidget(self.rank_spin)
        rank_lay.addWidget(self.alpha_note)
        rank_lay.addStretch(1)
        form.addRow("LoRA Rank", rank_w)

        # Learning rate row
        lr_w = QtWidgets.QWidget()
        lr_lay = QtWidgets.QHBoxLayout(lr_w)
        lr_lay.setContentsMargins(0, 0, 0, 0)
        lr_lay.setSpacing(8)
        self.lr_edit = QtWidgets.QLineEdit()
        self.lr_edit.setObjectName("simple_lr_edit")
        self.lr_edit.setPlaceholderText("4e-4")
        self.lr_edit.setMaximumWidth(160)
        self.lr_edit.textChanged.connect(self._on_lr_changed)
        self.lr_edit.editingFinished.connect(self._resync_from_view)
        self.lr_hint_label = make_label("Default: 4e-4 (AdamW8bit + ReREX)", color=THEME.text_muted)
        self.lr_hint_label.setObjectName("simple_lr_hint")
        lr_lay.addWidget(self.lr_edit)
        lr_lay.addWidget(self.lr_hint_label)
        lr_lay.addStretch(1)
        form.addRow("Learning Rate", lr_w)

        lay.addLayout(form)

        # Compact auto-defaults summary footer
        summary_frame = QtWidgets.QWidget()
        set_role(summary_frame, "panel")
        sf_lay = QtWidgets.QHBoxLayout(summary_frame)
        sf_lay.setContentsMargins(10, 7, 10, 7)
        self.defaults_summary_label = make_label(
            f"Managed automatically: {SIMPLE_DEFAULT_SUMMARY}",
            color=THEME.text_muted,
        )
        self.defaults_summary_label.setObjectName("simple_defaults_summary")
        self.defaults_summary_label.setWordWrap(True)
        sf_lay.addWidget(self.defaults_summary_label, 1)
        lay.addWidget(summary_frame)

        return gb

    def _build_captions_card(self) -> QtWidgets.QGroupBox:
        gb, lay = group_box(
            "5. Captions & Augmentations", QtWidgets.QVBoxLayout, role="section"
        )
        lay.setSpacing(8)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        # Caption variations per image
        vars_w = QtWidgets.QWidget()
        vars_lay = QtWidgets.QHBoxLayout(vars_w)
        vars_lay.setContentsMargins(0, 0, 0, 0)
        vars_lay.setSpacing(8)
        self.caption_variations_spin = NoScrollSpinBox()
        self.caption_variations_spin.setObjectName("simple_caption_variations_spin")
        self.caption_variations_spin.setLocale(QtCore.QLocale.c())
        self.caption_variations_spin.setRange(0, 200)
        self.caption_variations_spin.setMinimumWidth(84)
        self.caption_variations_spin.setToolTip(
            "Augmented caption variants cached per image (0 = fixed-caption RAM cache; "
            ">= 1 = persistent SQLite cache supporting mixing & augmentations)."
        )
        self.caption_variations_spin.valueChanged.connect(
            lambda val: self._emit_patch({"captionVariations": int(val)})
        )
        self.vars_hint_label = make_label(
            "0 = fixed captions; >= 1 enables persistent variation caching",
            color=THEME.text_muted,
        )
        self.vars_hint_label.setObjectName("simple_vars_hint")
        vars_lay.addWidget(self.caption_variations_spin)
        vars_lay.addWidget(self.vars_hint_label, 1)
        form.addRow("Caption Variants", vars_w)

        # Caption mode
        self.caption_mode_combo = NoScrollComboBox()
        self.caption_mode_combo.setObjectName("simple_caption_mode_combo")
        for label, mode_val in (
            ("Tags", "tags"),
            ("Natural Language", "nl"),
            ("Mixed (tags + NL)", "mixed"),
            ("Tags + JSON", "mixed_json"),
            ("Tags + JSON + boxes", "mixed_json_layout"),
        ):
            self.caption_mode_combo.addItem(label, mode_val)
        self.caption_mode_combo.currentIndexChanged.connect(
            self._on_caption_mode_changed
        )
        form.addRow("Caption Mode", self.caption_mode_combo)

        # Dynamic mixed weights container (shown only for mixed modes)
        self.mixed_weights_container = QtWidgets.QWidget()
        self.mixed_weights_container.setObjectName("simple_mixed_weights_container")
        mw_grid = QtWidgets.QGridLayout(self.mixed_weights_container)
        mw_grid.setContentsMargins(0, 2, 0, 2)
        mw_grid.setHorizontalSpacing(8)
        mw_grid.setVerticalSpacing(4)
        self.mixed_weight_spins: dict[str, NoScrollDoubleSpinBox] = {}
        self.mixed_weight_labels: dict[str, QtWidgets.QLabel] = {}
        self._active_weight_keys: list[str] = []
        all_weight_keys = list(
            dict.fromkeys(
                k for m in SIMPLE_MIXED_MODES for k in MIX_DEFAULTS[m].keys()
            )
        )
        for idx, key in enumerate(all_weight_keys):
            lbl = make_label(
                CAPTION_WEIGHT_LABELS.get(key, key), color=THEME.text_muted
            )
            spin = NoScrollDoubleSpinBox()
            spin.setObjectName(f"simple_weight_{key}")
            spin.setLocale(QtCore.QLocale.c())
            spin.setRange(0.0, 1000.0)
            spin.setDecimals(2)
            spin.setSingleStep(5.0)
            spin.setMinimumWidth(72)
            spin.valueChanged.connect(self._on_mixed_weights_changed)
            row_i, col_pair = divmod(idx, 2)
            mw_grid.addWidget(lbl, row_i, col_pair * 2)
            mw_grid.addWidget(spin, row_i, col_pair * 2 + 1)
            self.mixed_weight_labels[key] = lbl
            self.mixed_weight_spins[key] = spin
        self.mixed_weights_row_label = QtWidgets.QLabel("Mixed Weights")
        self.mixed_weights_row_label.hide()
        self.mixed_weights_container.hide()
        form.addRow(self.mixed_weights_row_label, self.mixed_weights_container)

        # Shuffle tags + Pin first N tags
        shuffle_w = QtWidgets.QWidget()
        shuffle_lay = QtWidgets.QHBoxLayout(shuffle_w)
        shuffle_lay.setContentsMargins(0, 0, 0, 0)
        shuffle_lay.setSpacing(8)
        self.shuffle_tags_chk = QtWidgets.QCheckBox("Shuffle tags")
        self.shuffle_tags_chk.setObjectName("simple_shuffle_tags_chk")
        self.shuffle_tags_chk.toggled.connect(
            lambda checked: self._emit_patch({"shuffleTags": bool(checked)})
        )
        self.shuffle_keep_first_n_spin = NoScrollSpinBox()
        self.shuffle_keep_first_n_spin.setObjectName("simple_shuffle_keep_first_n_spin")
        self.shuffle_keep_first_n_spin.setLocale(QtCore.QLocale.c())
        self.shuffle_keep_first_n_spin.setRange(0, 20)
        self.shuffle_keep_first_n_spin.setMinimumWidth(64)
        self.shuffle_keep_first_n_spin.setToolTip(
            "Hold the first N tags in place while shuffling or dropping the rest."
        )
        self.shuffle_keep_first_n_spin.valueChanged.connect(
            lambda val: self._emit_patch({"shuffleKeepFirstN": int(val)})
        )
        shuffle_lay.addWidget(self.shuffle_tags_chk)
        shuffle_lay.addSpacing(8)
        shuffle_lay.addWidget(make_label("Pin first N:", color=THEME.text_muted))
        shuffle_lay.addWidget(self.shuffle_keep_first_n_spin)
        shuffle_lay.addStretch(1)
        form.addRow("Tag Order", shuffle_w)

        # Tag dropout + Min tags kept
        tdrop_w = QtWidgets.QWidget()
        tdrop_lay = QtWidgets.QHBoxLayout(tdrop_w)
        tdrop_lay.setContentsMargins(0, 0, 0, 0)
        tdrop_lay.setSpacing(8)
        self.tag_dropout_spin = NoScrollDoubleSpinBox()
        self.tag_dropout_spin.setObjectName("simple_tag_dropout_spin")
        self.tag_dropout_spin.setLocale(QtCore.QLocale.c())
        self.tag_dropout_spin.setRange(0.0, 1.0)
        self.tag_dropout_spin.setDecimals(2)
        self.tag_dropout_spin.setSingleStep(0.05)
        self.tag_dropout_spin.setMinimumWidth(76)
        self.tag_dropout_spin.setToolTip("Fraction of tags dropped per sample (0.0 to 1.0).")
        self.tag_dropout_spin.valueChanged.connect(
            lambda val: self._emit_patch({"tagDropout": round(float(val), 6)})
        )
        self.min_tags_kept_spin = NoScrollSpinBox()
        self.min_tags_kept_spin.setObjectName("simple_min_tags_kept_spin")
        self.min_tags_kept_spin.setLocale(QtCore.QLocale.c())
        self.min_tags_kept_spin.setRange(0, 50)
        self.min_tags_kept_spin.setMinimumWidth(64)
        self.min_tags_kept_spin.setToolTip("Tag dropout never drops below this many tags.")
        self.min_tags_kept_spin.valueChanged.connect(
            lambda val: self._emit_patch({"minTagsKept": int(val)})
        )
        tdrop_lay.addWidget(self.tag_dropout_spin)
        tdrop_lay.addSpacing(8)
        tdrop_lay.addWidget(make_label("Min tags kept:", color=THEME.text_muted))
        tdrop_lay.addWidget(self.min_tags_kept_spin)
        tdrop_lay.addStretch(1)
        form.addRow("Tag Dropout", tdrop_w)

        # Caption dropout (CFG)
        cdrop_w = QtWidgets.QWidget()
        cdrop_lay = QtWidgets.QHBoxLayout(cdrop_w)
        cdrop_lay.setContentsMargins(0, 0, 0, 0)
        cdrop_lay.setSpacing(8)
        self.caption_dropout_spin = NoScrollDoubleSpinBox()
        self.caption_dropout_spin.setObjectName("simple_caption_dropout_spin")
        self.caption_dropout_spin.setLocale(QtCore.QLocale.c())
        self.caption_dropout_spin.setRange(0.0, 1.0)
        self.caption_dropout_spin.setDecimals(2)
        self.caption_dropout_spin.setSingleStep(0.05)
        self.caption_dropout_spin.setMinimumWidth(76)
        self.caption_dropout_spin.setToolTip(
            "Fraction of samples trained with an empty caption (CFG conditioning, 0.0 to 1.0)."
        )
        self.caption_dropout_spin.valueChanged.connect(
            lambda val: self._emit_patch({"captionDropout": round(float(val), 6)})
        )
        cdrop_lay.addWidget(self.caption_dropout_spin)
        cdrop_lay.addWidget(
            make_label("Empty caption rate (CFG, 0–1)", color=THEME.text_muted)
        )
        cdrop_lay.addStretch(1)
        form.addRow("Caption Dropout", cdrop_w)

        # Protected tags
        self.protected_tags_edit = QtWidgets.QLineEdit()
        self.protected_tags_edit.setObjectName("simple_protected_tags_edit")
        self.protected_tags_edit.setPlaceholderText("trigger, character name, ...")
        self.protected_tags_edit.setToolTip(
            "Comma-separated tags that are never dropped or shuffled."
        )
        self.protected_tags_edit.textChanged.connect(self._on_protected_tags_changed)
        self.protected_tags_edit.editingFinished.connect(self._resync_from_view)
        form.addRow("Protected Tags", self.protected_tags_edit)

        # Prose sentence shuffling
        prose_w = QtWidgets.QWidget()
        prose_lay = QtWidgets.QHBoxLayout(prose_w)
        prose_lay.setContentsMargins(0, 0, 0, 0)
        prose_lay.setSpacing(10)
        self.nl_shuffle_sentences_chk = QtWidgets.QCheckBox("Shuffle prose sentences")
        self.nl_shuffle_sentences_chk.setObjectName("simple_nl_shuffle_sentences_chk")
        self.nl_shuffle_sentences_chk.toggled.connect(
            lambda checked: self._emit_patch({"nlShuffleSentences": bool(checked)})
        )
        self.nl_keep_first_sentence_chk = QtWidgets.QCheckBox("Pin first sentence")
        self.nl_keep_first_sentence_chk.setObjectName("simple_nl_keep_first_sentence_chk")
        self.nl_keep_first_sentence_chk.toggled.connect(
            lambda checked: self._emit_patch({"nlKeepFirstSentence": bool(checked)})
        )
        prose_lay.addWidget(self.nl_shuffle_sentences_chk)
        prose_lay.addWidget(self.nl_keep_first_sentence_chk)
        prose_lay.addStretch(1)
        form.addRow("Prose Order", prose_w)

        lay.addLayout(form)
        return gb

    def _make_path_row(
        self,
        *,
        kind: str,
        placeholder: str,
        on_change,
    ) -> tuple[QtWidgets.QLineEdit, QtWidgets.QWidget]:
        holder = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        line = QtWidgets.QLineEdit()
        line.setPlaceholderText(placeholder)
        browse = make_btn("Browse")
        browse.setFixedWidth(80)

        def pick():
            start = usable_dialog_start(line.text())
            if kind == "folder":
                chosen = QtWidgets.QFileDialog.getExistingDirectory(
                    holder, "Select folder", start
                )
            else:
                chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                    holder,
                    "Select checkpoint file",
                    start,
                    "Safetensors (*.safetensors);;All files (*)",
                )
            if chosen:
                line.setText(chosen)

        browse.clicked.connect(pick)
        line.textChanged.connect(lambda text: on_change(text))
        row.addWidget(line, 1)
        row.addWidget(browse)
        return line, holder

    # ---------------------------------------------------------------- helpers

    def _emit_patch(self, patch: dict[str, Any]) -> None:
        if self._applying:
            return
        self.patchRequested.emit(patch)

    def _on_autosave_toggled(self, checked: bool) -> None:
        if not self._applying:
            self.autosaveToggled.emit(bool(checked))

    def _on_stage_unit_changed(self, _index: int) -> None:
        if self._applying:
            return
        unit = self.stage_unit_combo.currentData()
        if unit in ("steps", "epochs", "stage_epochs"):
            self._emit_patch({"stageUnit": unit})

    def _on_caption_mode_changed(self, _index: int) -> None:
        if self._applying:
            return
        mode = self.caption_mode_combo.currentData()
        if mode:
            self._emit_patch({"captionMode": mode})

    def _on_mixed_weights_changed(self, *_args) -> None:
        if self._applying or not self._active_weight_keys:
            return
        weights = {
            k: round(float(self.mixed_weight_spins[k].value()), 6)
            for k in self._active_weight_keys
            if k in self.mixed_weight_spins
        }
        self._emit_patch({"mixedWeights": weights})

    def _on_protected_tags_changed(self, text: str) -> None:
        if self._applying:
            return
        tags = sorted(
            {p.strip().lower() for p in text.replace("\n", ",").split(",") if p.strip()}
        )
        self._emit_patch({"protectedTags": tags})

    def _resync_from_view(self) -> None:
        if self._applying or not self._view:
            return
        self.set_view(self._view)

    def _on_lr_changed(self, text: str) -> None:
        if self._applying:
            return
        cleaned = text.strip()
        if not cleaned:
            return
        try:
            val = float(cleaned)
        except ValueError:
            return
        if math.isfinite(val) and val > 0:
            self._emit_patch({"lr": val})

    @staticmethod
    def _set_line_if_changed(line: QtWidgets.QLineEdit, value: str) -> None:
        if line.text() == value:
            return
        if line.hasFocus() and line.text().strip() == value.strip():
            return
        pos = line.cursorPosition()
        line.setText(value)
        line.setCursorPosition(min(pos, len(value)))

    def set_autosave(self, enabled: bool) -> None:
        prev = self._applying
        self._applying = True
        try:
            self.autosave_chk.setChecked(bool(enabled))
        finally:
            self._applying = prev

    # ---------------------------------------------------------------- datasets table

    def _insert_dataset_row(self, path: str = "", repeats: float = 1.0) -> None:
        idx = self.datasets_table.rowCount()
        self.datasets_table.insertRow(idx)

        holder = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(holder)
        hl.setContentsMargins(2, 2, 2, 2)
        hl.setSpacing(4)
        line = QtWidgets.QLineEdit(path)
        line.setPlaceholderText("Select folder containing training images…")
        browse = make_btn("Browse")
        browse.setFixedWidth(70)

        def pick():
            start = usable_dialog_start(line.text())
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                holder, "Select dataset folder", start
            )
            if chosen:
                line.setText(chosen)

        browse.clicked.connect(pick)
        line.textChanged.connect(self._emit_datasets_patch)
        hl.addWidget(line, 1)
        hl.addWidget(browse)

        rep = NoScrollDoubleSpinBox()
        rep.setLocale(QtCore.QLocale.c())
        rep.setRange(0.0, 100_000.0)
        rep.setDecimals(3)
        rep.setSingleStep(0.5)
        rep.setValue(float(repeats))
        rep.valueChanged.connect(self._emit_datasets_patch)

        rem_holder = QtWidgets.QWidget()
        rl = QtWidgets.QHBoxLayout(rem_holder)
        rl.setContentsMargins(2, 2, 2, 2)
        rem = make_btn("Remove")
        rem.setFixedWidth(72)
        rem.clicked.connect(lambda _checked=False, w=rem_holder: self._remove_dataset_row(w))
        rl.addWidget(rem)

        self.datasets_table.setCellWidget(idx, 0, holder)
        self.datasets_table.setCellWidget(idx, 1, rep)
        self.datasets_table.setCellWidget(idx, 2, rem_holder)
        self.datasets_table.setRowHeight(
            idx, max(38, line.sizeHint().height() + 8, rep.sizeHint().height() + 8)
        )

    def _read_datasets_table(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i in range(self.datasets_table.rowCount()):
            cell = self.datasets_table.cellWidget(i, 0)
            rep = self.datasets_table.cellWidget(i, 1)
            if cell is None or rep is None:
                continue
            line = cell.findChild(QtWidgets.QLineEdit)
            if line is None:
                continue
            p = line.text().strip()
            if p:
                rows.append({"path": p, "num_repeats": float(rep.value())})
        return rows

    def _emit_datasets_patch(self, *_args) -> None:
        if self._applying:
            return
        self._emit_patch({"datasets": self._read_datasets_table()})

    def _add_dataset_row(self) -> None:
        # Insert a draft blank row directly so focus and existing rows are preserved
        # until the user enters or browses a folder path.
        prev = self._applying
        self._applying = True
        try:
            self._insert_dataset_row("", 1.0)
        finally:
            self._applying = prev

    def _add_subfolders_dialog(self) -> None:
        current = self._read_datasets_table()
        start = usable_dialog_start(current[-1]["path"] if current else "")
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select parent folder containing dataset subfolders", start
        )
        if not chosen:
            return
        try:
            self.import_subfolders(chosen)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Add Subfolders", str(exc))

    def import_subfolders(self, root_path: str) -> dict[str, Any]:
        from ..ui_core.dataset_discovery import (
            format_subfolder_scan_summary,
            merge_discovered_paths,
            scan_dataset_subfolders,
        )

        scan = scan_dataset_subfolders(root_path)
        current = self._read_datasets_table()
        new_folders, duplicates = merge_discovered_paths(
            [row["path"] for row in current], scan["folders"]
        )
        if new_folders:
            prev = self._applying
            self._applying = True
            try:
                if self.datasets_table.rowCount() == 1 and not current:
                    self.datasets_table.setRowCount(0)
                for item in new_folders:
                    self._insert_dataset_row(item["path"], 1.0)
            finally:
                self._applying = prev
            self._emit_datasets_patch()
        summary = format_subfolder_scan_summary(
            scan, added_count=len(new_folders), duplicate_count=duplicates
        )
        self.datasets_scan_status.setText(summary)
        self.datasets_scan_status.show()
        return {**scan, "added": len(new_folders), "duplicates": duplicates, "summary": summary}

    def _remove_dataset_row(self, marker_widget: QtWidgets.QWidget) -> None:
        target = -1
        for i in range(self.datasets_table.rowCount()):
            if self.datasets_table.cellWidget(i, 2) is marker_widget:
                target = i
                break
        if target < 0:
            return
        self.datasets_table.removeRow(target)
        if self.datasets_table.rowCount() == 0:
            prev = self._applying
            self._applying = True
            try:
                self._insert_dataset_row("", 1.0)
            finally:
                self._applying = prev
        self._emit_datasets_patch()

    def _sync_datasets_table(self, datasets: list[dict[str, Any]]) -> None:
        desired = [
            {"path": str(d.get("path") or "").strip(), "num_repeats": float(d.get("num_repeats", 1.0))}
            for d in datasets
            if str(d.get("path") or "").strip()
        ]
        current = self._read_datasets_table()
        if (
            self.datasets_table.rowCount() > 0
            and len(current) == len(desired)
            and all(
                c["path"] == d["path"] and math.isclose(c["num_repeats"], d["num_repeats"], abs_tol=1e-6)
                for c, d in zip(current, desired)
            )
        ):
            return
        self.datasets_table.setRowCount(0)
        if not desired:
            self._insert_dataset_row("", 1.0)
            return
        for item in desired:
            self._insert_dataset_row(item["path"], item["num_repeats"])

    # ---------------------------------------------------------------- resolution table

    def _insert_resolution_row(
        self, row_data: dict[str, Any], *, res_mode: str, stage_unit: str, total_rows: int
    ) -> None:
        idx = self.res_table.rowCount()
        self.res_table.insertRow(idx)

        res_spin = NoScrollSpinBox()
        res_spin.setLocale(QtCore.QLocale.c())
        res_spin.setRange(64, 8192)
        res_spin.setSingleStep(64)
        res_spin.setKeyboardTracking(False)
        res_spin.setValue(int(row_data.get("resolution", 1024)))
        res_spin.valueChanged.connect(self._emit_resolution_rows_patch)

        bs_spin = NoScrollSpinBox()
        bs_spin.setLocale(QtCore.QLocale.c())
        bs_spin.setRange(1, 512)
        bs_spin.setSingleStep(1)
        bs_spin.setValue(int(row_data.get("batch_size", 4)))
        bs_spin.valueChanged.connect(self._emit_resolution_rows_patch)

        budget_spin = NoScrollDoubleSpinBox()
        budget_spin.setLocale(QtCore.QLocale.c())
        if stage_unit == "stage_epochs":
            budget_spin.setRange(0.05, 100_000.0)
            budget_spin.setDecimals(2)
            budget_spin.setSingleStep(0.5)
            budget_spin.setSuffix("")
            budget_spin.setValue(float(row_data.get("epochs", 1.0)))
        else:
            budget_spin.setRange(0.1, 100.0)
            budget_spin.setDecimals(2)
            budget_spin.setSingleStep(5.0)
            budget_spin.setSuffix(" %")
            budget_spin.setValue(float(row_data.get("share", 1.0)) * 100.0)
        budget_spin.valueChanged.connect(self._emit_resolution_rows_patch)
        budget_spin.editingFinished.connect(self._resync_from_view)

        lr_spin = NoScrollDoubleSpinBox()
        lr_spin.setLocale(QtCore.QLocale.c())
        lr_spin.setRange(1.0, MAX_STAGE_LR_MUL * 100.0)
        lr_spin.setDecimals(1)
        lr_spin.setSingleStep(10.0)
        lr_spin.setSuffix(" %")
        lr_spin.setValue(float(row_data.get("lr_mul", 1.0)) * 100.0)
        lr_spin.setToolTip("Stage learning rate multiplier (100% = base LR, max 300%).")
        lr_spin.valueChanged.connect(self._emit_resolution_rows_patch)

        rem_holder = QtWidgets.QWidget()
        rl = QtWidgets.QHBoxLayout(rem_holder)
        rl.setContentsMargins(2, 2, 2, 2)
        rem = make_btn("Remove")
        rem.setFixedWidth(72)
        rem.setEnabled(total_rows > 1)
        rem.clicked.connect(lambda _checked=False, w=rem_holder: self._remove_resolution_row(w))
        rl.addWidget(rem)

        self.res_table.setCellWidget(idx, 0, res_spin)
        self.res_table.setCellWidget(idx, 1, bs_spin)
        self.res_table.setCellWidget(idx, 2, budget_spin)
        self.res_table.setCellWidget(idx, 3, lr_spin)
        self.res_table.setCellWidget(idx, 4, rem_holder)
        self.res_table.setRowHeight(idx, max(38, res_spin.sizeHint().height() + 8))

    def _read_resolution_rows(self) -> list[dict[str, Any]]:
        stage_unit = self._table_stage_unit or self._view.get("stageUnit", "steps")
        existing = self._view.get("resolutionRows") or []
        rows: list[dict[str, Any]] = []
        for i in range(self.res_table.rowCount()):
            res_w = self.res_table.cellWidget(i, 0)
            bs_w = self.res_table.cellWidget(i, 1)
            budget_w = self.res_table.cellWidget(i, 2)
            lr_w = self.res_table.cellWidget(i, 3)
            if not (res_w and bs_w and budget_w and lr_w):
                continue
            prev_row = existing[i] if i < len(existing) else {}
            if stage_unit == "stage_epochs":
                share = prev_row.get("share")
                epochs = float(budget_w.value())
            else:
                share = max(0.0001, float(budget_w.value()) / 100.0)
                epochs = prev_row.get("epochs", 1.0)
            rows.append(
                {
                    "resolution": int(res_w.value()),
                    "batch_size": int(bs_w.value()),
                    "share": share,
                    "epochs": epochs,
                    "lr_mul": max(0.01, float(lr_w.value()) / 100.0),
                }
            )
        return rows

    def _emit_resolution_rows_patch(self, *_args) -> None:
        if self._applying:
            return
        rows = self._read_resolution_rows()
        if rows:
            self._emit_patch({"resolutionRows": rows})

    def _add_resolution_row(self) -> None:
        rows = self._read_resolution_rows()
        used = {r["resolution"] for r in rows}
        next_res = next((t for t in _SUGGESTED_TIERS if t not in used), None)
        if next_res is None:
            last = rows[-1]["resolution"] if rows else 1024
            next_res = min(8192, last + 256)
        last_bs = rows[-1]["batch_size"] if rows else 4
        new_row = {
            "resolution": int(next_res),
            "batch_size": int(last_bs),
            "share": None,
            "epochs": 1.0,
            "lr_mul": 1.0,
        }
        self._emit_patch({"resolutionRows": rows + [new_row]})

    def _remove_resolution_row(self, marker_widget: QtWidgets.QWidget) -> None:
        target = -1
        for i in range(self.res_table.rowCount()):
            if self.res_table.cellWidget(i, 4) is marker_widget:
                target = i
                break
        rows = self._read_resolution_rows()
        if target < 0 or len(rows) <= 1:
            return
        remaining = [r for i, r in enumerate(rows) if i != target]
        self._emit_patch({"resolutionRows": remaining})

    def _sync_resolution_table(self, view: dict[str, Any]) -> None:
        res_mode = view.get("resolutionMode", "single")
        stage_unit = view.get("stageUnit", "steps")
        rows = view.get("resolutionRows") or []
        is_staged = res_mode == "staged"
        is_single = res_mode == "single"

        self.res_table.horizontalHeaderItem(2).setText(
            "Epochs" if stage_unit == "stage_epochs" else "Share %"
        )
        self.res_table.setColumnHidden(2, not is_staged)
        self.res_table.setColumnHidden(3, not is_staged)
        self.res_table.setColumnHidden(4, is_single)
        self.add_res_btn.setVisible(not is_single)
        self.add_res_btn.setText("+ Add Stage" if is_staged else "+ Add Resolution")

        same_shape = (
            self.res_table.rowCount() == len(rows)
            and self._table_res_mode == res_mode
            and self._table_stage_unit == stage_unit
        )
        if same_shape:
            for i, row_data in enumerate(rows):
                res_w = self.res_table.cellWidget(i, 0)
                bs_w = self.res_table.cellWidget(i, 1)
                budget_w = self.res_table.cellWidget(i, 2)
                lr_w = self.res_table.cellWidget(i, 3)
                rem_holder = self.res_table.cellWidget(i, 4)
                if res_w and not res_w.hasFocus():
                    val = int(row_data.get("resolution", 1024))
                    if res_w.value() != val:
                        res_w.setValue(val)
                if bs_w and not bs_w.hasFocus():
                    val = int(row_data.get("batch_size", 4))
                    if bs_w.value() != val:
                        bs_w.setValue(val)
                if budget_w and not budget_w.hasFocus():
                    target_b = (
                        float(row_data.get("epochs", 1.0))
                        if stage_unit == "stage_epochs"
                        else float(row_data.get("share", 1.0)) * 100.0
                    )
                    if not math.isclose(budget_w.value(), target_b, abs_tol=1e-4):
                        budget_w.setValue(target_b)
                if lr_w and not lr_w.hasFocus():
                    target_lr = float(row_data.get("lr_mul", 1.0)) * 100.0
                    if not math.isclose(lr_w.value(), target_lr, abs_tol=1e-4):
                        lr_w.setValue(target_lr)
                if rem_holder is not None:
                    rem_btn = rem_holder.findChild(QtWidgets.QPushButton)
                    if rem_btn is not None:
                        rem_btn.setEnabled(len(rows) > 1)
        else:
            self.res_table.setRowCount(0)
            for row_data in rows:
                self._insert_resolution_row(
                    row_data, res_mode=res_mode, stage_unit=stage_unit, total_rows=len(rows)
                )
            self._table_res_mode = res_mode
            self._table_stage_unit = stage_unit

    # ---------------------------------------------------------------- exposure preview

    def set_exposure_context(self, flat: dict[str, Any], world: int) -> None:
        key = repr((flat, world))
        self._exposure_context = (copy.deepcopy(flat), int(world), key)
        if self._exposure_key is not None and key != self._exposure_key and self.exposure_text.isVisible():
            self.exposure_text.setPlainText("Settings changed. Recalculate dataset exposure.")
        self._update_stage_summary(flat, int(world))

    def _update_stage_summary(self, flat: dict[str, Any], world: int) -> None:
        if not flat.get("resolution_schedule.enabled"):
            self.stage_summary_label.setText("")
            return
        stages = flat.get("resolution_schedule.stages") or []
        unit = flat.get("resolution_schedule.unit", "steps")
        total = flat.get("train.epochs" if unit == "epochs" else "train.max_steps")
        accum = int(flat.get("train.gradient_accumulation_steps") or 1)
        batches = flat.get("train.batch_size")
        try:
            budgets = ResolutionSchedule(enabled=True, stages=stages, unit=unit).budgets(total)
            parts = []
            for stage, budget in zip(stages, budgets):
                res = stage["resolution"]
                bs = batches.get(res, "?") if isinstance(batches, dict) else batches
                eff = bs * world * accum if isinstance(bs, int) else "?"
                label = f"{budget:g} ep" if unit != "steps" else f"{budget} steps"
                parts.append(f"{res}px: {label} (eff. batch {eff})")
            self.stage_summary_label.setText("  ·  ".join(parts))
        except (ValueError, TypeError, KeyError) as exc:
            self.stage_summary_label.setText(str(exc))

    def _scan_exposure(self) -> None:
        from ..ui_core.stage_preview import preview_stages

        if self._exposure_context is None:
            return
        flat, world, key = self._exposure_context
        self.exposure_btn.setEnabled(False)
        self.exposure_text.show()
        self.exposure_text.setPlainText("Scanning dataset…")

        def work():
            try:
                text = preview_stages(flat, world)["text"]
            except Exception as exc:
                text = str(exc)
            try:
                self._exposure_ready.emit(text, key)
            except RuntimeError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _show_exposure(self, text: str, key: str) -> None:
        self.exposure_btn.setEnabled(True)
        self._exposure_key = key
        if self._exposure_context is not None and self._exposure_context[2] == key:
            self.exposure_text.setPlainText(text)
        else:
            self.exposure_text.setPlainText("Settings changed. Recalculate dataset exposure.")

    # ---------------------------------------------------------------- view sync

    @staticmethod
    def _format_lr(value: float) -> str:
        if not math.isfinite(value):
            return ""
        if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            mantissa, exp = f"{value:.12e}".split("e")
            mantissa = mantissa.rstrip("0").rstrip(".")
            return f"{mantissa}e{int(exp)}"
        return f"{value:g}"

    def set_view(self, view: dict[str, Any]) -> None:
        """Render a ``derive_simple_view(...)`` dictionary into all Simple Mode controls."""
        self._view = copy.deepcopy(view)
        self._applying = True
        try:
            # Banners
            compat_errors = view.get("compatErrors") or []
            if compat_errors:
                self.compat_banner.setText("\n".join(f"✗ {e}" for e in compat_errors))
                self.compat_banner.show()
            else:
                self.compat_banner.hide()

            auto_notes = view.get("autoNotes") or []
            if auto_notes:
                self.auto_notes_banner.setText("\n".join(f"• {n}" for n in auto_notes))
                self.auto_notes_banner.show()
            else:
                self.auto_notes_banner.hide()

            expert_reasons = view.get("expertReasons") or []
            if expert_reasons:
                preview = "; ".join(expert_reasons[:3])
                more = f" (+{len(expert_reasons) - 3} more)" if len(expert_reasons) > 3 else ""
                self.expert_banner_label.setText(
                    f"Preserving {len(expert_reasons)} Expert setting(s) from this config: {preview}{more}"
                )
                self.expert_banner_frame.show()
            else:
                self.expert_banner_frame.hide()

            # Card 1: Model
            is_anima = view.get("modelFamily") == "anima"
            self.model_family_moss_btn.setChecked(not is_anima)
            self.model_family_anima_btn.setChecked(is_anima)
            self.header_title_label.setText(
                "SIMPLE TRAINING — ANIMA LoRA" if is_anima else "SIMPLE TRAINING — MOSS-IMAGE LoRA"
            )
            self.model_card_box.setTitle(
                "1. Model (Anima)" if is_anima else "1. Model (MOSS-Image)"
            )
            if is_anima:
                self.model_path_edit.setPlaceholderText("e.g. anima or /path/to/Anima")
                self.transformer_edit.setPlaceholderText("e.g. anima-base-v1.0.safetensors")
                self.text_encoder_edit.setPlaceholderText("e.g. qwen_3_06b_base.safetensors")
                self.vae_edit.setPlaceholderText("e.g. qwen_image_vae.safetensors")
                self.dir_hint_label.setText(
                    "Local Anima Diffusers directory or single-file folder. Uses native BF16 DiT + live frozen Qwen3-0.6B."
                )
                self.files_hint_label.setText(
                    "Uses bundled offline Anima Qwen3 & T5XXL tokenizers automatically. "
                    "Select unquantized BF16/FP16 anima-base, qwen_3_06b_base, and qwen_image_vae .safetensors."
                )
                self.run_name_edit.setPlaceholderText("anima-lora")
            else:
                self.model_path_edit.setPlaceholderText("e.g. moss-image or /path/to/MOSS-Image")
                self.transformer_edit.setPlaceholderText(
                    "Select unquantized BF16/FP16 MOSS transformer .safetensors"
                )
                self.text_encoder_edit.setPlaceholderText(
                    "Select unquantized BF16/FP16 Qwen3.5 text encoder .safetensors"
                )
                self.vae_edit.setPlaceholderText("Select MOSS VAE .safetensors")
                self.dir_hint_label.setText(
                    "Local Diffusers directory or Hugging Face ID containing transformer, text_encoder, and vae."
                )
                self.files_hint_label.setText(
                    "Uses bundled MOSS-Image configs and Qwen3.5 tokenizer automatically. "
                    "Pre-quantized / int8_convrot transformer and text encoder checkpoints are blocked."
                )
                self.run_name_edit.setPlaceholderText("moss-lora")

            single_files = view.get("modelSourceMode") == "single_files"
            self.model_dir_btn.setChecked(not single_files)
            self.model_files_btn.setChecked(single_files)
            self.dir_container.setVisible(not single_files)
            self.files_container.setVisible(single_files)
            self._set_line_if_changed(self.model_path_edit, str(view.get("modelPath") or ""))
            self._set_line_if_changed(self.transformer_edit, str(view.get("transformerPath") or ""))
            self._set_line_if_changed(self.text_encoder_edit, str(view.get("textEncoderPath") or ""))
            self._set_line_if_changed(self.vae_edit, str(view.get("vaePath") or ""))

            field_errors = view.get("fieldErrors") or {}
            tf_err = field_errors.get("transformer_path")
            self.transformer_error_label.setText(f"✗ {tf_err}" if tf_err else "")
            self.transformer_error_label.setVisible(bool(tf_err))
            te_err = field_errors.get("text_encoder_path")
            self.text_encoder_error_label.setText(f"✗ {te_err}" if te_err else "")
            self.text_encoder_error_label.setVisible(bool(te_err))

            # Card 2: Run & Datasets
            self._set_line_if_changed(self.run_name_edit, str(view.get("runName") or ""))
            self._set_line_if_changed(self.output_dir_edit, str(view.get("outputDir") or "output"))
            self._sync_datasets_table(view.get("datasets") or [])

            # Card 3: Resolution & Batching
            packed = view.get("batchingMode") == "packed"
            self.batching_packed_btn.setChecked(packed)
            self.batching_bucketing_btn.setChecked(not packed)
            attn = view.get("attentionBackend") or "sdpa"
            self.attention_badge.setText(f"Attention backend: {attn}")

            res_mode = view.get("resolutionMode", "single")
            self.res_single_btn.setChecked(res_mode == "single")
            self.res_multires_btn.setChecked(res_mode == "multires")
            self.res_staged_btn.setChecked(res_mode == "staged")

            is_staged = res_mode == "staged"
            self.stage_unit_label.setVisible(is_staged)
            self.stage_unit_combo.setVisible(is_staged)
            self.exposure_container.setVisible(is_staged)
            stage_unit = view.get("stageUnit", "steps")
            u_idx = self.stage_unit_combo.findData(stage_unit)
            if u_idx >= 0 and self.stage_unit_combo.currentIndex() != u_idx:
                self.stage_unit_combo.setCurrentIndex(u_idx)

            self._sync_resolution_table(view)

            # Card 4: Length & LoRA
            per_stage_epochs = is_staged and stage_unit == "stage_epochs"
            self.length_epochs_btn.setVisible(not per_stage_epochs)
            self.length_steps_btn.setVisible(not per_stage_epochs)
            self.length_spin.setVisible(not per_stage_epochs)
            self.stage_epochs_length_note.setVisible(per_stage_epochs)
            length_unit = view.get("lengthUnit", "epochs")
            self.length_epochs_btn.setChecked(length_unit == "epochs")
            self.length_steps_btn.setChecked(length_unit == "steps")
            length_val = int(view.get("lengthValue", 10))
            if not self.length_spin.hasFocus() and self.length_spin.value() != length_val:
                self.length_spin.setValue(length_val)

            rank = int(view.get("rank", 16))
            alpha = float(view.get("alpha", rank))
            if not self.rank_spin.hasFocus() and self.rank_spin.value() != rank:
                self.rank_spin.setValue(rank)
            for preset_rank, btn in self.rank_preset_btns.items():
                btn.setChecked(preset_rank == rank)
            if math.isclose(alpha, float(rank), abs_tol=1e-9):
                self.alpha_note.setText(f"alpha = {rank} (auto-synced)")
            else:
                self.alpha_note.setText(f"alpha = {alpha:g} (custom, preserved)")

            default_lr = float(view.get("defaultLr", 2e-5 if is_anima else 4e-4))
            default_lr_text = self._format_lr(default_lr)
            self.lr_edit.setPlaceholderText(default_lr_text)
            self.lr_hint_label.setText(f"Default: {default_lr_text} (AdamW8bit + ReREX)")

            lr = float(view.get("lr", default_lr))
            lr_text = self._format_lr(lr)
            if self.lr_edit.hasFocus():
                try:
                    cur_lr = float(self.lr_edit.text().strip())
                except ValueError:
                    cur_lr = None
                if cur_lr is None or not math.isclose(cur_lr, lr, rel_tol=1e-9, abs_tol=1e-12):
                    self._set_line_if_changed(self.lr_edit, lr_text)
            else:
                self._set_line_if_changed(self.lr_edit, lr_text)

            summary = view.get("defaultsSummary") or (
                ANIMA_DEFAULT_SUMMARY if is_anima else SIMPLE_DEFAULT_SUMMARY
            )
            self.defaults_summary_label.setText(f"Managed automatically: {summary}")

            # Card 5: Captions & Augmentations
            live_te = bool(view.get("liveTextEncoder", False))
            self.caption_variations_spin.setEnabled(not live_te)
            if live_te:
                self.vars_hint_label.setText(
                    "Live frozen Qwen3-0.6B on GPU — augmentations run on the fly every step"
                    if is_anima
                    else "Live text encoder — augmentations run on the fly every step"
                )
            else:
                self.vars_hint_label.setText(
                    "0 = fixed captions; >= 1 enables persistent variation caching"
                )
            cap_vars = int(view.get("captionVariations", 0 if live_te else 15))
            if cap_vars > self.caption_variations_spin.maximum():
                self.caption_variations_spin.setMaximum(cap_vars)
            if (
                not self.caption_variations_spin.hasFocus()
                and self.caption_variations_spin.value() != cap_vars
            ):
                self.caption_variations_spin.setValue(cap_vars)

            cap_mode = str(view.get("captionMode") or "tags")
            c_idx = self.caption_mode_combo.findData(cap_mode)
            if c_idx >= 0 and self.caption_mode_combo.currentIndex() != c_idx:
                self.caption_mode_combo.setCurrentIndex(c_idx)

            is_mixed = cap_mode in SIMPLE_MIXED_MODES
            mixed_weights = view.get("mixedWeights") or {}
            active_keys = list(MIX_DEFAULTS[cap_mode].keys()) if is_mixed else []
            self._active_weight_keys = active_keys
            self.mixed_weights_row_label.setVisible(is_mixed)
            self.mixed_weights_container.setVisible(is_mixed)
            for key, spin in self.mixed_weight_spins.items():
                show_key = key in active_keys
                self.mixed_weight_labels[key].setVisible(show_key)
                spin.setVisible(show_key)
                if show_key and not spin.hasFocus():
                    target_w = float(mixed_weights.get(key, MIX_DEFAULTS[cap_mode][key]))
                    if not math.isclose(spin.value(), target_w, abs_tol=1e-4):
                        spin.setValue(target_w)

            shuffle_tags = bool(view.get("shuffleTags", False))
            self.shuffle_tags_chk.setChecked(shuffle_tags)
            keep_first = int(view.get("shuffleKeepFirstN", 0))
            if (
                not self.shuffle_keep_first_n_spin.hasFocus()
                and self.shuffle_keep_first_n_spin.value() != keep_first
            ):
                self.shuffle_keep_first_n_spin.setValue(keep_first)

            tag_drop = float(view.get("tagDropout", 0.0))
            if (
                not self.tag_dropout_spin.hasFocus()
                and not math.isclose(self.tag_dropout_spin.value(), tag_drop, abs_tol=1e-4)
            ):
                self.tag_dropout_spin.setValue(tag_drop)
            self.shuffle_keep_first_n_spin.setEnabled(shuffle_tags or tag_drop > 0.0)

            min_kept = int(view.get("minTagsKept", 3))
            if (
                not self.min_tags_kept_spin.hasFocus()
                and self.min_tags_kept_spin.value() != min_kept
            ):
                self.min_tags_kept_spin.setValue(min_kept)

            cap_drop = float(view.get("captionDropout", 0.0))
            if (
                not self.caption_dropout_spin.hasFocus()
                and not math.isclose(
                    self.caption_dropout_spin.value(), cap_drop, abs_tol=1e-4
                )
            ):
                self.caption_dropout_spin.setValue(cap_drop)

            protected = list(view.get("protectedTags") or [])
            protected_text = ", ".join(protected)
            if self.protected_tags_edit.hasFocus():
                cur_parsed = sorted(
                    {
                        p.strip().lower()
                        for p in self.protected_tags_edit.text().replace("\n", ",").split(",")
                        if p.strip()
                    }
                )
                if cur_parsed != protected:
                    self._set_line_if_changed(self.protected_tags_edit, protected_text)
            else:
                self._set_line_if_changed(self.protected_tags_edit, protected_text)

            nl_shuffle = bool(view.get("nlShuffleSentences", False))
            self.nl_shuffle_sentences_chk.setChecked(nl_shuffle)
            self.nl_keep_first_sentence_chk.setChecked(
                bool(view.get("nlKeepFirstSentence", False))
            )
            self.nl_keep_first_sentence_chk.setEnabled(nl_shuffle)
        finally:
            self._applying = False
