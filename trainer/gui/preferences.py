"""Machine-local GUI preferences and PreferencesDialog."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6 import QtWidgets

from ..ui_core.preferences import Preferences, preferences_path
from .widgets import make_btn, make_label, THEME

__all__ = ["Preferences", "PreferencesDialog", "preferences_path"]


class PreferencesDialog(QtWidgets.QDialog):
    """Machine-local GUI preferences dialog."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        config_dir: str | Path,
        preferences: Preferences,
        ui_mode: str = "expert",
        platform: str | None = None,
        install_cpp_callback=None,
        reset_callback=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("GUI preferences")
        self._preferences = preferences
        self._reset_callback = reset_callback
        self.reset_performed = False
        resolved_platform = sys.platform if platform is None else platform

        layout = QtWidgets.QVBoxLayout(self)

        layout.addWidget(QtWidgets.QLabel("Interface mode:"))
        self.ui_mode = QtWidgets.QComboBox()
        self.ui_mode.setObjectName("ui_mode")
        self.ui_mode.addItem("Simple — Guided MOSS-Image LoRA setup", "simple")
        self.ui_mode.addItem("Expert — Full settings and all tabs", "expert")
        current_mode = ui_mode if ui_mode in ("simple", "expert") else "expert"
        self.ui_mode.setCurrentIndex(max(0, self.ui_mode.findData(current_mode)))
        layout.addWidget(self.ui_mode)
        mode_help = make_label(
            "Simple Mode provides a single-page MOSS-Image LoRA form with proven defaults while "
            "keeping Run Queue, Live Metrics, Console, and Utils accessible. Expert Mode exposes "
            "all settings tabs.",
            color=THEME.text_muted,
        )
        mode_help.setWordWrap(True)
        layout.addWidget(mode_help)

        layout.addWidget(
            QtWidgets.QLabel("Folder for saved TOMLs (blank uses the repository's configs/):")
        )
        row = QtWidgets.QHBoxLayout()
        self.folder = QtWidgets.QLineEdit(str(config_dir))
        self.folder.setMinimumWidth(420)
        row.addWidget(self.folder)

        def browse():
            selected = QtWidgets.QFileDialog.getExistingDirectory(
                self, "TOML folder", self.folder.text()
            )
            if selected:
                self.folder.setText(selected)

        row.addWidget(make_btn("Browse", browse))
        row.addWidget(make_btn("Use default", self.folder.clear))
        layout.addLayout(row)

        self.experimental = QtWidgets.QCheckBox("Enable advanced experimental settings")
        self.experimental.setObjectName("show_experimental")
        self.experimental.setChecked(bool(preferences.values.get("show_experimental", False)))
        layout.addWidget(self.experimental)
        experimental_help = QtWidgets.QLabel(
            "Show the Experimental tab by default. This does not enable individual training "
            "features. Configs with active experiments always show their controls, even when "
            "this preference is off."
        )
        experimental_help.setWordWrap(True)
        layout.addWidget(experimental_help)

        self.allocator: QtWidgets.QComboBox | None = None
        if resolved_platform == "win32":
            layout.addWidget(QtWidgets.QLabel("CUDA memory allocator:"))
            self.allocator = QtWidgets.QComboBox()
            self.allocator.setObjectName("windows_allocator")
            self.allocator.addItem("Default — respect environment, otherwise native", "inherit")
            self.allocator.addItem("Native — compatibility", "native")
            self.allocator.addItem("cudaMallocAsync — optional memory savings", "cudaMallocAsync")
            saved = preferences.values.get("windows_allocator", "inherit")
            self.allocator.setCurrentIndex(max(0, self.allocator.findData(saved)))
            layout.addWidget(self.allocator)
            help_text = QtWidgets.QLabel(
                "Native is the compatibility default. cudaMallocAsync can reduce VRAM use, "
                "but may crash on some Windows setups; select Native if that happens. "
                "An explicit selection overrides allocator environment settings. "
                "Applies to the next training, caching, or calibration process, including queued "
                "jobs; running jobs are unchanged."
            )
            help_text.setWordWrap(True)
            layout.addWidget(help_text)
            if install_cpp_callback is not None:
                layout.addWidget(
                    make_btn("Install English C++ language pack", install_cpp_callback)
                )

        info = QtWidgets.QLabel(
            f"Remembered for future launches in:\n{preferences.path}\n"
            "Existing TOMLs are not moved."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        btn_row = QtWidgets.QHBoxLayout()
        self.reset_btn = make_btn("Reset preferences", self._confirm_and_reset)
        self.reset_btn.setObjectName("reset_preferences_btn")
        self.reset_btn.setToolTip(
            "Clear all saved GUI preferences so defaults and the Welcome mode chooser "
            "are restored on next startup."
        )
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch(1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        btn_row.addWidget(buttons)
        layout.addLayout(btn_row)

    def _confirm_and_reset(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            self,
            "Reset GUI preferences",
            "Clear all saved GUI preferences (interface mode, TOML folder, experimental tab, "
            "autosave, and collapsed sections)?\n\n"
            "Existing TOML configs are not deleted. The Welcome mode chooser will appear again "
            "on next startup.",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        if self._reset_callback is not None:
            self._reset_callback()
        else:
            self._preferences.reset()
        self.reset_performed = True
        self.reject()

    def selected_ui_mode(self) -> str:
        data = self.ui_mode.currentData()
        return data if data in ("simple", "expert") else "expert"

    def selected_config_dir(self) -> str:
        return self.folder.text().strip()

    def show_experimental(self) -> bool:
        return bool(self.experimental.isChecked())

    def selected_allocator(self) -> str | None:
        return self.allocator.currentData() if self.allocator is not None else None
