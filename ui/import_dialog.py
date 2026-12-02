"""External annotation import with a reviewable, write-free preview."""

from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QCheckBox, QPlainTextEdit,
    QFileDialog, QMessageBox, QApplication)
from PySide6.QtCore import Qt

from core.import_manager import prepare_import, apply_import
from i18n import tr


class ImportDialog(QDialog):
    def __init__(self, project, classes, parent=None):
        super().__init__(parent)
        self.project, self.classes = project, classes
        self.plan = None
        self.result_data = None
        self.setWindowTitle(tr("action_import_labels"))
        self.resize(760, 580)
        layout = QVBoxLayout(self)
        hint = QLabel(tr("import_formats_hint"))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QHBoxLayout()
        self.path = QLineEdit()
        row.addWidget(self.path)
        folder = QPushButton(tr("import_folder"))
        file = QPushButton(tr("import_file"))
        folder.clicked.connect(self._folder)
        file.clicked.connect(self._file)
        row.addWidget(folder)
        row.addWidget(file)
        layout.addLayout(row)
        form = QFormLayout()
        self.format = QComboBox()
        for title, value in [(tr("import_auto_format"), "auto"), ("YOLO TXT", "yolo"),
                             ("LabelMe JSON", "labelme"), ("Pascal VOC XML (1-based)", "voc"), ("COCO JSON", "coco")]:
            self.format.addItem(title, value)
        form.addRow(tr("import_format"), self.format)
        self.policy = QComboBox()
        for title, value in [("improved_policy_skip", "skip"), ("improved_policy_append", "append"), ("improved_policy_replace", "replace")]:
            self.policy.addItem(tr(title), value)
        form.addRow(tr("improved_existing"), self.policy)
        layout.addLayout(form)
        self.project_ids = QCheckBox(tr("import_project_ids"))
        layout.addWidget(self.project_ids)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview)
        buttons = QHBoxLayout()
        self.preview_button = QPushButton(tr("import_preview"))
        self.preview_button.clicked.connect(self._preview)
        self.apply_button = QPushButton(tr("import_apply"))
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self._apply)
        cancel = QPushButton(tr("auto_label_cancel"))
        cancel.clicked.connect(self.reject)
        for widget in (self.preview_button, self.apply_button, cancel):
            buttons.addWidget(widget)
        layout.addLayout(buttons)
        self.path.textChanged.connect(self._invalidate)
        self.format.currentIndexChanged.connect(self._invalidate)
        self.policy.currentIndexChanged.connect(self._invalidate)
        self.project_ids.toggled.connect(self._invalidate)

    def _invalidate(self, *args):
        self.plan = None
        self.apply_button.setEnabled(False)
        self.preview.clear()

    def _folder(self):
        path = QFileDialog.getExistingDirectory(self, tr("import_select_folder"))
        if path:
            self.path.setText(path)

    def _file(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("import_file"), "", "Annotations (*.txt *.json *.xml)")
        if path:
            self.path.setText(path)

    def _preview(self):
        self._invalidate()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.plan = prepare_import(self.path.text().strip(), self.project, self.classes,
                policy=self.policy.currentData(), format=self.format.currentData(),
                use_project_ids=self.project_ids.isChecked())
            self.preview.setPlainText(self.plan.summary())
            self.apply_button.setEnabled(bool(self.plan.labels))
        except Exception as exc:
            self.preview.setPlainText(str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def _apply(self):
        if self.plan is None:
            return
        if self.policy.currentData() == "replace":
            if QMessageBox.question(self, tr("warning"), tr("import_replace_confirm"),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        try:
            self.result_data = apply_import(self.plan, self.project)
        except Exception as exc:
            self._invalidate()
            self.preview.setPlainText(str(exc))
            return
        self.accept()
