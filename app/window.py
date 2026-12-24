"""Ana pencere, daraltılabilir gezinme menüsü ve sayfa geçişleri."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QMainWindow, QScrollArea, QStackedWidget,
    QVBoxLayout, QWidget,
)

from .analytics import Analytics
from .comparison import Comparison
from .controls import EXPORT, select
from .dashboard import Dashboard
from .evidence import Evidence
from .recommend import Recommendation
from .settings import Settings
from .data import ProjectData
from .explorer import Explorer
from .i18n import AppState, PAGES
from .icons import MUTED, TEAL, icon
from .studio import Studio
from .widgets import button, divider, label


TITLE = "Aerial Image Denoising Studio"


def apply_style(app: QApplication, light=False):
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(QPalette.Window, QColor("#0B1120"))
    palette.setColor(QPalette.Base, QColor("#0F172A"))
    palette.setColor(QPalette.Text, QColor("#F1F5F9"))
    palette.setColor(QPalette.Highlight, QColor("#115E59"))
    palette.setColor(QPalette.WindowText, QColor("#F1F5F9"))
    palette.setColor(QPalette.Button, QColor("#151F32"))
    palette.setColor(QPalette.ButtonText, QColor("#F1F5F9"))
    app.setPalette(palette)
    folder = Path(__file__).resolve().parent
    qss = (folder / "style.qss").read_text(encoding="utf-8")
    if light:
        palette.setColor(QPalette.Window, QColor("#EFF4FA"))
        palette.setColor(QPalette.Base, QColor("#FFFFFF"))
        palette.setColor(QPalette.Button, QColor("#F1F5F9"))
        for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
            palette.setColor(role, QColor("#152236"))
        app.setPalette(palette)
        qss += (folder / "light.qss").read_text(encoding="utf-8")
    app.setStyleSheet(qss.replace("@ARROW@", (folder / "down.svg").as_posix()))
    app.setApplicationName(TITLE)
    app.setWindowIcon(icon("logo"))


class PageStack(QStackedWidget):
    def heightForWidth(self, width):
        widget = self.currentWidget()
        return widget.heightForWidth(width) if widget else -1

    def minimumSizeHint(self):
        # Açık histogramın boyutu diğer sayfaların düzenini değiştirmesin.
        if self.currentWidget():
            return self.currentWidget().minimumSizeHint()
        return super().minimumSizeHint()


class MainWindow(QMainWindow):
    def __init__(self, storage=None):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setMinimumSize(780, 456)
        self.data = ProjectData()
        self.state = AppState(storage)
        self.evidence = Evidence()
        apply_style(QApplication.instance(), self.state.light)
        self.collapsed = False
        self.manual_sidebar = False
        self.page = "dashboard"

        body = QWidget()
        body.setObjectName("body")
        self.setCentralWidget(body)
        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sidebar = self.make_sidebar()
        layout.addWidget(self.sidebar)
        content = QVBoxLayout()
        content.setSpacing(0)
        layout.addLayout(content, 1)
        self.header = self.make_header()
        content.addWidget(self.header)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.stack = PageStack()
        self.stack.currentChanged.connect(self.stack.updateGeometry)
        self.stack.setObjectName("page")
        self.scroll.setWidget(self.stack)
        content.addWidget(self.scroll, 1)
        self.dashboard = Dashboard(self.data, self.state)
        self.explorer = Explorer(self.data, self.state)
        self.stack.addWidget(self.dashboard)
        self.stack.addWidget(self.explorer)
        self.noise = Studio(self.state)
        self.denoising = Studio(self.state, filtering=True)
        self.stack.addWidget(self.noise)
        self.stack.addWidget(self.denoising)
        self.comparison = Comparison(self)
        self.smart = Recommendation(self)
        self.analytics = Analytics(self)
        self.settings = Settings(self)
        for page in (self.comparison, self.smart, self.analytics, self.settings):
            self.stack.addWidget(page)
        self.dashboard.open_image.connect(self.open_image)
        self.explorer.gallery.model().modelReset.connect(self.update_action)
        self.state.studio.updated.connect(self.update_action)
        self.state.language_changed.connect(self.translate)
        self.state.preferences_changed.connect(self.preference)
        self.translate()
        self.preference("info")
        if self.state.prefs["remember"]:
            saved = self.data.by_name.get(self.state.storage.value("image", ""))
            if saved:
                self.explorer.open_image(saved)
        self.navigate(self.state.prefs["startup"])
        self.resize(1366, 768)

    def make_sidebar(self):
        bar = QFrame()
        bar.setObjectName("sidebar")
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(11, 0, 11, 15)
        layout.setSpacing(4)
        logo = QHBoxLayout()
        logo.setSpacing(10)
        self.mark = label()
        self.mark.setFixedSize(43, 78)
        self.mark.setAlignment(Qt.AlignCenter)
        self.mark.setPixmap(icon("logo").pixmap(QSize(40, 40), self.devicePixelRatioF()))
        self.mark.setToolTip(TITLE)
        self.brand = label("Aerial Image\nDenoising Studio", "brand")
        logo.addWidget(self.mark)
        logo.addWidget(self.brand, 1)
        layout.addLayout(logo)
        layout.addWidget(divider())
        self.sections = {}
        self.nav = {}
        for key in PAGES:
            if key in ("dashboard", "noise"):
                title = label("", "section")
                title.setContentsMargins(14, 15, 0, 6)
                layout.addWidget(title)
                self.sections["workspace" if key == "dashboard" else "tools"] = title
            if key == "settings":
                layout.addStretch()
            item = button(key, "nav")
            item.setIconSize(QSize(20, 20))
            item.setFixedHeight(42)
            item.setCheckable(True)
            item.clicked.connect(lambda checked, target=key: self.navigate(target))
            layout.addWidget(item)
            self.nav[key] = item
        layout.addWidget(divider())
        layout.addSpacing(6)
        segment = QFrame()
        segment.setObjectName("segment")
        self.language_row = QHBoxLayout(segment)
        self.language_row.setContentsMargins(3, 3, 3, 3)
        self.language_row.setSpacing(2)
        self.languages = {}
        for language in ("en", "tr"):
            option = button(role="segment")
            option.setCheckable(True)
            option.setAutoExclusive(True)
            option.setFixedHeight(31)
            option.clicked.connect(lambda checked, code=language: self.state.set_language(code))
            self.language_row.addWidget(option)
            self.languages[language] = option
        layout.addWidget(segment)
        return bar

    def make_header(self):
        bar = QFrame()
        bar.setObjectName("header")
        bar.setFixedHeight(71)
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 0, 24, 0)
        row.setSpacing(15)
        self.toggle = button("sidebar", "plain", MUTED)
        self.toggle.setIconSize(QSize(21, 21))
        self.toggle.clicked.connect(self.toggle_sidebar)
        row.addWidget(self.toggle)
        row.addWidget(divider(True))
        self.heading = label("", "title")
        row.addWidget(self.heading)
        row.addStretch()
        self.source = label("UC Merced Land Use", "secondary")
        self.database = label()
        self.database.setPixmap(icon("database", TEAL).pixmap(QSize(17, 17), self.devicePixelRatioF()))
        row.addWidget(self.database)
        row.addWidget(self.source)
        self.separator = divider(True)
        row.addWidget(self.separator)
        self.export = button("export")
        self.export.clicked.connect(self.export_results)
        row.addWidget(self.export)
        self.change = button("images", "fit")
        self.change.clicked.connect(lambda: self.navigate("explorer"))
        row.addWidget(self.change)
        self.action = button("arrow", "primary", "#062925")
        self.action.clicked.connect(self.quick_action)
        row.addWidget(self.action)
        return bar

    def quick_action(self):
        if self.page == "dashboard":
            self.navigate("explorer")
        elif self.page == "explorer":
            self.explorer.random_image()
        elif self.page in ("noise", "denoising"):
            self.navigate("denoising" if self.page == "noise" else "noise")
        elif self.page in ("comparison", "analytics"):
            self.export_results()

    def export_results(self):
        from .exporting import ExportDialog
        dialog = ExportDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def ensure_noise(self, options, then):
        session = self.state.studio
        if session.busy or session.original is None:
            return
        if session.noisy and session.options == options:
            then()
            return
        params = self.noise.params
        with QSignalBlocker(params.choice), QSignalBlocker(params.seed):
            select(params.choice, options.kind)
            params.seed.setValue(options.seed)
        params.fields[options.kind].set_value(options.level * (100 if options.kind == "salt_pepper" else 1))
        params.edit()
        session.start_noise(options, then)

    def preference(self, key):
        if key == "theme":
            apply_style(QApplication.instance(), self.state.light)
            self.state.language_changed.emit()
        if key in ("info", "theme", "smooth"):
            self.update_header()
            self.explorer.filename.setVisible(self.state.prefs["info"])
            self.explorer.info_card.setVisible(self.state.prefs["info"])
            self.explorer.canvas.update()
            self.noise.refresh()
            self.denoising.refresh()
            self.comparison.refresh()
        if key in ("kind", "gaussian", "salt_pepper", "seed") and not self.state.studio.options:
            self.noise.params.reset()
            from .processing import NoiseSettings
            prefs = self.state.prefs
            kind = prefs["kind"]
            level = prefs[kind] / (100 if kind == "salt_pepper" else 1)
            self.comparison.input.load(NoiseSettings(kind, level, prefs["seed"]))
            self.comparison.edit()
        if key == "mode" and self.state.studio.options is None:
            for page in (self.comparison, self.denoising.params):
                select(page.preset, self.state.prefs["mode"])

    def open_image(self, item):
        self.navigate("explorer", item)

    def navigate(self, key, item=None):
        self.page = key
        self.stack.setCurrentIndex(PAGES.index(key))
        self.nav[key].setFocus(Qt.OtherFocusReason)
        if key == "explorer":
            self.explorer.open_image(item)
        elif key in ("noise", "denoising", "comparison", "smart") and not self.explorer.initialized:
            self.explorer.open_image()
        if key == "smart":
            self.smart.sync_input()
        if key == "comparison":
            self.comparison.refresh()
        if key == "analytics":
            self.analytics.redraw()
        self.scroll.verticalScrollBar().setValue(0)
        self.scroll.horizontalScrollBar().setValue(0)
        self.update_header()
        self.update_sidebar()

    def update_action(self):
        enabled = self.page != "explorer" or self.explorer.gallery.model().rowCount() > 1
        if self.page == "noise":
            enabled = self.state.studio.noisy is not None
        if self.page == "comparison":
            enabled = self.state.selected is not None and not self.state.studio.busy
        self.export.setEnabled(self.page == "dashboard" or (self.state.selected is not None and not self.state.studio.busy))
        self.action.setEnabled(enabled)

    def update_header(self):
        self.heading.setText(self.state.t(self.page))
        explorer = self.page == "explorer"
        studio = self.page in ("noise", "denoising", "comparison", "smart")
        source = self.state.selected.path.name if studio and self.state.selected else "UC Merced Land Use"
        if self.page == "analytics":
            source = self.data.scope(self.state)
        elif self.page == "explorer" and self.data.is_sample:
            source = self.state.t(("Sample library", "Örnek arşiv")) + " · " + str(len(self.data.images))
        self.source.setText(source)
        self.source.setVisible(self.width() >= (1310 if studio else 1020) and (not studio or self.state.prefs["info"]))
        self.database.setVisible(self.source.isVisibleTo(self.header))
        self.change.setVisible(studio)
        self.change.setText(" " + self.state.t("change_image"))
        self.export.setVisible(self.page in PAGES[:4] or self.page == "smart")
        self.export.setToolTip(self.state.t(EXPORT))
        self.action.setVisible(self.page in PAGES[:5] or self.page == "analytics")
        self.action.setLayoutDirection(Qt.LeftToRight if explorer else Qt.RightToLeft)
        self.action.setIcon(icon("random" if explorer else "arrow", "#062925"))
        caption = {"explorer": "random", "noise": "send", "denoising": "noise"}.get(self.page, "open")
        self.action.setText(" " + self.state.t(caption) + " ")
        if self.page in ("comparison", "analytics"):
            self.action.setText(" " + self.state.t(EXPORT) + " ")
            self.action.setIcon(icon("export", "#062925"))
        self.separator.setVisible(not self.source.isHidden() and self.page != "settings")
        self.update_action()

    def toggle_sidebar(self):
        self.manual_sidebar = True
        self.collapsed = not self.collapsed
        self.update_sidebar()

    def update_sidebar(self):
        compact = self.collapsed
        self.sidebar.setFixedWidth(68 if compact else 240)
        self.brand.setVisible(not compact)
        self.toggle.setToolTip(self.state.t("expand" if compact else "collapse"))
        for key, title in self.sections.items():
            title.setVisible(not compact and self.height() >= 645)
            text = self.state.t(key)
            title.setText((text.replace("i", "İ") if self.state.language == "tr" else text).upper())
        for key, item in self.nav.items():
            active = key == self.page
            item.setObjectName("compact" if compact else "nav")
            item.setChecked(active)
            item.setText("" if compact else "  " + self.state.t(key))
            item.setAccessibleName(self.state.t(key))
            item.setToolTip(self.state.t(key) if compact else "")
            item.setIcon(icon(key, self.state.color("gaussian" if active else "noisy")))
            item.setFixedHeight(30 if self.height() < 510 else 36 if self.height() < 580 else 42)
            item.style().unpolish(item)
            item.style().polish(item)
        self.language_row.setDirection(QHBoxLayout.TopToBottom if compact else QHBoxLayout.LeftToRight)
        for key, text in [("en", "English"), ("tr", "Türkçe")]:
            item = self.languages[key]
            item.setText(key.upper() if compact else text)
            item.setAccessibleName(text)
            item.setChecked(self.state.language == key)

    def translate(self):
        self.update_sidebar()
        self.update_header()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.manual_sidebar:
            self.collapsed = self.width() < 1190
        self.header.setFixedHeight(58 if self.height() < 670 else 71)
        self.dashboard.set_compact(self.height() < 620)
        compact = self.height() < 635
        for pane in self.comparison.panes.values():
            pane.canvas.setMinimumHeight(113 if compact else 165)
        gap = 4 if compact else 8
        self.comparison.root.setSpacing(gap)
        self.comparison.root.setContentsMargins(14, gap, 14, gap)
        self.comparison.summary.layout().setSpacing(2 if compact else 5)
        margin = 7 if compact else 18
        for page in (self.smart, self.settings):
            page.layout().setContentsMargins(margin, margin, margin, margin)
            page.layout().setSpacing(6 if compact else 12)
        self.smart.body.layout().setSpacing(6 if compact else 12)
        self.smart.hero.layout().setSpacing(5 if compact else 10)
        self.smart.hero.layout().setContentsMargins(margin, margin, margin, margin)
        self.smart.table.setMinimumHeight(116 if compact else 130)
        self.settings.setObjectName("compactSettings" if compact else "settingsPage")
        self.update_sidebar()
        self.update_header()
