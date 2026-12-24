"""Bağımsız ölçümlere dayalı sıralamayı seçili görüntünün sonucundan ayırır."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from .controls import MODES, NoiseInput, Table, action, box, caption, card, choose, field, params_text, select
from .measurements import value_text
from .processing import NoiseSettings, PRESETS
from .widgets import badge, label


PRIORITIES = {
    "psnr": ("Maximum PSNR", "En yüksek PSNR"), "ssim": ("Maximum SSIM", "En yüksek SSIM"),
    "balanced": ("Balanced quality", "Dengeli kalite"), "speed": ("Fastest processing", "En hızlı işlem"),
    "edge": ("Edge preservation", "Kenar koruma"),
}
REASONS = {
    "psnr": ("PSNR presets ranked by highest mean PSNR.", "PSNR ayarları ortalama PSNR değerine göre sıralandı."),
    "ssim": ("SSIM presets ranked by highest mean SSIM.", "SSIM ayarları ortalama SSIM değerine göre sıralandı."),
    "balanced": ("Balanced presets ranked by the average of PSNR and SSIM ranks. Ties use PSNR, then SSIM, then speed.",
                 "Dengeli ayarlar PSNR ve SSIM sıra ortalamasına göre sıralandı. Eşitlikte PSNR, SSIM ve hız kullanıldı."),
    "speed": ("Lowest median time across the four recorded presets for each filter. Times depend on hardware.",
              "Her filtrenin dört kayıtlı ayarındaki en düşük medyan süre kullanıldı. Hız donanıma bağlıdır."),
    "edge": ("Highest mean Sobel gradient correlation on 210 images. Quality and time below use the full evaluation set.",
             "210 görüntüde en yüksek ortalama Sobel gradyan korelasyonu. Kalite ve süre tam değerlendirme kümesindendir."),
}
DISCLAIMER = ("Recorded results for a specified noise condition. This ranking is not a new independent validation.",
              "Belirtilen gürültü koşulunun kayıtlı sonuçlarıdır. Sıralama yeni bir bağımsız doğrulama değildir.")


class Recommendation(QWidget):
    def __init__(self, window):
        super().__init__()
        self.host, self.state = window, window.state
        self.session = self.state.studio
        self.applied = None
        self.last_options = None
        self.ranking = []
        outer = box(self, margin=18, gap=12)
        selectors, row = card(True, 13, 16)
        outer.addWidget(selectors)
        self.input = NoiseInput(self.state, row, self.refresh, seed=False)
        self.priority = choose(self.state, PRIORITIES, "balanced")
        self.category = choose(self.state, ["all", *window.data.classes])
        field(row, self.state, ("Optimization priority", "Optimizasyon önceliği"), self.priority, 1)
        field(row, self.state, "class", self.category, 1)
        self.warning = label("", "heading")
        self.warning.setAlignment(Qt.AlignCenter)
        self.warning.setWordWrap(True)
        outer.addWidget(self.warning, 1)
        self.body = QWidget()
        outer.addWidget(self.body, 1)
        layout = box(self.body, gap=12)
        self.hero, info = card(margin=18)
        layout.addWidget(self.hero)
        head = box(horizontal=True, gap=14)
        head.addWidget(badge("smart", "#2DD4BF", 50))
        left = box(gap=1)
        left.addWidget(caption(self.state, ("Recommended filter", "Önerilen filtre"), "secondary"))
        self.name = label("", "title")
        left.addWidget(self.name)
        head.addLayout(left)
        head.addStretch()
        self.samples = label("", "count")
        head.addWidget(self.samples)
        info.addLayout(head)
        self.parameters = label("", "strong")
        self.reason = label("", "secondary")
        self.reason.setWordWrap(True)
        info.addWidget(self.parameters)
        info.addWidget(self.reason)
        self.table = Table(self.state)
        self.table.setMinimumHeight(130)
        self.table.verticalHeader().setSectionResizeMode(self.table.verticalHeader().ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        self.actual = label("", "strong")
        self.actual.setWordWrap(True)
        layout.addWidget(self.actual)
        buttons = box(horizontal=True, gap=8)
        self.actions = []
        for name, func, symbol in [
            (("Apply Recommended Filter", "Önerilen Filtreyi Uygula"), self.apply, "play"),
            (("Open in Denoising Studio", "Gürültü Giderme'de Aç"), self.open, "denoising"),
            (("Compare Alternatives", "Alternatifleri Karşılaştır"), self.compare, "comparison"),
            (("View Evidence", "Kanıtları İncele"), self.evidence, "analytics"),
        ]:
            widget = action(self.state, name, func, symbol, not self.actions)
            buttons.addWidget(widget)
            self.actions.append(widget)
        layout.addLayout(buttons)
        note = caption(self.state, DISCLAIMER, "muted")
        note.setWordWrap(True)
        outer.addWidget(note)
        self.priority.currentIndexChanged.connect(self.refresh)
        self.category.currentIndexChanged.connect(self.refresh)
        self.state.language_changed.connect(self.refresh)
        self.session.updated.connect(self.actual_result)
        self.refresh()

    def sync_input(self):
        options = self.session.options
        if options and options != self.last_options:
            self.input.load(options)
            self.refresh()
        self.last_options = options

    def refresh(self):
        t = self.state.t
        kind, level = self.input.condition()
        priority = self.priority.currentData()
        category = self.category.currentData()
        self.ranking = self.host.evidence.recommend(kind, level, priority, category)
        self.body.setVisible(bool(self.ranking))
        self.warning.setVisible(not self.ranking)
        if not self.ranking:
            if (kind, level) not in PRESETS:
                text = ("No measurements at this level. Gaussian σ = 5, 10, 20, 30, 50. Salt-and-pepper = 1, 3, 5, 10, 20%.",
                        "Bu düzeyde ölçüm yok. Gauss σ = 5, 10, 20, 30, 50. Tuz ve biber = %1, 3, 5, 10, 20.")
            elif priority == "edge":
                text = ("Edge evidence covers 210 images across all classes, only at σ = 20 or 5% salt-and-pepper. Select All classes.",
                        "Kenar analizi tüm sınıflardan 210 görüntüde yalnızca σ = 20 veya %5 tuz ve biber için var. Tüm sınıfları seçin.")
            else:
                text = ("No results for this class.", "Bu sınıf için sonuç bulunamadı.")
            self.warning.setText(t(text))
            return
        win = self.ranking[0]
        method = win["filter_name"]
        self.name.setText(t("filter_" + method))
        self.name.setStyleSheet(f"color: {self.state.color(method)}")
        self.parameters.setText(t(MODES[win["mode"]]) + "    /    " + params_text(self.state, win["params"]))
        self.samples.setText(t(("Evaluation", "Değerlendirme")) + "   ·   n = " + self.state.number(int(win["sample_count"])))
        reason = t(REASONS[priority])
        if priority == "edge":
            reason += "   r = " + self.state.number(win["edge"], 4)
        elif priority == "balanced":
            reason += "   " + t(("Winning mean rank", "Kazanan sıra ortalaması")) + " " + self.state.number(win["score"], 1)
        self.reason.setText(reason)
        rows = []
        for i, record in enumerate(self.ranking, 1):
            line = [f"{i}   {t(record['filter_name'])}"]
            for key, digits in [("mean_psnr_db", 2), ("mean_ssim", 4), ("median_time_ms", 4),
                                ("mean_delta_psnr_db", 2), ("mean_delta_ssim", 4)]:
                line.append(value_text(self.state, float(record[key]), digits, "delta" in key))
            if priority in ("edge", "balanced"):
                line.append(self.state.number(record["edge"] if priority == "edge" else record["score"], 4 if priority == "edge" else 1))
            rows.append(line)
        headings = ["filter", ("Mean PSNR (dB)", "Ort. PSNR (dB)"), ("Mean SSIM", "Ort. SSIM"),
                    ("Median ms", "Medyan ms"), ("Mean ΔPSNR", "Ort. ΔPSNR"), ("Mean ΔSSIM", "Ort. ΔSSIM")]
        if priority in ("edge", "balanced"):
            headings.append("Sobel r" if priority == "edge" else ("Mean rank", "Ort. sıra"))
        self.table.fill(headings, rows, colors=[r["filter_name"] for r in self.ranking])
        for i, record in enumerate(self.ranking):
            self.table.item(i, 0).setToolTip(params_text(self.state, record["params"]))
        self.actual_result()

    def actual_result(self):
        t, session = self.state.t, self.session
        for control in (self.input.kind, self.input.level, self.priority, self.category):
            control.setEnabled(not session.busy)
        for widget in self.actions[:3]:
            widget.setEnabled(session.original is not None and not session.busy)
        text = t("processing") if session.busy else t(("Current image", "Seçili görüntü"))
        if session.error:
            text = t("failed")
        elif session.record and not session.busy:
            text += "    " + session.record.path.name
            if self.ranking and self.applied == self.signature() and session.filtered and session.single_params == self.expected():
                metrics = session.filtered.metrics
                text += "    ·    PSNR " + value_text(self.state, metrics["psnr_db"]) + " dB    ·    SSIM " + value_text(self.state, metrics["ssim"], 4)
                text += "    ·    " + value_text(self.state, session.filtered.time_ms, 4) + " ms"
        self.actual.setText(text)

    def signature(self):
        return self.input.condition(), self.priority.currentData(), self.category.currentData(), id(self.session.noisy)

    def expected(self):
        best = self.ranking[0]
        return {best["filter_name"]: best["params"]}

    def with_noise(self, callback):
        kind, level = self.input.condition()
        current = self.session.options
        if current and (current.kind, current.level) == (kind, level):
            options = current
        else:
            options = NoiseSettings(kind, level, self.host.noise.params.seed.value())
        self.host.ensure_noise(options, callback)

    def prepare(self):
        best = self.ranking[0]
        params = self.host.denoising.params
        select(params.choice, best["filter_name"])
        select(params.preset, best["mode"])

    def apply(self):
        def run():
            self.prepare()
            self.applied = self.signature()
            self.host.denoising.params.apply_filter()
        self.with_noise(run)

    def open(self):
        def run():
            self.prepare()
            self.host.navigate("denoising")
        self.with_noise(run)

    def compare(self):
        def run():
            page = self.host.comparison
            page.input.load(self.session.options)
            page.edit()
            modes = {row["mode"] for row in self.ranking}
            select(page.preset, next(iter(modes)) if len(modes) == 1 else "custom")
            page.load_custom({row["filter_name"]: row["params"] for row in self.ranking})
            select(page.view, "grid")
            self.host.navigate("comparison")
            page.compare()
        self.with_noise(run)

    def evidence(self):
        self.host.navigate("analytics")
        self.host.analytics.show_evidence(self.input.condition(), self.priority.currentData(),
                                          self.category.currentData(), self.ranking[0])
