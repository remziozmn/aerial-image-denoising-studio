"""CSV özetlerini ve etkileşimli ölçümleri çizen ortak grafik alanı."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QSizePolicy, QToolTip

from .icons import FILTER_COLORS


class Plot(FigureCanvasQTAgg):
    def __init__(self, state):
        super().__init__(Figure(figsize=(7, 3.2), dpi=100))
        self.state = state
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(270, 155)
        self.mpl_connect("motion_notify_event", self.hover)
        self.mpl_connect("scroll_event", self.zoom)
        self.mpl_connect("button_press_event", self.reset_view)
        self.ax = None
        self.points = []

    def color(self, key, index):
        if key in FILTER_COLORS:
            return self.state.color(key)
        return [self.state.color(k) for k in ("gaussian", "bilateral", "median", "noisy")][index % 4]

    def begin(self, title, heat=False):
        self.figure.clear()
        self.points = []
        self.cells = None
        self.ax = ax = self.figure.add_subplot()
        self.fg = "#26364E" if self.state.light else "#D6E0EE"
        self.bg = "#FFFFFF" if self.state.light else "#151F32"
        self.figure.set_facecolor(self.bg)
        ax.set_facecolor(self.bg)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=self.fg, length=0, labelsize=8, pad=6)
        ax.set_title(self.state.t(title), color=self.fg, loc="left", fontsize=10, pad=12, weight="bold")
        self.figure.subplots_adjust(left=.24 if heat else .12, right=.96, bottom=.16, top=.88)
        if not heat:
            ax.grid(axis="y", alpha=.18, color=self.fg, linestyle="--")
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        return ax

    def finish(self):
        self.origin = self.ax.get_xlim(), self.ax.get_ylim()
        self.draw_idle()

    def bars(self, title, keys, values, digits=2, labels=None):
        ax = self.begin(title)
        names = labels or [self.state.t(k) for k in keys]
        bars = ax.bar(range(len(keys)), values, width=.54,
                      color=[self.color(k, i) for i, k in enumerate(keys)])
        ax.set_xticks(range(len(keys)), names)
        ax.bar_label(bars, fmt=f"%.{digits}f", padding=3, color=self.fg, fontsize=8)
        ax.margins(y=.20)
        if min(values) < 0:
            ax.axhline(0, color=self.fg, lw=.65)
        self.points = [(i, v, f"{n}   {v:.6g}") for i, (n, v) in enumerate(zip(names, values))]
        self.finish()

    def lines(self, title, labels, series, selected=None, scatter=False, xlabel=""):
        ax = self.begin(title)
        for i, (name, values) in enumerate(series.items()):
            color = self.color(name, i)
            xs, ys = values if scatter else (range(len(values)), values)
            ax.plot(xs, ys, marker="o", ls="none" if scatter else "-", lw=2,
                    ms=6 if scatter else 5, color=color, label=self.state.t(name))
            for x, y, text in zip(xs, ys, labels):
                prefix = f"{x:.4g} ms   " if scatter else ""
                self.points.append((x, y, f"{self.state.t(name)}   {text}   {prefix}{y:.6g}"))
        if not scatter:
            ax.set_xticks(range(len(labels)), labels)
            if selected is not None:
                ax.axvline(selected, color=self.fg, ls=":", alpha=.5)
        if xlabel:
            ax.set_xlabel(xlabel, color=self.fg, fontsize=8)
        ax.legend(frameon=False, fontsize=8, labelcolor=self.fg, ncols=min(4, len(series)),
                  loc="upper center", bbox_to_anchor=(.5, -.13 if not xlabel else -.23))
        self.figure.subplots_adjust(bottom=.25 if not xlabel else .33)
        ax.margins(y=.13)
        self.finish()

    def heatmap(self, title, columns, names, values, digits=2, highlight=None):
        ax = self.begin(title, True)
        self.cells = columns, names, values
        values = np.array(values)
        artist = ax.imshow(values, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_xticks(range(len(columns)), columns)
        ax.set_yticks(range(len(names)), names)
        ax.tick_params(labelsize=7.5 if len(names) < 16 else 7)
        self.figure.subplots_adjust(left=.30 if len(names) > 15 else .15, bottom=.09, top=.91)
        for (r, c), value in np.ndenumerate(values):
            if np.isfinite(value):
                ax.text(c, r, f"{value:.{digits}f}", ha="center", va="center", fontsize=7.3,
                        color="#0B1120" if artist.norm(value) > .62 else "white", clip_on=True)
        if highlight is not None:
            ax.axhspan(highlight - .48, highlight + .48, fill=False, ec="#FB923C", lw=2)
        self.finish()

    def hover(self, event):
        if event.inaxes is not self.ax or not self.ax:
            return
        text = ""
        if self.cells:
            columns, names, values = self.cells
            c, r = round(event.xdata), round(event.ydata)
            if 0 <= r < len(names) and 0 <= c < len(columns):
                text = f"{names[r]}   {columns[c]}   {values[r][c]:.6g}"
        elif self.points:
            xy = self.ax.transData.transform([(x, y) for x, y, _ in self.points])
            distances = np.linalg.norm(xy - [event.x, event.y], axis=1)
            if distances.min() < 28:
                text = self.points[distances.argmin()][2]
        if text:
            QToolTip.showText(QCursor.pos(), text, self)
        else:
            QToolTip.hideText()

    def zoom(self, event):
        if self.ax and event.inaxes == self.ax:
            for limits, setter, pivot in ((self.ax.get_xlim(), self.ax.set_xlim, event.xdata),
                                          (self.ax.get_ylim(), self.ax.set_ylim, event.ydata)):
                setter([pivot + (x - pivot) * (1.2 ** -event.step) for x in limits])
            self.draw_idle()

    def reset_view(self, event):
        if self.ax and event.dblclick:
            self.ax.set_xlim(self.origin[0])
            self.ax.set_ylim(self.origin[1])
            self.draw_idle()
