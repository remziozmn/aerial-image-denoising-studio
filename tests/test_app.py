"""Masaüstü ekranlarını proje verileriyle, deney çalıştırmadan sınar."""

import pytest
from PySide6.QtCore import QPoint, Qt, QSettings
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.data import thumbnail
from app.i18n import PAGES
from app.window import MainWindow, apply_style
from src.dataset import read_image


@pytest.fixture(scope="module")
def application():
    app = QApplication.instance() or QApplication([])
    apply_style(app)
    return app


@pytest.fixture
def window(application, tmp_path):
    thumbnail.cache_clear()
    window = MainWindow(QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat))
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    QTest.qWait(40)
    yield window
    window.close()
    window.deleteLater()


def test_dashboard_and_navigation(window):
    assert window.stack.currentWidget() == window.dashboard
    assert window.state.language == "en"
    assert list(window.dashboard.counts.values()) == [2100, 21, 1994, 3]
    assert thumbnail.cache_info().currsize == 0
    dashboard = window.dashboard
    dashboard.noise.setCurrentIndex(1)
    dashboard.metric_box.setCurrentIndex(1)
    assert dashboard.chart.metric_key == "mean_ssim"
    assert dashboard.chart.rows == window.data.series["salt_pepper"]
    assert len(dashboard.chart.rows) == 5
    dashboard.next.click()
    tile = dashboard.tiles[0]
    tile.click()
    assert window.state.selected == tile.record
    assert window.explorer.gallery.model().rowCount() == (2 if window.data.is_sample else 100)
    for key in PAGES[4:]:
        window.nav[key].click()
        assert window.stack.currentWidget() is getattr(window, key)
    window.nav["dashboard"].click()
    assert dashboard.noise.currentIndex() == dashboard.metric_box.currentIndex() == 1


def test_browser_filters_metadata_and_rgb(window):
    window.action.click()
    page = window.explorer
    gallery = page.gallery
    QTest.qWait(60)
    assert gallery.model().rowCount() == (42 if window.data.is_sample else 2100)
    assert 0 < thumbnail.cache_info().currsize < 96
    page.classes.setCurrentIndex(page.classes.findData("airplane"))
    page.search.setText("AIRPLANE19.tif" if window.data.is_sample else "AIRPLANE02.tif")
    assert gallery.model().rowCount() == 1
    assert page.values["partition"].text() == ("Pilot" if window.data.is_sample else "Excluded")
    assert not window.action.isEnabled()
    page.search.setText("missing")
    assert window.state.selected is None and page.canvas.image.isNull()
    assert not page.next.isEnabled()
    page.search.setText("airplane62" if window.data.is_sample else "airplane55")
    rgb = read_image(window.state.selected.path)
    image = page.canvas.image
    assert image.size().toTuple() == (rgb.shape[1], rgb.shape[0])
    if not window.data.is_sample:
        assert image.width() != image.height()
    assert image.pixelColor(11, 20).getRgb()[:3] == tuple(rgb[20, 11])
    page.search.clear()
    assert window.action.isEnabled()
    original = window.state.selected
    page.next.click()
    assert window.state.selected != original
    page.previous.click()
    assert window.state.selected == original
    window.action.click()
    assert window.state.selected != original


def test_language_keeps_view_and_selection(window):
    window.action.click()
    page = window.explorer
    page.classes.setCurrentIndex(page.classes.findData("beach"))
    page.search.setText("beach")
    page.next.click()
    canvas = page.canvas
    QTest.qWait(40)
    center = canvas.rect().center()
    wheel = QWheelEvent(center, canvas.mapToGlobal(center), QPoint(), QPoint(0, 120),
                        Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
    fitted = canvas.zoom
    QApplication.sendEvent(canvas, wheel)
    assert canvas.zoom > fitted
    QTest.mousePress(canvas, Qt.LeftButton, pos=center)
    QTest.mouseMove(canvas, center + QPoint(12, 16))
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=center + QPoint(12, 16))
    assert not canvas.offset.isNull()
    saved = window.state.selected, canvas.zoom, canvas.offset
    window.languages["tr"].click()
    QTest.qWait(40)
    assert page.isVisible() and page.search.text() == "beach"
    assert page.classes.currentText() == "Sahil"
    assert (window.state.selected, canvas.zoom, canvas.offset) == saved
    page.reset.click()
    assert canvas.zoom == 1 and canvas.offset.isNull()
    page.fit.click()
    assert canvas.fitted
    window.toggle.click()
    assert window.collapsed
    window.languages["en"].click()
    assert page.classes.currentText() == "Beach"


def wait_for_studio(window):
    from time import monotonic, sleep

    session = window.state.studio
    deadline = monotonic() + 12
    while session.busy and monotonic() < deadline:
        QApplication.processEvents()
        sleep(.01)
    QApplication.processEvents()
    assert not session.busy
    assert not session.error, session.error
    return session


def test_noise_realizations_and_seed(window):
    import numpy as np
    from app.processing import CONFIG
    from src.noise import generate_noisy_image

    window.navigate("noise")
    page = window.noise
    params = page.params
    for i, (kind, level) in enumerate([("gaussian", 20), ("salt_pepper", .05)]):
        params.choice.setCurrentIndex(i)
        params.submit.click()
        session = wait_for_studio(window)
        original = read_image(window.state.selected.path)
        expected = generate_noisy_image(original, session.record.image_id, kind, level, CONFIG)
        assert np.array_equal(expected, session.noisy.pixels)
        page.realize.click()
        wait_for_studio(window)
        assert session.options.repetition == 1 and session.options.seed == 42
        assert not np.array_equal(expected, session.noisy.pixels)
        params.submit.click()
        wait_for_studio(window)
        assert np.array_equal(expected, session.noisy.pixels)
        assert np.array_equal(original, session.original)
        page.alternate.click()
        assert all(curve.sum() == original.shape[0] * original.shape[1] for curve in page.histogram.curves)
        page.difference.click()
        assert np.array_equal(page.panes[1].pixels, np.abs(expected.astype(int) - original))
    params.reset()
    assert session.noisy is None
    params.fields["gaussian"].spin.setValue(0)
    params.submit.click()
    wait_for_studio(window)
    assert session.noisy.metrics == {"mse": 0, "psnr_db": float("inf"), "ssim": 1}
    assert not page.realize.isEnabled()


def test_studio_presets_results_and_invalidation(window):
    import numpy as np
    from app.processing import CONFIG, PRESETS
    from src.filters import apply_filter
    from src.metrics import calculate_quality_metrics

    window.navigate("noise")
    window.noise.params.submit.click()
    session = wait_for_studio(window)
    noisy = session.noisy
    window.action.click()
    page = window.denoising
    params = page.params
    assert page.isVisible()
    for i, method in enumerate(("gaussian", "median", "bilateral")):
        params.choice.setCurrentIndex(i)
        params.reset()
        assert params.options() == CONFIG["filters"][method]
        for mode in ("psnr", "ssim", "balanced"):
            params.preset.setCurrentIndex(params.preset.findData(mode))
            assert params.options() == PRESETS["gaussian", 20][method][mode]["parameters"]
        params.submit.click()
        wait_for_studio(window)
        assert session.noisy is noisy
        result = session.filtered
        expected = apply_filter(noisy.pixels, method, params.options())
        assert np.array_equal(result.pixels, expected)
        assert result.metrics == calculate_quality_metrics(session.original, expected, CONFIG["metrics"])
        assert result.time_ms >= 0
        assert result.improvement["mse_reduction"] == noisy.metrics["mse"] - result.metrics["mse"]
        page.difference.click()
        assert np.array_equal(page.panes[2].pixels, np.abs(expected.astype(int) - session.original))
        window.languages["tr"].click()
        window.navigate("noise")
        window.navigate("denoising")
        assert session.filtered is result and params.preset.currentData() == "balanced"
        page.difference.click()
    params.fields["diameter"].slider.setValue(2)
    assert params.options()["diameter"] == 7
    assert params.preset.currentData() == "custom"
    assert session.filtered is None and session.noisy is noisy
    window.navigate("noise")
    window.noise.params.fields["gaussian"].spin.setValue(17)
    assert session.noisy is None
    window.noise.params.submit.click()
    wait_for_studio(window)
    window.action.click()
    assert params.note.isVisible()
    assert not any(params.preset.model().item(i).isEnabled() for i in (1, 2, 3))
    params.submit.click()
    window.navigate("explorer")
    window.explorer.next.click()
    session.pool.waitForDone(5000)
    QApplication.processEvents()
    assert session.noisy is None and session.filtered is None


def test_studio_view_controls(window):
    window.navigate("noise")
    page = window.noise
    page.params.submit.click()
    wait_for_studio(window)
    page.controls.plus.click()
    left, right = [pane.canvas for pane in page.panes]
    assert not left.fitted and left.zoom == right.zoom
    center = left.rect().center()
    QTest.mousePress(left, Qt.LeftButton, pos=center)
    QTest.mouseMove(left, center + QPoint(10, 20))
    QTest.mouseRelease(left, Qt.LeftButton, pos=center + QPoint(10, 20))
    assert left.offset == right.offset and not left.offset.isNull()
    page.controls.actual.click()
    assert left.zoom * left.devicePixelRatioF() == pytest.approx(1)
    page.controls.reset.click()
    assert left.fitted and right.fitted
    window.action.click()
    denoising = window.denoising
    spin = denoising.params.fields["kernel_size"].spin
    spin.selectAll()
    QTest.keyClicks(spin, "4")
    QTest.keyClick(spin, Qt.Key_Return)
    assert spin.value() % 2 == 1
    denoising.params.submit.click()
    wait_for_studio(window)
    denoising.alternate.click()
    QTest.qWait(60)
    canvas = denoising.comparison.canvas
    point = canvas.rect().center()
    QTest.mousePress(canvas, Qt.LeftButton, pos=point)
    QTest.mouseMove(canvas, point + QPoint(60, 0))
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=point + QPoint(60, 0))
    assert canvas.split > .5 and not canvas.secondary.isNull()


def test_comparison_shares_pixels_and_region(window):
    import numpy as np
    from app.controls import select
    from src.filters import apply_filter

    window.navigate("noise")
    window.noise.params.submit.click()
    session = wait_for_studio(window)
    noisy = session.noisy
    window.navigate("comparison")
    page = window.comparison
    select(page.preset, "custom")
    page.custom_fields["median"]["kernel_size"].spin.setValue(7)
    page.go.click()
    wait_for_studio(window)
    assert session.noisy is noisy and len(session.compared) == 3
    for name, item in session.compared.items():
        assert np.array_equal(item.pixels, apply_filter(noisy.pixels, name, session.comparison_params[name]))
        assert item.time_ms >= 0
    select(page.view, "table")
    assert page.table.rowCount() == 4 and page.table.columnCount() == 7
    select(page.view, "maps")
    select(page.gain, 1)
    QTest.qWait(40)
    page.region.click()
    canvas = page.panes["gaussian"].canvas
    point = canvas.rect().center()
    QTest.mousePress(canvas, Qt.LeftButton, pos=point - QPoint(30, 40))
    QTest.mouseMove(canvas, point + QPoint(50, 60))
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=point + QPoint(50, 60))
    assert not canvas.fitted
    for name, item in session.compared.items():
        pane = page.panes[name]
        assert pane.pixels is item.difference
        assert pane.canvas.zoom == canvas.zoom
        assert pane.canvas.offset == canvas.offset
    page.new.click()
    wait_for_studio(window)
    assert session.options.repetition == 1
    assert not np.array_equal(noisy.pixels, session.noisy.pixels)


def test_recommendation_evidence_and_actions(window):
    from app.controls import select
    from app.evidence import matching

    evidence = window.evidence
    assert not evidence.recommend("gaussian", 17, "balanced")
    assert not evidence.recommend("gaussian", 30, "edge")
    assert not evidence.recommend("gaussian", 20, "edge", "forest")
    assert not evidence.recommend("gaussian", 20, "ssim", "unknown")
    rows = evidence.recommend("gaussian", 20, "psnr", "airplane")
    assert len(rows) == 3 and int(rows[0]["sample_count"]) == 94
    assert float(rows[0]["mean_psnr_db"]) == max(float(row["mean_psnr_db"]) for row in rows)
    window.navigate("smart")
    page = window.smart
    select(page.input.kind, "salt_pepper")
    select(page.priority, "edge")
    page.apply()
    session = wait_for_studio(window)
    expected = max(r["mean_correlation"] for r in matching(evidence.edges, "salt_pepper", .05) if r["filter_name"] != "noisy")
    assert page.ranking[0]["edge"] == expected
    assert session.single_params == page.expected()
    assert session.filtered and "PSNR" in page.actual.text()
    page.evidence()
    assert window.analytics.tab == "edges"
    window.navigate("smart")
    select(page.priority, "speed")
    page.compare()
    wait_for_studio(window)
    assert session.comparison_params == {r["filter_name"]: r["params"] for r in page.ranking}


def test_settings_and_analytics(window):
    from app.controls import select

    window.navigate("comparison")
    window.comparison.go.click()
    session = wait_for_studio(window)
    previous = session.compared
    window.navigate("settings")
    controls = window.settings.editors
    for key, value in (("remember", 1), ("language", "tr"), ("theme", "light"),
                       ("startup", "analytics"), ("sync", 0), ("mode", "balanced")):
        select(controls[key], value)
    controls["level"].setValue(22.5)
    assert session.compared is previous and window.state.light
    assert not window.comparison.controls.sync.isChecked()
    saved = window.state.storage
    saved.sync()
    other = MainWindow(saved)
    other.setAttribute(Qt.WA_DontShowOnScreen)
    other.show()
    assert other.state.language == "tr" and other.page == "analytics"
    assert other.state.selected == window.state.selected
    assert other.noise.params.fields["gaussian"].spin.value() == 22.5
    for index in range(8):
        other.analytics.tabs.setCurrentIndex(index)
        QApplication.processEvents()
        assert (other.analytics.partition if index == 0 else other.analytics.plot).figure.axes
    other.close()
    other.deleteLater()


def test_export_current_experiment(window, tmp_path):
    import csv
    import json
    import numpy as np
    from PIL import Image
    from app.data import ROOT
    from app.exporting import Snapshot, current_chart, output_directory

    window.navigate("comparison")
    window.comparison.go.click()
    session = wait_for_studio(window)
    snap = Snapshot(session)
    files = snap.write(tmp_path, "experiment", "PNG", 300)
    assert len(files) == 12
    with files[-1].open(encoding="utf-8") as stream:
        meta = json.load(stream)
    assert meta["noise"]["seed"] == 42 and meta["noise"]["repetition"] == 0
    assert meta["filters"] == session.comparison_params
    with files[-2].open(encoding="utf-8-sig") as stream:
        assert len(list(csv.DictReader(stream))) == 4
    for fmt in ("PNG", "TIFF"):
        first = snap.write(tmp_path, "noisy", fmt, 300)[0]
        second = snap.write(tmp_path, "noisy", fmt, 300)[0]
        assert first != second and np.array_equal(read_image(first), session.noisy.pixels)
    for folder in ("data/raw", "results", "config"):
        with pytest.raises(PermissionError):
            output_directory(ROOT / folder)
    window.navigate("analytics")
    chart, name = current_chart(window)
    png = snap.write(tmp_path, "chart", "PNG", 300, chart, name)[0]
    assert Image.open(png).info["dpi"][0] == pytest.approx(300, abs=.01)
    pdf = snap.write(tmp_path, "chart", "PDF", 300, chart, name)[0]
    assert pdf.read_bytes().startswith(b"%PDF")
