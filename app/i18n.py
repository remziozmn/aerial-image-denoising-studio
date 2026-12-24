"""Arayüz metinleri, sınıf adları ve oturum boyunca paylaşılan seçimler."""

import json
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Signal

from .data import ImageRecord
from .processing import StudioSession
from .icons import FILTER_COLORS


PAGES = ("dashboard", "explorer", "noise", "denoising", "comparison", "smart", "analytics", "settings")
TEXT = {
    "dashboard": ("Dashboard", "Genel Bakış"),
    "explorer": ("Dataset Explorer", "Veri Gezgini"),
    "noise": ("Noise Studio", "Gürültü Stüdyosu"),
    "denoising": ("Denoising Studio", "Gürültü Giderme"),
    "comparison": ("Filter Comparison", "Filtre Karşılaştırma"),
    "smart": ("Smart Recommendation", "Akıllı Öneri"),
    "analytics": ("Analytics", "Analizler"),
    "settings": ("Settings", "Ayarlar"),
    "workspace": ("Workspace", "Çalışma alanı"),
    "tools": ("Analysis tools", "Analiz araçları"),
    "collapse": ("Collapse sidebar", "Menüyü daralt"),
    "expand": ("Expand sidebar", "Menüyü genişlet"),
    "open": ("Explore dataset", "Veri setini incele"),
    "images": ("Dataset Images", "Veri Seti Görüntüleri"),
    "classes": ("Land Use Classes", "Arazi Sınıfları"),
    "evaluation_count": ("Evaluation Images", "Test Görüntüleri"),
    "methods": ("Filter Methods", "Filtre Yöntemleri"),
    "preview": ("Dataset preview", "Veri seti önizlemesi"),
    "prev_set": ("Previous samples", "Önceki örnekler"),
    "next_set": ("Next samples", "Sonraki örnekler"),
    "performance": ("Filter performance", "Filtre performansı"),
    "balanced": ("Balanced parameters", "Dengeli parametreler"),
    "highlights": ("Top filters by noise type", "Gürültüye göre en iyi filtreler"),
    "best": ("Highest mean PSNR across all levels", "Tüm düzeylerde en yüksek ortalama PSNR"),
    "gaussian_noise": ("Gaussian noise", "Gauss gürültüsü"),
    "salt_pepper_noise": ("Salt-and-pepper", "Tuz ve biber"),
    "gaussian": ("Gaussian", "Gauss"),
    "median": ("Median", "Medyan"),
    "bilateral": ("Bilateral", "Bilateral"),
    "noisy": ("Noisy", "Gürültülü"),
    "metric": ("Quality metric", "Kalite ölçütü"),
    "noise_type": ("Noise type", "Gürültü türü"),
    "library": ("Image library", "Görüntü arşivi"),
    "all": ("All classes", "Tüm sınıflar"),
    "search": ("Search by filename", "Dosya adıyla ara"),
    "none": ("No matching images", "Eşleşen görüntü yok"),
    "unavailable": ("Image unavailable", "Görüntü açılamadı"),
    "random": ("Random image", "Rastgele görüntü"),
    "previous": ("Previous image", "Önceki görüntü"),
    "next": ("Next image", "Sonraki görüntü"),
    "fit": ("Fit to view", "Sığdır"),
    "reset": ("Reset zoom", "Yakınlaştırmayı sıfırla"),
    "zoom_in": ("Zoom in", "Yakınlaştır"),
    "zoom_out": ("Zoom out", "Uzaklaştır"),
    "details": ("Image details", "Görüntü bilgileri"),
    "filename": ("Filename", "Dosya adı"),
    "class": ("Class", "Sınıf"),
    "resolution": ("Resolution", "Çözünürlük"),
    "channels": ("Channels", "Kanallar"),
    "size": ("File size", "Dosya boyutu"),
    "partition": ("Dataset partition", "Veri bölümü"),
    "pilot": ("Pilot", "Pilot"),
    "evaluation": ("Evaluation", "Değerlendirme"),
    "excluded": ("Excluded", "Hariç"),
    "statistics": ("Image statistics", "Görüntü istatistikleri"),
    "mean": ("Mean intensity", "Ortalama yoğunluk"),
    "contrast": ("Contrast", "Kontrast"),
    "entropy": ("Entropy", "Entropi"),
    "edges": ("Edge density", "Kenar yoğunluğu"),
    "agricultural": ("Agricultural", "Tarım alanı"),
    "airplane": ("Airplane", "Uçak"),
    "baseballdiamond": ("Baseball diamond", "Beyzbol sahası"),
    "beach": ("Beach", "Sahil"),
    "buildings": ("Buildings", "Binalar"),
    "chaparral": ("Chaparral", "Çalılık"),
    "denseresidential": ("Dense residential", "Yoğun yerleşim"),
    "forest": ("Forest", "Orman"),
    "freeway": ("Freeway", "Otoyol"),
    "golfcourse": ("Golf course", "Golf sahası"),
    "harbor": ("Harbor", "Liman"),
    "intersection": ("Intersection", "Kavşak"),
    "mediumresidential": ("Medium residential", "Orta yoğunluklu yerleşim"),
    "mobilehomepark": ("Mobile home park", "Mobil ev parkı"),
    "overpass": ("Overpass", "Üst geçit"),
    "parkinglot": ("Parking lot", "Otopark"),
    "river": ("River", "Nehir"),
    "runway": ("Runway", "Pist"),
    "sparseresidential": ("Sparse residential", "Seyrek yerleşim"),
    "storagetanks": ("Storage tanks", "Depolama tankları"),
    "tenniscourt": ("Tennis court", "Tenis kortu"),
    "original": ("Original Image", "Orijinal Görüntü"),
    "noisy_image": ("Noisy Image", "Gürültülü Görüntü"),
    "filtered": ("Filtered Image", "Filtrelenmiş Görüntü"),
    "change_image": ("Change Image", "Görüntüyü Değiştir"),
    "send": ("Send to Denoising Studio", "Gürültü Giderme'ye Gönder"),
    "make_noise": ("Generate Noise", "Gürültü Ekle"),
    "new_realization": ("New Realization", "Yeni Örnek"),
    "realization_tip": ("Draw a new sample with the same seed and noise settings.",
                        "Aynı tohum ve gürültü ayarlarıyla yeni bir örnek üretir."),
    "generate_tip": ("Reproduce the first sample for this image, seed and level.",
                     "Bu görüntü, tohum ve düzey için ilk örneği yeniden üretir."),
    "noise_reset": ("Reset", "Sıfırla"),
    "seed": ("Random Seed", "Rastgele Tohum"),
    "seed_tip": ("Controls the repeatable random sequence.", "Tekrarlanabilir rastgele sayı dizisini belirler."),
    "sample": ("Sample", "Örnek"),
    "sigma": ("Standard Deviation (σ)", "Standart Sapma (σ)"),
    "sigma_tip": ("Standard deviation of additive Gaussian noise in intensity units.",
                  "Eklenen Gauss gürültüsünün yoğunluk birimi cinsinden standart sapması."),
    "density": ("Noise Density (%)", "Gürültü Yoğunluğu (%)"),
    "density_tip": ("Percentage of pixels assigned black or white.", "Siyah veya beyaz yapılacak piksellerin yüzdesi."),
    "quick": ("Quick Levels", "Hazır Düzeyler"),
    "level": ("Applied Noise Level", "Uygulanan Düzey"),
    "noise_choice_gaussian": ("Gaussian Noise", "Gauss Gürültüsü"),
    "noise_choice_salt_pepper": ("Salt-and-Pepper Noise", "Tuz ve Biber Gürültüsü"),
    "filter": ("Filter", "Filtre"),
    "filter_gaussian": ("Gaussian Filter", "Gauss Filtresi"),
    "filter_median": ("Median Filter", "Medyan Filtresi"),
    "filter_bilateral": ("Bilateral Filter", "Bilateral Filtre"),
    "preset": ("Parameter Preset", "Parametre Modu"),
    "default": ("Default", "Varsayılan"),
    "psnr": ("PSNR Optimized", "PSNR Odaklı"),
    "ssim_mode": ("SSIM Optimized", "SSIM Odaklı"),
    "balanced_mode": ("Balanced", "Dengeli"),
    "custom": ("Custom", "Özel"),
    "unoptimized": ("No optimized presets at this level. Use Default or Custom.",
                    "Bu düzey için optimizasyon yok. Varsayılan veya Özel modu kullanın."),
    "kernel_size": ("Kernel Size", "Çekirdek Boyutu"),
    "kernel_size_tip": ("Odd side length of the filter window, in pixels.", "Filtre penceresinin piksel cinsinden tek sayılı kenar uzunluğu."),
    "diameter": ("Diameter", "Çap"),
    "diameter_tip": ("Odd diameter of the pixel neighborhood.", "İşlenen komşuluğun piksel cinsinden tek sayılı çapı."),
    "sigma_x": ("Sigma X", "Sigma X"),
    "sigma_y": ("Sigma Y", "Sigma Y"),
    "sigma_x_tip": ("Horizontal Gaussian spread in pixels.", "Yatay Gauss yayılımı, piksel cinsinden."),
    "sigma_y_tip": ("Vertical Gaussian spread in pixels.", "Dikey Gauss yayılımı, piksel cinsinden."),
    "sigma_color": ("Sigma Color", "Renk Sigması"),
    "sigma_space": ("Sigma Space", "Uzamsal Sigma"),
    "sigma_color_tip": ("Larger values allow mixing more distant colors.", "Büyüdükçe farklı renklerin katkısı artar."),
    "sigma_space_tip": ("Larger values increase the influence of distant pixels.", "Büyüdükçe uzaktaki piksellerin etkisi artar."),
    "apply": ("Apply Filter", "Filtreyi Uygula"),
    "reset_params": ("Reset Parameters", "Parametreleri Sıfırla"),
    "parameters": ("Parameters", "Parametreler"),
    "before_after": ("Before / After", "Önce / Sonra"),
    "drag": ("Drag the divider to compare", "Karşılaştırmak için çizgiyi sürükleyin"),
    "difference": ("Difference Map", "Fark Haritası"),
    "difference_tip": ("Absolute RGB difference from the original. Gain affects the preview only.",
                       "Orijinalle mutlak RGB farkı. Kazanç yalnızca önizlemeyi etkiler."),
    "histogram": ("Histogram", "Histogram"),
    "hist_title": ("Intensity histogram", "Yoğunluk histogramı"),
    "hist_tip": ("Grayscale intensity (0–255) and pixel count.", "Gri düzey (0–255) ve piksel sayısı."),
    "sync": ("Synchronize zoom and pan", "Yakınlaştırma ve kaydırmayı eşleştir"),
    "actual": ("Actual size", "Gerçek boyut"),
    "reset_view": ("Reset view", "Görünümü sıfırla"),
    "fullscreen": ("Double-click for full screen", "Tam ekran için çift tıklayın"),
    "close_preview": ("Close preview", "Önizlemeyi kapat"),
    "metric_name": ("Metric", "Ölçüt"),
    "after": ("Filtered", "Filtreli"),
    "improvement": ("Improvement", "İyileşme"),
    "time": ("Processing Time", "İşlem Süresi"),
    "time_tip": ("Median of five filter runs after three warm-ups. Excludes quality metrics.",
                 "Üç ısınmadan sonra beş filtre süresinin medyanı. Kalite ölçümleri hariçtir."),
    "mse_tip": ("Mean squared error relative to the original. Lower is better.",
                "Orijinale göre ortalama karesel hata. Düşük değer daha iyidir."),
    "psnr_db_tip": ("Peak signal-to-noise ratio. Higher is better.", "Tepe sinyal-gürültü oranı. Yüksek değer daha iyidir."),
    "ssim_tip": ("Structural similarity to the original. Higher is better.",
                 "Orijinalle yapısal benzerlik. Yüksek değer daha iyidir."),
    "need_noise": ("Generate an image in Noise Studio first", "Önce Gürültü Stüdyosu’nda görüntü üretin"),
    "need_generate": ("Generate noise to see the result", "Sonucu görmek için gürültü ekleyin"),
    "need_filter": ("Apply a filter to see the result", "Sonucu görmek için filtre uygulayın"),
    "processing": ("Processing…", "İşleniyor…"),
    "failed": ("Processing failed", "İşlem başarısız"),
}


DEFAULTS = {
    "language": "en", "theme": "dark", "remember": False, "startup": "dashboard",
    "zoom": "fit", "sync": True, "smooth": True, "info": True,
    "kind": "gaussian", "gaussian": 20.0, "salt_pepper": 5.0, "seed": 42,
    "mode": "default", "directory": str(Path.home() / "Aerial Studio Exports"),
    "format": "PNG", "dpi": 300,
}


class AppState(QObject):
    language_changed = Signal()
    selection_changed = Signal(object)
    preferences_changed = Signal(str)

    def __init__(self, storage=None):
        super().__init__()
        self.storage = storage if storage is not None else QSettings("AerialImageDenoising", "StudioSubmission")
        self.prefs = DEFAULTS.copy()
        try:
            self.prefs.update(json.loads(self.storage.value("preferences", "{}")))
        except (TypeError, ValueError):
            pass
        self.language = self.prefs["language"]
        self.selected: ImageRecord | None = None
        self.studio = StudioSession(self)
        self.selection_changed.connect(self.studio.select)

    def select(self, record):
        if record != self.selected:
            self.selected = record
            if record and self.prefs["remember"]:
                self.storage.setValue("image", record.path.name)
            self.selection_changed.emit(record)

    def change(self, key, value):
        if self.prefs[key] == value:
            return
        self.prefs[key] = value
        self.storage.setValue("preferences", json.dumps(self.prefs))
        if key == "remember":
            if value and self.selected:
                self.storage.setValue("image", self.selected.path.name)
            elif not value:
                self.storage.remove("image")
        if key == "language":
            self.language = value
            self.language_changed.emit()
        self.preferences_changed.emit(key)

    @property
    def light(self):
        return self.prefs["theme"] == "light"

    def color(self, method):
        if self.light:
            return {"gaussian": "#087C73", "median": "#C05810", "bilateral": "#7143C5",
                    "noisy": "#64748B"}[method]
        return FILTER_COLORS[method]

    def set_language(self, language):
        self.change("language", language)

    def t(self, key):
        if isinstance(key, tuple):
            return key[self.language == "tr"]
        return TEXT[key][self.language == "tr"] if key in TEXT else key

    def number(self, value, digits=0):
        result = f"{value:,.{digits}f}"
        if self.language == "tr":
            return result.translate(str.maketrans(",.", ".,"))
        return result
