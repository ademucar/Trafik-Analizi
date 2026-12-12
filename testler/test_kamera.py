"""Görüntü sabitleme: bilinen kamera hareketinin alt piksel hassasiyette geri bulunması."""

import cv2
import numpy as np
import pytest

from akis.kamera import GoruntuSabitleyici

G, Y = 1280, 720
NOKTALAR = np.float32([[200, 600], [1080, 600], [640, 360], [300, 250], [1000, 250]])


@pytest.fixture(scope="module")
def sahne() -> np.ndarray:
    """Köşe ve doku açısından zengin yapay bir sahne."""
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur(rng.integers(0, 255, (Y, G, 3), dtype=np.uint8), (0, 0), 3)
    for _ in range(250):
        x, y = int(rng.integers(0, G)), int(rng.integers(0, Y))
        renk = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))), renk, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), renk, -1)
    return img


def kamera_hareketi(t: float) -> np.ndarray:
    """Referans -> kare homografisi: kayma, küçük dönme ve hafif perspektif."""
    a = np.deg2rad(1.5 * np.sin(t))
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 25 * np.sin(0.7 * t) + 4 * t],
                     [s, c, 12 * np.cos(1.3 * t)],
                     [2e-6 * t, 1e-6 * t, 1.0]])


def hata(h_bulunan: np.ndarray, h_gercek_ters: np.ndarray) -> float:
    a = cv2.perspectiveTransform(NOKTALAR.reshape(-1, 1, 2), h_bulunan)
    b = cv2.perspectiveTransform(NOKTALAR.reshape(-1, 1, 2), h_gercek_ters)
    return float(np.linalg.norm(a - b, axis=2).max())


def test_ardisik_karelerde_alt_piksel_hassasiyet(sahne):
    sab = GoruntuSabitleyici(sahne)
    hatalar = []
    for t in np.linspace(0, 4, 40):
        hareket = kamera_hareketi(t)
        kare = cv2.warpPerspective(sahne, hareket, (G, Y), borderMode=cv2.BORDER_REFLECT)
        r = sab.hizala(kare)
        assert r.basarili
        hatalar.append(hata(r.h, np.linalg.inv(hareket)))
    assert max(hatalar) < 0.5, f"en büyük hata {max(hatalar):.2f} px"
    # Kaba (ORB) aşama yalnızca ilk karede gerekmeli; sonrası ince izlemeyle sürer.
    assert sab.kaba_sayisi == 1


def test_ani_sicramada_kaba_hizalamaya_doner(sahne):
    sab = GoruntuSabitleyici(sahne)
    sab.hizala(cv2.warpPerspective(sahne, kamera_hareketi(0), (G, Y), borderMode=cv2.BORDER_REFLECT))
    sicrama = np.array([[1, 0, 120.0], [0, 1, -60.0], [0, 0, 1]])  # tek karede 134 px
    r = sab.hizala(cv2.warpPerspective(sahne, sicrama, (G, Y), borderMode=cv2.BORDER_REFLECT))
    assert r.basarili
    assert hata(r.h, np.linalg.inv(sicrama)) < 0.5
