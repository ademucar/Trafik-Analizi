"""OpenCV için Türkçe karakterli dosya yollarını güvenli hale getirme.

OpenCV, Windows'ta ASCII olmayan karakter içeren yollarla (ör. "UÇAR")
dosya açamaz/yazamaz ve çoğu zaman hata vermeden başarısız olur. Bu modül
yolu, Windows'un kısa (8.3) adına ya da göreli yola çevirerek sorunu aşar.
"""

from __future__ import annotations

import os
from pathlib import Path


def _kisa_yol(yol: Path) -> str | None:
    if os.name != "nt":
        return None
    import ctypes

    tampon = ctypes.create_unicode_buffer(1024)
    uzunluk = ctypes.windll.kernel32.GetShortPathNameW(str(yol), tampon, 1024)
    return tampon.value if uzunluk else None


def cv2_yolu(yol: str | Path, yazilacak: bool = False) -> str:
    """OpenCV'ye verilebilecek, ASCII karakterli bir yol döndürür."""
    yol = Path(yol).resolve()
    if str(yol).isascii():
        return str(yol)

    if yazilacak:
        yol.parent.mkdir(parents=True, exist_ok=True)
        kisa_klasor = _kisa_yol(yol.parent)
        if kisa_klasor and kisa_klasor.isascii() and yol.name.isascii():
            return os.path.join(kisa_klasor, yol.name)
    else:
        kisa = _kisa_yol(yol)
        if kisa and kisa.isascii():
            return kisa

    try:
        goreli = os.path.relpath(yol)
        if goreli.isascii():
            return goreli
    except ValueError:  # farklı sürücü
        pass
    return str(yol)
