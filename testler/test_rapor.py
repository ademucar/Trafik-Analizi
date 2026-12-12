"""Otomatik yorumdaki Türkçe sayı eklerinin testi."""

from akis.rapor import iyelik


def test_iyelik_eki_okunusa_gore():
    beklenen = {0: "'ı", 1: "'i", 2: "'si", 3: "'ü", 4: "'ü", 5: "'i", 6: "'sı", 7: "'si", 8: "'i", 9: "'u",
                10: "'u", 20: "'si", 30: "'u", 40: "'ı", 47: "'si", 50: "'si", 60: "'ı", 70: "'i", 80: "'i",
                90: "'ı", 100: "'ü", 1000: "'i"}
    for sayi, ek in beklenen.items():
        assert iyelik(sayi) == ek, sayi
