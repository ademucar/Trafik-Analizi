import numpy as np
import pandas as pd
import pytest

from akis.analizci import iz_hizlari
from akis.ozet import IZ_SUTUNLARI


def test_iz_hizi_tum_izden_ve_aykiri_noktaya_dayanikli():
    t = np.arange(40) / 30
    z = 15 + 25 * t  # 25 m/sn = 90 km/sa
    z[20] += 15      # kimlik karışmasından kaynaklı tek aykırı nokta
    izler = pd.DataFrame({"zaman_sn": t, "iz_id": 5, "z": z, "x": 3.0, "yon": "giden", "hiz": None})[IZ_SUTUNLARI]
    hiz = iz_hizlari(izler, pd.Series([5, 6]), yedek=pd.Series([None, 77.0]))
    assert hiz.iloc[0] == pytest.approx(90, abs=0.5)
    assert hiz.iloc[1] == 77.0  # izi olmayan araç için yedek değer
