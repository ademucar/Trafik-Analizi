"""Dışa aktarılmış (sabit girdili) modellerin girdi boyutunun doğru okunması."""

from akis.analizci import model_girdi_boyutu


def test_pytorch_modeli_varsayilan_boyutu_kullanir(tmp_path):
    assert model_girdi_boyutu(tmp_path / "yolov8n.pt", 640) == 640


def test_openvino_metadata_boyutu_okunur(tmp_path):
    klasor = tmp_path / "yolov8n_openvino_model"
    klasor.mkdir()
    (klasor / "metadata.yaml").write_text("task: detect\nimgsz:\n- 384\n- 640\n", encoding="utf-8")
    assert model_girdi_boyutu(klasor, 640) == (384, 640)


def test_bozuk_metadata_varsayilana_doner(tmp_path):
    klasor = tmp_path / "model"
    klasor.mkdir()
    (klasor / "metadata.yaml").write_text("task: detect\n", encoding="utf-8")
    assert model_girdi_boyutu(klasor, 512) == 512
