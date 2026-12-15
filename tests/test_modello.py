"""I test che caricano il modello linguistico: pytest -m lento."""
from pathlib import Path

import pytest

from rilevatore_ai import analisi

ESEMPI = Path(__file__).resolve().parent.parent / "esempi"
pytestmark = pytest.mark.lento


def test_il_testo_generato_sta_sopra_quello_rivisto():
    prima = analisi.analizza((ESEMPI / "prima.txt").read_text())
    dopo = analisi.analizza((ESEMPI / "dopo.txt").read_text())
    for r in (prima, dopo):
        assert 0 <= r["probabilita"] <= 1 and r["fascia"] in analisi.FASCE
        assert r["famiglie"] and r["frasi"]
    assert prima["probabilita"] > dopo["probabilita"]


def test_il_testo_umano():
    r = analisi.analizza((ESEMPI / "umano.txt").read_text())
    assert r["fascia"] != "generato"
