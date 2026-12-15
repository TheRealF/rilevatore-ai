"""I test che non caricano il modello: girano in un secondo."""
import json
from pathlib import Path

import pytest

from rilevatore_ai import analisi, hook

ESEMPI = Path(__file__).resolve().parent.parent / "esempi"


def test_le_spie_della_sbobba():
    r = analisi.stile((ESEMPI / "sbobba.txt").read_text())
    chiavi = {e["chiave"] for e in r["evidenziati"]}
    assert "non…, è" in chiavi                      # «Non è un corso, è un percorso»
    assert {"mondo-oggi", "permette-di", "attribuzione-vaga"} <= chiavi
    for e in r["evidenziati"]:
        assert e["pezzo"] and e["perche"]


def test_la_revisione_toglie_spie():
    prima = analisi.stile((ESEMPI / "prima.txt").read_text())
    dopo = analisi.stile((ESEMPI / "dopo.txt").read_text())
    assert len(dopo["evidenziati"]) < len(prima["evidenziati"])


def test_indice_solo_col_genere():
    t = (ESEMPI / "sbobba.txt").read_text()
    assert analisi.stile(t)["epanortosi"]["indice"] is None
    r = analisi.stile(t, "argomentativo")["epanortosi"]
    assert r["genere"] == "argomentativo" and r["indice"] is not None


def test_rifiuta_il_testo_corto_e_quello_non_italiano():
    with pytest.raises(analisi.TestoRifiutato) as e:
        analisi.stile("troppo poco")
    assert e.value.motivo == "corto"
    with pytest.raises(analisi.TestoRifiutato) as e:
        analisi.controlla_ingresso("The quick brown fox jumps over the lazy dog and keeps running. " * 10)
    assert e.value.motivo == "lingua"


def test_in_breve_si_legge():
    r = analisi.stile((ESEMPI / "sbobba.txt").read_text())
    testo = analisi.in_breve(r)
    assert "Spie da rileggere" in testo and "«" in testo


def test_l_hook_toglie_il_codice():
    t = "Ecco il comando:\n```bash\nnon è un corso, è un percorso\n```\nfine `non è x, è y`"
    assert "percorso" not in hook.prosa(t)


def _trascrizione(tmp_path, righe):
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in righe))
    return str(p)


def test_l_hook_legge_solo_l_ultima_risposta(tmp_path):
    p = _trascrizione(tmp_path, [
        {"type": "user", "message": {"role": "user", "content": "prima domanda"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "VECCHIA"}]}},
        {"type": "user", "message": {"role": "user", "content": "scrivimi un post"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Uno."}, {"type": "tool_use", "id": "x", "name": "Read", "input": {}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x"},
                                                                 {"type": "text", "text": "avviso di sistema"}]}},
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": "riga di servizio"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Due."}]}},
    ])
    assert hook.ultima_risposta(p) == "Uno.\n\nDue."


def test_l_hook_tace_sui_testi_brevi_e_parla_sui_lunghi(monkeypatch, capsys):
    monkeypatch.delenv("RILEVATORE_URL", raising=False)
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps({"last_assistant_message": "Fatto."})))
    assert hook.main() == 0 and capsys.readouterr().out == ""

    testo = (ESEMPI / "prima.txt").read_text()
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps({"last_assistant_message": testo})))
    hook.main()
    out = json.loads(capsys.readouterr().out)
    assert out["systemMessage"].startswith("Rilevatore AI:")


def test_l_hook_fa_riscrivere_una_volta_sola(monkeypatch, capsys):
    monkeypatch.delenv("RILEVATORE_URL", raising=False)
    monkeypatch.setenv("RILEVATORE_RISCRIVI_SPIE", "1")
    testo = (ESEMPI / "prima.txt").read_text()
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps({"last_assistant_message": testo})))
    hook.main()
    assert json.loads(capsys.readouterr().out)["decision"] == "block"
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(
        json.dumps({"last_assistant_message": testo, "stop_hook_active": True})))
    hook.main()
    assert "decision" not in json.loads(capsys.readouterr().out)
