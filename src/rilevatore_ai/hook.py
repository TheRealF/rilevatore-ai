"""hook.py: l'hook di Claude Code che controlla ogni risposta in italiano.

Si mette sull'evento Stop (vedi il README). Quando Claude ha finito di
rispondere, l'hook prende il testo dell'ultima risposta, toglie il codice e,
se resta un testo italiano di almeno 60 parole, lo controlla e mostra il
risultato in una riga:

    Rilevatore AI: 3 spie · «rappresenta», «non è un corso, è un percorso», ...

Di serie fa solo il controllo di stile, che non carica modelli e ci mette
qualche millisecondo. Per avere anche la probabilità serve un rilevatore che
gira come server HTTP (`rilevatore-server`, o uno compatibile) e il suo
indirizzo in RILEVATORE_URL, per esempio http://127.0.0.1:8047.

Per far riscrivere il testo a Claude invece di mostrare e basta:
  RILEVATORE_RISCRIVI_SOPRA=0.6   con la probabilità, se la supera
  RILEVATORE_RISCRIVI_SPIE=4      senza probabilità, da quante spie in su
Claude riscrive una volta sola: al giro dopo l'hook lascia passare
(`stop_hook_active`), così non si entra in un ciclo.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from typing import Optional

from . import analisi

MIN_PAROLE = int(os.getenv("RILEVATORE_HOOK_MIN_PAROLE", "60"))
CODICE = re.compile(r"```.*?```", re.S)
CODICE_IN_LINEA = re.compile(r"`[^`\n]*`")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
TABELLA = re.compile(r"^\s*\|.*\|\s*$", re.M)
# La forma del markdown: chi legge la risposta la vede già resa, e un
# grassetto in chat non dice niente su chi ha scritto.
ENFASI = re.compile(r"\*\*|__")
TESTATA = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
PUNTO_ELENCO = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M)


def prosa(testo: str) -> str:
    """Il testo senza codice, link e tabelle: quello che una persona legge."""
    t = CODICE.sub(" ", testo)
    t = CODICE_IN_LINEA.sub(" ", t)
    t = LINK.sub(r"\1", t)
    t = TABELLA.sub(" ", t)
    t = ENFASI.sub("", t)
    t = TESTATA.sub("", t)
    t = PUNTO_ELENCO.sub("", t)
    return t.strip()


def _testi(contenuto) -> list:
    if isinstance(contenuto, str):
        return [contenuto]
    if isinstance(contenuto, list):
        return [b.get("text", "") for b in contenuto if isinstance(b, dict) and b.get("type") == "text"]
    return []


def ultima_risposta(percorso: str) -> str:
    """Il testo scritto da Claude dopo l'ultimo messaggio dell'utente."""
    righe = []
    with open(percorso, encoding="utf-8") as f:
        for riga in f:
            try:
                righe.append(json.loads(riga))
            except ValueError:
                continue
    pezzi: list = []
    for r in reversed(righe):
        msg = r.get("message") or {}
        ruolo = msg.get("role") or r.get("type")
        if ruolo == "assistant":
            pezzi[:0] = _testi(msg.get("content"))
        elif ruolo == "user":
            contenuto = msg.get("content")
            # I risultati degli strumenti arrivano come messaggi «user», a
            # volte con un avviso di sistema accanto, e così le righe di
            # servizio (isMeta): non sono l'utente che parla, si va oltre.
            if r.get("isMeta") or (isinstance(contenuto, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in contenuto)):
                continue
            break
    # La stessa risposta può comparire due volte nella trascrizione.
    visti, unici = set(), []
    for p in pezzi:
        if p.strip() and p not in visti:
            visti.add(p)
            unici.append(p)
    return "\n\n".join(unici)


def _probabilita(testo: str) -> Optional[dict]:
    url = os.getenv("RILEVATORE_URL")
    if not url:
        return None
    req = urllib.request.Request(url.rstrip("/") + "/process", data=json.dumps({"testo": testo}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(os.getenv("RILEVATORE_HOOK_TIMEOUT", "30"))) as r:
            d = json.loads(r.read())
        return d if d.get("status") == "success" else None
    except Exception:  # noqa: BLE001  il rilevatore spento non deve fermare Claude
        return None


def valuta(testo: str) -> Optional[dict]:
    """Il risultato per un testo, o None se non c'è niente da controllare."""
    t = prosa(testo)
    if len(analisi.segnali.sb.parole(t)) < MIN_PAROLE:
        return None
    try:
        analisi.controlla_ingresso(t)
    except analisi.TestoRifiutato:
        return None  # non italiano, troppo corto o troppo lungo
    st = analisi.stile(t)
    return {"testo": t, "stile": st, "modello": _probabilita(t)}


def messaggio(v: dict) -> str:
    ev = v["stile"]["evidenziati"]
    parti = ["Rilevatore AI:"]
    m = v["modello"]
    if m:
        parti.append(f"{round(m['probabilita'] * 100)}% generato ({m['fascia']}) ·")
    if ev:
        esempi = ", ".join("«" + " ".join(e["pezzo"].split())[:50] + "»" for e in ev[:3])
        quante = "1 spia" if len(ev) == 1 else f"{len(ev)} spie"
        parti.append(f"{quante} · {esempi}" + (", ..." if len(ev) > 3 else ""))
    else:
        parti.append("nessuna spia di stile")
    return " ".join(parti)


def da_riscrivere(v: dict) -> bool:
    m = v["modello"]
    sopra = os.getenv("RILEVATORE_RISCRIVI_SOPRA")
    if m and sopra:
        return m["probabilita"] > float(sopra)
    spie = os.getenv("RILEVATORE_RISCRIVI_SPIE")
    return bool(spie) and len(v["stile"]["evidenziati"]) >= int(spie)


def main() -> int:
    try:
        evento = json.load(sys.stdin)
    except ValueError:
        return 0
    testo = evento.get("last_assistant_message") or ""
    if not testo and evento.get("transcript_path"):
        try:
            testo = ultima_risposta(evento["transcript_path"])
        except OSError:
            return 0
    v = valuta(testo) if testo else None
    if v is None:
        return 0
    out = {"systemMessage": messaggio(v)}
    if da_riscrivere(v) and not evento.get("stop_hook_active"):
        righe = [f"- «{' '.join(e['pezzo'].split())}»: {e['perche']}" for e in v["stile"]["evidenziati"][:15]]
        out = {
            "decision": "block",
            "reason": (messaggio(v) + "\nIl testo che hai appena scritto suona generato. Riscrivilo togliendo "
                       "queste formule senza aggiungerne altre, e tieni i fatti:\n" + "\n".join(righe)),
        }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
