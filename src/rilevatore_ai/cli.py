"""cli.py: il rilevatore dalla riga di comando.

    rilevatore testo.md                  # probabilità e spie
    rilevatore --stile testo.md          # solo le spie, in un attimo
    cat bozza.txt | rilevatore -         # da standard input
    rilevatore --json testo.md           # il risultato intero, per un altro programma
    rilevatore --soglia 0.5 testi/*.md   # esce con 1 se un testo supera la soglia
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__, analisi


def _leggi(percorso: str) -> str:
    if percorso == "-":
        return sys.stdin.read()
    p = Path(percorso)
    if p.suffix.lower() in (".html", ".htm"):
        t = analisi.segnali.sb.testo(str(p))
        return t or ""
    return p.read_text(encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rilevatore",
                                 description="Quanto un testo italiano somiglia a un testo generato.")
    ap.add_argument("file", nargs="+", help="file .txt, .md o .html; - per lo standard input")
    ap.add_argument("--stile", action="store_true", help="solo le spie di stile, senza modello linguistico")
    ap.add_argument("--genere", choices=analisi.GENERI, help="il genere, per l'Indice di epanortosi")
    ap.add_argument("--completo", action="store_true", help="sui testi lunghi legge pezzi sparsi su tutto il testo")
    ap.add_argument("--json", action="store_true", help="il risultato intero in JSON")
    ap.add_argument("--soglia", type=float, help="esce con 1 se la probabilità di un testo la supera")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    esito = 0
    for f in a.file:
        testo = _leggi(f)
        try:
            r = analisi.stile(testo, a.genere) if a.stile else analisi.analizza(testo, a.genere, a.completo)
        except analisi.TestoRifiutato as e:
            print(f"{f}: {e}", file=sys.stderr)
            esito = max(esito, 2)
            continue
        if a.json:
            print(json.dumps({"file": f, **r}, ensure_ascii=False))
        else:
            if len(a.file) > 1:
                print(f"## {f}")
            print(analisi.in_breve(r, max_spie=50))
            if len(a.file) > 1:
                print()
        if a.soglia is not None and "probabilita" in r and r["probabilita"] > a.soglia:
            esito = max(esito, 1)
    return esito


if __name__ == "__main__":
    sys.exit(main())
