"""compiti.py — i compiti dati ai modelli per scrivere una notizia, e la
pulizia di quello che scrivono. Li usano genera_notizie.py (MLX, sul Mac) e
gpu/genera_vllm.py (vLLM, sulla GPU in affitto): stessa ricetta in tutti e due.
"""
from __future__ import annotations

import re

COMPITI = [
    "Scrivi un articolo di giornale in italiano con questo titolo: «{titolo}». Circa {n} parole. "
    "Scrivi solo il testo dell'articolo, senza titolo.",
    "Sei un giornalista di {testata}. Scrivi l'articolo che va sotto questo titolo: «{titolo}». "
    "Lunghezza: circa {n} parole. Niente titolo, niente elenchi puntati.",
    "Scrivi una notizia per un quotidiano italiano a partire da questo titolo: «{titolo}». "
    "Usa lo stile della cronaca, circa {n} parole, e restituisci solo l'articolo.",
]


def pulisci_uscita(t: str) -> str:
    """Via il markdown e le righe di servizio: i testi umani non le hanno, e
    il classificatore imparerebbe a riconoscere un asterisco."""
    righe = []
    for x in t.split("\n"):
        x = x.strip()
        if not x or x.startswith("#") or re.match(r"^(titolo|title|occhiello|sommario)\s*:", x, re.I):
            continue
        x = re.sub(r"\*\*|__|\*", "", x)
        righe.append(x)
    return "\n".join(righe)
