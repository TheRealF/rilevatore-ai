"""compiti.py — i compiti dati ai modelli, e la pulizia di quello che scrivono.

Le notizie (COMPITI) li usano genera_notizie.py (MLX, sul Mac) e
gpu/genera_vllm.py (vLLM, sulla GPU); gli altri generi (prompt_per) genera.py
(MLX) e gpu/genera_generi_vllm.py (vLLM). Stessa ricetta sul Mac e sulla GPU.
"""
from __future__ import annotations

import random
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


# Gli altri generi: voci di enciclopedia, testi web, temi, post.
TEMI = [
    "il ruolo della scuola nella formazione del cittadino", "lo smart working dopo la pandemia",
    "i social network e la qualità dell'informazione", "il turismo di massa nelle città d'arte",
    "la fuga dei cervelli dall'Italia", "l'intelligenza artificiale nel mondo del lavoro",
    "il cambiamento climatico e le scelte individuali", "il valore della lettura oggi",
    "lo sport come strumento di inclusione", "la crisi demografica italiana",
    "il volontariato tra i giovani", "la privacy nell'epoca degli smartphone",
    "il rapporto tra generazioni in famiglia", "la musica come linguaggio universale",
    "l'importanza della memoria storica", "il consumo critico e la moda veloce",
    "il diritto alla casa nelle grandi città", "l'educazione finanziaria a scuola",
    "il ruolo dei musei nel ventunesimo secolo", "la parità di genere nelle professioni STEM",
    "l'agricoltura biologica e i suoi limiti", "il dialetto come patrimonio culturale",
    "la sanità pubblica e le liste d'attesa", "la sicurezza stradale tra i neopatentati",
    "il futuro dei piccoli borghi", "l'uso dei videogiochi nella didattica",
    "il lavoro precario e i giovani", "la libertà di stampa", "il fast food e le abitudini alimentari",
    "l'energia nucleare in Italia", "le serie tv e il modo di raccontare storie",
    "l'adolescenza e l'ansia da prestazione", "il valore del silenzio", "viaggiare da soli",
]
POST = [
    "il lancio di un nuovo servizio di consulenza per piccole imprese", "una giornata di formazione aziendale",
    "i risultati di un progetto con un cliente", "l'assunzione di una nuova figura nel team",
    "la partecipazione a una fiera di settore", "un consiglio pratico sulla gestione del tempo",
    "l'apertura di una nuova sede", "una riflessione sulla leadership", "un webinar gratuito sul marketing digitale",
    "i dieci anni di attività di uno studio professionale", "un nuovo prodotto per la cura della casa",
    "un evento in un ristorante del centro", "la sostenibilità in un'azienda manifatturiera",
]


def prompt_per(voce: dict, rnd: random.Random) -> tuple[str, str, int]:
    n = rnd.choice([150, 250, 350, 450, 600])
    if voce["tipo"] == "wiki":
        return (f"Scrivi la voce di un'enciclopedia in italiano su «{voce['titolo']}». Circa {n} parole. "
                "Scrivi solo il testo della voce, senza titolo.", "enciclopedico", n)
    if voce["tipo"] == "web":
        return (f"Scrivi un testo per un sito web italiano che cominci così: «{voce['incipit']}». Circa {n} parole. "
                "Continua in modo naturale e scrivi solo il testo.", "web", n)
    if voce["tipo"] == "notizia":
        return (f"Scrivi un articolo di cronaca per un quotidiano italiano a partire da questo spunto: «{voce['incipit']}». "
                f"Circa {n} parole, con un attacco giornalistico. Scrivi solo l'articolo, senza titolo.", "giornalistico", n)
    if voce["tipo"] == "tema":
        stile = rnd.choice(["uno studente di quinta superiore", "una studentessa universitaria", "un adulto che scrive per un blog"])
        return (f"Scrivi un tema argomentativo in italiano su: {voce['argomento']}. Lo scrive {stile}. "
                f"Circa {n} parole, senza titolo.", "saggio", n)
    return (f"Scrivi un post per LinkedIn di un'azienda italiana su {voce['argomento']}. Circa {min(n, 300)} parole.",
            "promozionale", min(n, 300))
