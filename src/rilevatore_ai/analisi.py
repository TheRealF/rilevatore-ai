"""analisi.py: il cuore del rilevatore, senza server intorno.

Due funzioni, e servono a due cose diverse:

  stile(testo)     le spie di stile e l'Indice di epanortosi. Python puro,
                   millisecondi, niente modello. Serve a chi scrive: dice
                   quali frasi rivedere.

  analizza(testo)  la probabilità che il testo sia generato. Carica due
                   Qwen2.5-0.5B (la prima volta li scarica, circa 1 GB) e ci
                   mette qualche secondo su CPU.

La riga di comando (cli.py), il server MCP (mcp_server.py), il server HTTP
(server.py) e l'hook di Claude Code (hook.py) chiamano tutti queste due.

Il testo non si salva da nessuna parte e non finisce nei log.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import segnali

logger = logging.getLogger(__name__)

MIN_PAROLE_STILE = 20
MIN_PAROLE = int(os.getenv("RILEVATORE_MIN_PAROLE", "60"))
MAX_PAROLE = int(os.getenv("RILEVATORE_MAX_PAROLE", "20000"))
# Sotto questo numero di parole il risultato si dà, ma con l'avviso.
PAROLE_AFFIDABILI = 150
# Il modello legge al massimo FINESTRE finestre da 512 token (circa 350 parole
# l'una). Oltre, le misure di stile vedono tutto il testo e quelle del modello
# solo l'inizio: lo dice la risposta (`troncato`).
FINESTRE = int(os.getenv("RILEVATORE_FINESTRE", "3"))
# Con completo=True ne legge fino a tante, sparse su tutto il testo.
FINESTRE_COMPLETO = int(os.getenv("RILEVATORE_FINESTRE_COMPLETO", "6"))
# fp32 è la precisione con cui il classificatore è stato addestrato. bf16 va
# bene dove la CPU lo fa in hardware (AVX-512 BF16): la differenza sulle misure
# è sotto l'1% della loro variabilità, e il tempo si dimezza.
PRECISIONE = os.getenv("RILEVATORE_PRECISIONE", "fp32")

MODELLO = json.loads((Path(__file__).parent / "modello.json").read_text())

# Le parole più comuni dell'italiano: se ne mancano, il testo non è italiano e
# il rilevatore non ha niente da dire.
FUNZIONALI = set("il lo la i gli le un una di a da in con su per che non è e ma del della dei "
                 "delle nel nella al alla si come più anche questo questa sono ha".split())

FAMIGLIE = {
    "prevedibilita": "Prevedibilità per un modello linguistico",
    "stile_appreso": "Stile, letto da un classificatore addestrato",
    "epanortosi": "Correzione al rialzo (epanortosi)",
    "formule": "Formule ricorrenti",
    "calchi": "Calchi dall'inglese",
    "ritmo": "Ritmo e densità",
}

FASCE = {
    "generato": "Il testo ha le misure tipiche di un testo generato.",
    "incerto": "Le misure non bastano per dire da che parte sta.",
    "umano": "Il testo ha le misure tipiche di un testo scritto da una persona.",
}


class TestoRifiutato(ValueError):
    """Il testo non si può analizzare: troppo corto, troppo lungo, non italiano.
    `motivo` è una parola sola (corto, lungo, lingua), il messaggio si legge."""

    def __init__(self, motivo: str, messaggio: str):
        super().__init__(messaggio)
        self.motivo = motivo


# ---------------------------------------------------------------------------
# I modelli si caricano alla prima analisi, una volta sola per processo.
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_lm = None
_enc = None
_enc_provato = False


_ultimo_uso = 0.0
_guardiano = None


def _libera_quando_fermo() -> None:
    """Con RILEVATORE_LIBERA_DOPO=secondi, toglie i modelli dalla memoria
    quando nessuno analizza da tanto. Serve al server MCP: ogni sessione di un
    client ne avvia uno, e dieci sessioni non devono tenere dieci copie da 2 GB."""
    global _lm, _enc, _enc_provato
    while True:
        time.sleep(30)
        dopo = float(os.getenv("RILEVATORE_LIBERA_DOPO", "0") or 0)
        with _lock:
            if _lm is not None and dopo and time.time() - _ultimo_uso > dopo:
                import gc

                _lm, _enc, _enc_provato = None, None, False
                gc.collect()
                logger.info("modelli tolti dalla memoria dopo %.0f secondi fermi", dopo)


def scarica_modelli() -> None:
    """Scarica i due modelli su disco senza caricarli in memoria: la prima
    analisi non aspetta la rete e intanto non occupa niente."""
    try:
        from huggingface_hub import snapshot_download

        from .misure_lm import ESECUTORE, OSSERVATORE

        for m in (OSSERVATORE, ESECUTORE):
            snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
    except Exception as e:  # noqa: BLE001
        logger.error("download dei modelli non riuscito: %s", type(e).__name__)


def modello_linguistico():
    global _lm, _ultimo_uso, _guardiano
    with _lock:
        _ultimo_uso = time.time()
        if _guardiano is None and float(os.getenv("RILEVATORE_LIBERA_DOPO", "0") or 0):
            _guardiano = threading.Thread(target=_libera_quando_fermo, daemon=True)
            _guardiano.start()
        if _lm is None:
            import torch
            from transformers.utils import logging as hf_logging

            from .misure_lm import ESECUTORE, OSSERVATORE, MisureLM

            hf_logging.disable_progress_bar()
            hf_logging.set_verbosity_error()

            fili = os.getenv("RILEVATORE_CPU_THREADS")
            if fili:
                torch.set_num_threads(int(fili))
            logger.info("carico %s e %s", OSSERVATORE, ESECUTORE)
            _lm = MisureLM(precisione=PRECISIONE)
    return _lm


def encoder():
    """L'encoder addestrato, se i pesi ci sono (vedi encoder.py). Il modello
    v2 non lo usa: senza pesi la misura vale la media e il resto non cambia."""
    global _enc, _enc_provato
    if "enc_logit" not in MODELLO["caratteristiche"]:
        return None
    with _lock:
        if not _enc_provato:
            _enc_provato = True
            from .encoder import Encoder

            if Encoder.disponibile():
                logger.info("carico l'encoder")
                _enc = Encoder(precisione=PRECISIONE)
    return _enc


def scalda() -> None:
    """Carica i modelli e fa un'analisi di prova, così la prima vera non
    aspetta. Da chiamare in un filo a parte."""
    try:
        from .misure_lm import misura_testo

        misura_testo(modello_linguistico(), "Questa è una frase di prova per scaldare il modello. " * 12, 1)
        if encoder() is not None:
            encoder().punteggio(["Questa è una frase di prova per scaldare l'encoder."])
        logger.info("modelli pronti")
    except Exception as e:  # noqa: BLE001
        logger.error("riscaldamento non riuscito: %s", type(e).__name__)


# ---------------------------------------------------------------------------
def _pulisci(testo: str) -> str:
    return (testo or "").replace("\r\n", "\n").strip()


def _con_pezzi(testo: str, ev: List[Dict]) -> List[Dict]:
    """Le spie col pezzo di testo che le fa scattare: le posizioni sono in
    caratteri sul testo ripulito (a capo uniformati, spazi ai bordi tolti)."""
    return [{**e, "pezzo": testo[e["inizio"]:e["fine"]]} for e in ev]


def indice_epanortosi(testo: str, n: int, genere: Optional[str]) -> Dict:
    """L'Indice di epanortosi del paper (arXiv:2607.21498): densità della
    correzione enfatica per 10.000 parole, divisa per il tasso umano del
    genere (Tabella 1 e §7.8). Senza genere, o per un genere senza base umana
    pubblicata (il promozionale), la densità c'è e l'indice no."""
    occorrenze = len(segnali.sb.canale1(testo))
    densita = occorrenze * 10000 / max(n, 1)
    base, fonte = segnali.sb.BASI.get(genere or "", (None, ""))
    return {
        "occorrenze": occorrenze,
        "densita": round(densita, 1),
        "genere": genere if genere in segnali.sb.BASI else None,
        "base_umana": base,
        "fonte_base": fonte or None,
        "indice": round(densita / base, 2) if base else None,
    }


GENERI = sorted(segnali.sb.BASI)


def stile(testo: str, genere: Optional[str] = None) -> Dict:
    """Le spie di stile e l'Indice di epanortosi, senza modello linguistico.
    Non è un verdetto su chi ha scritto il testo: dice dove guardare."""
    testo = _pulisci(testo)
    n = len(segnali.sb.parole(testo))
    if n < MIN_PAROLE_STILE:
        raise TestoRifiutato("corto", f"Servono almeno {MIN_PAROLE_STILE} parole.")
    if n > MAX_PAROLE:
        raise TestoRifiutato("lungo", f"Il testo supera le {MAX_PAROLE} parole. Passane una parte.")
    m = segnali.misura(testo)
    ev = segnali.evidenzia(testo)
    return {
        "parole": n,
        "epanortosi": indice_epanortosi(testo, n, genere),
        "conteggi": {f: sum(1 for e in ev if e["famiglia"] == f) for f in ("epanortosi", "formula", "calco")},
        "ritmo": {"variazione_frasi": round(m["frasi_cv"], 3), "piatto": bool(m["ritmo_piatto"])},
        "densita": {"appigli_ogni_100_parole": round(m["appigli_x100"], 1),
                    "frasi_senza_appigli": round(m["frasi_vuote"], 3)},
        "evidenziati": _con_pezzi(testo, ev),
    }


def classifica(misure: Dict[str, float]) -> tuple:
    nomi = MODELLO["caratteristiche"]
    z = MODELLO["intercetta"]
    contributi = {}
    for i, nome in enumerate(nomi):
        x = misure.get(nome)
        if x is None or x != x:  # misura assente (encoder senza pesi) o NaN: vale la media
            x = MODELLO["media"][i]
        c = MODELLO["coef"][i] * (x - MODELLO["media"][i]) / MODELLO["scala"][i]
        contributi[nome] = c
        z += c
    return 1 / (1 + math.exp(-z)), contributi


def fascia(p: float) -> str:
    s = MODELLO["soglie"]
    if p >= s["generato"]:
        return "generato"
    if p <= s["umano"]:
        return "umano"
    return "incerto"


def famiglia_di(nome: str) -> str:
    if nome.startswith("lm_"):
        return "prevedibilita"
    if nome == "enc_logit":
        return "stile_appreso"
    if nome in ("epa_x1000", "sup_x1000"):
        return "epanortosi"
    if nome.startswith("formula_") or nome == "formule_x1000":
        return "formule"
    if nome.startswith("calco_") or nome == "calchi_x1000":
        return "calchi"
    return "ritmo"


def _punteggio_encoder(testo: str, completo: bool) -> Optional[float]:
    e = encoder()
    if e is None:
        return None
    if not completo:
        return e.punteggio([testo])
    parole = testo.split()
    pezzi = [" ".join(parole[i:i + 350]) for i in range(0, len(parole), 350)]
    if len(pezzi) > FINESTRE_COMPLETO:
        passo = (len(pezzi) - 1) / (FINESTRE_COMPLETO - 1)
        pezzi = [pezzi[round(i * passo)] for i in range(FINESTRE_COMPLETO)]
    return e.punteggio(pezzi)


def controlla_ingresso(testo: str) -> int:
    """Le parole del testo, o TestoRifiutato se non si può analizzare."""
    parole = segnali.sb.parole(testo)
    n = len(parole)
    if n < MIN_PAROLE:
        raise TestoRifiutato("corto", f"Servono almeno {MIN_PAROLE} parole: su un testo più corto "
                                      "qualunque risposta sarebbe un tiro di dadi.")
    if n > MAX_PAROLE:
        raise TestoRifiutato("lungo", f"Il testo supera le {MAX_PAROLE} parole. Passane una parte.")
    funz = sum(1 for p in parole if p.lower() in FUNZIONALI) / n
    if funz < 0.12:
        raise TestoRifiutato("lingua", "Questo testo non sembra in italiano. Il rilevatore è tarato "
                                       "solo sull'italiano.")
    return n


def analizza(testo: str, genere: Optional[str] = None, completo: bool = False) -> Dict:
    """La probabilità che il testo sia generato, con le misure che la spiegano.

    completo=True legge fino a FINESTRE_COMPLETO pezzi sparsi su tutto il
    testo invece dei primi FINESTRE: serve sui testi lunghi."""
    from .misure_lm import misura_testo

    inizio = time.time()
    testo = _pulisci(testo)
    n = controlla_ingresso(testo)

    m_lm, frasi, troncato = misura_testo(modello_linguistico(), testo,
                                         FINESTRE_COMPLETO if completo else FINESTRE, sparse=completo)
    misure = {**segnali.misura(testo), **m_lm}
    if "enc_logit" in MODELLO["caratteristiche"]:
        misure["enc_logit"] = _punteggio_encoder(testo, completo)
    p, contributi = classifica(misure)

    # Solo le famiglie che il classificatore usa: le altre restano spie.
    per_famiglia = {k: 0.0 for k in FAMIGLIE if any(famiglia_di(c) == k for c in MODELLO["caratteristiche"])}
    for nome, c in contributi.items():
        per_famiglia[famiglia_di(nome)] += c

    etichette = MODELLO.get("etichette", {})
    segn = sorted(
        ({"chiave": k, "nome": etichette.get(k, k), "famiglia": famiglia_di(k),
          "valore": round(misure.get(k) or 0.0, 4), "contributo": round(c, 3)}
         for k, c in contributi.items() if abs(c) >= 0.05),
        key=lambda d: -abs(d["contributo"]),
    )[:12]

    # La prevedibilità frase per frase, normalizzata sul testo stesso: 1 è la
    # frase più prevedibile, 0 la più sorprendente.
    out_frasi: List[Dict] = []
    if frasi:
        vals = [s for _, _, s in frasi]
        lo, hi = min(vals), max(vals)
        for a, b, s in frasi:
            out_frasi.append({"inizio": a, "fine": b,
                              "prevedibilita": round(1 - (s - lo) / (hi - lo), 3) if hi > lo else 0.5})

    global _ultimo_uso
    _ultimo_uso = time.time()
    f = fascia(p)
    return {
        "versione": MODELLO["versione"],
        "parole": n,
        "affidabile": n >= PAROLE_AFFIDABILI,
        "troncato": troncato,
        "probabilita": round(p, 4),
        "fascia": f,
        "spiegazione": FASCE[f],
        "famiglie": [{"chiave": k, "nome": FAMIGLIE[k], "contributo": round(v, 3)}
                     for k, v in sorted(per_famiglia.items(), key=lambda kv: -kv[1])],
        "segnali": segn,
        "frasi": out_frasi,
        "evidenziati": _con_pezzi(testo, segnali.evidenzia(testo)),
        "epanortosi": indice_epanortosi(testo, n, genere),
        "misure": {k: round(v, 4) for k, v in misure.items()
                   if v is not None and k in ("lm_binoculars", "lm_fastdetect", "epa_x1000",
                                              "calchi_x1000", "formule_x1000")},
        "tempo": round(time.time() - inizio, 2),
    }


# ---------------------------------------------------------------------------
# Il riassunto che leggono una persona o un modello.
# ---------------------------------------------------------------------------
def _riga_spia(e: Dict) -> str:
    pezzo = " ".join(e["pezzo"].split())
    if len(pezzo) > 90:
        pezzo = pezzo[:87] + "..."
    return f"«{pezzo}»: {e['perche']}"


def in_breve(r: Dict, max_spie: int = 8) -> str:
    """Il risultato in poche righe di italiano. `r` è il risultato di
    analizza() oppure di stile()."""
    righe = []
    if "probabilita" in r:
        pct = round(r["probabilita"] * 100)
        righe.append(f"Probabilità che il testo sia generato: {pct}% (fascia: {r['fascia']}). {r['spiegazione']}")
        if not r["affidabile"]:
            righe.append(f"Il testo ha solo {r['parole']} parole: sotto le {PAROLE_AFFIDABILI} il risultato vale meno.")
        if r["troncato"]:
            righe.append("Il modello ha letto solo una parte del testo; con completo=True lo legge tutto a campione.")
    else:
        righe.append(f"Controllo di stile su {r['parole']} parole (senza modello linguistico, niente probabilità).")
    epa = r["epanortosi"]
    if epa["indice"] is not None:
        righe.append(f"Indice di epanortosi: {epa['indice']} (1 è il tasso delle persone che scrivono "
                     f"un testo {epa['genere']}).")
    elif epa["occorrenze"]:
        righe.append(f"Epanortosi: {epa['occorrenze']} ({epa['densita']} ogni 10.000 parole). "
                     "Indica il genere per avere l'indice.")
    ev = r.get("evidenziati") or []
    if ev:
        righe.append(f"Spie da rileggere ({len(ev)}):")
        righe += ["  - " + _riga_spia(e) for e in ev[:max_spie]]
        if len(ev) > max_spie:
            righe.append(f"  e altre {len(ev) - max_spie}.")
    else:
        righe.append("Nessuna spia di stile trovata.")
    return "\n".join(righe)
