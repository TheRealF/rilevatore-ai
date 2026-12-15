"""segnali.py — le misure di stile, con il punto del testo che le fa scattare.

Tre famiglie:
  - l'epanortosi enfatica e le sue altre superfici (canali 1 e 1b di sbobba.py,
    cioè i pattern del paper di Federico Boggia, arXiv:2607.21498);
  - le formule (canale 2 di sbobba.py) e i calchi dall'inglese (calchi.py);
  - il ritmo e la densità (canali 4 e 6 di sbobba.py) e qualche misura
    semplice di punteggiatura.

`misura()` restituisce i numeri che vanno al classificatore; `evidenzia()` i
pezzi di testo da sottolineare nella pagina, ognuno col suo perché.
"""
from __future__ import annotations

import re

try:  # dentro il worker è un pacchetto, negli script di addestramento no
    from . import calchi
    from . import sbobba as sb
except ImportError:
    import calchi
    import sbobba as sb

# Le formule di sbobba che diventano una misura a sé. Le altre finiscono nel
# totale: prese una per una sono troppo rare per pesare qualcosa.
FORMULE_A_SE = ("riempitivi", "svuotaverbi", "permette-di", "mondo-oggi", "meta-guida",
                "gerundio-commento", "attribuzione-vaga", "rinforzi", "la-chiave", "ecco")

SPIEGA_EPA = {
    "non…ma": "correzione al rialzo: «non X, ma Y»",
    "non solo…ma": "correzione al rialzo: «non solo X, ma Y»",
    "non…, è": "correzione al rialzo: «non X, è Y»",
}
SPIEGA_FORMULE = {
    "riempitivi": "aggettivo di rinforzo che non porta un fatto («fondamentale», «significativo»)",
    "svuotaverbi": "verbo svuotato («rappresenta», «costituisce», «si configura»)",
    "permette-di": "«permette di», «consente di», «è in grado di» al posto del verbo",
    "la-chiave": "formula del «la chiave è», «fa la differenza»",
    "ecco": "«Ecco» a inizio frase",
    "mondo-oggi": "apertura da tema («nel mondo di oggi», «nell'era digitale»)",
    "meta-guida": "il testo che parla di sé («in questo articolo vedremo», «in conclusione»)",
    "gerundio-commento": "gerundio di commento in coda («…, evidenziando»)",
    "puffery": "formula celebrativa («una pietra miliare», «degno di nota»)",
    "attribuzione-vaga": "fonte vaga («gli esperti concordano», «gli studi dimostrano»)",
    "rinforzi": "avverbio di rinforzo («semplicemente», «estremamente»)",
    "anglicismi": "anglicismo da slide («best practice», «mindset»)",
    "marketing": "gergo da marketing («rivoluzionario», «percorso trasformativo»)",
    "domanda-retorica": "domanda retorica d'apertura («Ti sei mai chiesto…»)",
    "due-punti-a-effetto": "due punti a effetto («Il bello: …»)",
    "frammento": "frammento a effetto («Punto.», «Tutto qui.»)",
    "schiarirsi-la-voce": "formula per prendere la parola («Detto questo», «Andiamo con ordine»)",
    "finta-rivelazione": "finta rivelazione («quello che nessuno ti dice»)",
    "elenco-negato": "elenco di negazioni prima dell'affermazione",
    "guida-al-lettore": "guida al lettore («in altre parole», «come puoi vedere»)",
    "apostrofe": "apostrofe al lettore («Fidati», «Credimi»)",
    "trattino-lungo": "trattino lungo come pausa",
}

PAROLA = re.compile(r"[A-Za-zÀ-ÿ']+")
FRASI = re.compile(r"(?<=[.!?])\s+")


def _x1000(n: int, parole: int) -> float:
    return n * 1000 / max(parole, 1)


def misura(t: str) -> dict:
    """Le misure di stile di un testo, tutte numeri (mai None)."""
    parole = sb.parole(t)
    n = max(len(parole), 1)
    c1, c1b, c2, c4 = sb.canale1(t), sb.canale1b(t), sb.canale2(t), sb.canale4(t)
    nfrasi, cv, piatto = sb.ritmo(t)
    app, vuote, _ = sb.densita(t)
    frasi = [f for f in FRASI.split(t) if f.strip()]
    lun = [len(PAROLA.findall(f)) for f in frasi] or [0]

    f = {
        "epa_x1000": _x1000(len(c1), n),
        "sup_x1000": _x1000(len(c1b), n),
        "formule_x1000": _x1000(sum(len(v) for v in c2.values()), n),
        "ritmo_x1000": _x1000(len(c4), n),
        "io_x1000": _x1000(len(re.findall(sb.IO, t, re.I)), n),
        "frasi_cv": cv if cv is not None else 0.5,
        "ritmo_piatto": float(bool(piatto)),
        "appigli_x100": app if app is not None else 0.0,
        "frasi_vuote": (vuote if vuote is not None else 50.0) / 100,
        "parole_per_frase": sum(lun) / len(lun),
        "lunghezza_parola": sum(len(p) for p in parole) / n,
        "ttr": _mattr([p.lower() for p in parole]),
        "esclamativi_x1000": _x1000(t.count("!"), n),
        "domande_x1000": _x1000(t.count("?"), n),
        "puntevirgola_x1000": _x1000(t.count(";"), n),
        "duepunti_x1000": _x1000(t.count(":"), n),
        "parentesi_x1000": _x1000(t.count("("), n),
        "virgole_x1000": _x1000(t.count(","), n),
    }
    for k in FORMULE_A_SE:
        f[f"formula_{k}"] = _x1000(len(c2.get(k, [])), n)
    for k, v in calchi.conta(t, n).items():
        f[f"calco_{k}"] = v
    f["calchi_x1000"] = sum(v for k, v in f.items() if k.startswith("calco_"))
    return f


def _mattr(tok: list, finestra: int = 100) -> float:
    """Ricchezza del lessico a finestra mobile: non dipende dalla lunghezza."""
    if len(tok) <= finestra:
        return len(set(tok)) / max(len(tok), 1)
    vals = [len(set(tok[i:i + finestra])) / finestra for i in range(0, len(tok) - finestra + 1, 10)]
    return sum(vals) / len(vals)


def evidenzia(t: str) -> list[dict]:
    """I pezzi di testo da sottolineare: inizio, fine, famiglia e perché."""
    out = []

    def add(a, b, famiglia, chiave, perche):
        # Alcuni pattern cominciano dal punto della frase prima («. Questo
        # permette»): la sottolineatura parte dalla prima parola.
        while a < b and t[a] in " \t\n.!?;:,":
            a += 1
        if a < b:
            out.append({"inizio": a, "fine": b, "famiglia": famiglia, "chiave": chiave, "perche": perche})

    for nome, rx in (("non…ma", sb.RE_NONMA), ("non solo…ma", sb.RE_NONSOLO), ("non…, è", sb.RE_NONVIRG)):
        for m in rx.finditer(t):
            if nome == "non…ma" and sb.IDIT.search(m.group(0)):
                continue
            add(m.start(), m.end(), "epanortosi", nome, SPIEGA_EPA[nome])
    for nome, pat in sb.SUPERFICI.items():
        if nome in ("anzi", "invece-di", "piuttosto-che", "nel-senso-che", "semmai", "a-ben-vedere"):
            continue  # italiano normalissimo: da leggere, non da sottolineare
        for m in re.finditer(pat, t, re.I):
            add(m.start(), m.end(), "epanortosi", nome, "un'altra forma della correzione al rialzo")
    for nome, pat in sb.FORMULE.items():
        for m in re.finditer(pat, t, re.I):
            add(m.start(), m.end(), "formula", nome, SPIEGA_FORMULE.get(nome, "formula ricorrente nei testi generati"))
    for k, a, b in calchi.trova(t):
        add(a, b, "calco", k, calchi.SPIEGAZIONI[k])
    out.sort(key=lambda d: (d["inizio"], -(d["fine"] - d["inizio"])))
    # Niente sovrapposizioni: vince il pezzo che comincia prima.
    puliti, fine = [], -1
    for d in out:
        if d["inizio"] >= fine:
            puliti.append(d)
            fine = d["fine"]
    return puliti
