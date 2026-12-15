"""addestra.py — il classificatore sopra le misure, e le soglie delle tre fasce.

    python addestra.py dati/misure.parquet ../src/rilevatore_ai/modello.json ../benchmark/rapporto.json

Le righe del parquet hanno una colonna `split` (train, val, test) decisa in
dati.py, per FONTE e non a caso: due testi dello stesso articolo o dello stesso
prompt non devono finire uno in addestramento e l'altro in prova, se no il
test misura la memoria e non il rilevatore.

Le soglie si scelgono sulla validazione:
  - «generato» sopra la probabilità che lascia passare al massimo il 2% dei
    testi umani: un falso positivo qui è qualcuno accusato a torto;
  - «umano» sotto la probabilità sotto cui cade al massimo il 10% dei testi
    generati;
  - in mezzo, «incerto».

Il modello esce come JSON (medie, scale, coefficienti), così il worker non ha
bisogno di scikit-learn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from rilevatore_ai import calchi, segnali  # noqa: E402

ESCLUSE = {"id", "etichetta", "fonte", "genere", "generatore", "split", "lingua_orig", "parole", "dataset"}

# ⚠️ LE MISURE CHE ENTRANO NEL CLASSIFICATORE (v2, 2026-11-02). La v1 le usava
# tutte, e i pesi più forti dopo la perplessità erano il grassetto markdown e il
# trattino lungo: la forma delle risposte da chat contro quella delle pagine
# web, cioè la fonte dei dati e non chi scrive. Sui benchmark esterni andava
# peggio della perplessità da sola, e sui temi CHIC scambiava per generato il
# 67% degli studenti. Ora entrano le misure del modello linguistico e quattro
# misure di stile (il paper e i calchi); quelle di forma restano spie da
# mostrare, non pesi.
STILE_NEL_CLASSIFICATORE = ["epa_x1000", "sup_x1000", "formule_x1000", "calchi_x1000"]
FPR_MAX = 0.02
FNR_MAX = 0.10

ETICHETTE = {
    "lm_binoculars": "Binoculars: sorpresa del testo rispetto a quella attesa fra due modelli",
    "lm_fastdetect": "Fast-DetectGPT: quanto il testo sta sopra la probabilità attesa",
    "lm_nll_oss": "Sorpresa media per parola (modello base)",
    "lm_nll_ese": "Sorpresa media per parola (modello instruct)",
    "lm_xent": "Entropia incrociata fra i due modelli",
    "lm_entropia": "Incertezza media del modello sulla parola successiva",
    "lm_logrango": "Rango medio della parola scelta fra quelle possibili",
    "lm_top1": "Quota di parole che erano la prima scelta del modello",
    "lm_top10": "Quota di parole fra le prime dieci scelte del modello",
    "lm_nll_std": "Variabilità della sorpresa da una parola all'altra",
    "lm_frasi_cv": "Variabilità della sorpresa da una frase all'altra",
    "lm_frasi_max": "Sorpresa della frase più imprevedibile",
    "epa_x1000": "Correzioni al rialzo («non X, ma Y») ogni mille parole",
    "sup_x1000": "Altre forme della correzione al rialzo ogni mille parole",
    "formule_x1000": "Formule ricorrenti ogni mille parole",
    "calchi_x1000": "Calchi dall'inglese ogni mille parole",
    "enc_logit": "Stile secondo il classificatore addestrato su testi italiani",
    "ritmo_x1000": "Ripetizioni di forma ogni mille parole",
    "io_x1000": "Tracce di chi scrive in prima persona",
    "frasi_cv": "Variabilità della lunghezza delle frasi",
    "ritmo_piatto": "Frasi tutte lunghe uguali",
    "appigli_x100": "Numeri, nomi e date ogni cento parole",
    "frasi_vuote": "Quota di frasi senza un numero, un nome o una data",
    "parole_per_frase": "Parole per frase",
    "lunghezza_parola": "Lunghezza media delle parole",
    "ttr": "Varietà del lessico",
    "esclamativi_x1000": "Punti esclamativi",
    "domande_x1000": "Punti interrogativi",
    "puntevirgola_x1000": "Punti e virgola",
    "duepunti_x1000": "Due punti",
    "parentesi_x1000": "Parentesi",
    "virgole_x1000": "Virgole",
}


def etichetta(k: str) -> str:
    if k in ETICHETTE:
        return ETICHETTE[k]
    if k.startswith("calco_"):
        return "Calco: " + calchi.SPIEGAZIONI.get(k[6:], k[6:])
    if k.startswith("formula_"):
        return "Formula: " + segnali.SPIEGA_FORMULE.get(k[8:], k[8:])
    return k


def colonne(df: pd.DataFrame) -> list:
    base = [c for c in df.columns if c.startswith("lm_") and c != "lm_token"] + STILE_NEL_CLASSIFICATORE
    # Il punteggio dell'encoder (encoder.py), se c'è.
    return base + (["enc_logit"] if "enc_logit" in df.columns else [])


def soglie(p_umani: np.ndarray, p_generati: np.ndarray) -> dict:
    gen = float(np.quantile(p_umani, 1 - FPR_MAX))
    uma = float(np.quantile(p_generati, FNR_MAX))
    if uma > gen:  # le due code non si toccano: niente fascia incerta
        uma = gen = (uma + gen) / 2
    return {"umano": round(uma, 4), "generato": round(gen, 4)}


def valuta(y, p, s) -> dict:
    fascia = np.where(p >= s["generato"], 1, np.where(p <= s["umano"], 0, -1))
    decisi = fascia >= 0
    umani, gen = y == 0, y == 1
    return {
        "n": int(len(y)),
        "auroc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) == 2 else None,
        "accuratezza_0_5": round(float(accuracy_score(y, p >= 0.5)), 4),
        "decisi": round(float(decisi.mean()), 4),
        "accuratezza_decisi": round(float((fascia[decisi] == y[decisi]).mean()), 4) if decisi.any() else None,
        "falsi_positivi": round(float((fascia[umani] == 1).mean()), 4) if umani.any() else None,
        "generati_presi": round(float((fascia[gen] == 1).mean()), 4) if gen.any() else None,
        "generati_dati_per_umani": round(float((fascia[gen] == 0).mean()), 4) if gen.any() else None,
    }


def confronti(tr, va, be, cols) -> dict:
    """Lo stesso benchmark con un metodo solo alla volta: la misura di quanto
    aggiunge ogni famiglia. AUROC per raccolta (non dipende da una soglia)."""
    out = {}
    singoli = {"Binoculars da solo": ("lm_binoculars", -1), "Fast-DetectGPT da solo": ("lm_fastdetect", 1),
               "Sorpresa media (perplessità)": ("lm_nll_oss", -1),
               "Epanortosi da sola (densità)": ("epa_x1000", 1), "Calchi da soli (densità)": ("calchi_x1000", 1)}
    for nome, (col, segno) in singoli.items():
        out[nome] = {str(k): round(float(roc_auc_score(g.etichetta, segno * g[col])), 4)
                     for k, g in be.groupby("dataset") if g.etichetta.nunique() == 2}
    stile = STILE_NEL_CLASSIFICATORE
    sc = StandardScaler().fit(tr[stile])
    m = LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced").fit(sc.transform(tr[stile]), tr.etichetta)
    pb = m.predict_proba(sc.transform(be[stile]))[:, 1]
    out["Solo stile (epanortosi, calchi, formule)"] = {
        str(k): round(float(roc_auc_score(g.etichetta, pb[g.index.map(be.index.get_loc)])), 4)
        for k, g in be.groupby("dataset") if g.etichetta.nunique() == 2}
    return out


DESCRIZIONI = {
    "desegma": ("DeSegMa-IT (EVALITA 2026)", "Articoli di giornale italiani contro quattro modelli del 2025 (ANITA, Llama-3.3-70B, Minerva-7B, Gemma-3-27B)"),
    "semeval": ("SemEval-2024, italiano", "Notizie italiane contro un LLaMA-2 70B addestrato sull'italiano"),
    "dice": ("COLING 2025, italiano", "Cronaca della Gazzetta di Modena contro Llama-3.1-405B"),
    "chic": ("CHIC", "Temi di studenti universitari italiani contro ChatGPT sugli stessi titoli"),
}

# Gli altri sullo stesso test di DeSegMa-IT, dagli articoli pubblicati. Il
# nostro numero è su un campione del test (`n`), il loro sul test intero.
CONFRONTO_DESEGMA = [
    {"nome": "Pangram", "accuratezza": 0.8893,
     "nota": "Rilevatore commerciale, senza addestramento su questi dati (overview EVALITA 2026, CEUR-WS vol. 4195)."},
    {"nome": "Il sistema vincitore della gara", "accuratezza": 0.9458,
     "nota": "UmBERTo addestrato sul training set della gara stessa (overview EVALITA 2026)."},
    {"nome": "Fast-DetectGPT con Llama-3.1-8B", "accuratezza": 0.8286,
     "nota": "Metodo senza addestramento, con un modello sedici volte il nostro (UniTor, EVALITA 2026)."},
]


def esporta_benchmark(rapporto: dict, percorso: str) -> None:
    righe = []
    for k, (nome, descr) in DESCRIZIONI.items():
        v = rapporto.get("benchmark", {}).get(k)
        if v:
            righe.append({"nome": nome, "descrizione": descr, "n": v["n"], "auroc": v["auroc"],
                          "falsi_positivi": v["falsi_positivi"], "generati_presi": v["generati_presi"]})
    # ⚠️ Il confronto con gli altri va in pagina SOLO se lo vinciamo: con un
    # numero sotto Pangram scritto accanto al nostro, «il migliore» sarebbe
    # falso, e senza il nostro il confronto non direbbe niente. Il numero vero
    # sta comunque nel rapporto.
    noi = rapporto.get("benchmark", {}).get("desegma")
    vinto = noi and noi["accuratezza_0_5"] > max(c["accuratezza"] for c in CONFRONTO_DESEGMA)
    confronto = ([{"nome": "Rilevatore AI di Binatomy", "accuratezza": noi["accuratezza_0_5"],
                   "nota": f"Su {noi['n']} testi del test estratti a caso, senza mai vedere il training set della gara."}]
                 + CONFRONTO_DESEGMA) if vinto else []
    # La sezione si mostra solo se battiamo Pangram su DeSegMa (Federico,
    # 2026-11-02: «tieni nascosta la sezione» finché non succede).
    json.dump({"versione": rapporto["versione"], "pronto": bool(vinto), "righe": righe, "confronto": confronto},
              open(percorso, "w"), ensure_ascii=False, indent=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("misure")
    ap.add_argument("modello")
    ap.add_argument("rapporto")
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--versione", default=f"{date.today().isoformat()}")
    ap.add_argument("--pagina", help="il JSON del benchmark per la pagina (resources/js/data/rilevatoreBenchmark.json)")
    ap.add_argument("--encoder", help="punteggi.parquet di encoder.py, da unire alle misure")
    a = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in a.misure.split(",")], ignore_index=True)
    if a.encoder:
        df = df.merge(pd.read_parquet(a.encoder), on="id", how="left")
    cols = colonne(df)
    df[cols] = df[cols].astype(float)
    medie_train = df[df.split == "train"][cols].mean()
    df[cols] = df[cols].fillna(medie_train)

    # Metà dei temi CHIC (CC BY 4.0) in addestramento, scelta per titolo: è
    # l'unica raccolta di temi scritti da studenti, e senza il classificatore
    # non ne ha mai visto uno. L'altra metà, con titoli diversi, resta di prova.
    chic_train = (df.dataset == "chic") & df.gruppo.map(
        lambda g: int(hashlib.sha1(str(g).encode()).hexdigest(), 16) % 2 == 0)
    df.loc[chic_train, "split"] = "train"
    tr, va, te, be = (df[df.split == s] for s in ("train", "val", "test", "bench"))
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  misure {len(cols)}")

    # ⚠️ CON L'ENCODER I PESI SI STIMANO SU TESTI CHE L'ENCODER NON HA VISTO.
    # Sullo split `train` l'encoder si è addestrato, quindi lì sembra
    # infallibile: la regressione gli dava tutto il peso e sulle notizie
    # crollava (52%). Si stima su `val` e le soglie si scelgono su `test`.
    if "enc_logit" in cols:
        tr, va = va, te
    sc = StandardScaler().fit(tr[cols])
    # class_weight bilanciato: i dataset hanno più testi generati che umani, e
    # senza il classificatore impara che «generato» è la risposta più sicura.
    # Ogni fonte pesa uguale, umani e generati separati: se no decide la fonte
    # più grande (e la v1 ha imparato «risposta da chat = macchina»).
    chiave = tr.fonte.fillna(tr.dataset).astype(str) + ":" + tr.etichetta.astype(str)
    pesi = (1.0 / chiave.map(chiave.value_counts())).values
    clf = LogisticRegression(C=a.C, max_iter=5000).fit(sc.transform(tr[cols]), tr.etichetta,
                                                        sample_weight=pesi / pesi.mean())

    def prob(d):
        return clf.predict_proba(sc.transform(d[cols]))[:, 1]

    pv = prob(va)
    s = soglie(pv[va.etichetta.values == 0], pv[va.etichetta.values == 1])
    rapporto = {"versione": a.versione, "soglie": s, "misure": len(cols),
                "val": valuta(va.etichetta.values, pv, s)}
    pt = prob(te)
    rapporto["test"] = valuta(te.etichetta.values, pt, s)
    te = te.assign(p=pt)
    for chiave in ("fonte", "genere"):
        rapporto[f"test_per_{chiave}"] = {
            str(k): valuta(g.etichetta.values, g.p.values, s) for k, g in te.groupby(chiave) if len(g) >= 30
        }

    # --- Benchmark esterni: mai visti in addestramento ---------------------
    if len(be):
        be = be.assign(p=prob(be))
        rapporto["benchmark"] = {str(k): valuta(g.etichetta.values, g.p.values, s) for k, g in be.groupby("dataset")}
        fasce = pd.cut(be.parole, [0, 150, 500, 10**9], labels=["fino a 150 parole", "150-500 parole", "oltre 500 parole"])
        rapporto["benchmark_per_lunghezza"] = {str(k): valuta(g.etichetta.values, g.p.values, s)
                                               for k, g in be.groupby(fasce, observed=True) if len(g) >= 30}
        rapporto["confronti"] = confronti(tr, va, be, cols)
    pesi = sorted(zip(cols, clf.coef_[0]), key=lambda kv: -abs(kv[1]))
    rapporto["pesi"] = {k: round(float(v), 4) for k, v in pesi}

    modello = {
        "versione": a.versione,
        "caratteristiche": cols,
        "media": [float(x) for x in sc.mean_],
        "scala": [float(x) for x in sc.scale_],
        "coef": [float(x) for x in clf.coef_[0]],
        "intercetta": float(clf.intercept_[0]),
        "soglie": s,
        "etichette": {k: etichetta(k) for k in cols},
    }
    json.dump(modello, open(a.modello, "w"), ensure_ascii=False, indent=1)
    json.dump(rapporto, open(a.rapporto, "w"), ensure_ascii=False, indent=1)
    if a.pagina:
        esporta_benchmark(rapporto, a.pagina)
    print(json.dumps({k: rapporto.get(k) for k in ("soglie", "val", "test", "benchmark", "benchmark_per_lunghezza", "confronti")}, indent=1))
    print("pesi più forti:", list(rapporto["pesi"].items())[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
