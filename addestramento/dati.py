"""dati.py — il corpus: testi italiani scritti da persone e da modelli.

    python dati.py scarica   CARTELLA    # fonti grezze, umani.jsonl e i benchmark
    python dati.py assembla  CARTELLA    # corpus.jsonl con train/val/test

## Le due famiglie di dati, e perché non si mescolano

**Addestramento**: solo fonti con una licenza che permette l'uso commerciale.
  umani      OASST2 (Apache-2.0), Aya (Apache-2.0), mC4 2020 (ODC-BY, prima di
             ChatGPT), Wikipedia (CC BY-SA)
  generati   tagengo-gpt4 (GPT-4, Apache-2.0), capybara-claude-ita (Claude 3
             Opus, MIT), WildChat (GPT-3.5/4, ODC-BY), più quelli generati da
             noi con genera.py negli stessi generi dei testi umani (voci di
             enciclopedia sugli stessi titoli, articoli sugli stessi incipit)

**Benchmark** (solo per misurare, mai per addestrare):
  desegma    DeSegMa-IT, EVALITA 2026, sub-task A, test. Generatori del 2025 mai
             visti in addestramento. È il test su cui il paper ufficiale riporta
             Pangram (88,9%) e il vincitore (94,6%). Parte umana CC BY-NC-SA.
  semeval    SemEval-2024 Task 8, multilingue, righe italiane (LLaMA-2 70B
             addestrato sull'italiano). Parte umana CC BY-NC-SA, tokenizzata:
             si ricompone.
  dice       COLING 2025 GenAI-Detect, test multilingue, righe italiane (cronaca
             della Gazzetta di Modena contro Llama-3.1-405B). Codifica rotta
             sul lato umano: si ripara con ftfy, se no il compito è banale.
  chic       CHIC, temi di studenti universitari italiani contro ChatGPT sugli
             stessi titoli (CC BY 4.0).

⚠️ Ogni testo passa dalla stessa pulizia (`pulisci`): spazi prima della
punteggiatura, caratteri di controllo, a capo multipli. Gli artefatti di un
dataset (il lato umano tokenizzato, la codifica rotta) altrimenti diventano la
cosa che il classificatore impara.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import zipfile
from pathlib import Path

import ftfy
import pandas as pd
from huggingface_hub import hf_hub_download

MIN_PAROLE = 60
MAX_PAROLE = 1200
PAROLA = re.compile(r"[A-Za-zÀ-ÿ']+")
random.seed(7)


def pulisci(t: str) -> str:
    t = ftfy.fix_text(str(t))
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", t)
    t = re.sub(r" +([,.;:!?)\]»])", r"\1", t)          # «parola ,» → «parola,»
    t = re.sub(r"([(\[«]) +", r"\1", t)
    t = re.sub(r"\b([A-Za-zÀ-ÿ]+') +(?=[A-Za-zÀ-ÿ])", r"\1", t)  # «l' uomo» → «l'uomo»
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def taglia(t: str, max_parole: int = MAX_PAROLE) -> str:
    """Taglia a fine frase dopo max_parole parole."""
    if len(PAROLA.findall(t)) <= max_parole:
        return t
    frasi = re.split(r"(?<=[.!?])\s+", t)
    out, n = [], 0
    for f in frasi:
        n += len(PAROLA.findall(f))
        out.append(f)
        if n >= max_parole:
            break
    return " ".join(out)


def riga(testo, etichetta, fonte, genere, generatore, dataset, gruppo=None, **extra):
    t = taglia(pulisci(testo))
    n = len(PAROLA.findall(t))
    if n < MIN_PAROLE:
        return None
    rid = hashlib.sha1((fonte + t[:300]).encode()).hexdigest()[:16]
    return {"id": rid, "testo": t, "etichetta": int(etichetta), "fonte": fonte, "genere": genere,
            "generatore": generatore, "dataset": dataset, "gruppo": gruppo or rid, **extra}


def scrivi(righe, percorso):
    righe = [r for r in righe if r]
    visti, out = set(), []
    for r in righe:
        if r["id"] not in visti:
            visti.add(r["id"])
            out.append(r)
    with open(percorso, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{percorso.name}: {len(out)} righe "
          f"({sum(r['etichetta'] == 0 for r in out)} umani, {sum(r['etichetta'] == 1 for r in out)} generati)")


def hf_parquet(repo, nome_file):
    return pd.read_parquet(hf_hub_download(repo, nome_file, repo_type="dataset"))


# --------------------------------------------------------------------------
def scarica(c: Path):
    c.mkdir(parents=True, exist_ok=True)

    # --- umani -----------------------------------------------------------
    umani = []
    oa = pd.concat([pd.read_parquet(hf_hub_download("OpenAssistant/oasst2", f, repo_type="dataset"))
                    for f in ("data/train-00000-of-00001-88ba0162028a73fc.parquet", "data/validation-00000-of-00001-1deeef95c3248fe0.parquet")])
    oa = oa[(oa.lang == "it") & (~oa.deleted) & (~oa.synthetic.fillna(False))]
    umani += [riga(r.text, 0, "oasst2", "conversazionale", "umano", "addestramento") for r in oa.itertuples()]

    aya = pd.read_parquet(hf_hub_download("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet", repo_type="dataset"))
    aya = aya[aya.language == "Italian"]
    umani += [riga(r.targets, 0, "aya", "conversazionale", "umano", "addestramento") for r in aya.itertuples()]

    # mC4 2020 (c4 multilingue): web italiano di prima di ChatGPT.
    import gzip
    righe_c4 = []
    for i in range(2):
        p = hf_hub_download("allenai/c4", f"multilingual/c4-it.tfrecord-0000{i}-of-01024.json.gz", repo_type="dataset")
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for linea in f:
                righe_c4.append(json.loads(linea)["text"])
    random.shuffle(righe_c4)
    for t in righe_c4[:9000]:
        r = riga(t, 0, "mc4", "web", "umano", "addestramento")
        if r:
            r["incipit"] = re.split(r"(?<=[.!?])\s+", r["testo"])[0][:220]
        umani.append(r)

    wiki = hf_parquet("wikimedia/wikipedia", "20231101.it/train-00003-of-00010.parquet")
    wiki = wiki.sample(n=min(6000, len(wiki)), random_state=7)
    for r in wiki.itertuples():
        x = riga(r.text, 0, "wikipedia", "enciclopedico", "umano", "addestramento")
        if x:
            x["titolo"] = r.title
        umani.append(x)
    scrivi(umani, c / "umani.jsonl")

    # --- generati (fonti pubbliche) ----------------------------------------
    gen = []
    tg = hf_parquet("lightblue/tagengo-gpt4", "data/train-00000-of-00001.parquet")
    tg = tg[tg.language == "Italian"]
    for r in tg.itertuples():
        risposta = r.response if isinstance(r.response, str) else r.response[0]
        gen.append(riga(risposta, 1, "tagengo", "conversazionale", "gpt-4", "addestramento"))

    cap = hf_parquet("efederici/capybara-claude-15k-ita", "data/train-00000-of-00001.parquet")
    for r in cap.itertuples():
        for turno in r.conversations:
            if turno.get("role") == "assistant":
                gen.append(riga(turno.get("content", ""), 1, "capybara", "conversazionale", "claude-3-opus", "addestramento"))
    scrivi(gen, c / "generati_pubblici.jsonl")

    # --- benchmark -----------------------------------------------------------
    # DeSegMa-IT e CHIC non stanno su Hugging Face: si scaricano a mano (vedi
    # il README) e, se mancano, il benchmark si fa senza di loro.
    bench = []
    desegma = c / "desegma" / "desegma-it.subTaskA.with_labels.test.1117_1835.csv"
    if desegma.exists():
        d = pd.read_csv(desegma)
        for r in d.itertuples():
            bench.append(riga(r.text, r.label, "desegma", "giornalistico",
                              "umano" if r.label == 0 else "2025 (ANITA, Llama-3.3-70B, Minerva-7B, Gemma-3-27B)", "desegma"))
    else:
        print(f"[!] manca {desegma}: niente DeSegMa-IT nel benchmark")

    se = pd.concat([pd.read_parquet(p) for p in [hf_hub_download("d0rj/SemEval2024-task8", f, repo_type="dataset")
                                                  for f in ("subtaskA_multilingual/test-00000-of-00001.parquet",)]])
    se = se[se.domain == "italian"]
    for r in se.itertuples():
        bench.append(riga(r.text, r.label, "semeval", "giornalistico", "umano" if r.label == 0 else "llama-2-70b-ita", "semeval"))

    p = hf_hub_download("anyangsong/COLING2025-MGT-Detection-Task1",
                        "multilingual/test_set_multilingual_with_label.jsonl", repo_type="dataset")
    with open(p, encoding="utf-8") as f:
        for linea in f:
            j = json.loads(linea)
            if j.get("language") == "Italian":
                bench.append(riga(j["text"], j["label"], "dice", "giornalistico",
                                  "umano" if j["label"] == 0 else j.get("model", "llama-3.1-405b"), "dice"))

    chic = c / "chic.zip"
    if chic.exists():
        with zipfile.ZipFile(chic) as z:
            for nome in z.namelist():
                base = nome.rsplit("/", 1)[-1]
                if not base.endswith(".txt"):
                    continue
                t = z.read(nome).decode("utf-8", errors="replace")
                umano = base.startswith("HUM_")
                bench.append(riga(t, 0 if umano else 1, "chic", "saggio", "umano" if umano else "gpt-3.5", "chic",
                                  gruppo=base.split("_", 1)[1]))
    else:
        print(f"[!] manca {chic}: niente CHIC nel benchmark")
    scrivi(bench, c / "benchmark.jsonl")


# --------------------------------------------------------------------------
TESTATE = re.compile(
    r"(ansa\.it|repubblica\.it|corriere\.it|lastampa\.it|ilfattoquotidiano\.it|ilgiornale\.it|ilsole24ore\.com"
    r"|fanpage\.it|ilpost\.it|today\.it|tgcom24|rainews\.it|tg24\.sky\.it|ilmessaggero\.it|ilmattino\.it|leggo\.it"
    r"|gazzetta\.it|ilsecoloxix\.it|ilrestodelcarlino\.it|lanazione\.it|ilgiorno\.it|quotidiano\.net|unionesarda\.it"
    r"|ilfoglio\.it|huffingtonpost\.it|agi\.it|adnkronos\.com|avvenire\.it|iltempo\.it|liberoquotidiano\.it"
    r"|ilmanifesto\.it|ilgazzettino\.it|ilcentro\.it|gazzettadiparma\.it|varesenews\.it|bergamonews\.it|ilsussidiario\.net"
    r"|euronews\.com|lettera43\.it|linkiesta\.it|ilpiccolo\.it|ildolomiti\.it|vicenzatoday|milanotoday|romatoday"
    r"|napolitoday|torinotoday|palermotoday|firenzetoday|bolognatoday|genovatoday|livornotoday|ilsecolo|bsnews\.it)")


SPORCO = re.compile(r"cookie|©|riproduzione riservata|leggi anche|iscriviti|newsletter|clicca|condividi|"
                    r"abbonati|pubblicità|tutti i diritti|p\.? ?iva|redazione@|seguici|commenti", re.I)


def corpo_della_notizia(t: str) -> tuple:
    """Il titolo (prima riga, senza « - Testata») e il corpo dell'articolo:
    solo le righe di testo vero. Il contorno della pagina (titolo col nome
    del sito, «Leggi anche», cookie) non c'è nei testi generati, e lasciarlo
    sarebbe insegnare al classificatore a riconoscere il sito invece di chi
    scrive."""
    righe = [x.strip() for x in t.split("\n") if x.strip()]
    if not righe:
        return "", ""
    titolo = re.split(r"\s[-|–—]\s", righe[0])[0].strip()
    if not (4 <= len(titolo.split()) <= 25):
        titolo = ""
    corpo = [x for x in righe[1:] if len(x.split()) >= 8 and x[-1] in ".!?»\"'" and not SPORCO.search(x)]
    return titolo, "\n".join(corpo)


def notizie(c: Path, quante: int = int(os.getenv("NOTIZIE_QUANTE", "4000")),
            per_testata: int = int(os.getenv("NOTIZIE_PER_TESTATA", "60"))):
    """Notizie di testate italiane da mC4 (2020, ODC-BY): il lato umano della
    ricetta di DeSegMa, ma con una licenza che permette di addestrare."""
    import gzip
    righe, per = [], {}
    for i in range(int(os.getenv("NOTIZIE_FRAMMENTI", "4"))):
        p = hf_hub_download("allenai/c4", f"multilingual/c4-it.tfrecord-{i:05d}-of-01024.json.gz", repo_type="dataset")
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for linea in f:
                j = json.loads(linea)
                m = TESTATE.search(j.get("url", ""))
                if not m or len(j["text"].split()) < 150:
                    continue
                testata = m.group(1).replace("\\", "")
                if per.get(testata, 0) >= per_testata:
                    continue
                titolo, corpo = corpo_della_notizia(j["text"])
                if not titolo or len(corpo.split()) < 150:
                    continue
                r = riga(corpo, 0, "notizie-mc4", "giornalistico", "umano", "addestramento", testata=testata)
                if r:
                    r["titolo"] = titolo
                    per[testata] = per.get(testata, 0) + 1
                    righe.append(r)
    random.shuffle(righe)
    scrivi(righe[:quante], c / "notizie_umane.jsonl")


def assembla(c: Path, quanti_per_fonte: int = 1500, quanti_bench: int = 1000):
    righe = []
    # Se c'è, la versione filtrata per perplessità (gpu/perplessita.py) vince.
    generate = "notizie_generate_filtrate.jsonl" if (c / "notizie_generate_filtrate.jsonl").exists() else "notizie_generate.jsonl"
    for nome in ("umani.jsonl", "generati_pubblici.jsonl", "generati_locali.jsonl", "wildchat.jsonl",
                 "notizie_umane.jsonl", generate):
        p = c / nome
        if p.exists():
            righe += [json.loads(x) for x in open(p, encoding="utf-8")]
    df = pd.DataFrame(righe)
    # Al massimo `quanti_per_fonte` testi per fonte, così nessuna fonte decide da sola.
    # ⚠️ Niente groupby().apply(): da pandas 3 toglie la colonna del gruppo.
    # Le risposte da chat generate sono tante e quelle umane poche: se pesano
    # troppo il classificatore impara «chat = macchina». Si tengono più basse.
    tetto = {"tagengo": 1000, "capybara": 1000, "notizie-mc4": 20000, "notizie-generate": 20000}
    df = pd.concat([g.sample(n=min(len(g), tetto.get(f, quanti_per_fonte)), random_state=7) for f, g in df.groupby("fonte")])
    # Lo split si fa per GRUPPO: la voce umana e quella generata sullo stesso
    # titolo finiscono insieme, se no il test misura la memoria. E si decide
    # dall'impronta del gruppo, non a sorte: aggiungendo testi dopo, quelli
    # già misurati restano dove stavano.
    def split_di(gruppo: str) -> str:
        h = int(hashlib.sha1(str(gruppo).encode()).hexdigest(), 16) % 10
        return "train" if h < 8 else "val" if h == 8 else "test"

    df["split"] = df.gruppo.map(split_di)

    bench = pd.DataFrame([json.loads(x) for x in open(c / "benchmark.jsonl", encoding="utf-8")])
    # Sulla GPU il test di DeSegMa si misura intero (BENCH_DESEGMA_TUTTO=1):
    # è il numero da mettere accanto a quello di Pangram, che è sul test intero.
    tutto_desegma = os.getenv("BENCH_DESEGMA_TUTTO") == "1"
    bench = pd.concat([g if (tutto_desegma and k[0] == "desegma") else g.sample(n=min(len(g), quanti_bench // 2), random_state=7)
                       for k, g in bench.groupby(["dataset", "etichetta"])])
    bench["split"] = "bench"
    tutto = pd.concat([df, bench], ignore_index=True)
    with open(c / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in tutto.to_dict("records"):
            f.write(json.dumps({k: v for k, v in r.items() if not (isinstance(v, float) and v != v)}, ensure_ascii=False) + "\n")
    print(tutto.groupby(["split", "fonte", "etichetta"]).size().to_string())


if __name__ == "__main__":
    cosa, cartella = sys.argv[1], Path(sys.argv[2])
    {"scarica": scarica, "assembla": assembla, "notizie": notizie}[cosa](cartella)
