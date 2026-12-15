"""encoder.py — un classificatore che legge lo stile, non la prevedibilità.

    python encoder.py addestra CARTELLA USCITA   # fine-tuning, poi i punteggi di tutto il corpus
    python encoder.py punteggi CARTELLA USCITA   # solo i punteggi, con un modello già addestrato

Perché serve. Le misure di prevedibilità (Binoculars, Fast-DetectGPT) sono
cieche dove il testo generato è stato scelto apposta per avere una perplessità
umana: è come è costruito DeSegMa-IT, ed è lì che la v2 stava al caso (0,62).
Un encoder addestrato a distinguere impara altro: le scelte di parole, la
struttura, i tic dei modelli. È quello che fanno i sistemi migliori di EVALITA
2026 (UmBERTo, ModernBERT) e Pangram.

Base: dbmdz/bert-base-italian-xxl-cased (MIT, 110M parametri). Sul server del
sito costa una frazione di secondo per testo.

L'addestramento usa solo lo split `train` del corpus (fonti con licenza
commerciale, più metà dei temi CHIC); `val` serve a scegliere l'epoca. I
benchmark non si toccano. I punteggi (logit) di tutte le righe finiscono in
`USCITA/punteggi.parquet`, che addestra.py unisce alle altre misure.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import os

# Tutto si cambia dall'ambiente, così lo stesso script gira sul Mac (BERT base)
# e sulla GPU in affitto (XLM-R-large, ModernBERT-large).
BASE = os.getenv("ENCODER_BASE", "dbmdz/bert-base-italian-xxl-cased")
MAX_TOKEN = int(os.getenv("ENCODER_MAX_TOKEN", "256"))  # lo stile si legge nei primi 256 token (vale anche nel worker)
LOTTO = int(__import__("os").getenv("ENCODER_LOTTO", "16"))
EPOCHE = int(os.getenv("ENCODER_EPOCHE", "2"))
LR = float(os.getenv("ENCODER_LR", "2e-5"))


def dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def carica(cartella: Path) -> pd.DataFrame:
    righe = [json.loads(x) for x in open(cartella / "corpus.jsonl", encoding="utf-8")]
    df = pd.DataFrame(righe)
    # Come in addestra.py: metà dei temi CHIC (per titolo) in addestramento.
    chic_train = (df.dataset == "chic") & df.gruppo.map(
        lambda g: int(hashlib.sha1(str(g).encode()).hexdigest(), 16) % 2 == 0)
    df.loc[chic_train, "split"] = "train"
    return df


def pesi(tr: pd.DataFrame) -> np.ndarray:
    # Ogni fonte pesa uguale, umani e generati separati (come la regressione).
    chiave = tr.fonte.fillna(tr.dataset).astype(str) + ":" + tr.etichetta.astype(str)
    w = (1.0 / chiave.map(chiave.value_counts())).values
    return w / w.sum()


@torch.inference_mode()
def punteggi(m, tok, testi: list, dev) -> np.ndarray:
    m.eval()
    out = []
    ordine = np.argsort([len(t) for t in testi])
    for i in range(0, len(testi), 32):
        idx = ordine[i:i + 32]
        enc = tok([testi[j] for j in idx], truncation=True, max_length=MAX_TOKEN, padding=True, return_tensors="pt").to(dev)
        logit = m(**enc).logits.float()
        out.append((idx, (logit[:, 1] - logit[:, 0]).cpu().numpy()))
    s = np.zeros(len(testi))
    for idx, v in out:
        s[idx] = v
    return s


def addestra(cartella: Path, uscita: Path) -> None:
    dev = dispositivo()
    df = carica(cartella)
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    passi = EPOCHE * math.ceil(len(tr) / LOTTO)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * passi)) * max(0.0, (passi - s) / passi))
    w = pesi(tr)
    rnd = np.random.default_rng(5)
    migliore, passo = -1.0, 0
    for epoca in range(EPOCHE):
        m.train()
        # Campionamento pesato: a ogni epoca un giro intero del corpus, con le
        # fonti piccole ripescate più spesso.
        scelta = rnd.choice(len(tr), size=len(tr), replace=True, p=w)
        for i in range(0, len(scelta), LOTTO):
            b = tr.iloc[scelta[i:i + LOTTO]]
            enc = tok(list(b.testo), truncation=True, max_length=MAX_TOKEN, padding=True, return_tensors="pt").to(dev)
            y = torch.tensor(b.etichetta.values, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logit = m(**enc).logits
            loss = torch.nn.functional.cross_entropy(logit.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            passo += 1
            if passo % 50 == 0:
                print(f"epoca {epoca} passo {passo}/{passi} loss {loss.item():.3f}", flush=True)
        sv = punteggi(m, tok, list(va.testo), dev)
        auc = roc_auc_score(va.etichetta, sv)
        print(f"fine epoca {epoca}: AUROC val {auc:.4f}", flush=True)
        if auc > migliore:
            migliore = auc
            m.save_pretrained(uscita / "modello")
            tok.save_pretrained(uscita / "modello")
    scrivi_punteggi(cartella, uscita)


def scrivi_punteggi(cartella: Path, uscita: Path) -> None:
    dev = dispositivo()
    df = carica(cartella)
    tok = AutoTokenizer.from_pretrained(uscita / "modello")
    m = AutoModelForSequenceClassification.from_pretrained(uscita / "modello").to(dev)
    s = punteggi(m, tok, list(df.testo), dev)
    pd.DataFrame({"id": df.id, "enc_logit": s}).to_parquet(uscita / "punteggi.parquet")
    for k, g in df[df.split == "bench"].assign(s=s[df.split == "bench"]).groupby("dataset"):
        print(f"{k}: AUROC {roc_auc_score(g.etichetta, g.s):.4f}  acc0 {((g.s > 0) == g.etichetta).mean():.3f}")


if __name__ == "__main__":
    cosa, cartella, uscita = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    uscita.mkdir(parents=True, exist_ok=True)
    random.seed(5)
    torch.manual_seed(5)
    {"addestra": addestra, "punteggi": scrivi_punteggi}[cosa](cartella, uscita)
