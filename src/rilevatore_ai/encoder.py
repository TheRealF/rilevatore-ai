"""encoder.py — il punteggio dell'encoder addestrato (addestramento/encoder.py).

Legge lo stile invece della prevedibilità: è la misura che serve dove il
testo generato ha una perplessità umana (DeSegMa-IT). I pesi (~400 MB) non
stanno nel repository: si indica la cartella con RILEVATORE_ENCODER, se no si
cercano in encoder/ accanto a questo file. Se non ci sono il rilevatore
funziona lo stesso, senza questa misura. Il modello v2 non la usa.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CARTELLA = Path(os.getenv("RILEVATORE_ENCODER") or Path(__file__).parent / "encoder")
MAX_TOKEN = 256  # lo stile si legge nei primi 256 token, e l'addestramento costa la metà (vale anche nell'addestramento)


class Encoder:
    def __init__(self, precisione: str = "fp32"):
        dtype = torch.bfloat16 if precisione == "bf16" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(CARTELLA)
        self.m = AutoModelForSequenceClassification.from_pretrained(CARTELLA, dtype=dtype).eval()

    @staticmethod
    def disponibile() -> bool:
        return (CARTELLA / "config.json").exists()

    @torch.inference_mode()
    def punteggio(self, pezzi: list) -> float:
        """Il logit medio sui pezzi del testo (le stesse finestre del modello linguistico)."""
        enc = self.tok(pezzi, truncation=True, max_length=MAX_TOKEN, padding=True, return_tensors="pt")
        logit = self.m(**enc).logits.float()
        return float((logit[:, 1] - logit[:, 0]).mean())
