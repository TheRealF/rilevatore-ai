"""genera_notizie.py — la gemella generata di ogni notizia umana.

    python genera_notizie.py CARTELLA [--lotto 16] [--solo N]

La ricetta di DeSegMa-IT (EVALITA 2026), rifatta con dati che si possono usare
per un prodotto: per ogni articolo di notizie_umane.jsonl (mC4, testate
italiane) un modello del 2025 scrive l'articolo dallo stesso titolo, della
stessa lunghezza. I modelli sono della stessa famiglia di quelli del training
di DeSegMa (Qwen3-4B, Gemma-3-4B, Mistral-Nemo) più Llama-3.2-3B; quelli del
suo test (ANITA, Llama-3.3-70B, Minerva-7B, Gemma-3-27B) non si usano mai,
così il benchmark resta una prova su generatori mai visti.

La gemella eredita il `gruppo` dell'articolo umano: stessi split.

Il filtro di perplessità (tenere solo i generati che sembrano umani a un
modello linguistico, come ha fatto DeSegMa) si fa dopo, in addestramento,
sulle misure già calcolate.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compiti import COMPITI, pulisci_uscita  # noqa: E402
from dati import riga  # noqa: E402

# Quanti articoli per modello: Mistral-Nemo (12B) è tre volte più lento.
QUOTE = {"qwen3-4b-2507": 350, "gemma-3-4b": 350, "llama-3.2-3b": 350, "mistral-nemo-12b": 150}

MODELLI = {
    "qwen3-4b-2507": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "gemma-3-4b": "mlx-community/gemma-3-4b-it-4bit",
    "llama-3.2-3b": "mlx-community/Llama-3.2-3B-Instruct-4bit",
    "mistral-nemo-12b": "mlx-community/Mistral-Nemo-Instruct-2407-4bit",
}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cartella")
    ap.add_argument("--lotto", type=int, default=16)
    ap.add_argument("--solo", type=int, default=0, help="quante notizie al massimo (per provare)")
    a = ap.parse_args()
    c = Path(a.cartella)
    rnd = random.Random(23)

    umane = [json.loads(x) for x in open(c / "notizie_umane.jsonl", encoding="utf-8")]
    if a.solo:
        umane = umane[:a.solo]
    out_p = c / "notizie_generate.jsonl"
    fatte = {json.loads(x)["gruppo"] for x in open(out_p, encoding="utf-8")} if out_p.exists() else set()
    out = open(out_p, "a", encoding="utf-8")

    nomi = list(MODELLI)
    per_modello = {nome: [u for i, u in enumerate(umane) if nomi[i % len(nomi)] == nome and u["gruppo"] not in fatte]
                   [:QUOTE[nome]] for nome in nomi}
    # In un lotto aspettano tutti il più lungo: si ordinano per lunghezza.
    for nome in per_modello:
        per_modello[nome].sort(key=lambda u: len(u["testo"].split()))

    for nome, voci in per_modello.items():
        if not voci:
            continue
        m, tok = load(MODELLI[nome])
        t0, fatti = time.time(), 0
        for i in range(0, len(voci), a.lotto):
            blocco = voci[i:i + a.lotto]
            prompts, lunghe = [], []
            for u in blocco:
                n = max(120, min(600, round(len(u["testo"].split()) / 10) * 10))
                compito = rnd.choice(COMPITI).format(titolo=u["titolo"], testata=u.get("testata", "un quotidiano"), n=n)
                prompts.append(tok.apply_chat_template([{"role": "user", "content": compito}], add_generation_prompt=True))
                lunghe.append(int(n * 2.0) + 60)
            temp = rnd.choice([0.5, 0.7, 0.9])
            r = batch_generate(m, tok, prompts, max_tokens=max(lunghe), sampler=make_sampler(temp=temp, top_p=0.95))
            for u, testo in zip(blocco, r.texts):
                x = riga(pulisci_uscita(testo), 1, "notizie-generate", "giornalistico", nome, "addestramento",
                         gruppo=u["gruppo"], temperatura=temp)
                if x:
                    out.write(json.dumps(x, ensure_ascii=False) + "\n")
                    fatti += 1
            out.flush()
            print(f"{nome} {i + len(blocco)}/{len(voci)}  {fatti} scritti  {(time.time() - t0) / 60:.1f} min", flush=True)
        del m
    return 0


if __name__ == "__main__":
    sys.exit(main())
