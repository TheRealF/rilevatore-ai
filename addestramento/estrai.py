"""estrai.py — calcola le misure per ogni testo di un file JSONL.

    python estrai.py dati/corpus.jsonl dati/misure.parquet [--dispositivo mps]

Ogni riga del JSONL: {"testo", "etichetta" (1 = generato), "fonte", "genere",
"generatore", "lingua_orig"}. Le misure sono le stesse del worker, calcolate
dalle stesse funzioni (si importano dal pacchetto rilevatore_ai), con le stesse finestre: un
classificatore addestrato su misure diverse da quelle che vede in produzione
sbaglierebbe senza dirlo.

Riprende da dove si era fermato: le righe già misurate restano nel file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

QUI = Path(__file__).resolve().parent
from rilevatore_ai import segnali  # noqa: E402
from rilevatore_ai.misure_lm import MisureLM, misura_testo  # noqa: E402

FINESTRE = 3  # come RILEVATORE_FINESTRE nel worker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("uscita")
    ap.add_argument("--dispositivo", default="mps")
    ap.add_argument("--ogni", type=int, default=500, help="salva ogni N righe")
    ap.add_argument("--parte", default="0/1", help="i/n: misura solo le righe con indice %% n == i (due processi, GPU e CPU)")
    a = ap.parse_args()

    i_parte, n_parti = (int(x) for x in a.parte.split("/"))
    righe = [json.loads(r) for k, r in enumerate(open(a.corpus, encoding="utf-8")) if k % n_parti == i_parte]
    if a.dispositivo == "cpu":
        import torch
        torch.set_num_threads(6)
    out = Path(a.uscita)
    fatte = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    gia = set(fatte["id"]) if len(fatte) else set()
    print(f"{len(righe)} testi, {len(gia)} già misurati", flush=True)

    m = MisureLM(dispositivo=a.dispositivo)
    nuove, t0 = [], time.time()
    for i, r in enumerate(righe):
        if r["id"] in gia:
            continue
        try:
            lm, _, _ = misura_testo(m, r["testo"], FINESTRE)
            st = segnali.misura(r["testo"])
        except Exception as e:  # noqa: BLE001
            print(f"salto {r['id']}: {type(e).__name__}: {e}", flush=True)
            continue
        nuove.append({**{k: r[k] for k in r if k != "testo"},
                      "parole": len(segnali.sb.parole(r["testo"])), **st, **lm})
        if len(nuove) % a.ogni == 0:
            fatte = pd.concat([fatte, pd.DataFrame(nuove)], ignore_index=True)
            fatte.to_parquet(out)
            nuove = []
            print(f"{i + 1}/{len(righe)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    if nuove:
        fatte = pd.concat([fatte, pd.DataFrame(nuove)], ignore_index=True)
        fatte.to_parquet(out)
    print(f"fatto: {len(fatte)} righe in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
