"""perplessita.py — il filtro di DeSegMa-IT: tenere i testi generati che a un
modello linguistico sembrano umani.

    python perplessita.py CARTELLA

DeSegMa ha filtrato i suoi testi generati con la perplessità di
gemma-3-12b-it, per tenere quelli che le somigliano a quella umana. È il
motivo per cui chi misura la prevedibilità (come la nostra v2) lì sta al caso:
per insegnare al classificatore a riconoscerli serve la stessa difficoltà.

Si misura la sorpresa media per token di ogni notizia, umana e generata, e
si tengono i generati sopra il 20° percentile degli umani: i più prevedibili
(i più facili) si scartano. Esce notizie_generate_filtrate.jsonl, che
dati.py assembla preferisce all'originale.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELLO = "unsloth/gemma-3-12b-it"


@torch.inference_mode()
def sorpresa(m, tok, testi, lotto=16):
    out = []
    for i in range(0, len(testi), lotto):
        enc = tok(testi[i:i + lotto], return_tensors="pt", truncation=True, max_length=512, padding=True).to("cuda")
        logit = m(**enc).logits[:, :-1].float()
        y = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:].float()
        nll = torch.nn.functional.cross_entropy(logit.transpose(1, 2), y, reduction="none")
        out += ((nll * mask).sum(1) / mask.sum(1)).cpu().tolist()
    return np.array(out)


def main() -> int:
    c = Path(sys.argv[1])
    umane = [json.loads(x) for x in open(c / "notizie_umane.jsonl", encoding="utf-8")]
    generate = [json.loads(x) for x in open(c / "notizie_generate.jsonl", encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(MODELLO)
    tok.padding_side = "right"
    m = AutoModelForCausalLM.from_pretrained(MODELLO, dtype=torch.bfloat16, device_map="cuda").eval()
    su = sorpresa(m, tok, [u["testo"] for u in umane])
    sg = sorpresa(m, tok, [g["testo"] for g in generate])
    soglia = float(np.quantile(su, 0.20))
    tenute = [g for g, s in zip(generate, sg) if s >= soglia]
    with open(c / "notizie_generate_filtrate.jsonl", "w", encoding="utf-8") as f:
        for g in tenute:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"sorpresa umane: mediana {np.median(su):.3f}; generate: mediana {np.median(sg):.3f}; "
          f"soglia {soglia:.3f}; tenute {len(tenute)}/{len(generate)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
