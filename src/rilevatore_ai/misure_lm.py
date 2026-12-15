"""misure_lm.py — quanto un testo è prevedibile per un modello linguistico.

Un testo generato sceglie quasi sempre la parola più probabile; una persona no.
Due misure note lo leggono senza addestrare niente:

  Binoculars (Hans et al., 2024): la perplessità del testo sotto un modello,
  divisa per quanto due modelli parenti (base e instruct) si sorprendono l'uno
  dell'altro su quello stesso testo. Più è bassa, più il testo è da macchina.

  Fast-DetectGPT (Bao et al., 2024), versione analitica: di quanto la
  probabilità del testo sta sopra a quella che il modello si aspetta da un
  testo campionato da lui stesso, in deviazioni standard. Più è alta, più il
  testo è da macchina.

Accanto calcoliamo statistiche semplici sui token (rango, entropia) e la
variabilità della sorpresa da una frase all'altra: le persone scrivono a
strappi, i modelli in piano.

Tutte le misure girano su CPU con due modelli da mezzo miliardo di parametri
che condividono il tokenizer.
"""
from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OSSERVATORE = "Qwen/Qwen2.5-0.5B"
ESECUTORE = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_TOKEN = 512
PEZZO = 128  # token per pezzo quando si calcolano le probabilità (vedi misura)

FRASE = re.compile(r"(?<=[.!?])\s+")


class MisureLM:
    def __init__(self, osservatore: str = OSSERVATORE, esecutore: str = ESECUTORE,
                 dispositivo: str = "cpu", max_token: int = MAX_TOKEN, precisione: str = "fp32"):
        self.dev = torch.device(dispositivo)
        self.max_token = max_token
        self.tok = AutoTokenizer.from_pretrained(osservatore)
        self.tok.padding_side = "right"
        # bf16 sul server del sito (EPYC Zen 4, AVX-512 BF16): 3,0 secondi invece
        # di 6,9 per 500 token, metà memoria. Misurato il 2026-11-02 sullo stesso
        # testo: Binoculars cambia di 0,002 e Fast-DetectGPT di 0,02, meno
        # dell'1% della loro variabilità fra un testo e l'altro, quindi il
        # classificatore addestrato in fp32 (sul Mac) vale anche qui. Sul Mac
        # l'addestramento resta in fp32.
        kw = {"dtype": torch.bfloat16 if precisione == "bf16" else torch.float32}
        self.oss = AutoModelForCausalLM.from_pretrained(osservatore, **kw).to(self.dev).eval()
        self.ese = AutoModelForCausalLM.from_pretrained(esecutore, **kw).to(self.dev).eval()

    @torch.inference_mode()
    def misura(self, testo: str) -> dict:
        enc = self.tok(testo, return_tensors="pt", truncation=True,
                       max_length=self.max_token, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0][1:]
        ids = enc["input_ids"].to(self.dev)
        if ids.shape[1] < 16:
            raise ValueError("testo troppo corto")
        # ⚠️ Le probabilità sul vocabolario intero (152.000 voci per token)
        # non stanno in memoria tutte insieme: per 500 token sono 300 MB a
        # tabella, e il calcolo ne tiene una decina. Sul worker (tetto 6 GB, con
        # 4 GB di modelli) è stato un OOM alla prima analisi. Quindi il modello
        # dà gli stati nascosti, che sono piccoli, e le probabilità si fanno a
        # pezzi da PEZZO token, buttando ogni pezzo appena misurato. I numeri
        # sono quelli di prima: cambia solo l'ordine dei conti.
        y = ids[0, 1:]
        h_o = self.oss.model(input_ids=ids).last_hidden_state[0, :-1]
        h_e = self.ese.model(input_ids=ids).last_hidden_state[0, :-1]
        parti = [self._vettori(self.oss.lm_head(h_o[a:a + PEZZO]).float(),
                               self.ese.lm_head(h_e[a:a + PEZZO]).float(), y[a:a + PEZZO])
                 for a in range(0, y.shape[0], PEZZO)]
        vettori = {k: torch.cat([p[k] for p in parti]) for k in parti[0]}
        return self._aggrega(vettori, testo, offsets)

    @torch.inference_mode()
    def misura_lotto(self, testi: list) -> list:
        """Come `misura`, ma tanti testi in un passaggio solo.

        Serve all'addestramento, sulla GPU del Mac: lì ogni lunghezza nuova
        ricompila il modello, quindi si allunga a multipli di 128 token (le
        forme diventano quattro) e si passa un lotto intero. A destra il
        riempimento non cambia niente di quello che sta prima, perché il
        modello guarda solo all'indietro: i numeri sono quelli di `misura`.
        """
        enc = self.tok(testi, return_tensors="pt", truncation=True, max_length=self.max_token,
                       padding="longest", return_offsets_mapping=True)
        lung = enc["attention_mask"].sum(1)
        L = int(((enc["input_ids"].shape[1] + 127) // 128) * 128)
        pad = L - enc["input_ids"].shape[1]
        ids = F.pad(enc["input_ids"], (0, pad), value=self.tok.pad_token_id).to(self.dev)
        mask = F.pad(enc["attention_mask"], (0, pad), value=0).to(self.dev)
        lo_t = self.oss(input_ids=ids, attention_mask=mask).logits.float()
        le_t = self.ese(input_ids=ids, attention_mask=mask).logits.float()
        out = []
        for i, testo in enumerate(testi):
            n = int(lung[i])
            if n < 16:
                out.append(None)
                continue
            out.append(self._statistiche(lo_t[i, :n - 1], le_t[i, :n - 1], ids[i, 1:n], testo,
                                         enc["offset_mapping"][i][1:n]))
        return out

    def _statistiche(self, lo, le, y, testo: str, offsets) -> dict:
        return self._aggrega(self._vettori(lo, le, y), testo, offsets)

    @staticmethod
    def _vettori(lo, le, y) -> dict:
        """Le misure token per token, dai logit dei due modelli."""
        lp_o = F.log_softmax(lo, -1)
        lp_e = F.log_softmax(le, -1)
        p_o = lp_o.exp()

        nll_e = -lp_e.gather(1, y[:, None])[:, 0]          # sorpresa per token (esecutore)
        nll_o = -lp_o.gather(1, y[:, None])[:, 0]          # sorpresa per token (osservatore)
        # Binoculars: entropia incrociata oss→ese, token per token.
        x_ent = -(p_o * lp_e).sum(-1)
        # Fast-DetectGPT analitico: media e varianza attese sotto l'osservatore.
        mu = (p_o * lp_o).sum(-1)
        var = (p_o * lp_o.pow(2)).sum(-1) - mu.pow(2)
        # Rango del token scelto.
        rango = (lo > lo.gather(1, y[:, None])).sum(-1).float() + 1
        return {"nll_e": nll_e, "nll_o": nll_o, "x_ent": x_ent, "mu": mu, "var": var, "rango": rango}

    def _aggrega(self, v: dict, testo: str, offsets) -> dict:
        nll_e, nll_o, x_ent, mu, var, rango = (v[k] for k in ("nll_e", "nll_o", "x_ent", "mu", "var", "rango"))
        fdg = ((-nll_o).sum() - mu.sum()) / var.sum().clamp_min(1e-6).sqrt()
        ent_o = -mu

        # Un trasferimento solo verso la CPU: sulla GPU ogni lettura aspetta.
        t = torch.stack([nll_e.mean(), x_ent.mean(), fdg, nll_o.mean(), ent_o.mean(),
                         rango.log().mean(), (rango == 1).float().mean(), (rango <= 10).float().mean(),
                         nll_o.std()]).cpu().tolist()
        per_frase = self._per_frase(testo, offsets, nll_o.cpu().tolist())

        return {
            "lm_token": int(nll_o.shape[0]),
            "lm_binoculars": t[0] / t[1],
            "lm_fastdetect": t[2],
            "lm_nll_oss": t[3],
            "lm_nll_ese": t[0],
            "lm_xent": t[1],
            "lm_entropia": t[4],
            "lm_logrango": t[5],
            "lm_top1": t[6],
            "lm_top10": t[7],
            "lm_nll_std": t[8],
            "lm_frasi_cv": per_frase["cv"],
            "lm_frasi_max": per_frase["max"],
            "_frasi": per_frase["frasi"],
        }

    def _per_frase(self, testo: str, offsets, nll: list) -> dict:
        # Confini delle frasi in caratteri, poi ogni token alla sua frase.
        confini, pos = [], 0
        for pezzo in FRASE.split(testo):
            i = testo.find(pezzo, pos)
            if i < 0:
                continue
            confini.append((i, i + len(pezzo)))
            pos = i + len(pezzo)
        valori = [[] for _ in confini]
        j = 0
        for k, (a, _) in enumerate(offsets.tolist()):
            while j < len(confini) - 1 and a >= confini[j][1]:
                j += 1
            if confini:
                valori[j].append(nll[k])
        frasi = [(a, b, sum(v) / len(v)) for (a, b), v in zip(confini, valori) if len(v) >= 4]
        medie = [m for _, _, m in frasi]
        if len(medie) < 3:
            return {"cv": float("nan"), "max": float("nan"), "frasi": frasi}
        media = sum(medie) / len(medie)
        sd = math.sqrt(sum((m - media) ** 2 for m in medie) / (len(medie) - 1))
        return {"cv": sd / media if media else float("nan"), "max": max(medie), "frasi": frasi}


def finestre(testo: str, tok, max_token: int = 500) -> list:
    """Il testo diviso in pezzi da ~500 token, tagliati a fine frase."""
    frasi = [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|\n|$)", testo)]
    pezzi, inizio, fine, conto = [], None, 0, 0
    for a, b in frasi:
        n = len(tok(testo[a:b], add_special_tokens=False)["input_ids"])
        if inizio is not None and conto + n > max_token:
            pezzi.append((inizio, fine))
            inizio, conto = None, 0
        if inizio is None:
            inizio = a
        fine, conto = b, conto + n
    if inizio is not None:
        pezzi.append((inizio, fine))
    return pezzi


def misura_testo(m: MisureLM, testo: str, quante: int = 3, sparse: bool = False) -> tuple:
    """Le misure mediate su `quante` finestre, pesate sui token.

    Di solito le prime; con `sparse` distribuite su tutto il testo (inizio,
    mezzo, fine), per l'analisi estesa: un testo lungo si giudica intero.

    Restituisce (misure, frasi con la loro sorpresa, troncato?).
    """
    pezzi = finestre(testo, m.tok)
    if sparse and len(pezzi) > quante:
        passo = (len(pezzi) - 1) / (quante - 1)
        letti = [pezzi[round(i * passo)] for i in range(quante)]
    else:
        letti = pezzi[:quante]
    somme: dict = {}
    frasi = []
    for a, b in letti:
        try:
            r = m.misura(testo[a:b])
        except ValueError:
            continue
        n = r["lm_token"]
        for k, v in r.items():
            if k.startswith("_") or k == "lm_token" or v != v:  # v != v: NaN
                continue
            somme.setdefault(k, [0.0, 0])
            somme[k][0] += v * n
            somme[k][1] += n
        frasi += [(a + x, a + y, s) for x, y, s in r["_frasi"]]
    medie = {k: s / w for k, (s, w) in somme.items() if w}
    return medie, frasi, len(letti) < len(pezzi)


def misura_testi(m: MisureLM, testi: list, quante: int = 3, lotto: int = 16) -> list:
    """`misura_testo` per tanti testi, a lotti di finestre di lunghezza simile.

    Stesse finestre e stessa media pesata di `misura_testo`: cambia solo
    quanti pezzi passano insieme dal modello.
    """
    pezzi = []  # (indice del testo, inizio, fine, testo della finestra)
    for k, t in enumerate(testi):
        for a, b in finestre(t, m.tok)[:quante]:
            pezzi.append((k, a, b, t[a:b]))
    pezzi.sort(key=lambda p: len(p[3]))
    risultati = [None] * len(pezzi)
    for i in range(0, len(pezzi), lotto):
        blocco = pezzi[i:i + lotto]
        for j, r in enumerate(m.misura_lotto([p[3] for p in blocco])):
            risultati[i + j] = r
    somme = [dict() for _ in testi]
    for (k, a, b, _), r in zip(pezzi, risultati):
        if r is None:
            continue
        n = r["lm_token"]
        for chiave, v in r.items():
            if chiave.startswith("_") or chiave == "lm_token" or v != v:
                continue
            somme[k].setdefault(chiave, [0.0, 0])
            somme[k][chiave][0] += v * n
            somme[k][chiave][1] += n
    return [{c: s / w for c, (s, w) in d.items() if w} for d in somme]
