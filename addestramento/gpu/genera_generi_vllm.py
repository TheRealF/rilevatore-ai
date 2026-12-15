"""genera_generi_vllm.py — i generi che non sono notizie, sulla GPU, con vLLM.

    python genera_generi_vllm.py CARTELLA NOME_MODELLO

La versione GPU di genera.py: voci di enciclopedia sugli STESSI titoli delle
voci umane di Wikipedia, testi web sugli STESSI incipit delle pagine umane di
mC4, temi argomentativi e post aziendali. Senza, il lato umano avrebbe voci e
pagine web e quello generato quasi solo risposte da chat, e il classificatore
imparerebbe che una voce di enciclopedia è umana in quanto voce.

Gli stessi otto modelli di genera_vllm.py, ognuno sulla sua fetta di titoli e
di incipit. Il testo generato eredita il `gruppo` di quello umano, così
finiscono nello stesso split. Riprende da dove si era fermato. Un modello per
processo, come genera_vllm.py.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compiti import POST, TEMI, prompt_per, pulisci_uscita  # noqa: E402
from dati import riga  # noqa: E402
from genera_vllm import MODELLI, testo_finale  # noqa: E402

# Quanti testi per modello e per genere.
QUOTE = {"web": 150, "wiki": 150, "tema": 60, "post": 40}


def main() -> int:
    c, chi = Path(sys.argv[1]), sys.argv[2]
    rnd = random.Random(31)
    umani = [json.loads(x) for x in open(c / "umani.jsonl", encoding="utf-8")]
    wiki = [u for u in umani if u["fonte"] == "wikipedia" and u.get("titolo")]
    web = [u for u in umani if u["fonte"] == "mc4" and len(u.get("incipit", "")) > 40]
    rnd.shuffle(wiki)
    rnd.shuffle(web)

    out_p = c / "generati_locali.jsonl"
    fatti = {json.loads(x)["semi"] for x in open(out_p, encoding="utf-8")} if out_p.exists() else set()

    for k, (nome, repo, _, extra) in enumerate(MODELLI):
        if nome != chi:
            continue
        q = QUOTE
        voci = ([{"tipo": "web", "incipit": w["incipit"], "gruppo": w["gruppo"]} for w in web[k * q["web"]:(k + 1) * q["web"]]]
                + [{"tipo": "wiki", "titolo": w["titolo"], "gruppo": w["gruppo"]} for w in wiki[k * q["wiki"]:(k + 1) * q["wiki"]]]
                + [{"tipo": "tema", "argomento": rnd.choice(TEMI)} for _ in range(q["tema"])]
                + [{"tipo": "post", "argomento": rnd.choice(POST)} for _ in range(q["post"])])
        da_fare = []
        for v in voci:
            semi = f"{nome}|{v['tipo']}|{v.get('titolo') or v.get('incipit') or v['argomento']}"
            if semi in fatti:
                continue
            testo_prompt, genere, parole = prompt_per(v, rnd)
            temp = rnd.choice([0.3, 0.7, 0.7, 1.0])
            da_fare.append((v, semi, testo_prompt, genere, parole, temp))
        if not da_fare:
            continue

        t0 = time.time()
        llm = LLM(model=repo, max_model_len=4096, gpu_memory_utilization=0.88, trust_remote_code=True, **extra)
        messaggi = [[{"role": "user", "content": p}] for _, _, p, _, _, _ in da_fare]
        parametri = [SamplingParams(temperature=temp, top_p=0.95,
                                    max_tokens=int(parole * 2.2) + (1500 if "gpt-oss" in nome else 80))
                     for _, _, _, _, parole, temp in da_fare]
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if nome.startswith("qwen3-14b") else {}
        risposte = llm.chat(messaggi, parametri, use_tqdm=False, **kw)
        scritti = 0
        with open(out_p, "a", encoding="utf-8") as out:
            for (v, semi, _, genere, _, temp), r in zip(da_fare, risposte):
                x = riga(pulisci_uscita(testo_finale(r.outputs[0].text)), 1, "locale", genere, nome,
                         "addestramento", gruppo=v.get("gruppo"), semi=semi, temperatura=temp)
                if x:
                    out.write(json.dumps(x, ensure_ascii=False) + "\n")
                    scritti += 1
        print(f"{nome}: {scritti}/{len(da_fare)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
