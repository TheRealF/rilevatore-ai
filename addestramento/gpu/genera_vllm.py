"""genera_vllm.py — la gemella generata di ogni notizia, su una GPU, con vLLM.

    python genera_vllm.py CARTELLA NOME_MODELLO

Come genera_notizie.py (la versione MLX per il Mac), ma per 15.000 notizie:
otto modelli di famiglie diverse, ognuno su una fetta delle notizie umane.
Nessuno è un generatore del test di DeSegMa-IT (ANITA, Llama-3.3-70B,
Minerva-7B, Gemma-3-27B), così il benchmark resta una prova su modelli mai
visti. Riprende da dove si era fermato.

⚠️ Un modello per processo (tutto.sh li chiama in fila): vLLM non libera bene
la memoria della GPU fra un modello e l'altro nello stesso processo.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dati import riga  # noqa: E402
from compiti import COMPITI, pulisci_uscita  # noqa: E402

# (nome, repository, quota sulle notizie, argomenti in più per vLLM)
MODELLI = [
    ("qwen3-4b-2507", "Qwen/Qwen3-4B-Instruct-2507", 0.12, {}),
    ("qwen3-14b", "Qwen/Qwen3-14B", 0.13, {}),
    ("gpt-oss-20b", "openai/gpt-oss-20b", 0.13, {}),
    ("mistral-nemo-12b", "mistralai/Mistral-Nemo-Instruct-2407", 0.12, {"tokenizer_mode": "mistral"}),
    ("gemma-3-12b", "unsloth/gemma-3-12b-it", 0.13, {}),
    ("llama-3.1-8b", "unsloth/Llama-3.1-8B-Instruct", 0.13, {}),
    ("mistral-small-3.2-24b", "mistralai/Mistral-Small-3.2-24B-Instruct-2506", 0.12, {"tokenizer_mode": "mistral"}),
    ("phi-4", "microsoft/phi-4", 0.12, {}),
]


def testo_finale(t: str) -> str:
    """gpt-oss scrive prima il ragionamento e poi la risposta: si tiene la risposta."""
    for segno in ("assistantfinal", "<|channel|>final<|message|>"):
        if segno in t:
            t = t.split(segno)[-1]
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def main() -> int:
    c = Path(sys.argv[1])
    rnd = random.Random(29)
    umane = [json.loads(x) for x in open(c / "notizie_umane.jsonl", encoding="utf-8")]
    rnd.shuffle(umane)
    out_p = c / "notizie_generate.jsonl"
    fatte = {json.loads(x)["gruppo"] for x in open(out_p, encoding="utf-8")} if out_p.exists() else set()

    inizio = 0
    for nome, repo, quota, extra in MODELLI:
        n = int(len(umane) * quota)
        fetta = [u for u in umane[inizio:inizio + n] if u["gruppo"] not in fatte]
        inizio += n
        if nome != sys.argv[2] or not fetta:
            continue
        t0 = time.time()
        llm = LLM(model=repo, max_model_len=4096, gpu_memory_utilization=0.88, trust_remote_code=True, **extra)
        messaggi, parametri = [], []
        for u in fetta:
            parole = max(120, min(600, round(len(u["testo"].split()) / 10) * 10))
            compito = rnd.choice(COMPITI).format(titolo=u["titolo"], testata=u.get("testata", "un quotidiano"), n=parole)
            messaggi.append([{"role": "user", "content": compito}])
            parametri.append(SamplingParams(temperature=rnd.choice([0.5, 0.7, 0.9]), top_p=0.95,
                                            max_tokens=int(parole * 2.2) + (1500 if "gpt-oss" in nome else 80)))
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if nome.startswith("qwen3-14b") else {}
        risposte = llm.chat(messaggi, parametri, use_tqdm=False, **kw)
        scritti = 0
        with open(out_p, "a", encoding="utf-8") as out:
            for u, r, sp in zip(fetta, risposte, parametri):
                x = riga(pulisci_uscita(testo_finale(r.outputs[0].text)), 1, "notizie-generate", "giornalistico",
                         nome, "addestramento", gruppo=u["gruppo"], temperatura=sp.temperature)
                if x:
                    out.write(json.dumps(x, ensure_ascii=False) + "\n")
                    scritti += 1
        print(f"{nome}: {scritti}/{len(fetta)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
