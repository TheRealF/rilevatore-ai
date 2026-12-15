"""genera.py — testi generati negli stessi generi dei testi umani del corpus.

    python genera.py CARTELLA [--per-modello 260]

Le fonti pubbliche di testo generato in italiano sono quasi tutte risposte da
chat. Le persone però incollano nel rilevatore voci, articoli, temi, post: se
il lato «generato» fosse solo chat, il classificatore imparerebbe a
riconoscere una risposta da chat invece di un testo da macchina.

Qui tre modelli aperti (MLX, 4 bit, sul Mac) scrivono:
  - la voce di enciclopedia sullo STESSO titolo di una voce umana di Wikipedia;
  - l'articolo sullo STESSO incipit di una pagina web umana di mC4;
  - temi argomentativi e post aziendali su un elenco di argomenti.
La voce generata eredita il `gruppo` di quella umana: finiscono nello stesso
split, così il test non premia la memoria del titolo.

Temperatura e lunghezza cambiano da un testo all'altro, come cambiano nell'uso
vero. Riprende da dove si era fermato.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dati import riga  # noqa: E402

MODELLI = {
    "qwen2.5-7b": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "llama-3.1-8b": "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
    "gemma-2-9b": "mlx-community/gemma-2-9b-it-4bit",
}

# Quanti testi per modello e per genere. Le notizie per prime: sono il genere
# su cui la v2 non trova la soglia (i testi generati finiscono in «incerto»).
QUOTE = {"notizia": 40, "web": 30, "wiki": 30, "tema": 15, "post": 10}

TEMI = [
    "il ruolo della scuola nella formazione del cittadino", "lo smart working dopo la pandemia",
    "i social network e la qualità dell'informazione", "il turismo di massa nelle città d'arte",
    "la fuga dei cervelli dall'Italia", "l'intelligenza artificiale nel mondo del lavoro",
    "il cambiamento climatico e le scelte individuali", "il valore della lettura oggi",
    "lo sport come strumento di inclusione", "la crisi demografica italiana",
    "il volontariato tra i giovani", "la privacy nell'epoca degli smartphone",
    "il rapporto tra generazioni in famiglia", "la musica come linguaggio universale",
    "l'importanza della memoria storica", "il consumo critico e la moda veloce",
    "il diritto alla casa nelle grandi città", "l'educazione finanziaria a scuola",
    "il ruolo dei musei nel ventunesimo secolo", "la parità di genere nelle professioni STEM",
    "l'agricoltura biologica e i suoi limiti", "il dialetto come patrimonio culturale",
    "la sanità pubblica e le liste d'attesa", "la sicurezza stradale tra i neopatentati",
    "il futuro dei piccoli borghi", "l'uso dei videogiochi nella didattica",
    "il lavoro precario e i giovani", "la libertà di stampa", "il fast food e le abitudini alimentari",
    "l'energia nucleare in Italia", "le serie tv e il modo di raccontare storie",
    "l'adolescenza e l'ansia da prestazione", "il valore del silenzio", "viaggiare da soli",
]
POST = [
    "il lancio di un nuovo servizio di consulenza per piccole imprese", "una giornata di formazione aziendale",
    "i risultati di un progetto con un cliente", "l'assunzione di una nuova figura nel team",
    "la partecipazione a una fiera di settore", "un consiglio pratico sulla gestione del tempo",
    "l'apertura di una nuova sede", "una riflessione sulla leadership", "un webinar gratuito sul marketing digitale",
    "i dieci anni di attività di uno studio professionale", "un nuovo prodotto per la cura della casa",
    "un evento in un ristorante del centro", "la sostenibilità in un'azienda manifatturiera",
]


def prompt_per(voce: dict, rnd: random.Random) -> tuple[str, str, int]:
    n = rnd.choice([150, 250, 350, 450, 600])
    if voce["tipo"] == "wiki":
        return (f"Scrivi la voce di un'enciclopedia in italiano su «{voce['titolo']}». Circa {n} parole. "
                "Scrivi solo il testo della voce, senza titolo.", "enciclopedico", n)
    if voce["tipo"] == "web":
        return (f"Scrivi un testo per un sito web italiano che cominci così: «{voce['incipit']}». Circa {n} parole. "
                "Continua in modo naturale e scrivi solo il testo.", "web", n)
    if voce["tipo"] == "notizia":
        return (f"Scrivi un articolo di cronaca per un quotidiano italiano a partire da questo spunto: «{voce['incipit']}». "
                f"Circa {n} parole, con un attacco giornalistico. Scrivi solo l'articolo, senza titolo.", "giornalistico", n)
    if voce["tipo"] == "tema":
        stile = rnd.choice(["uno studente di quinta superiore", "una studentessa universitaria", "un adulto che scrive per un blog"])
        return (f"Scrivi un tema argomentativo in italiano su: {voce['argomento']}. Lo scrive {stile}. "
                f"Circa {n} parole, senza titolo.", "saggio", n)
    return (f"Scrivi un post per LinkedIn di un'azienda italiana su {voce['argomento']}. Circa {min(n, 300)} parole.",
            "promozionale", min(n, 300))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cartella")
    ap.add_argument("--per-modello", type=int, default=260)
    a = ap.parse_args()
    c = Path(a.cartella)
    rnd = random.Random(11)

    umani = [json.loads(x) for x in open(c / "umani.jsonl", encoding="utf-8")]
    wiki = [u for u in umani if u["fonte"] == "wikipedia" and u.get("titolo")]
    web = [u for u in umani if u["fonte"] == "mc4" and len(u.get("incipit", "")) > 40]
    rnd.shuffle(wiki)
    rnd.shuffle(web)

    out_p = c / "generati_locali.jsonl"
    fatti = {json.loads(x)["semi"] for x in open(out_p, encoding="utf-8")} if out_p.exists() else set()
    out = open(out_p, "a", encoding="utf-8")

    for k, (nome, repo) in enumerate(MODELLI.items()):
        m, tok = load(repo)
        n = a.per_modello
        q = QUOTE
        voci = ([{"tipo": "notizia", "incipit": w["incipit"], "gruppo": w["gruppo"]} for w in web[1000 + k * q["notizia"]:1000 + (k + 1) * q["notizia"]]]
                + [{"tipo": "web", "incipit": w["incipit"], "gruppo": w["gruppo"]} for w in web[k * q["web"]:(k + 1) * q["web"]]]
                + [{"tipo": "wiki", "titolo": w["titolo"], "gruppo": w["gruppo"]} for w in wiki[k * q["wiki"]:(k + 1) * q["wiki"]]]
                + [{"tipo": "tema", "argomento": rnd.choice(TEMI)} for _ in range(q["tema"])]
                + [{"tipo": "post", "argomento": rnd.choice(POST)} for _ in range(q["post"])])
        # Intercalati: se il giro si ferma a metà, ci sono già tutti i generi.
        rnd.shuffle(voci)
        t0 = time.time()
        for i, v in enumerate(voci):
            semi = f"{nome}|{v['tipo']}|{v.get('titolo') or v.get('incipit') or v['argomento']}"
            if semi in fatti:
                continue
            testo_prompt, genere, parole = prompt_per(v, rnd)
            msgs = [{"role": "user", "content": testo_prompt}]
            p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            temp = rnd.choice([0.3, 0.7, 0.7, 1.0])
            testo = generate(m, tok, prompt=p, max_tokens=int(parole * 2.2) + 60,
                             sampler=make_sampler(temp=temp, top_p=0.95), verbose=False)
            r = riga(testo, 1, "locale", genere, nome, "addestramento", gruppo=v.get("gruppo"),
                     semi=semi, temperatura=temp)
            if r:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
            if i % 20 == 0:
                print(f"{nome} {i}/{len(voci)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        del m
    return 0


if __name__ == "__main__":
    sys.exit(main())
