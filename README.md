# Rilevatore AI

Il rilevatore AI per l'italiano. Ti dice quanto un testo somiglia a un testo
generato da un modello linguistico, e ti indica le frasi che lo fanno sembrare
tale.

Lo puoi usare in quattro modi:

- come **server MCP** dentro Claude o qualunque agente, così ogni testo che ti
  scrive passa dal controllo prima di arrivarti;
- come **hook di Claude Code**, che controlla da solo ogni risposta in italiano;
- dalla **riga di comando**;
- come **servizio HTTP**, lo stesso che gira dietro
  [affaricomplicati.it/rilevatore-ai](https://affaricomplicati.it/rilevatore-ai).

Gira sul tuo computer. Il testo non esce dalla macchina e non finisce in nessun
log.

## Come funziona

Mette insieme tre famiglie di misure, e un classificatore impara quanto pesa
ognuna su testi italiani etichettati.

1. **Quanto il testo è prevedibile.** Un modello che genera sceglie quasi sempre
   la parola più probabile, una persona no. Lo misurano due metodi pubblicati,
   [Binoculars](https://arxiv.org/abs/2401.12070) e
   [Fast-DetectGPT](https://arxiv.org/abs/2310.05130), con due modelli piccoli
   (Qwen2.5-0.5B base e instruct) che girano su CPU.
2. **L'epanortosi.** È la correzione al rialzo, «non è un corso, è un percorso».
   I pattern e le basi umane per genere vengono dal mio paper
   [Artificial Epanorthosis](https://arxiv.org/abs/2607.21498). I modelli la
   mettono al doppio del tasso umano in un discorso e a un quinto in una
   chiacchierata, quindi la misura si legge sempre contro il genere del testo.
3. **Le formule e i calchi dall'inglese.** «Rappresenta», «permette di»,
   «giocare un ruolo», «fondamentale», il gerundio di commento in coda. Le
   liste vengono da [niente-sbobba](https://github.com/TheRealF/niente-sbobba).

Il risultato è una probabilità e una fascia: **generato**, **incerto** o
**umano**. Accanto ci sono le spie trovate nel testo, ognuna col suo perché.

## Come si installa

Serve [uv](https://docs.astral.sh/uv/). La prima analisi scarica i due modelli,
circa 1 GB, e da lì in poi ogni testo richiede qualche secondo.

### In Claude Code

```bash
claude mcp add rilevatore-ai -- uvx --from git+https://github.com/TheRealF/rilevatore-ai rilevatore-mcp
```

### In Claude Desktop, Cursor e gli altri client MCP

```json
{
  "mcpServers": {
    "rilevatore-ai": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/TheRealF/rilevatore-ai", "rilevatore-mcp"]
    }
  }
}
```

Il server ha due strumenti:

| Strumento | Cosa fa | Tempo |
| --- | --- | --- |
| `rilevatore_analizza` | la probabilità, la fascia e le spie | qualche secondo |
| `rilevatore_controlla_stile` | solo le spie e l'Indice di epanortosi, senza modello | millisecondi |

All'avvio il server scarica i modelli su disco, li carica in memoria alla prima
analisi (circa 2 GB) e li libera dopo 15 minuti senza analisi. Così anche dieci
sessioni aperte insieme non pesano sul computer.

Il server chiede al modello di controllare i testi in italiano che scrive per te
e di riportarti la percentuale. Se la fascia è «generato» o «incerto», il
modello riscrive le frasi segnalate e controlla di nuovo.

### Senza installare niente: il connettore online

Su claude.ai puoi aggiungere un connettore personalizzato con questo indirizzo:

```
https://affaricomplicati.it/api/mcp/rilevatore
```

Ha gli stessi strumenti ed è gratuito. L'analisi con la percentuale accetta
testi fino a 500 parole e ha un tetto di analisi al minuto, condiviso da tutti
quelli che la usano. Per i testi più lunghi c'è la versione locale, che non ha
limiti. In questo caso il testo passa dal nostro server, che non lo salva.

### L'hook di Claude Code

L'hook mostra il risultato a ogni risposta di Claude in italiano di almeno 60
parole, senza che tu debba chiederlo. Va in `~/.claude/settings.json`:

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "uvx --from git+https://github.com/TheRealF/rilevatore-ai rilevatore-hook"
          }
        ]
      }
    ]
  }
}
```

Di serie fa solo il controllo di stile, che non carica modelli e non rallenta
niente. Ti mostra una riga come questa:

```
Rilevatore AI: 5 spie · «rappresenta», «Non è un corso, è», «permette di», ...
```

Per avere anche la percentuale, tieni acceso il servizio HTTP (vedi sotto) e
indica il suo indirizzo all'hook con `RILEVATORE_URL=http://127.0.0.1:8047`.
Con `RILEVATORE_RISCRIVI_SOPRA=0.6` (oppure `RILEVATORE_RISCRIVI_SPIE=4` senza
percentuale), invece di mostrarti il risultato, l'hook chiede a Claude di
riscrivere il testo. Lo chiede una volta sola, così non si entra in un ciclo.

### Dalla riga di comando

```bash
uv tool install git+https://github.com/TheRealF/rilevatore-ai

rilevatore bozza.md                    # probabilità e spie
rilevatore --stile bozza.md            # solo le spie, subito
rilevatore --genere giornalistico articolo.txt
cat testo.txt | rilevatore -
rilevatore --soglia 0.5 testi/*.md     # esce con 1 se un testo la supera
rilevatore --json bozza.md             # tutto il risultato, per un altro programma
```

I generi che danno l'Indice di epanortosi sono: accademico, argomentativo,
conversazionale, didattico, enciclopedico, giornalistico, narrativo e oratorio.
Per il promozionale una base umana pubblicata non esiste, e lo strumento lo
dice invece di inventarsela.

### Come servizio HTTP

```bash
uv tool install 'rilevatore-ai[server] @ git+https://github.com/TheRealF/rilevatore-ai'
rilevatore-server --porta 8047
curl -s localhost:8047/process -H 'Content-Type: application/json' -d '{"testo": "..."}'
```

C'è anche un `Dockerfile`, con i modelli già dentro l'immagine.

## Quanto ti puoi fidare

Quanto basta per rivedere un testo, non abbastanza per accusare qualcuno.

Ho scelto le soglie in modo che un testo scritto da una persona finisca in
«generato» il meno possibile: sulla validazione succede al massimo al 2% dei
testi umani. Questo ha un prezzo. Molti testi generati finiscono in «incerto»
e alcuni in «umano». Un risultato «umano» quindi non dimostra niente.

Questi sono i numeri della versione attuale (v2) su quattro raccolte esterne,
che il modello non ha mai visto in addestramento.

| Raccolta | Cosa contiene | AUROC | Persone date per «generato» | Testi generati dati per «umano» |
| --- | --- | --- | --- | --- |
| [CHIC](https://researchdata.cab.unipd.it/1706/), Università di Padova | temi di studenti universitari e di ChatGPT sugli stessi titoli | 0,985 | 0% | 1% |
| [COLING 2025](https://huggingface.co/datasets/anyangsong/COLING2025-MGT-Detection-Task1), righe italiane | cronaca locale e Llama-3.1-405B | 1,000 | 0% | 2% |
| [SemEval-2024 Task 8](https://github.com/mbzuai-nlp/SemEval2024-task8), righe italiane | notizie e LLaMA-2 70B | 0,993 | 0% | 17% |
| [DeSegMa-IT](https://desegma.github.io), EVALITA 2026 | notizie e quattro modelli del 2025, scelte perché abbiano la perplessità di un testo umano | **0,624** | 0,2% | **88%** |

L'AUROC dice quanto il rilevatore mette in ordine i testi, da 0,5 (a caso) a 1
(perfetto).

Su DeSegMa-IT il rilevatore va male, e lo scrivo qui apposta. Quella raccolta è
costruita per ingannare proprio le misure di prevedibilità, che sono il segnale
più forte di questa versione. Sulla stessa prova
[l'overview di EVALITA 2026](https://aclanthology.org/2026.evalita-1.5/) riporta
Pangram all'88,9% di accuratezza e il sistema vincitore al 94,6%. Il nostro
rilevatore, con la soglia a 0,5, arriva al 51%.

La v3, con un encoder addestrato sullo stile, saliva a 0,856 su DeSegMa, ma su
CHIC dava per «generato» il 9% dei temi veri degli studenti. Un tema scritto da
uno studente e segnato come generato è l'errore peggiore che questo strumento
possa fare, quindi la v3 non l'ho mai messa in servizio. La v4 sta in
`addestramento/gpu/`: otto modelli generano notizie con la ricetta di DeSegMa,
e due encoder grandi imparano a distinguerle. Quando sarà pronta, questi numeri
cambiano qui.

I numeri completi, divisi anche per genere e per lunghezza, sono in
[`benchmark/rapporto-v2.json`](benchmark/rapporto-v2.json). Sotto le 150 parole
il risultato vale meno, e il rilevatore te lo dice.

## I dati

Le raccolte qui sopra servono solo a misurare. La parte umana di DeSegMa-IT e
di SemEval è CC BY-NC-SA, quindi non ci addestro niente: il modello che ne
uscisse non potrebbe essere usato liberamente.

Il classificatore è addestrato solo su fonti che lo permettono:

| Fonte | Cosa | Licenza |
| --- | --- | --- |
| [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) | conversazioni scritte da persone | Apache-2.0 |
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset) | risposte scritte da persone | Apache-2.0 |
| [mC4](https://huggingface.co/datasets/allenai/c4), 2020 | pagine web italiane di prima di ChatGPT | ODC-BY |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | voci di enciclopedia | CC BY-SA |
| [tagengo-gpt4](https://huggingface.co/datasets/lightblue/tagengo-gpt4) | risposte di GPT-4 | Apache-2.0 |
| [capybara-claude-ita](https://huggingface.co/datasets/efederici/capybara-claude-15k-ita) | risposte di Claude 3 Opus | MIT |
| generati da noi | voci e articoli sugli stessi titoli e incipit dei testi umani | |

Lo script `addestramento/dati.py` scarica le fonti da Hugging Face e assembla
il corpus, dividendo addestramento e prova per fonte. In questo modo due testi
dello stesso articolo non finiscono uno da una parte e uno dall'altra.
DeSegMa-IT e CHIC si scaricano a mano dalle loro pagine e vanno messi in
`dati/desegma/` e in `dati/chic.zip`.

```bash
uv pip install -e '.[addestramento]'
cd addestramento
python dati.py scarica ../dati
python dati.py assembla ../dati
python estrai.py ../dati/corpus.jsonl ../dati/misure.parquet
python addestra.py ../dati/misure.parquet ../src/rilevatore_ai/modello.json ../benchmark/rapporto.json
```

Il modello che esce è un file JSON di poche righe (medie, scale e pesi), e
per usarlo non serve scikit-learn.

## Quello che non fa

Non ti dice chi ha scritto un testo. Ti dice quanto il testo somiglia a quelli
generati che ha visto, e dove guardare. Un testo scritto da una persona e
ripulito da un modello, o generato e poi riscritto a mano, sta in mezzo, e il
rilevatore lo mette in «incerto».

Funziona solo sull'italiano. Su un testo in un'altra lingua si rifiuta di
rispondere.

## Citare

```bibtex
@misc{boggia2026epanorthosis,
  title  = {Artificial Epanorthosis: Why large language models overuse a classical rhetorical figure, and how to mitigate it},
  author = {Boggia, Federico},
  year   = {2026},
  eprint = {2607.21498},
  archivePrefix = {arXiv}
}
```

## Licenza

MIT, per il codice e per il modello in `src/rilevatore_ai/modello.json`. I due
Qwen2.5-0.5B che il rilevatore scarica sono Apache-2.0.
