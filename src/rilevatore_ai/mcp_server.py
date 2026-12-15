"""mcp_server.py: il rilevatore come server MCP locale, su stdio.

    rilevatore-mcp

Gira sul computer di chi lo usa: il testo non esce mai dalla macchina. Due
strumenti, con gli stessi nomi del connettore online di binatomy.com, così una
skill o un prompt scritti per uno valgono anche per l'altro:

  rilevatore_controlla_stile   le spie di stile, in millisecondi
  rilevatore_analizza          la probabilità che il testo sia generato

All'avvio scarica su disco i due modelli (circa 1 GB, solo la prima volta) in
un filo a parte, senza caricarli: li carica la prima analisi e li toglie dalla
memoria dopo 15 minuti senza analisi (RILEVATORE_LIBERA_DOPO, in secondi). Ogni
sessione del client avvia un server suo, e così dieci sessioni aperte non
tengono dieci copie dei modelli. RILEVATORE_SCALDA=0 spegne il download.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Annotated, Optional

import anyio
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__, analisi

ISTRUZIONI = (
    "Questo server dice quanto un testo in italiano somiglia a un testo generato da un modello "
    "linguistico, e quali frasi lo fanno sembrare tale. Gira sul computer di chi lo usa.\n\n"
    "Quando scrivi per l'utente un testo in italiano destinato a essere letto da qualcuno (un post, "
    "una mail, un articolo, il testo di una pagina) di almeno 60 parole, controllalo con "
    "rilevatore_analizza prima di consegnarlo e riporta all'utente la percentuale e la fascia. "
    "Se la fascia è «generato» o «incerto», riscrivi le frasi segnalate tra le spie e controlla "
    "di nuovo. Per rivedere le frasi mentre scrivi basta rilevatore_controlla_stile, che è "
    "immediato. Il codice, gli elenchi puntati e i testi in altre lingue non vanno controllati.\n\n"
    "La probabilità è una stima statistica: da sola non dimostra chi ha scritto un testo e non "
    "basta per accusare nessuno."
)

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    mcp = MCPServer("rilevatore-ai", title="Rilevatore AI", instructions=ISTRUZIONI, version=__version__,
                    website_url="https://github.com/TheRealF/rilevatore-ai", log_level="WARNING")
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    mcp = FastMCP("rilevatore-ai", instructions=ISTRUZIONI, log_level="WARNING")

Testo = Annotated[str, Field(description="Il testo da controllare, per intero e così com'è.")]
Genere = Annotated[Optional[str], Field(
    default=None,
    description="Il genere del testo, se lo sai: serve all'Indice di epanortosi, che si legge "
                "contro il tasso umano di quel genere. Uno di: " + ", ".join(analisi.GENERI) + ".")]


def _genere(g: Optional[str]) -> Optional[str]:
    return g if g in analisi.GENERI else None


@mcp.tool(
    name="rilevatore_controlla_stile",
    title="Controlla lo stile di un testo italiano",
    description=(
        "Trova in un testo italiano le spie che i modelli linguistici lasciano più spesso: la "
        "correzione al rialzo (epanortosi, del tipo «non è un corso, è un percorso»), le formule "
        "ricorrenti («rappresenta», «permette di», «fondamentale») e i calchi dall'inglese. Per ogni "
        "spia restituisce il pezzo di testo e il motivo. Calcola l'Indice di epanortosi del paper "
        "«Artificial Epanorthosis» (arXiv:2607.21498) quando il genere è indicato: 1 è il tasso delle "
        "persone che scrivono quel genere. Non usa il modello linguistico e non dà una probabilità: "
        "quella la dà rilevatore_analizza. Una spia da sola non è un errore. Da 20 parole in su."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                openWorldHint=False),
)
def controlla_stile(testo: Testo, genere: Genere = None) -> str:
    try:
        return analisi.in_breve(analisi.stile(testo, _genere(genere)), max_spie=30)
    except analisi.TestoRifiutato as e:
        raise ToolError(str(e)) from None


@mcp.tool(
    name="rilevatore_analizza",
    title="Quanto è generato questo testo italiano",
    description=(
        "Dice quanto è probabile che un testo italiano sia stato generato da un modello linguistico. "
        "Due modelli (Qwen2.5-0.5B base e instruct, coi metodi Binoculars e Fast-DetectGPT) misurano "
        "quanto il testo è prevedibile, e un classificatore unisce quelle misure all'epanortosi, alle "
        "formule e ai calchi dall'inglese. Restituisce la probabilità, la fascia (generato, incerto, "
        "umano) e le spie da rileggere. Gira sul computer dell'utente: la prima volta carica i modelli "
        "e ci mette di più, poi qualche secondo. Da 60 a 20.000 parole; sotto le 150 il risultato "
        "vale meno. La probabilità è una stima: da sola non dimostra chi ha scritto il testo."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                openWorldHint=False),
)
async def analizza(
    testo: Testo,
    genere: Genere = None,
    completo: Annotated[bool, Field(
        default=False,
        description="Sui testi lunghi legge pezzi sparsi su tutto il testo invece del solo inizio. "
                    "Ci mette il doppio.")] = False,
) -> str:
    try:
        r = await anyio.to_thread.run_sync(lambda: analisi.analizza(testo, _genere(genere), completo))
    except analisi.TestoRifiutato as e:
        raise ToolError(str(e)) from None
    return analisi.in_breve(r, max_spie=20)


def main() -> None:
    # Su stdio lo stdout è il canale del protocollo: i log vanno su stderr.
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"), stream=sys.stderr)
    os.environ.setdefault("RILEVATORE_LIBERA_DOPO", "900")
    if os.getenv("RILEVATORE_SCALDA", "1") != "0":
        threading.Thread(target=analisi.scarica_modelli, daemon=True).start()
    mcp.run()


if __name__ == "__main__":
    main()
