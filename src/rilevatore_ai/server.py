"""server.py: il rilevatore come servizio HTTP.

    rilevatore-server --porta 8047

  POST /process  {testo, completo?, genere?}
    -> {status: "success", probabilita, fascia, parole, famiglie[], segnali[],
        frasi[], evidenziati[], epanortosi{}, misure{}, versione, tempo}
    -> {status: "error", reason, message}   (sempre HTTP 200: è colpa del testo,
                                            non va ritentato)
  POST /stile    {testo, genere?}   solo le spie, senza modello
  GET  /health
  GET  /metrics  (se c'è prometheus-client)

È lo stesso servizio che gira dietro binatomy.com/rilevatore-ai. Il testo non
si salva da nessuna parte e non finisce nei log.
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
from typing import Dict, Optional

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import __version__, analisi

logger = logging.getLogger(__name__)

app = FastAPI(title="Rilevatore AI", version=__version__,
              description="Rilevatore di testo generato per l'italiano")

try:
    from prometheus_client import Counter, Histogram, generate_latest

    richieste = Counter("tool_requests_total", "Total requests", ["status"])
    durata = Histogram("tool_processing_seconds", "Processing time")
except ImportError:  # le metriche sono facoltative
    richieste = durata = generate_latest = None


def _conta(status: str) -> None:
    if richieste is not None:
        richieste.labels(status=status).inc()


class Richiesta(BaseModel):
    testo: str
    completo: bool = False
    genere: Optional[str] = None


def _errore(e: analisi.TestoRifiutato) -> JSONResponse:
    _conta(e.motivo)
    return JSONResponse({"status": "error", "reason": e.motivo, "message": str(e)})


@app.on_event("startup")
def _scalda() -> None:
    """Carica i modelli in un filo a parte: il controllo di salute risponde
    subito, e il primo utente non aspetta il caricamento."""
    if os.getenv("RILEVATORE_SCALDA", "1") != "0":
        threading.Thread(target=analisi.scalda, daemon=True).start()


@app.get("/health")
async def health() -> Dict:
    return {"status": "healthy", "service": "rilevatore-ai", "version": __version__,
            "modello": analisi.MODELLO["versione"], "lm_caricato": analisi._lm is not None}


@app.get("/metrics")
async def metrics():
    if generate_latest is None:
        return Response("prometheus-client non installato\n", media_type="text/plain", status_code=404)
    return Response(generate_latest(), media_type="text/plain")


@app.post("/stile")
def stile(req: Richiesta) -> JSONResponse:
    try:
        r = analisi.stile(req.testo, req.genere)
    except analisi.TestoRifiutato as e:
        return _errore(e)
    _conta("stile")
    return JSONResponse({"status": "success", **r})


@app.post("/process")
def process(req: Richiesta) -> JSONResponse:
    try:
        r = analisi.analizza(req.testo, req.genere, req.completo)
    except analisi.TestoRifiutato as e:
        return _errore(e)
    except Exception as e:  # noqa: BLE001
        logger.error("rilevatore: errore inatteso %s", type(e).__name__)
        _conta("error")
        return JSONResponse({"status": "error", "reason": "interno",
                             "message": "Errore interno del rilevatore."}, status_code=500)
    _conta("success")
    if durata is not None:
        durata.observe(r["tempo"])
    logger.info("analizzate %d parole in %.1fs, p=%.2f", r["parole"], r["tempo"], r["probabilita"])
    return JSONResponse({"status": "success", **r})


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(prog="rilevatore-server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--porta", type=int, default=8047)
    a = ap.parse_args()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    uvicorn.run(app, host=a.host, port=a.porta)


if __name__ == "__main__":
    main()
