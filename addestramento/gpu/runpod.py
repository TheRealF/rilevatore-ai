"""runpod.py — accende, guarda e spegne la GPU in affitto per la v4.

    python runpod.py crea      # un pod H100 (o A100 80 GB se non ce ne sono)
    python runpod.py stato     # indirizzo e porta SSH
    python runpod.py spegni    # lo cancella: da lì non costa più niente

La chiave API sta in ~/.config/runpod/chiave (la salva Federico, non passa
dalla chat); l'id del pod acceso in ~/.config/runpod/pod-rilevatore. Si entra
con la chiave SSH del Mac (~/.ssh/id_ed25519.pub), che il pod riceve in
PUBLIC_KEY all'avvio.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

API = "https://rest.runpod.io/v1"
CARTELLA = Path.home() / ".config" / "runpod"
GPU = ["NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL", "NVIDIA H100 PCIe", "NVIDIA A100-SXM4-80GB", "NVIDIA A100 80GB PCIe"]
IMMAGINE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"


def chiama(metodo: str, percorso: str, corpo: dict | None = None) -> dict:
    chiave = (CARTELLA / "chiave").read_text().strip()
    req = urllib.request.Request(API + percorso, method=metodo, data=json.dumps(corpo).encode() if corpo else None,
                                 headers={"Authorization": f"Bearer {chiave}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        testo = r.read().decode()
    return json.loads(testo) if testo else {}


def crea() -> None:
    pubblica = (Path.home() / ".ssh" / "id_ed25519.pub").read_text().strip()
    pod = chiama("POST", "/pods", {
        "name": "rilevatore-v4",
        "imageName": IMMAGINE,
        "gpuTypeIds": GPU,
        "gpuTypePriority": "custom",
        "gpuCount": 1,
        "cloudType": "SECURE",
        "containerDiskInGb": 250,
        "volumeInGb": 0,
        "ports": ["22/tcp"],
        "supportPublicIp": True,
        "env": {"PUBLIC_KEY": pubblica},
    })
    (CARTELLA / "pod-rilevatore").write_text(pod["id"])
    print("pod", pod["id"], pod.get("machine", {}).get("gpuTypeId") or "", pod.get("costPerHr", ""), "$/h")


def stato() -> None:
    pod = chiama("GET", "/pods/" + (CARTELLA / "pod-rilevatore").read_text().strip())
    print(json.dumps({k: pod.get(k) for k in ("id", "desiredStatus", "publicIp", "portMappings", "costPerHr")}))


def spegni() -> None:
    p = CARTELLA / "pod-rilevatore"
    chiama("DELETE", "/pods/" + p.read_text().strip())
    p.unlink()
    print("pod cancellato")


if __name__ == "__main__":
    {"crea": crea, "stato": stato, "spegni": spegni}[sys.argv[1]]()
