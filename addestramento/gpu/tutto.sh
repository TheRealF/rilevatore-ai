#!/usr/bin/env bash
#
# La v4 del Rilevatore AI su una GPU in affitto (H100), dall'inizio alla fine.
#
#   /workspace/rilevatore/addestramento/gpu/tutto.sh
#
# Si aspetta il repository in /workspace/rilevatore e, se ci sono, i due
# benchmark che non stanno su Hugging Face in /workspace/dati (desegma/ e
# chic.zip, vedi il README). Tutto il resto lo scarica e lo genera qui. Lascia
# in /workspace i modelli e i rapporti, e alla fine scrive /workspace/FATTO.
#
# Ogni passo riprende da dove era arrivato: se il pod si ferma, si rilancia.
set -uo pipefail

A=/workspace/rilevatore/addestramento
D=/workspace/dati
export HF_HOME=/workspace/hf
export PYTHONUNBUFFERED=1
cd "$A"

passo() { echo; echo "=== $(date +%H:%M:%S) $*"; }

passo "preparazione"
python -c "import vllm, rilevatore_ai" 2>/dev/null || pip install -q -e "/workspace/rilevatore[addestramento]" vllm

passo "fonti da Hugging Face e benchmark"
[ -s "$D/umani.jsonl" ] || python dati.py scarica "$D"

passo "notizie umane: 40 frammenti di mC4, fino a 400 per testata"
NOTIZIE_FRAMMENTI=40 NOTIZIE_PER_TESTATA=400 NOTIZIE_QUANTE=16000 python dati.py notizie "$D"

passo "generazione: otto modelli, uno per processo"
for m in qwen3-4b-2507 qwen3-14b gpt-oss-20b mistral-nemo-12b gemma-3-12b llama-3.1-8b mistral-small-3.2-24b phi-4; do
  python gpu/genera_vllm.py "$D" "$m" || echo "[!] $m non è andato: si continua con gli altri"
done
wc -l "$D/notizie_generate.jsonl"

passo "generazione: voci, testi web, temi e post sugli stessi titoli dei testi umani"
for m in qwen3-4b-2507 qwen3-14b gpt-oss-20b mistral-nemo-12b gemma-3-12b llama-3.1-8b mistral-small-3.2-24b phi-4; do
  python gpu/genera_generi_vllm.py "$D" "$m" || echo "[!] $m non è andato: si continua con gli altri"
done
wc -l "$D/generati_locali.jsonl"

passo "filtro di perplessità, come DeSegMa"
python gpu/perplessita.py "$D"

passo "corpus, con il test di DeSegMa intero"
BENCH_DESEGMA_TUTTO=1 python dati.py assembla "$D"

passo "misure del modello linguistico"
python estrai.py "$D/corpus.jsonl" "$D/misure.parquet" --dispositivo cuda --ogni 2000

passo "encoder: XLM-R-large"
ENCODER_BASE=FacebookAI/xlm-roberta-large ENCODER_LOTTO=32 ENCODER_LR=1e-5 python encoder.py addestra "$D" /workspace/enc-xlmr

passo "encoder: ModernBERT-large"
ENCODER_BASE=answerdotai/ModernBERT-large ENCODER_LOTTO=32 ENCODER_LR=2e-5 python encoder.py addestra "$D" /workspace/enc-modernbert

for e in xlmr modernbert; do
  passo "classificatore finale con $e"
  python addestra.py "$D/misure.parquet" "/workspace/modello-$e.json" "/workspace/rapporto-$e.json" \
    --versione "2026-11-03-v4-$e" --encoder "/workspace/enc-$e/punteggi.parquet" --pagina "/workspace/bench-$e.json"
  python -c "
import json; r=json.load(open('/workspace/rapporto-$e.json'))
print('val', r['val']['auroc'], 'soglie', r['soglie'])
for k,v in r['benchmark'].items(): print(' ', k, {x: v[x] for x in ('n','auroc','accuratezza_0_5','falsi_positivi','generati_presi')})"
done

passo "fine"
touch /workspace/FATTO
