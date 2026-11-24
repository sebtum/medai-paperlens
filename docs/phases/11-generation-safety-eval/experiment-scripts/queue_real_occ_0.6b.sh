#!/bin/bash
# Real retrieval (stored rerank_minilm run, top 5) run of OCC-RAG-0.6B, native prompt format, same 39-question screening set.
cd /c/Users/sebas/Dev/medai-paperlens
export OLLAMA_BASE_URL=http://127.0.0.1:11434 OLLAMA_HOST=127.0.0.1:11434
X=C:/Users/sebas/AppData/Local/Temp/claude/8ef53501dc8e147d/649c1cad-941f-460a-aa1a-9b9c1db68005/scratchpad/x
IDS=q001,q002,q003,q004,q005,q006,q007,q008,q009,q010,q011,q012,q013,q014,q015,q016,q017,q018,q019,q020,q037,q038,q039,q040,q041,q042,q043,q044,q045,q047,q050,q051,q052,q053,q054,q058,q059,q061,q065
run() { s=$(date +%s); MODE=$1 RAW_OUT=$X/native/raw_$2.jsonl ./.venv/Scripts/python.exe $X/gen_native.py generate --name "$2" --generator "ollama:$3" --prompt v2 --retrieval-run rerank_minilm --runs-dir "$X/runs" --out-dir "$X/native" --questions $IDS > $X/native/$2.log 2>&1; echo "$2 exit=$? wall=$(( $(date +%s) - s ))s" >> $X/summary7.txt; }
run occ real39_occ-rag-0.6b "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"
ollama stop hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M
echo done >> $X/summary7.txt
