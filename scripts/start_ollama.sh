#!/bin/sh
set -e

# Same defaults as the app (app/llm/factory.py) and docker-compose.yml.
MODEL="${OLLAMA_MODEL:-qwen3:0.6b}"
ANSWER_MODEL="${OLLAMA_ANSWER_MODEL:-hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M}"

ollama serve &
OLLAMA_PID=$!

echo "Waiting for Ollama server..."
until ollama list > /dev/null 2>&1; do
  sleep 2
done

echo "Pulling model: $MODEL"
ollama pull "$MODEL"
if [ "$ANSWER_MODEL" != "$MODEL" ]; then
  echo "Pulling model: $ANSWER_MODEL"
  ollama pull "$ANSWER_MODEL"
fi
echo "Models ready."

wait "$OLLAMA_PID"
