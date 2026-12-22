MODEL_PATH="${1:?Usage: bash Scripts/eval_toolhop.sh MODEL_PATH OUT_DIR}"
OUT_DIR="${2:?Usage: bash Scripts/eval_toolhop.sh MODEL_PATH OUT_DIR}"
export PYTHONPATH="Code${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$OUT_DIR"

for scenario in Direct Mandatory Free; do
    python3 Code/evaluation/evaluation_toolhop.py \
        --scenario "$scenario" \
        --series qwen25 \
        --model-path "$MODEL_PATH" \
        --input-file Data/ToolHop.json \
        --output-file "$OUT_DIR/$scenario.jsonl" \
        --enable-thinking
done
