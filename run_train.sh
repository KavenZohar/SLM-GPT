#!/usr/bin/env bash
set -e

WORKING_DIR="output"
TOKENIZER_FILE="${WORKING_DIR}/checkpoint/tokenizer.json"

python3 -m train.token_train --output "$TOKENIZER_FILE"
python3 -m train.pretrain \
    --tokenizer-file "$TOKENIZER_FILE" \
    --epochs 1 \
    --working-dir "$WORKING_DIR"
