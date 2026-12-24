#!/bin/bash
# Download the pinned Llama-3.2-1B-Instruct benchmark GGUF and verify it.
#
# Usage: ./scripts/download_q4k_model.sh [q4_k_m|q8_0]
#   q4_k_m  (default) 808 MB, Q4_K with Q6_K embedding/output and part of the layers
#   q8_0    1.32 GB, the same model for comparison

set -e

MODEL_DIR="${MODEL_DIR:-models}"
REPO="https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
REVISION="067b946cf014b7c697f3654f621d577a3e3afd1c"

case "${1:-q4_k_m}" in
    q4_k_m)
        REMOTE="Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        SHA256="6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83"
        ;;
    q8_0)
        REMOTE="Llama-3.2-1B-Instruct-Q8_0.gguf"
        SHA256="432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3"
        ;;
    *)
        echo "Usage: $0 [q4_k_m|q8_0]" >&2
        exit 2
        ;;
esac
FILE="$MODEL_DIR/$(echo "$REMOTE" | tr '[:upper:]' '[:lower:]')"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

mkdir -p "$MODEL_DIR"

if [ ! -f "$FILE" ]; then
    echo "Downloading $REMOTE..."
    curl -fL "$REPO/resolve/$REVISION/$REMOTE" -o "$FILE.part" --progress-bar
    if [ "$(sha256 "$FILE.part")" != "$SHA256" ]; then
        echo "Checksum mismatch: $FILE.part was not installed" >&2
        exit 1
    fi
    mv "$FILE.part" "$FILE"
elif [ "$(sha256 "$FILE")" != "$SHA256" ]; then
    echo "$FILE exists but is not the pinned file; move it away to download again" >&2
    exit 1
fi
echo "$FILE is ready (SHA-256 verified)"
