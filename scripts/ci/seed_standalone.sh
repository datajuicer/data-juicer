#!/usr/bin/env bash
# Seed a fresh standalone volume. DJ reads existing models via DATA_JUICER_EXTERNAL_MODELS_HOME.
set -euo pipefail
seed=$1
data=$2
mkdir -p "$data"/{huggingface/hub,torch,nltk,EasyOCR,u2net,dj/models}
shopt -s nullglob
for model in "$seed"/huggingface/hub/models--*; do
    dest="$data/huggingface/hub/${model##*/}"
    mkdir -p "$dest"
    # Keep directories writable for new revisions. Only share immutable content.
    for part in blobs snapshots; do
        if [[ -d "$model/$part" ]]; then
            cp -as "$model/$part" "$dest/"
        fi
    done
    if [[ -d "$model/refs" ]]; then
        cp -RL "$model/refs" "$dest/"
        chmod -R u+rwX "$dest/refs"
    fi
done
if [[ -d "$seed/nltk" ]]; then cp -a "$seed/nltk/." "$data/nltk/"; fi
for cache in torch EasyOCR u2net; do
    if [[ -d "$seed/$cache" ]]; then cp -as "$seed/$cache/." "$data/$cache/"; fi
done
