#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

download_to() {
    local url="$1"
    local outfile="$2"
    if command -v wget &> /dev/null; then
        wget --tries=10 --timeout=120 --retry-connrefused --waitretry=3 \
            "$url" -O "$outfile" && return 0
    fi
    if command -v curl &> /dev/null; then
        curl -fL --retry 10 --retry-delay 3 --connect-timeout 30 \
            --max-time 0 -o "$outfile" "$url" && return 0
    fi
    echo "Please install wget or curl to download the checkpoints." >&2
    return 1
}

if [ ! -d "pretrained" ]; then
    mkdir pretrained
fi

if [ ! -d "pretrained/sam2" ]; then
    mkdir pretrained/sam2
fi

# Define the URLs for SAM 2.1 checkpoints
SAM2p1_BASE_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824"
sam2p1_hiera_l_url="${SAM2p1_BASE_URL}/sam2.1_hiera_large.pt"
SAM2_OUT="pretrained/sam2/sam2.1_hiera_large.pt"

if [ -s "$SAM2_OUT" ]; then
    echo "Skip: already present $SAM2_OUT"
else
    echo "Downloading sam2.1_hiera_large.pt checkpoint..."
    download_to "$sam2p1_hiera_l_url" "$SAM2_OUT" || {
        echo "Failed to download checkpoint from $sam2p1_hiera_l_url"; exit 1;
    }
fi

if [ ! -d "pretrained/WiLoR" ]; then
    mkdir pretrained/WiLoR
fi

DET_OUT="pretrained/WiLoR/detector.pt"
CKPT_OUT="pretrained/WiLoR/wilor_final.ckpt"
YAML_OUT="pretrained/WiLoR/model_config.yaml"
YAML_PRIMARY="https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/model_config.yaml"
YAML_FALLBACK="https://raw.githubusercontent.com/rolpotamias/WiLoR/main/pretrained_models/model_config.yaml"

if [ -s "$DET_OUT" ]; then
    echo "Skip: already present $DET_OUT"
else
    echo "Downloading detector.pt..."
    download_to \
        "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt" \
        "$DET_OUT" || { echo "Failed to download detector.pt"; exit 1; }
fi

if [ -s "$CKPT_OUT" ]; then
    echo "Skip: already present $CKPT_OUT"
else
    echo "Downloading wilor_final.ckpt..."
    download_to \
        "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt" \
        "$CKPT_OUT" || { echo "Failed to download wilor_final.ckpt"; exit 1; }
fi

if [ -s "$YAML_OUT" ]; then
    echo "Skip: already present $YAML_OUT"
else
    echo "Downloading model_config.yaml (HF mirror; fallback: GitHub raw)..."
    rm -f "${YAML_OUT}.partial"
    for url in "$YAML_PRIMARY" "$YAML_FALLBACK"; do
        echo "Trying: $url"
        if download_to "$url" "${YAML_OUT}.partial" && mv -f "${YAML_OUT}.partial" "$YAML_OUT"; then
            echo "Saved $YAML_OUT"
            break
        fi
        rm -f "${YAML_OUT}.partial"
    done
    if [ ! -s "$YAML_OUT" ]; then
        echo "Failed to download model_config.yaml (tried HF and GitHub)." >&2
        exit 1
    fi
fi

echo "All checkpoints are downloaded successfully."
