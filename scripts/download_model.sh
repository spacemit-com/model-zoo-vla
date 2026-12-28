#!/usr/bin/env bash
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

cache="${VLA_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/models/vla}"

usage() {
    echo "Usage: $0 MODEL"
    echo "  SmolVLA-Base  SmolVLA-LIBERO  SmolVLA-SO101"
    echo "  Pi0-LIBERO    MolmoAct2-LIBERO"
    echo "  GR00T-N1.5-RoboCasa-GR1  GR00T-N1.7-LocoManiLab-G1  GR00T-N1.7-LIBERO"
    echo "Model cache (VLA_CACHE_DIR): $cache"
}

die() { echo "$*" >&2; exit 1; }

[[ $# == 1 ]] || { usage >&2; exit 2; }
case "$1" in
    -h|--help) usage; exit 0 ;;
    SmolVLA-Base)             folder=smolvla_base ;;
    SmolVLA-LIBERO)           folder=smolvla_libero ;;
    SmolVLA-SO101)            folder=smolvla_so101 ;;
    Pi0-LIBERO)               folder=pi0_libero ;;
    MolmoAct2-LIBERO)         folder=molmoact2_libero ;;
    GR00T-N1.5-RoboCasa-GR1)  folder=gr00t_n15_robocasa_gr1 ;;
    GR00T-N1.7-LocoManiLab-G1) folder=gr00t_n17 ;;
    GR00T-N1.7-LIBERO)        folder=gr00t_n17_libero ;;
    *) usage >&2; exit 2 ;;
esac

[[ "$cache" == /* ]] || die "Use an absolute path for VLA_CACHE_DIR"
dest="$cache/$folder"
[[ ! -e "$dest" && ! -L "$dest" ]] || die "Not overwriting $dest"
mkdir -p -- "$cache"
tmp=$(mktemp -d -- "$cache/.download.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

url="https://archive.spacemit.com/spacemit-ai/model_zoo/vla/$1-GGUF.tar.gz"
echo "Downloading $1 to $dest"
checksum=$(curl -fsSL --retry 2 "$url.md5")
checksum=${checksum%%[[:space:]]*}
[[ "$checksum" =~ ^[0-9a-fA-F]{32}$ ]] || die "Invalid MD5 for $1"
curl -fL --retry 2 -o "$tmp/model.tar.gz" "$url"
printf '%s  %s\n' "$checksum" "$tmp/model.tar.gz" | md5sum -c -

# Extract only the requested pair and publish it together on the same filesystem.
tar -xzf "$tmp/model.tar.gz" -C "$tmp" -- "$folder/model.gguf" "$folder/mmproj.gguf"
for file in "$tmp/$folder/"{model,mmproj}.gguf; do
    [[ -f "$file" && ! -L "$file" && "$(head -c 4 "$file")" == GGUF ]] || die "Invalid GGUF: $file"
done
mv -Tn -- "$tmp/$folder" "$dest"
[[ ! -e "$tmp/$folder" ]] || die "Not overwriting $dest"
echo "Installed $dest"
