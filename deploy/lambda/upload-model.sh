#!/bin/sh
# Puts OpenThai2.1 ASR Edge in S3, where the Lambda downloads it on a cold start: iApp's files
# at the revision the app pins (src/model.rs), each checked against its SHA-256 first. Does
# nothing if the model is already there. setup.sh and deploy.sh run it.
#   ./deploy/lambda/upload-model.sh s3://bucket/openthai21-edge/ [region]
#   ./deploy/lambda/upload-model.sh --fetch-only    only download to target/hf-model/openthai21-edge
set -eu
cd "$(dirname "$0")/../.."

HF=https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/783ff111a86527de0997a4ab9293a4b5fec84096
M=target/hf-model/openthai21-edge
# name in the model folder, path in the repo, SHA-256 (as in src/model.rs)
FILES="encoder.onnx onnx/encoder.onnx 8a0ea0e3d1b840b69cbc2feeabbf00e11a7c15ca9acc5928b88788cdaa7917e1
decoder_joint.onnx onnx/decoder_joint.onnx e6639872668e2707c9af28f59abca759940e5b5d308972df3fa077d25456c9e2
tokenizer.model onnx/tokenizer.model c822212df292d1f21ed12733a45e5c6dc646e9cb566026f88f47ec7827b6f3a6
meta.json onnx/meta.json 22a041ce7206149c640053c78f77f450bf4eea01fe0b26c244e3e8d884fa143c
LICENSE LICENSE ca77173c071044fa3b827c105e55da74207a28c4ff393795a1e5a908ee993462
NOTICE NOTICE 259104b007d67cde08eba9b3a18472202083025eb6947d23f5f6f4c00d38d0b8"

sha() { python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }

if [ "${1:-}" != --fetch-only ]; then
  S3=${1%/}
  REGION=${2:-ap-southeast-7}
  # NOTICE goes up last: if it is there, the rest is too.
  if aws s3 ls --region "$REGION" "$S3/NOTICE" >/dev/null 2>&1; then
    echo "model already in $S3/"
    exit 0
  fi
fi
mkdir -p "$M"
echo "$FILES" | while read -r name path sum; do
  if [ ! -f "$M/$name" ] || [ "$(sha "$M/$name")" != "$sum" ]; then
    curl -fL --progress-bar -o "$M/$name" "$HF/$path"
  fi
  [ "$(sha "$M/$name")" = "$sum" ] || { echo "$name: SHA-256 does not match the pinned revision" >&2; exit 1; }
done
if [ "${1:-}" = --fetch-only ]; then
  echo "model in $M"
  exit 0
fi
for name in encoder.onnx decoder_joint.onnx tokenizer.model meta.json LICENSE NOTICE; do
  aws s3 cp --region "$REGION" --only-show-errors "$M/$name" "$S3/$name"
done
echo "uploaded the model to $S3/"
