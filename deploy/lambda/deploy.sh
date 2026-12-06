#!/bin/sh
# Rebuild the Lambda image and roll it out to an existing function made by setup.sh.
#   NAME=poodpim-asr REGION=ap-southeast-7 ./deploy/lambda/deploy.sh
# (The original deployment is named thocr-asr: NAME=thocr-asr ./deploy/lambda/deploy.sh)
# A function still set up for OpenThai2.0 is moved to OpenThai2.1 on the way:
#   - the model goes into the same bucket, under openthai21-edge/;
#   - the function's role is allowed to read it;
#   - the function is pointed at it once the new code is in place.
set -eu
cd "$(dirname "$0")/../.."

REGION=${REGION:-ap-southeast-7}
NAME=${NAME:-${FUNCTION:-poodpim-asr}}
PREFIX=openthai21-edge
ACCT=$(aws sts get-caller-identity --query Account --output text)
REG=$ACCT.dkr.ecr.$REGION.amazonaws.com
TAG=v$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)-$(date +%Y%m%d%H%M%S)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
umask 077

MODEL_S3=$(aws lambda get-function-configuration --region "$REGION" --function-name "$NAME" \
  --query 'Environment.Variables.POODPIM_MODEL_S3 || Environment.Variables.THOCR_MODEL_S3' --output text)
NEW_S3=
case $MODEL_S3 in
  None | "" | */$PREFIX/) ;;
  s3://*)
    BUCKET=$(printf '%s' "$MODEL_S3" | sed 's#^s3://\([^/]*\).*#\1#')
    NEW_S3=s3://$BUCKET/$PREFIX/
    ./deploy/lambda/upload-model.sh "$NEW_S3" "$REGION"
    ROLE=$(aws lambda get-function-configuration --region "$REGION" --function-name "$NAME" --query Role --output text | sed 's#.*/##')
    aws iam put-role-policy --role-name "$ROLE" --policy-name model-read-openthai21 --policy-document \
      "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"s3:GetObject\",\"Resource\":\"arn:aws:s3:::$BUCKET/$PREFIX/*\"},{\"Effect\":\"Allow\",\"Action\":\"s3:ListBucket\",\"Resource\":\"arn:aws:s3:::$BUCKET\",\"Condition\":{\"StringLike\":{\"s3:prefix\":[\"$PREFIX/*\"]}}}]}"
    ;;
esac

docker buildx build --platform linux/arm64 --provenance=false --load -f deploy/lambda/Dockerfile -t "$NAME:build" .
# Fetch first: in a pipe, sh would hide an aws failure behind a vague docker error.
ECR_PASS=$(aws ecr get-login-password --region "$REGION")
printf '%s' "$ECR_PASS" | docker login --username AWS --password-stdin "$REG" >/dev/null
docker tag "$NAME:build" "$REG/$NAME:$TAG"
docker push --quiet "$REG/$NAME:$TAG" >/dev/null
aws lambda update-function-code --region "$REGION" --function-name "$NAME" --image-uri "$REG/$NAME:$TAG" >/dev/null
aws lambda wait function-updated-v2 --region "$REGION" --function-name "$NAME"

if [ -n "$NEW_S3" ]; then
  aws lambda get-function-configuration --region "$REGION" --function-name "$NAME" \
    --query 'Environment.Variables' --output json > "$TMP/env.json"
  python3 - "$TMP/env.json" "$NEW_S3" > "$TMP/env-new.json" <<'PY'
import json, sys
v = json.load(open(sys.argv[1])) or {}
v["POODPIM_MODEL_S3"] = sys.argv[2]
print(json.dumps({"Variables": v}))
PY
  aws lambda update-function-configuration --region "$REGION" --function-name "$NAME" \
    --description "PoodPim Thai dictation: OpenThai2.1 ASR Edge (ONNX)" \
    --environment "file://$TMP/env-new.json" >/dev/null
  aws lambda wait function-updated-v2 --region "$REGION" --function-name "$NAME"
  echo "moved $NAME to the OpenThai2.1 model in $NEW_S3"
fi
echo "deployed $NAME:$TAG ($REGION)"
