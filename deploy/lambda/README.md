# Serverless backend (AWS Lambda, ap-southeast-7 / Bangkok)

The desktop app can send audio to this instead of running the model locally
(menu → **Serverless (AWS Lambda)**).

## Set it up in your own AWS account

For yourself or your team, one command. It needs the AWS CLI (logged in), Docker with
buildx, curl, unzip and python3:

```sh
./deploy/lambda/setup.sh                                    # name poodpim-asr, Bangkok
NAME=myteam-asr REGION=ap-southeast-1 ./deploy/lambda/setup.sh
```

It downloads OpenThai2.1 ASR Edge from Hugging Face (iApp's files at the revision the app pins,
checked against their SHA-256) into a private S3 bucket, builds and pushes
the image, creates the IAM role, Lambda function, logs and HTTP API, wakes it once, and
prints the **API URL** and **API key**. Put both in PoodPim (menu → Server URL & API key…)
and share them only with your team. It is safe to re-run: existing pieces are reused and
the key is kept. At most 3 requests run at once (`MAX_CONCURRENCY`, a cap on the bill if
the key leaks).

```sh
NAME=myteam-asr REGION=ap-southeast-1 ./deploy/lambda/deploy.sh     # update the code later
# (a deployment made for OpenThai2.0 is moved to OpenThai2.1 on the way: model, role, setting)
NAME=myteam-asr REGION=ap-southeast-1 ./deploy/lambda/teardown.sh   # remove everything
```

### Moving a deployment from OpenThai2.0 to OpenThai2.1

deploy.sh (or setup.sh run again) moves a function made for OpenThai2.0 in this order: it
uploads the 2.1 model under `openthai21-edge/`, lets the role read it (a second policy,
`model-read-openthai21`, so the old one still works), puts in the new code, then points the
function at the new model. Between the last two steps, about a minute, an instance can start
with the new code and the 2.0 model, which that code can't load, so requests may fail. Deploy
when nobody is dictating.

```
app ──HTTPS──▶ API Gateway HTTP API ──▶ Lambda <name> (arm64, 4 GB, container image)
                (throttled 5 rps, burst 10)        │ cold start: s5cmd pulls the model (141 MB)
                                                   ▼ from S3 into /tmp (~11 s), loads it (~2 s)
                                             S3 <name>-models-<account>-<region>/openthai21-edge/
```

Lambda Function URLs are not available in ap-southeast-7 yet, hence API Gateway
(HTTP API, ~$1 per million requests; its integration timeout is 30 s).

## Endpoints

All need header `x-api-key` (the Lambda's `POODPIM_API_KEY` env var; the app keeps the
same key in its config file, mode 600).

| | |
|---|---|
| `POST /warm` | load the model if this instance is cold → `{"load_ms": n}` |
| `POST /transcribe?mixed=1` | body: WAV ≤ 120 s → `{"text", "audio_s", "ms"}` (413 if longer) |

The app sends ≤ 25 s segments cut at pauses (see [docs/how-it-works.md](../../docs/how-it-works.md#long-dictation)), so requests stay far
below Lambda's 6 MB payload limit and API Gateway's 30 s timeout.

The app calls `/warm` when the talk key goes down (so a cold start overlaps with
speaking) and waits for it before sending audio: one Lambda instance serves one
request at a time, so sending in parallel would start a second cold instance.

## The model's licence

The server runs OpenThai2.1 ASR Edge under the OpenThai Community License 1.0. Under its §4.5,
a server run for one organisation is that organisation's use, so an organisation earning more
than USD 10 million a year needs iApp's Enterprise License (sale@iapp.co.th) to run it.

## Measured with OpenThai2.0 (2026-11-15, from Bangkok; not yet measured with 2.1)

| | |
|---|---|
| cold start (`/warm`) | 13.6 s (S3 fetch 11.3 s, load + warm-up 1.7 s) |
| 6 s sentence, warm | ~0.9 s round trip (Lambda 0.63 s) |
| 32 s recording, warm | ~3.8 s |

With the int8 decoder (2026-11-21, 1.0.5, the app's vocabulary on, 10 test clips of 5-10 s):
each clip took 0.74-1.43 s round trip instead of 1.27-2.37 s with the fp32 decoder (12.1 s
instead of 20.8 s for all ten). Cold start: 16.5 s (one try; 13.9 s just before with fp32).
| memory used | ~2.1 GB of 4 GB |

With OpenThai2.0 the fp32 model (2.5 GB) took 32 s to fetch from S3, so the server used int8. OpenThai2.1's fp32 model is 141 MB, so the server uses the same fp32 files as the app.

## Resources made by setup.sh (all tagged `Project=<name>`)

| Resource | Name |
|---|---|
| Lambda | `<name>` (arm64, 4096 MB, timeout 120 s, /tmp 2048 MB), env `POODPIM_API_KEY`, `POODPIM_MODEL_S3` |
| ECR repo | `<name>` (lifecycle: keep last 2 images) |
| S3 bucket | `<name>-models-<account>-<region>`, prefix `openthai21-edge/` (private) |
| IAM role | `<name>-lambda-role` (basic logs + read that S3 prefix; `model-read-openthai21` on roles that were there before setup.sh ran) |
| API Gateway | HTTP API `<name>`, `$default` route/stage, throttled 5 rps, burst 10 |
| Logs | `/aws/lambda/<name>`, 14-day retention |

## Rotate the API key

Generate a new key, put it in the function's `POODPIM_API_KEY` with
`aws lambda update-function-configuration … --environment …` (keep `POODPIM_MODEL_S3`),
and in the app (menu → Server URL & API key…, or `echo NEWKEY | poodpim server <url>`).

## The original deployment (thocr-asr)

The app was first called thocr, and the first deployment was built by hand before
setup.sh existed. Its resources keep that name: renaming them means recreating them,
which would change the server URL that every installed app points to. Its function uses
`THOCR_API_KEY` / `THOCR_MODEL_S3` (the code reads `POODPIM_*` first and falls back to
`THOCR_*`), its bucket is `thocr-models-<account>-ap-southeast-7` and its role is
`thocr-lambda-role`, so teardown.sh does not fit it. Update its code with
`NAME=thocr-asr ./deploy/lambda/deploy.sh`; remove it by hand:

```sh
R=ap-southeast-7
API=$(aws apigatewayv2 get-apis --region $R --query "Items[?Name=='thocr-asr'].ApiId" --output text)
aws apigatewayv2 delete-api --region $R --api-id $API
aws lambda delete-function --region $R --function-name thocr-asr
aws ecr delete-repository --region $R --repository-name thocr-asr --force
B=thocr-models-$(aws sts get-caller-identity --query Account --output text)-$R
aws s3 rb s3://$B --force --region $R
aws iam delete-role-policy --role-name thocr-lambda-role --policy-name thocr-model-read
aws iam delete-role-policy --role-name thocr-lambda-role --policy-name model-read-openthai21   # once moved to 2.1
aws iam detach-role-policy --role-name thocr-lambda-role --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
aws iam delete-role --role-name thocr-lambda-role
aws logs delete-log-group --region $R --log-group-name /aws/lambda/thocr-asr
```

## Local test (no AWS)

```sh
docker buildx build --platform linux/arm64 --provenance=false --load -f deploy/lambda/Dockerfile -t thocr-asr:dev .
./deploy/lambda/upload-model.sh --fetch-only     # the model into target/hf-model/openthai21-edge
docker run --rm -p 9000:8080 -e POODPIM_API_KEY=test -e POODPIM_MODEL_DIR=/model \
  -v "$PWD/target/hf-model/openthai21-edge:/model:ro" thocr-asr:dev
python3 deploy/lambda/invoke_local.py test warm
python3 deploy/lambda/invoke_local.py test transcribe tests/audio/th1.wav
```
