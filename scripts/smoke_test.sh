#!/bin/sh
# Проверка живого сервиса: здоровье, описание, верный и неверный запрос.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
BASE="${1:-http://127.0.0.1:8000}"

echo "health"
curl -fsS "$BASE/health"
echo
echo "docs"
curl -fsS -o /dev/null -w "docs %{http_code}\n" "$BASE/docs"
echo "predict"
curl -fsS -X POST "$BASE/predict" \
  -H "content-type: application/json" \
  --data-binary @"$ROOT/fixtures/predict_ok.json"
echo
code=$(curl -s -o /tmp/tgml_bad.json -w "%{http_code}" -X POST "$BASE/predict" \
  -H "content-type: application/json" \
  -d '{"polygon":{"type":"Point","coordinates":[37.6,55.75]}}')
echo "bad ${code}"
test "$code" = "400"
echo "smoke ok"
