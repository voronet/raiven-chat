#!/usr/bin/env bash
# First run: ADMIN_USER=anton ADMIN_PASS=whatever ./run.sh
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
exec .venv/bin/uvicorn server:app --host 0.0.0.0 --port 8080
