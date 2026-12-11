#!/bin/bash
# Start the web interface on http://127.0.0.1:5000
# Run from the project root:  bash run_app.sh
# Train first if models/model.pkl does not exist:  bash run_train.sh
set -e
cd "$(dirname "$0")"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    ./venv/bin/pip install -r requirements.txt
fi
export NLTK_DATA="$PWD/nltk_data"
./venv/bin/python app.py
