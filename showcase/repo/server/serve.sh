#!/bin/bash
# Start the OpenAI-style server (engine/bonsai/serve.py); all arguments are passed through.
exec python3 "$(cd "$(dirname "$0")/.." && pwd)/engine/bonsai/serve.py" "$@"
