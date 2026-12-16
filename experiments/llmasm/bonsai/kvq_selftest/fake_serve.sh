#!/bin/bash
# bonsai_serve stand-in for kv8_eval.py's self-test (argv: MODEL CUBIN CTX, ignored)
exec python3 "$(dirname "$0")/fake_kvq_engine.py"
