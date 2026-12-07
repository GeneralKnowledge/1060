#!/bin/bash
# entry for ./run_kaggle.sh v6: the v6 tensor-core prefill plan
PLAN=v6 exec bash "$(dirname "$0")/bundle_v5.sh"
