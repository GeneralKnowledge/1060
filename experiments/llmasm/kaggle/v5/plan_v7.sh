#!/bin/bash
# entry for ./run_kaggle.sh v7: wide tensor-core passes + 16 GB autotune (bundle_v5.sh PLAN=v7)
PLAN=v7 exec bash "$(dirname "$0")/bundle_v5.sh"
