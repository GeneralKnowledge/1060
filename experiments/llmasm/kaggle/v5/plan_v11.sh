#!/bin/bash
# entry for ./run_kaggle.sh v11: CCI gate + split classes on GPU 0, then G0 on both T4s (bundle_v5.sh PLAN=v11)
PLAN=v11 exec bash "$(dirname "$0")/bundle_v5.sh"
