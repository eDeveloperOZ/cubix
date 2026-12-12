#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/setup.sh
exec cubix studio "$@"
