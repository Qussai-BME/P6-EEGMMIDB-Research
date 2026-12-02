#!/usr/bin/env bash
set -euo pipefail
: "${MYOSIM_DIR:?Set MYOSIM_DIR to the pinned MyoSim checkout}"
: "${EEGMMIDB_DIR:?Set EEGMMIDB_DIR to your local EEGMMIDB files directory}"
: "${C2_OUT:?Set C2_OUT to a NEW pilot output directory}"

python p6/c2_episode/scripts/run_preflight.py --profile smoke --output-dir "$C2_OUT"
python p6/c2_episode/scripts/run_wp5.py --data-dir "$EEGMMIDB_DIR" --output-dir "$C2_OUT" --subjects S001-S010 --allow-smoke-preflight --decode-only
python scripts/validate_wp5_outputs.py --run-dir "$C2_OUT" --allow-partial
python p6/c2_episode/scripts/run_wp5.py --data-dir "$EEGMMIDB_DIR" --output-dir "$C2_OUT" --subjects S001-S010 --allow-smoke-preflight --max-new-episodes 20
python scripts/validate_wp5_outputs.py --run-dir "$C2_OUT" --allow-partial
