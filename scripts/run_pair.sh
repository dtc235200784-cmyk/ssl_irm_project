#!/usr/bin/env bash
# Chạy trọn MỘT CẶP (cùng seed): huấn luyện + đánh giá cho cả hai cách chọn mẫu âm.
#
#   bash scripts/run_pair.sh 0                    # seed 0, kết quả trong runs/
#   bash scripts/run_pair.sh 1 /content/drive/MyDrive/nhom05_runs --amp
#
# Tham số: SEED [THƯ_MỤC_RUNS] [tham số thêm cho step4_train.py, vd. --amp --epochs 100]
# Chạy lại đúng lệnh này nếu bị ngắt: step4_train.py tự chạy tiếp từ checkpoint.
set -euo pipefail
SEED="${1:-0}"
RUNS="${2:-runs}"
shift $(( $# >= 2 ? 2 : $# ))

for NEG in random adaptive; do
  OUT="${RUNS}/${NEG}_seed${SEED}"
  echo "=== ${NEG} | seed ${SEED} -> ${OUT} ==="
  python step4_train.py --negatives "${NEG}" --seed "${SEED}" --out "${OUT}" "$@"
  python step4_evaluate.py --run "${OUT}"
done
