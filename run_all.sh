#!/usr/bin/env bash
# Chạy lại toàn bộ 4 notebook (Phần A, B, C, D), ghi đè kết quả vào chính các notebook.
# Notebook 04 ghi thêm results/partD, results/cwru và docs/latex/img/D_*.png; lần đầu tải dữ liệu CWRU về data/cwru/.
set -e
cd "$(dirname "$0")/notebooks"
for nb in 01_PhanA_CaiDat 02_PhanB_ChungMinh 03_PhanC_BaiTap 04_PhanD_UngDung; do
    echo ">> $nb"
    jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb" --ExecutePreprocessor.timeout=1800
done
echo "Xong."
