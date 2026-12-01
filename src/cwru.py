"""cwru.py — Kiểm định ngoài Phần D trên bộ dữ liệu ổ lăn Case Western Reserve University (CWRU).

Nguồn dữ liệu
    Bản gốc: https://engineering.case.edu/bearingdatacenter (file .mat).
    Mã này tải bản chuyển sang .npz (giữ nguyên chuỗi thời gian, bỏ siêu dữ liệu) từ kho GitHub
    srigas/CWRU_Bearing_NumPy — tiện tải bằng script và tránh tên biến .mat không nhất quán.
    Nếu đã có các file .mat gốc, dùng partD_starter.load_cwru_mat thay cho load_npz.

Tập con dùng (đầu dẫn động - DE, 12 kHz) cho 4 mức tải 0–3 HP (1797, 1772, 1750, 1730 rpm):
    bình thường; lỗi vòng trong (IR), bi (B), vòng ngoài tại 6:00 (OR@6) với đường kính 0.007", 0.014", 0.021".
    Lưu ý: dữ liệu bình thường của CWRU lấy mẫu 48 kHz (Smith & Randall 2015), nên được lọc chống chồng phổ và
    hạ xuống 12 kHz cho cùng tần số với dữ liệu lỗi DE 12 kHz.

Giao thức (giống Phần D trên quạt)
    - Mỗi bản ghi chia 5 khối thời gian; phần gập i: kiểm tra = khối i (mọi file), kiểm định = khối i+1 của file
      bình thường (đặt ngưỡng 99%), huấn luyện = 3 khối còn lại của file bình thường (cả 4 mức tải).
    - Đặc trưng: hai kênh DE, FE; mỗi kênh RMS, độ nhọn, hệ số đỉnh, log năng lượng 12 dải log từ f_min đến fs/2.
    - Siêu tham số: cấu hình MẶC ĐỊNH (partD.DEFAULTS), không tinh chỉnh trên dữ liệu lỗi CWRU.
    - Thêm: (a) khác tải: học bình thường ở tải 0–2, kiểm tra ở tải 3; (b) hạ tần số lấy mẫu xuống 2 kHz, 400 Hz,
      100 Hz (mức của điện thoại) để định lượng điện thoại "bỏ lỡ" bao nhiêu.

Chạy:  python src/cwru.py            (tải dữ liệu vào data/cwru/ nếu chưa có, ghi results/cwru/)
"""
import argparse
import os
import sys
import urllib.parse
import urllib.request
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partD  # noqa: E402
from partD_starter import sliding_windows, window_features  # noqa: E402

MIRROR = "https://raw.githubusercontent.com/srigas/CWRU_Bearing_NumPy/main/Data"
LOADS = {1797: 0, 1772: 1, 1750: 2, 1730: 3}
FAULT_TYPES = ["IR", "B", "OR@6"]
DIAMS = [7, 14, 21]
TYPE_VI = {"IR": "vòng trong", "B": "bi", "OR@6": "vòng ngoài @6:00"}


def file_list():
    files = []
    for rpm in LOADS:
        files.append((rpm, "normal", 0, f"{rpm}_Normal.npz"))
        for ft in FAULT_TYPES:
            for d in DIAMS:
                files.append((rpm, ft, d, f"{rpm}_{ft}_{d}_DE12.npz"))
    return files


def download(dest, mirror=MIRROR, verbose=True):
    """Tải các file .npz cần thiết (~110 MB) nếu chưa có."""
    os.makedirs(dest, exist_ok=True)
    for rpm, _, _, fname in file_list():
        out = os.path.join(dest, fname)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            continue
        url = f"{mirror}/{rpm}%20RPM/{urllib.parse.quote(fname)}"
        if verbose:
            print("Tải", fname)
        urllib.request.urlretrieve(url, out)


def load_npz(path):
    d = np.load(path)
    return {k: d[k].ravel().astype(float) for k in d.files}


def load_all(src):
    """Trả về danh sách bản ghi {rpm, load, type, diam, fs, sig (N, 2) = [DE, FE]} ở 12 kHz."""
    recs = []
    for rpm, ft, d, fname in file_list():
        x = load_npz(os.path.join(src, fname))
        sig = np.column_stack([x["DE"], x["FE"]])
        if ft == "normal":                                   # 48 kHz -> 12 kHz (lọc FIR chống chồng phổ)
            sig = signal.decimate(sig, 4, ftype="fir", axis=0, zero_phase=True)
        recs.append(dict(rpm=rpm, load=LOADS[rpm], type=ft, diam=d, fs=12000.0, sig=sig))
    return recs


def resample_recs(recs, fs_new):
    if fs_new == 12000:
        return recs
    out = []
    for r in recs:
        g = np.gcd(int(fs_new), 12000)
        sig = signal.resample_poly(r["sig"], int(fs_new) // g, 12000 // g, axis=0)
        out.append({**r, "fs": float(fs_new), "sig": sig})
    return out


def build_windows(recs, win_sec, n_bands=12, n_blocks=5, max_windows_fault=None):
    """Cửa sổ chồng 50%, gán khối thời gian, đặc trưng như phần quạt (dải log từ 2/win_sec đến fs/2)."""
    X, info, names = [], [], []
    for r in recs:
        fs = r["fs"]
        win = int(round(win_sec * fs)); hop = win // 2
        edges = np.geomspace(max(2.0 / win_sec, 2.0), fs / 2, n_bands + 1)
        W = sliding_windows(r["sig"], win, hop)
        dur = len(r["sig"]) / fs
        block_len = dur / n_blocks
        for j, w in enumerate(W):
            s = j * hop / fs
            b = int(s // block_len)
            if b >= n_blocks or s + win_sec > (b + 1) * block_len + 1e-9:
                continue
            f, names = window_features(w, fs, edges)
            X.append(f)
            info.append(dict(rpm=r["rpm"], load=r["load"], state="normal" if r["type"] == "normal" else "fault",
                             type=r["type"], diam=r["diam"], block=b, t_start=s))
    return np.array(X), names, pd.DataFrame(info)


def evaluate(X, info, train_loads=(0, 1, 2, 3), test_loads=(0, 1, 2, 3), n_blocks=5, alpha=partD.ALPHA,
             models=partD.MODEL_NAMES, grids=partD.DEFAULTS):
    """5 phần gập theo khối. Trả về danh sách {model: {FAR, AUROC, TPR_<type>_<diam>, TPR_<type>, TPR}}."""
    normal = (info.state == "normal").to_numpy()
    in_tr = info.load.isin(train_loads).to_numpy()
    in_te = info.load.isin(test_loads).to_numpy()
    folds = []
    for i in range(n_blocks):
        te = (info.block == i).to_numpy() & in_te
        va = (info.block == (i + 1) % n_blocks).to_numpy() & in_tr & normal
        tr = np.where(normal & in_tr & ~(info.block == i).to_numpy() & ~va)[0]
        res = {}
        for name in models:
            m = partD.make_model(name, grids[name][0]).fit(X[tr])
            thr = np.quantile(m.score(X[va]), 1 - alpha)
            s = m.score(X)
            alarm = s > thr
            r = dict(FAR=alarm[te & normal].mean(), TPR=alarm[te & ~normal].mean(),
                     AUROC=partD.auroc(s[te & normal], s[te & ~normal]))
            for ft in FAULT_TYPES:
                idx = te & (info.type == ft).to_numpy()
                r[f"TPR_{ft}"] = alarm[idx].mean()
                r[f"AUROC_{ft}"] = partD.auroc(s[te & normal], s[idx])
                for d in DIAMS:
                    idx2 = idx & (info.diam == d).to_numpy()
                    r[f"TPR_{ft}_{d}"] = alarm[idx2].mean()
            res[name] = r
        folds.append(res)
    return folds


def table(folds, keys, models=partD.MODEL_NAMES):
    return pd.DataFrame([{"Mô hình": n, **{k: partD.ms([f[n][k] for f in folds]) for k in keys}} for n in models])


def run(src, out_dir, verbose=True) -> Dict[str, Any]:
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 220)
    say = print if verbose else (lambda *a, **k: None)
    os.makedirs(out_dir, exist_ok=True)
    recs = load_all(src)
    say(f"{len(recs)} bản ghi CWRU (4 mức tải x [bình thường + 9 lỗi])")
    res: Dict[str, Any] = {}

    # 1. Kết quả chính ở 12 kHz, cửa sổ 2048 mẫu (~0.17 s)
    X, names, info = build_windows(recs, win_sec=2048 / 12000)
    say(f"12 kHz: {len(X)} cửa sổ ({(info.state == 'normal').sum()} bình thường) x {X.shape[1]} đặc trưng")
    folds = evaluate(X, info)
    keys = ["FAR"] + [f"TPR_{t}" for t in FAULT_TYPES] + ["TPR", "AUROC"]
    t_main = table(folds, keys)
    t_main.to_csv(f"{out_dir}/cwru_main.csv", index=False)
    t_diam = table(folds, [f"TPR_{t}_{d}" for t in FAULT_TYPES for d in DIAMS])
    t_diam.to_csv(f"{out_dir}/cwru_by_diameter.csv", index=False)
    say("\n=== CWRU 12 kHz, cả 4 mức tải ===\n" + t_main.to_string(index=False))
    say("\nTPR theo đường kính lỗi:\n" + t_diam.to_string(index=False))
    res.update(X=X, info=info, names=names, folds=folds, t_main=t_main, t_diam=t_diam)

    # 2. Khác tải: học bình thường ở tải 0–2, kiểm tra ở tải 3
    f_cross = evaluate(X, info, train_loads=(0, 1, 2), test_loads=(3,))
    f_same3 = evaluate(X, info, train_loads=(0, 1, 2, 3), test_loads=(3,))
    t_cross = pd.concat([table(f_same3, ["FAR", "TPR", "AUROC"]).assign(**{"Kịch bản": "tải 3 đã thấy"}),
                         table(f_cross, ["FAR", "TPR", "AUROC"]).assign(**{"Kịch bản": "tải 3 chưa thấy"})])
    t_cross.to_csv(f"{out_dir}/cwru_cross_load.csv", index=False)
    say("\n=== Khác tải (kiểm tra ở tải 3 HP) ===\n" + t_cross.to_string(index=False))
    res.update(t_cross=t_cross)

    # 3. Hạ tần số lấy mẫu xuống mức điện thoại
    rows = []
    for fs_new, win_sec in [(12000, 2048 / 12000), (2000, 0.25), (400, 0.25), (100, 0.5)]:
        rr = resample_recs(recs, fs_new)
        Xd, _, idd = build_windows(rr, win_sec=win_sec)
        fd = evaluate(Xd, idd, models=["PCA T²+SPE", "SVM một lớp"])
        for n in ["PCA T²+SPE", "SVM một lớp"]:
            row = {"fs (Hz)": fs_new, "Cửa sổ (s)": win_sec, "Mô hình": n,
                   "Số cửa sổ bình thường": int((idd.state == "normal").sum())}
            for k in keys:
                row[k] = partD.ms([f[n][k] for f in fd])
                row[k + "_mean"] = float(np.mean([f[n][k] for f in fd]))
            rows.append(row)
    t_fs = pd.DataFrame(rows)
    t_fs.to_csv(f"{out_dir}/cwru_downsampling.csv", index=False)
    say("\n=== Hạ tần số lấy mẫu ===\n" + t_fs[[c for c in t_fs.columns if not c.endswith("_mean")]]
        .to_string(index=False))
    res.update(t_fs=t_fs)
    return res


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(root, "data", "cwru"))
    ap.add_argument("--out", default=os.path.join(root, "results", "cwru"))
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    if not a.no_download:
        download(a.data)
    run(a.data, a.out)
