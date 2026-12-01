"""partD.py — Phần D, Đề tài 8: phát hiện bất thường quạt điện từ tín hiệu rung (dữ liệu thật).

Quy trình
    data/raw/*.csv (phyphox, ~100 Hz) + data/metadata.csv
      -> nội suy về lưới đều 100 Hz, bỏ 10 s đầu/cuối
      -> cửa sổ 2 s, bước 1 s; mỗi bản ghi chia 5 khối thời gian liên tiếp (32 s), bỏ cửa sổ vắt qua biên khối
      -> 45 đặc trưng/cửa sổ (3 trục x [RMS, độ nhọn, hệ số đỉnh, log năng lượng 12 dải tần])
      -> 4 mô hình chỉ học trên dữ liệu BÌNH THƯỜNG: PCA T²+SPE (Phần A), tự mã hóa tuyến tính (Phần A),
         SVM một lớp, rừng cô lập
      -> siêu tham số chọn trên khối kiểm định; ngưỡng = phân vị 99% điểm bất thường của khối kiểm định bình thường
      -> đánh giá trên khối kiểm tra: FAR, TPR từng lỗi, AUROC, độ trễ phát hiện; độ bền theo tốc độ (bỏ một tốc độ)

Vì mỗi điều kiện (trạng thái x tốc độ) chỉ có MỘT phiên ghi 3 phút, không thể chia train/test theo phiên như
partD_starter.evaluate. Thay vào đó dùng kiểm định chéo theo KHỐI THỜI GIAN: phần gập i lấy khối i của mọi bản
ghi làm kiểm tra, khối (i+1) mod 5 làm kiểm định, 3 khối còn lại (chỉ bản ghi bình thường) làm huấn luyện.
Các cửa sổ chồng lấp không bao giờ nằm ở hai khối khác nhau. Đánh giá "bỏ một tốc độ" bổ sung kịch bản khó hơn:
mô hình chưa từng thấy dữ liệu của tốc độ được kiểm tra.

Chạy:  python src/partD.py            (đọc data/, ghi results/partD/ và docs/latex/img/D_*.png)
"""
import argparse
import json
import os
import sys
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from partD_starter import (AEDetector, SklearnDetector, band_edges, load_phyphox_csv,  # noqa: E402
                           resample_uniform, sliding_windows, window_features)
from pca_core import PCAMonitor  # noqa: E402

SEED = 42
FS = 100.0          # tần số nội suy chung (phyphox trên iPhone cho ~99.87 Hz)
WIN_SEC = 2.0       # độ dài cửa sổ
HOP_SEC = 1.0       # bước cửa sổ (chồng lấp 50%)
TRIM_SEC = 10.0     # bỏ 10 s đầu và cuối (chạm tay bấm ghi, quạt chưa ổn định)
N_BLOCKS = 5        # số khối thời gian / số phần gập
N_BANDS = 12
ALPHA = 0.01        # tỷ lệ báo động giả mục tiêu
CONSEC = 3          # quy tắc xác nhận báo động: 3 cửa sổ liên tiếp
FAULTS = ["imbalance", "loose", "rub"]
FAULT_VI = {"normal": "bình thường", "imbalance": "mất cân bằng", "loose": "lỏng chân đế", "rub": "cọ xát"}
MODEL_NAMES = ["PCA T²+SPE", "Tự mã hóa tuyến tính", "SVM một lớp", "Rừng cô lập"]


# ============================================================================ 1. Dữ liệu
def load_recordings(meta_csv, raw_dir, fs=FS):
    """Đọc mọi bản ghi trong metadata.csv -> danh sách dict {row, t, acc} đã nội suy về fs và cắt hai đầu."""
    meta = pd.read_csv(meta_csv)
    recs = []
    for _, row in meta.iterrows():
        t, acc, _ = load_phyphox_csv(os.path.join(raw_dir, str(row["file"])))
        t_u, acc_u = resample_uniform(t, acc, fs)
        trim = int(TRIM_SEC * fs)
        recs.append(dict(row=row, t=t_u[trim:-trim] - t_u[trim], acc=acc_u[trim:-trim]))
    return meta, recs


ORDERS = (0.5, 1.0, 1.5, 2.0)     # bậc so với tần số quay f_r (3x vượt Nyquist 50 Hz ở tốc độ 2, 3 nên bỏ)


def estimate_frot(w, fs, f_lo=11.0, f_hi=23.0, nfft=2048):
    """Ước lượng tần số quay của một cửa sổ: đỉnh phổ (cộng 3 trục, đệm 0 tới nfft) trong [f_lo, f_hi] Hz.
    Dải 11–23 Hz bao các tốc độ của quạt thí nghiệm (quan sát 13.5–20 Hz) — đóng vai trò 'đồng hồ đo vòng quay'."""
    x = w - w.mean(0)
    spec = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], n=nfft, axis=0))**2).sum(1)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    m = (f >= f_lo) & (f <= f_hi)
    return f[m][np.argmax(spec[m])]


def window_features_order(w, fs, rel_bw=0.08):
    """Đặc trưng theo BẬC (order) — Mục 8.2 tài liệu chuẩn bị: năng lượng quanh 0.5x, 1x, 1.5x, 2x f_r
    và năng lượng còn lại ngoài các bậc, cùng RMS, độ nhọn, hệ số đỉnh. Dải tần đi theo f_r nên ít phụ thuộc
    tốc độ hơn các dải cố định."""
    fr = estimate_frot(w, fs)
    feats, names = [], []
    hann = np.hanning(len(w))
    freqs = np.fft.rfftfreq(len(w), 1.0 / fs)
    for c in range(w.shape[1]):
        x = w[:, c] - w[:, c].mean()
        rms = np.sqrt(np.mean(x**2))
        kurt = stats.kurtosis(x, fisher=False)
        crest = np.max(np.abs(x)) / (rms + 1e-12)
        spec = np.abs(np.fft.rfft(x * hann))**2
        used = np.zeros_like(freqs, dtype=bool)
        orders = []
        for o in ORDERS:
            band = np.abs(freqs - o * fr) <= max(rel_bw * o * fr, 0.75)   # >= 1.5 bin (độ phân giải 0.5 Hz)
            orders.append(spec[band].sum())
            used |= band
        resid = spec[(freqs >= 2.0) & ~used].sum()
        feats += [rms, kurt, crest] + list(np.log10(np.array(orders + [resid]) + 1e-12))
        names += [f"{c}_rms", f"{c}_kurt", f"{c}_crest"] + [f"{c}_ord{o:g}x" for o in ORDERS] + [f"{c}_resid"]
    return np.array(feats), names


def build_windows(recs, fs=FS, win_sec=WIN_SEC, hop_sec=None, n_blocks=N_BLOCKS, n_bands=N_BANDS,
                  feature_set="base"):
    """Cắt cửa sổ, tính đặc trưng, gán khối thời gian. Trả về X, tên đặc trưng, bảng info.
    feature_set: 'base' (45 đặc trưng, dải tần cố định), 'order' (24 đặc trưng theo bậc) hoặc 'both'."""
    hop_sec = win_sec / 2 if hop_sec is None else hop_sec
    win, hop = int(round(win_sec * fs)), int(round(hop_sec * fs))
    edges = band_edges(fs, n_bands)

    def feat(w):
        if feature_set == "base":
            return window_features(w, fs, edges)
        if feature_set == "order":
            return window_features_order(w, fs)
        f1, n1 = window_features(w, fs, edges)
        f2, n2 = window_features_order(w, fs)
        keep = [i for i, n in enumerate(n2) if not n.split("_", 1)[1] in ("rms", "kurt", "crest")]
        return np.r_[f1, f2[keep]], n1 + [n2[i] for i in keep]
    X, info, names = [], [], []
    for rec in recs:
        acc, row = rec["acc"], rec["row"]
        dur = len(acc) / fs
        block_len = dur / n_blocks
        W = sliding_windows(acc, win, hop)
        starts = np.arange(len(W)) * hop_sec
        for w, s in zip(W, starts):
            b = int(s // block_len)
            if s + win_sec > (b + 1) * block_len + 1e-9 or b >= n_blocks:   # vắt qua biên khối -> bỏ
                continue
            f, names = feat(w)
            X.append(f)
            info.append(dict(session=row["session_id"], state=row["state"], speed=int(row["speed"]),
                             t_start=s, block=b))
    return np.array(X), names, pd.DataFrame(info)


# ============================================================================ 2. Mô hình
class PCADetector:
    """PCAMonitor của Phần A. Điểm bất thường gộp = max(T²/giới hạn F, SPE/giới hạn Jackson–Mudholkar),
    nên điểm > 1 tương đương quy tắc 'T² hoặc SPE vượt giới hạn lý thuyết'."""
    def __init__(self, var_ratio=0.90, alpha=ALPHA):
        self.var_ratio, self.alpha = var_ratio, alpha

    def fit(self, X):
        self.mon = PCAMonitor(var_ratio=self.var_ratio, alpha=self.alpha).fit(X)
        return self

    def score(self, X):
        T2, SPE = self.mon.scores(X)
        t_lim, q_lim = self.mon.limits("theory")
        return np.maximum(T2 / t_lim, SPE / q_lim)

    def predict_theory(self, X):
        return self.mon.predict(X, kind="theory", rule="either")


# Cấu hình mặc định (không dùng dữ liệu lỗi để chọn) — dùng cho đối chứng và cho kiểm định ngoài CWRU
DEFAULTS = {
    "PCA T²+SPE": [dict(var_ratio=0.90)],
    "Tự mã hóa tuyến tính": [dict(k=5)],
    "SVM một lớp": [dict(nu=0.05, gamma="scale")],
    "Rừng cô lập": [dict(max_samples=256, max_features=1.0)],
}

GRIDS = {
    "PCA T²+SPE": [dict(var_ratio=v) for v in (0.70, 0.80, 0.90, 0.95, 0.99)],
    "Tự mã hóa tuyến tính": [dict(k=k) for k in (2, 3, 5, 8, 12)],
    "SVM một lớp": [dict(nu=nu, gamma=g) for nu in (0.01, 0.05, 0.1) for g in ("scale", 0.003, 0.03)],
    "Rừng cô lập": [dict(max_samples=m, max_features=f) for m in (64, 256) for f in (0.5, 1.0)],
}


def make_model(name, hp):
    if name == "PCA T²+SPE":
        return PCADetector(**hp)
    if name == "Tự mã hóa tuyến tính":
        return AEDetector(**hp)
    if name == "SVM một lớp":
        return SklearnDetector(OneClassSVM(kernel="rbf", **hp))
    if name == "Rừng cô lập":
        return SklearnDetector(IsolationForest(n_estimators=200, random_state=SEED, **hp))
    raise KeyError(name)


def auroc(s_norm, s_fault):
    y = np.r_[np.zeros(len(s_norm)), np.ones(len(s_fault))]
    return roc_auc_score(y, np.r_[s_norm, s_fault])


def select_and_fit(name, X, tr, va_norm, va_fault, alpha=ALPHA, grids=None):
    """Thử mọi siêu tham số trong lưới; chọn theo AUROC trên KHỐI KIỂM ĐỊNH (bình thường + lỗi);
    ngưỡng = phân vị (1-alpha) của điểm trên khối kiểm định bình thường."""
    best = None
    for hp in (grids or GRIDS)[name]:
        m = make_model(name, hp).fit(X[tr])
        a = auroc(m.score(X[va_norm]), m.score(X[va_fault]))
        if best is None or a > best[0] + 1e-12:
            best = (a, hp, m)
    assert best is not None, "lưới siêu tham số rỗng"
    a, hp, m = best
    thr = np.quantile(m.score(X[va_norm]), 1 - alpha)
    return m, hp, thr, a


# ============================================================================ 3. Đánh giá
def confirmed_delay(alarms, onset, consecutive=CONSEC, hop_sec=HOP_SEC, win_sec=WIN_SEC):
    """Độ trễ (s) từ lúc lỗi bắt đầu đến khi báo động được XÁC NHẬN (consecutive cửa sổ liên tiếp vượt ngưỡng),
    tính tới thời điểm KẾT THÚC cửa sổ xác nhận (lúc đó mới có đủ dữ liệu để ra quyết định).
    Trả về (độ trễ, số lần báo động xác nhận sai trước onset)."""
    def runs_hit(a):
        """Chỉ số các cửa sổ mà tại đó đủ `consecutive` báo động liên tiếp (đếm lại từ 0 sau mỗi lần xác nhận)."""
        hits, run = [], 0
        for i, x in enumerate(a):
            run = run + 1 if x else 0
            if run == consecutive:
                hits.append(i)
                run = 0
        return hits
    false_conf = len(runs_hit(alarms[:onset]))          # báo động xác nhận khi thiết bị còn bình thường
    post = runs_hit(alarms[onset:])                     # chỉ dùng cửa sổ sau khi lỗi bắt đầu
    delay = post[0] * hop_sec + win_sec if post else np.nan
    return delay, false_conf


def _fit_models(X, info, tr, va, alpha, per_speed, grids=None):
    """Trả về {tên: thông tin mô hình}; hàm điểm đã trừ ngưỡng: điểm - ngưỡng > 0 là báo động.
    per_speed=True: mỗi tốc độ một mô hình riêng (biện pháp (c) Mục 10.4), dùng tốc độ đã biết của cửa sổ."""
    normal = (info.state == "normal").to_numpy()
    speeds = info.speed.to_numpy()
    out = {}
    for name in MODEL_NAMES:
        if not per_speed:
            m, hp, thr, val_auc = select_and_fit(name, X, tr, va & normal, va & ~normal, alpha, grids)
            out[name] = dict(score=lambda Xq, m=m, t=thr: m.score(Xq) - t, model=m, thr=thr, hp=hp, val_auroc=val_auc)
        else:
            sub = {}
            for v in np.unique(speeds[tr]):
                sp = speeds == v
                m, hp, thr, val_auc = select_and_fit(name, X, tr[sp[tr]], va & normal & sp, va & ~normal & sp, alpha, grids)
                sub[v] = (m, thr, hp, val_auc)
            out[name] = dict(sub=sub, hp={int(v): s[2] for v, s in sub.items()},
                             val_auroc=float(np.mean([s[3] for s in sub.values()])))
    return out


def _scores_all(fitted, X, info):
    """Điểm đã trừ ngưỡng (> 0 = báo động) cho mọi cửa sổ. Ngưỡng có thể âm (SVM một lớp) nên không chia."""
    if "sub" not in fitted:
        return fitted["score"](X)
    s = np.full(len(X), np.nan)
    sp = info.speed.to_numpy()
    for v, (m, thr, _, _) in fitted["sub"].items():
        s[sp == v] = m.score(X[sp == v]) - thr
    return s


def far_tpr_consecutive(alarm, info, te, m):
    """FAR/TPR khi báo động chỉ được xác nhận sau m cửa sổ liên tiếp (tính trong từng bản ghi, theo thứ tự thời gian)."""
    conf = np.zeros_like(alarm)
    for sess in info.session[te].unique():
        idx = np.where(te & (info.session == sess).to_numpy())[0]
        idx = idx[np.argsort(info.t_start.to_numpy()[idx])]
        a = alarm[idx].astype(int)
        run = np.convolve(a, np.ones(m, int), mode="full")[:len(a)]      # số báo động trong m cửa sổ gần nhất
        conf[idx] = run >= m
    normal = (info.state == "normal").to_numpy()
    return conf[te & normal].mean(), conf[te & ~normal].mean()


def evaluate_split(X, info, tr, va, te, alpha=ALPHA, per_speed=False, grids=None):
    """Một lần chia: tr = chỉ số huấn luyện (bình thường), va/te = mặt nạ kiểm định/kiểm tra (mọi trạng thái)."""
    normal = (info.state == "normal").to_numpy()
    fitted = _fit_models(X, info, tr, va, alpha, per_speed, grids)
    out = {}
    for name in MODEL_NAMES:
        fm = fitted[name]
        s = _scores_all(fm, X, info)
        alarm = s > 0.0
        r = dict(hp=fm["hp"], val_auroc=fm["val_auroc"], FAR=alarm[te & normal].mean(),
                 AUROC=auroc(s[te & normal], s[te & ~normal]),
                 TPR=alarm[te & ~normal].mean())
        for f in FAULTS:
            idx = te & (info.state == f).to_numpy()
            r[f"TPR_{f}"] = alarm[idx].mean() if idx.any() else np.nan
            r[f"AUROC_{f}"] = auroc(s[te & normal], s[idx]) if idx.any() else np.nan
        for mc in range(1, 7):
            r[f"FAR_m{mc}"], r[f"TPR_m{mc}"] = far_tpr_consecutive(alarm, info, te, mc)
        if name == "PCA T²+SPE" and not per_speed:      # giới hạn LÝ THUYẾT và đóng góp riêng của T², SPE
            mon = fm["model"].mon
            T2, SPE = mon.scores(X)
            t_th, q_th = mon.limits("theory")
            mon.fit_empirical_limits(X[va & normal])
            t_em, q_em = mon.limits("empirical")
            a_th = (T2 > t_th) | (SPE > q_th)
            r["k"] = mon.k
            r["FAR_theory"] = a_th[te & normal].mean()
            r["TPR_theory"] = a_th[te & ~normal].mean()
            r["FAR_T2_theory"] = (T2[te & normal] > t_th).mean()
            r["FAR_SPE_theory"] = (SPE[te & normal] > q_th).mean()
            r["FAR_T2_emp"] = (T2[te & normal] > t_em).mean()
            r["FAR_SPE_emp"] = (SPE[te & normal] > q_em).mean()
            for f in FAULTS:
                idx = te & (info.state == f).to_numpy()
                if idx.any():
                    r[f"TPR_theory_{f}"] = a_th[idx].mean()
                    r[f"TPR_T2_{f}"] = (T2[idx] > t_em).mean()
                    r[f"TPR_SPE_{f}"] = (SPE[idx] > q_em).mean()
        # Độ trễ: ghép chuỗi [khối kiểm tra bình thường cùng tốc độ] + [khối kiểm tra lỗi], lỗi bắt đầu ở chỗ nối
        delays, false_conf = [], 0
        for f in FAULTS:
            for v in sorted(info.speed.unique()):
                n_idx = np.where(te & normal & (info.speed == v).to_numpy())[0]
                f_idx = np.where(te & (info.state == f).to_numpy() & (info.speed == v).to_numpy())[0]
                if len(n_idx) == 0 or len(f_idx) == 0:
                    continue
                n_idx = n_idx[np.argsort(info.t_start.to_numpy()[n_idx])]
                f_idx = f_idx[np.argsort(info.t_start.to_numpy()[f_idx])]
                stream = np.r_[alarm[n_idx], alarm[f_idx]]
                d, fc = confirmed_delay(stream, len(n_idx))
                rec = dict(fault=f, speed=int(v), delay=d)
                for mc in range(1, 7):
                    rec[f"delay_m{mc}"] = confirmed_delay(stream, len(n_idx), consecutive=mc)[0]
                delays.append(rec)
                false_conf += fc
        r["delays"] = delays
        r["delay_mean"] = np.nanmean([d["delay"] for d in delays]) if delays and not all(
            np.isnan(d["delay"]) for d in delays) else np.nan
        r["missed_streams"] = int(np.sum([np.isnan(d["delay"]) for d in delays]))
        r["n_streams"] = len(delays)
        r["false_confirmed"] = false_conf
        r["_score"] = s
        r["_fitted"] = fm
        out[name] = r
    return out


def blocked_cv(X, info, n_blocks=N_BLOCKS, alpha=ALPHA, per_speed=False, grids=None):
    """Kiểm định chéo theo khối thời gian (5 phần gập)."""
    normal = (info.state == "normal").to_numpy()
    folds = []
    for i in range(n_blocks):
        te = (info.block == i).to_numpy()
        va = (info.block == (i + 1) % n_blocks).to_numpy()
        tr = np.where(normal & ~te & ~va)[0]
        folds.append(evaluate_split(X, info, tr, va, te, alpha, per_speed, grids))
    return folds


def leave_one_speed_out(X, info, n_blocks=N_BLOCKS, alpha=ALPHA):
    """Độ bền theo tốc độ: huấn luyện + kiểm định trên 2 tốc độ, kiểm tra trên TOÀN BỘ dữ liệu tốc độ còn lại.
    Lặp 5 lần với khối kiểm định khác nhau -> trung bình ± độ lệch chuẩn."""
    normal = (info.state == "normal").to_numpy()
    res = {}
    for v in sorted(info.speed.unique()):
        held = (info.speed == v).to_numpy()
        runs = []
        for r in range(n_blocks):
            va = ~held & (info.block == r).to_numpy()
            tr = np.where(normal & ~held & ~va)[0]
            runs.append(evaluate_split(X, info, tr, va, held, alpha))
        res[v] = runs
    return res


# ============================================================================ 4. Tổng hợp
def ms(v, fmt=".3f"):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "—"
    return f"{v.mean():{fmt}} ± {v.std(ddof=1):{fmt}}" if len(v) > 1 else f"{v.mean():{fmt}}"


def _get(runs, name, key):
    return [r[name].get(key, np.nan) for r in runs]


def main_table(folds):
    """Bảng Mục 10.3 của tài liệu chuẩn bị: PCA với giới hạn lý thuyết và thực nghiệm + 3 mô hình so sánh."""
    rows = []
    pca = "PCA T²+SPE"
    rows.append({"Mô hình": "PCA T²+SPE (giới hạn lý thuyết)", "FAR": ms(_get(folds, pca, "FAR_theory")),
                 **{f"TPR {FAULT_VI[f]}": ms(_get(folds, pca, f"TPR_theory_{f}")) for f in FAULTS},
                 "TPR chung": ms(_get(folds, pca, "TPR_theory")), "AUROC": "(như dưới)", "Độ trễ (s)": "—"})
    for name in MODEL_NAMES:
        label = "PCA T²+SPE (ngưỡng thực nghiệm)" if name == pca else name
        rows.append({"Mô hình": label, "FAR": ms(_get(folds, name, "FAR")),
                     **{f"TPR {FAULT_VI[f]}": ms(_get(folds, name, f"TPR_{f}")) for f in FAULTS},
                     "TPR chung": ms(_get(folds, name, "TPR")), "AUROC": ms(_get(folds, name, "AUROC")),
                     "Độ trễ (s)": ms(_get(folds, name, "delay_mean"), ".1f")})
    return pd.DataFrame(rows)


def short_table(runs, keys=("FAR", "TPR_imbalance", "TPR_loose", "TPR_rub", "TPR", "AUROC")):
    return pd.DataFrame([{"Mô hình": n, **{k: ms(_get(runs, n, k)) for k in keys}} for n in MODEL_NAMES])


def pca_stat_table(folds):
    pca = "PCA T²+SPE"
    rows = [{"Thống kê": "T² (ngưỡng thực nghiệm)", "FAR": ms(_get(folds, pca, "FAR_T2_emp")),
             **{FAULT_VI[f]: ms(_get(folds, pca, f"TPR_T2_{f}")) for f in FAULTS}},
            {"Thống kê": "SPE (ngưỡng thực nghiệm)", "FAR": ms(_get(folds, pca, "FAR_SPE_emp")),
             **{FAULT_VI[f]: ms(_get(folds, pca, f"TPR_SPE_{f}")) for f in FAULTS}},
            {"Thống kê": "T² (giới hạn F)", "FAR": ms(_get(folds, pca, "FAR_T2_theory")),
             **{FAULT_VI[f]: "" for f in FAULTS}},
            {"Thống kê": "SPE (giới hạn Jackson–Mudholkar)", "FAR": ms(_get(folds, pca, "FAR_SPE_theory")),
             **{FAULT_VI[f]: "" for f in FAULTS}}]
    return pd.DataFrame(rows)


def consecutive_table(folds):
    rows = []
    for name in MODEL_NAMES:
        for mc in range(1, 7):
            d = [np.nanmean([x[f"delay_m{mc}"] for x in f[name]["delays"]]) for f in folds]
            miss = [np.mean([np.isnan(x[f"delay_m{mc}"]) for x in f[name]["delays"]]) for f in folds]
            rows.append(dict(model=name, m=mc, FAR=np.mean(_get(folds, name, f"FAR_m{mc}")),
                             FAR_sd=np.std(_get(folds, name, f"FAR_m{mc}"), ddof=1),
                             TPR=np.mean(_get(folds, name, f"TPR_m{mc}")),
                             delay=np.nanmean(d), delay_sd=np.nanstd(d, ddof=1), missed_frac=np.mean(miss)))
    return pd.DataFrame(rows)


def chosen_hparams(runs):
    out = {}
    for name in MODEL_NAMES:
        hps = [json.dumps(r[name]["hp"], ensure_ascii=False, sort_keys=True) for r in runs]
        vals, counts = np.unique(hps, return_counts=True)
        out[name] = {v: int(c) for v, c in zip(vals, counts)}
    return out


def speed_table(info, folds_by_scenario, loso_by_featset):
    """Gộp: (1) trong phân phối — mô hình chung / mô hình riêng từng tốc độ; (2) bỏ một tốc độ — theo bộ đặc trưng."""
    rows = []
    normal = (info.state == "normal").to_numpy()
    for scen, (inf, folds) in folds_by_scenario.items():
        for v in sorted(inf.speed.unique()):
            sp = (inf.speed == v).to_numpy()
            nrm = (inf.state == "normal").to_numpy()
            for name in MODEL_NAMES:
                fars, tprs, aucs = [], [], []
                for i, f in enumerate(folds):
                    te = (inf.block == i).to_numpy() & sp
                    s = f[name]["_score"]
                    fars.append((s[te & nrm] > 0).mean()); tprs.append((s[te & ~nrm] > 0).mean())
                    aucs.append(auroc(s[te & nrm], s[te & ~nrm]))
                rows.append(dict(scenario=scen, speed=int(v), model=name, FAR=ms(fars), TPR=ms(tprs), AUROC=ms(aucs),
                                 FAR_mean=np.mean(fars), TPR_mean=np.mean(tprs), AUROC_mean=np.mean(aucs)))
    for scen, loso in loso_by_featset.items():
        for v, runs in loso.items():
            for name in MODEL_NAMES:
                rows.append(dict(scenario=scen, speed=int(v), model=name, FAR=ms(_get(runs, name, "FAR")),
                                 TPR=ms(_get(runs, name, "TPR")), AUROC=ms(_get(runs, name, "AUROC")),
                                 FAR_mean=np.mean(_get(runs, name, "FAR")), TPR_mean=np.mean(_get(runs, name, "TPR")),
                                 AUROC_mean=np.mean(_get(runs, name, "AUROC"))))
    return pd.DataFrame(rows)


def _strip(runs):
    """Bỏ đối tượng mô hình/điểm để ghi JSON."""
    out = []
    for r in runs:
        out.append({n: {k: v for k, v in r[n].items() if not k.startswith("_")} for n in MODEL_NAMES})
    return out


def run(meta_csv, raw_dir, out_dir, fig_dir=None, verbose=True, quick=False) -> Dict[str, Any]:
    """Chạy toàn bộ Phần D trên dữ liệu thật. quick=True bỏ các phân tích phụ (độ nhạy cửa sổ, đặc trưng theo bậc)."""
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    os.makedirs(out_dir, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    meta, recs = load_recordings(meta_csv, raw_dir)
    X, names, info = build_windows(recs)
    say(f"{X.shape[0]} cửa sổ x {X.shape[1]} đặc trưng, {info.session.nunique()} phiên ghi")
    say(pd.crosstab(info.state, info.speed))

    # --- 1. Kết quả chính: kiểm định chéo theo khối, mô hình chung cho mọi tốc độ
    folds = blocked_cv(X, info)
    main = main_table(folds)
    pca_stats = pca_stat_table(folds)
    cons = consecutive_table(folds)
    main.to_csv(f"{out_dir}/main_blocked_cv.csv", index=False)
    pca_stats.to_csv(f"{out_dir}/pca_T2_vs_SPE.csv", index=False)
    cons.to_csv(f"{out_dir}/consecutive_m.csv", index=False)
    delays = pd.DataFrame([dict(model=n, fold=i, **d) for i, f in enumerate(folds) for n in MODEL_NAMES
                           for d in f[n]["delays"]])
    delays.to_csv(f"{out_dir}/detection_delays.csv", index=False)
    say("\n=== 1. Kiểm định chéo theo khối thời gian (5 phần gập) ===\n" + main.to_string(index=False))
    say("\nPCA: T² và SPE riêng\n" + pca_stats.to_string(index=False))
    say("\nk (số thành phần chính) theo phần gập:", _get(folds, "PCA T²+SPE", "k"))
    folds_def = blocked_cv(X, info, grids=DEFAULTS)           # đối chứng: không chọn siêu tham số bằng dữ liệu lỗi
    tab_def = short_table(folds_def)
    tab_def.to_csv(f"{out_dir}/default_hparams.csv", index=False)
    say("\nĐối chứng — siêu tham số mặc định (không dùng dữ liệu lỗi):\n" + tab_def.to_string(index=False))

    # --- 2. Độ bền theo tốc độ
    folds_ps = blocked_cv(X, info, per_speed=True)
    loso_base = leave_one_speed_out(X, info)
    scen_in = {"Trong phân phối — mô hình chung": (info, folds),
               "Trong phân phối — mô hình riêng từng tốc độ": (info, folds_ps)}
    scen_loso = {"Bỏ một tốc độ — đặc trưng dải cố định": loso_base}
    tab_ps = short_table(folds_ps)
    tab_ps.to_csv(f"{out_dir}/per_speed_models.csv", index=False)
    say("\nMô hình riêng từng tốc độ (trong phân phối):\n" + tab_ps.to_string(index=False))
    res: Dict[str, Any] = dict(meta=meta, recs=recs, X=X, names=names, info=info, folds=folds, folds_ps=folds_ps,
               folds_def=folds_def, tab_def=tab_def, tab_ps=tab_ps,
               loso_base=loso_base, main=main, pca_stats=pca_stats, cons=cons, delays=delays)
    if not quick:
        Xo, names_o, info_o = build_windows(recs, feature_set="order")
        assert (info_o[["session", "t_start"]].to_numpy() == info[["session", "t_start"]].to_numpy()).all()
        folds_o = blocked_cv(Xo, info)
        loso_order = leave_one_speed_out(Xo, info)
        scen_in["Trong phân phối — đặc trưng theo bậc"] = (info, folds_o)
        scen_loso["Bỏ một tốc độ — đặc trưng theo bậc"] = loso_order
        res.update(Xo=Xo, names_o=names_o, folds_o=folds_o, loso_order=loso_order)
    sp_tab = speed_table(info, scen_in, scen_loso)
    sp_tab.to_csv(f"{out_dir}/speed_robustness.csv", index=False)
    say("\n=== 2. Độ bền theo tốc độ ===")
    say(sp_tab.pivot_table(index=["scenario", "model"], columns="speed", values=["FAR_mean", "AUROC_mean"],
                           aggfunc="first").round(3).to_string())
    res["speed_table"] = sp_tab

    # --- 3. Độ nhạy theo độ dài cửa sổ (1 s, 2 s, 4 s; chồng 50%)
    if not quick:
        rows = []
        for ws in (1.0, 2.0, 4.0):
            if ws == WIN_SEC:
                fw, iw = folds, info
            else:
                Xw, _, iw = build_windows(recs, win_sec=ws)
                fw = blocked_cv(Xw, iw)
            for name in MODEL_NAMES:
                rows.append({"Cửa sổ (s)": ws, "Số cửa sổ": int(len(iw)), "Mô hình": name,
                             **{k: ms(_get(fw, name, k)) for k in ("FAR", "TPR", "AUROC")}})
        win_tab = pd.DataFrame(rows)
        win_tab.to_csv(f"{out_dir}/window_sensitivity.csv", index=False)
        say("\n=== 3. Độ nhạy theo độ dài cửa sổ ===\n" + win_tab.to_string(index=False))
        res["win_tab"] = win_tab

    hp = {"chung": chosen_hparams(folds), "riêng từng tốc độ": chosen_hparams(folds_ps)}
    with open(f"{out_dir}/summary.json", "w", encoding="utf-8") as fh:
        json.dump(dict(n_windows=int(X.shape[0]), n_features=int(X.shape[1]), feature_names=names,
                       config=dict(FS=FS, WIN_SEC=WIN_SEC, HOP_SEC=HOP_SEC, TRIM_SEC=TRIM_SEC, N_BLOCKS=N_BLOCKS,
                                   ALPHA=ALPHA, CONSEC=CONSEC, SEED=SEED, GRIDS=GRIDS),
                       chosen_hparams=hp, folds=_strip(folds)), fh, ensure_ascii=False, indent=1, default=float)
    say("\nSiêu tham số được chọn (số phần gập):", json.dumps(hp["chung"], ensure_ascii=False))
    if fig_dir:
        import partD_figures
        partD_figures.make_all(res, fig_dir)
    return res


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=os.path.join(root, "data", "metadata.csv"))
    ap.add_argument("--raw-dir", default=os.path.join(root, "data", "raw"))
    ap.add_argument("--out", default=os.path.join(root, "results", "partD"))
    ap.add_argument("--figs", default=os.path.join(root, "docs", "latex", "img"))
    ap.add_argument("--quick", action="store_true", help="bỏ phân tích độ nhạy cửa sổ và đặc trưng theo bậc")
    a = ap.parse_args()
    run(a.metadata, a.raw_dir, a.out, a.figs, quick=a.quick)
