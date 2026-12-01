"""partD_figures.py — Hình minh họa Phần D (gọi từ partD.run hoặc notebook 04)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

import partD  # noqa: E402

# Bảng màu phân loại (thứ tự cố định); trạng thái bình thường dùng xám trung tính
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STATE_COLOR = {"normal": "#8c8c8c", "imbalance": SERIES[0], "loose": SERIES[1], "rub": SERIES[2]}
MODEL_COLOR = dict(zip(partD.MODEL_NAMES, SERIES))
TEXT2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b0b0b0",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
})


def _save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_spectra(res, fig_dir):
    """Phổ công suất Welch (tổng 3 trục) theo trạng thái, mỗi tốc độ một ô."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, v in zip(axes, (1, 2, 3)):
        for rec in res["recs"]:
            row = rec["row"]
            if int(row["speed"]) != v:
                continue
            x = rec["acc"] - rec["acc"].mean(0)
            f, P = welch(x, fs=partD.FS, nperseg=512, axis=0)
            ax.semilogy(f, P.sum(1), lw=1.6, color=STATE_COLOR[row["state"]],
                        label=f'{partD.FAULT_VI[row["state"]]} ({row["session_id"]})')
        ax.set_title(f"Tốc độ {v}")
        ax.set_xlabel("Tần số (Hz)")
        ax.legend(fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("Mật độ phổ công suất ((m/s²)²/Hz)")
    fig.suptitle("Phổ rung theo trạng thái (Welch, cộng 3 trục, sau khi bỏ 10 s đầu/cuối)", y=1.03)
    return _save(fig, fig_dir, "D_pho_rung.png")


def fig_signals(res, fig_dir):
    """5 s tín hiệu trục x của mỗi trạng thái ở tốc độ 3."""
    fig, axes = plt.subplots(4, 1, figsize=(9, 5.4), sharex=True, sharey=True)
    order = ["normal", "imbalance", "loose", "rub"]
    for ax, st in zip(axes, order):
        rec = next(r for r in res["recs"] if r["row"]["state"] == st and int(r["row"]["speed"]) == 3)
        n = int(5 * partD.FS)
        x = rec["acc"][:n, 0] - rec["acc"][:, 0].mean()
        ax.plot(np.arange(n) / partD.FS, x, lw=1.0, color=STATE_COLOR[st])
        ax.set_ylabel(partD.FAULT_VI[st], rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("Thời gian (s)")
    fig.suptitle("Gia tốc trục x (m/s², đã trừ trung bình), tốc độ 3 — 5 s đầu sau khi cắt", y=1.0)
    return _save(fig, fig_dir, "D_tin_hieu.png")


def fig_pca_scores(res, fig_dir):
    """Chiếu mọi cửa sổ lên 2 thành phần chính của dữ liệu bình thường (khối 0–2) + phổ trị riêng."""
    X, info = res["X"], res["info"]
    normal = (info.state == "normal").to_numpy()
    tr = normal & info.block.isin([0, 1, 2]).to_numpy()
    mon = partD.PCAMonitor(var_ratio=0.90).fit(X[tr])
    Z = (X - mon.mean_) / mon.std_
    _, S, Vt = np.linalg.svd(Z[tr], full_matrices=False)
    T = Z @ Vt[:2].T
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    markers = {1: "o", 2: "s", 3: "^"}
    for st in ["normal", "imbalance", "loose", "rub"]:
        for v in (1, 2, 3):
            m = (info.state == st).to_numpy() & (info.speed == v).to_numpy()
            if m.any():
                a1.scatter(T[m, 0], T[m, 1], s=14, marker=markers[v], color=STATE_COLOR[st], alpha=0.75,
                           edgecolors="white", linewidths=0.4,
                           label=f"{partD.FAULT_VI[st]}" if v == 1 or (st == "loose" and v == 3) else None)
    h, l = a1.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    a1.legend(seen.values(), seen.keys(), title="Trạng thái (o/□/△ = tốc độ 1/2/3)", fontsize=8, title_fontsize=8)
    a1.set_xlabel("Thành phần chính 1"); a1.set_ylabel("Thành phần chính 2")
    a1.set_xscale("symlog"); a1.set_yscale("symlog")
    a1.set_title("Tọa độ trên 2 thành phần chính (PCA học trên bình thường)")
    lam = S**2 / (tr.sum() - 1)
    cum = np.cumsum(lam) / lam.sum()
    a2.plot(np.arange(1, len(cum) + 1), cum, lw=2, color=SERIES[0], marker="o", ms=3)
    for r in (0.90, 0.95, 0.99):
        k = int(np.searchsorted(cum, r) + 1)
        a2.axhline(r, color="#bbbbbb", lw=0.8, ls="--")
        a2.annotate(f"{r:.0%}: k={k}", (k, r), xytext=(4, -11), textcoords="offset points", fontsize=8, color=TEXT2)
    a2.set_xlabel("Số thành phần k"); a2.set_ylabel("Tỉ lệ phương sai tích lũy")
    a2.set_title("Phương sai giải thích (45 đặc trưng đã chuẩn hóa)")
    fig.tight_layout()
    return _save(fig, fig_dir, "D_pca_toa_do.png")


def fig_control_chart(res, fig_dir, speed=3, fold=0):
    """Biểu đồ kiểm soát T² và SPE: chuỗi [khối kiểm tra bình thường] -> [khối kiểm tra lỗi], phần gập 0."""
    X, info = res["X"], res["info"]
    mon = res["folds"][fold]["PCA T²+SPE"]["_fitted"]["model"].mon
    T2, SPE = mon.scores(X)
    t_th, q_th = mon.T2_lim_F_, mon.SPE_lim_JM_
    t_em, q_em = mon.T2_lim_emp_, mon.SPE_lim_emp_
    te = (info.block == fold).to_numpy() & (info.speed == speed).to_numpy()
    n_idx = np.where(te & (info.state == "normal").to_numpy())[0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), sharey="row")
    for j, f in enumerate(partD.FAULTS):
        f_idx = np.where(te & (info.state == f).to_numpy())[0]
        if len(f_idx) == 0:
            continue
        idx = np.r_[n_idx, f_idx]
        t = np.arange(len(idx)) * partD.HOP_SEC
        for i, (val, lt, le, lab) in enumerate([(T2, t_th, t_em, "T²"), (SPE, q_th, q_em, "SPE")]):
            ax = axes[i, j]
            ax.semilogy(t[:len(n_idx)], val[idx][:len(n_idx)], color=STATE_COLOR["normal"], lw=1.6, marker="o", ms=3)
            ax.semilogy(t[len(n_idx) - 1:], val[idx][len(n_idx) - 1:], color=STATE_COLOR[f], lw=1.6, marker="o", ms=3)
            ax.axhline(lt, color="#191919", ls=":", lw=1.1, label="giới hạn lý thuyết")
            ax.axhline(le, color="#191919", ls="--", lw=1.1, label="giới hạn thực nghiệm 99%")
            ax.axvline(len(n_idx) * partD.HOP_SEC, color="#bbbbbb", lw=1)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(f"bình thường → {partD.FAULT_VI[f]}")
            if i == 1:
                ax.set_xlabel("Thời gian trên chuỗi ghép (s)")
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"Biểu đồ kiểm soát PCA (tốc độ {speed}, phần gập {fold}; k = {mon.k})", y=1.01)
    fig.tight_layout()
    return _save(fig, fig_dir, "D_bieu_do_kiem_soat.png")


def fig_model_bars(res, fig_dir):
    """TPR từng lỗi, FAR, AUROC của 4 mô hình (trung bình ± độ lệch chuẩn, 5 phần gập):
    (a) một mô hình chung cho mọi tốc độ, (b) mỗi tốc độ một mô hình."""
    cats = [("FAR", "Báo động giả (FAR)")] + [(f"TPR_{f}", f"Phát hiện: {partD.FAULT_VI[f]}") for f in partD.FAULTS] \
        + [("AUROC", "AUROC")]
    panels = [("folds", "(a) Một mô hình chung cho cả 3 tốc độ")]
    if "folds_ps" in res:
        panels.append(("folds_ps", "(b) Mỗi tốc độ một mô hình riêng"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 3.3 * len(panels)), sharex=True, squeeze=False)
    w = 0.19
    x = np.arange(len(cats))
    for ax, (key, title) in zip(axes[:, 0], panels):
        folds = res[key]
        for i, name in enumerate(partD.MODEL_NAMES):
            mu = [np.mean([f[name][k] for f in folds]) for k, _ in cats]
            sd = [np.std([f[name][k] for f in folds], ddof=1) for k, _ in cats]
            ax.bar(x + (i - 1.5) * w, mu, w * 0.92, yerr=sd, color=MODEL_COLOR[name], label=name,
                   error_kw=dict(ecolor="#555555", lw=0.8, capsize=2))
        ax.axhline(partD.ALPHA, color="#191919", ls=":", lw=1)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, loc="left")
    axes[0, 0].annotate("α = 0.01", (-0.45, partD.ALPHA), xytext=(0, 3), textcoords="offset points", fontsize=8,
                        color=TEXT2)
    axes[-1, 0].set_xticks(x, [c for _, c in cats])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=8.5)
    fig.tight_layout()
    return _save(fig, fig_dir, "D_so_sanh_mo_hinh.png")


def fig_consecutive(res, fig_dir):
    cons = res["cons"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    for name in partD.MODEL_NAMES:
        c = cons[cons.model == name]
        a1.plot(c.m, c.FAR, marker="o", lw=2, ms=5, color=MODEL_COLOR[name], label=name)
        a2.plot(c.m, c.delay, marker="o", lw=2, ms=5, color=MODEL_COLOR[name], label=name)
    a1.set_xlabel("m (số cửa sổ báo động liên tiếp để xác nhận)"); a1.set_ylabel("FAR sau xác nhận")
    a2.set_xlabel("m"); a2.set_ylabel("Độ trễ phát hiện trung bình (s)")
    a1.set_title("Báo động giả giảm khi tăng m"); a2.set_title("Độ trễ tăng khi tăng m")
    a1.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir, "D_m_lien_tiep.png")


def fig_speed(res, fig_dir):
    """AUROC và FAR theo tốc độ kiểm tra cho các kịch bản độ bền (mô hình PCA và SVM một lớp)."""
    st = res["speed_table"]
    scen = list(dict.fromkeys(st.scenario))
    short = {s: s.replace("Trong phân phối — ", "Đã thấy: ").replace("Bỏ một tốc độ — ", "Chưa thấy: ") for s in scen}
    colors = dict(zip(scen, ["#257de0", "#00b894", "#6a4ce2", "#f47230", "#f2a600"]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharex=True)
    for j, name in enumerate(["PCA T²+SPE", "SVM một lớp"]):
        for i, (col, lab) in enumerate([("AUROC_mean", "AUROC"), ("FAR_mean", "FAR")]):
            ax = axes[i, j]
            w = 0.8 / len(scen)
            for k, s in enumerate(scen):
                d = st[(st.scenario == s) & (st.model == name)].sort_values("speed")
                ax.bar(d.speed + (k - (len(scen) - 1) / 2) * w, d[col], w * 0.92, color=colors[s], label=short[s])
            ax.set_ylim(0, 1.05)
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 1:
                ax.set_xticks([1, 2, 3], ["tốc độ 1", "tốc độ 2", "tốc độ 3"])
    axes[1, 0].axhline(partD.ALPHA, color="#191919", ls=":", lw=1)
    axes[1, 1].axhline(partD.ALPHA, color="#191919", ls=":", lw=1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=8.5)
    fig.tight_layout()
    return _save(fig, fig_dir, "D_do_ben_toc_do.png")


def fig_spe_contrib(res, fig_dir, fold=0):
    """Đóng góp trung bình của từng đặc trưng vào SPE (bình phương phần dư chuẩn hóa) theo trạng thái."""
    X, info, names = res["X"], res["info"], res["names"]
    mon = res["folds"][fold]["PCA T²+SPE"]["_fitted"]["model"].mon
    Z = (X - mon.mean_) / mon.std_
    E = Z - (Z @ mon.P_) @ mon.P_.T
    te = (info.block == fold).to_numpy()
    rows = []
    for st in ["normal"] + partD.FAULTS:
        m = te & (info.state == st).to_numpy()
        rows.append((E[m]**2).mean(0))
    M = np.log10(np.array(rows) + 1e-3)
    axis_name = {"0": "x", "1": "y", "2": "z"}
    labels = [f"{axis_name[n.split('_')[0]]}·{n.split('_', 1)[1]}" for n in names]
    fig, ax = plt.subplots(figsize=(12, 2.6))
    im = ax.imshow(M, aspect="auto", cmap="Blues")
    ax.set_yticks(range(4), [partD.FAULT_VI[s] for s in ["normal"] + partD.FAULTS])
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("log10 đóng góp SPE", fontsize=8)
    ax.set_title(f"Đóng góp của từng đặc trưng vào SPE (khối kiểm tra phần gập {fold}) — band0 thấp nhất … band11 gần 50 Hz")
    return _save(fig, fig_dir, "D_dong_gop_SPE.png")


def fig_cwru_fs(t_fs, fig_dir):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3))
    for i, name in enumerate(["PCA T²+SPE", "SVM một lớp"]):
        d = t_fs[t_fs["Mô hình"] == name]
        a1.plot(d["fs (Hz)"], d["TPR_mean"], marker="o", lw=2, color=SERIES[i * 2], label=name)
        a2.plot(d["fs (Hz)"], d["FAR_mean"], marker="o", lw=2, color=SERIES[i * 2], label=name)
    for ax in (a1, a2):
        ax.set_xscale("log"); ax.set_xlabel("Tần số lấy mẫu (Hz)")
        ax.axvline(100, color="#bbbbbb", lw=1, ls="--")
        ax.annotate("điện thoại\n(~100 Hz)", (100, 0.05), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=TEXT2)
    a1.set_ylabel("Tỷ lệ phát hiện (TPR)"); a2.set_ylabel("FAR")
    a1.set_ylim(0, 1.05); a2.set_ylim(0, 0.3)
    a1.set_title("CWRU: phát hiện lỗi ổ lăn khi hạ fs"); a2.set_title("CWRU: báo động giả khi hạ fs")
    a1.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir, "D_cwru_ha_tan_so.png")


def make_all(res, fig_dir):
    paths = [fig_signals(res, fig_dir), fig_spectra(res, fig_dir), fig_pca_scores(res, fig_dir),
             fig_control_chart(res, fig_dir), fig_model_bars(res, fig_dir), fig_consecutive(res, fig_dir),
             fig_speed(res, fig_dir), fig_spe_contrib(res, fig_dir)]
    return paths
