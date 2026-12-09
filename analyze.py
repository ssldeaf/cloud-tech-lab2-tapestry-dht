"""Анализ результатов: python analyze.py  ->  results/summary.csv, results/*.csv, figures/*.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

EXPS = [("exp1_stable", "Эксп. 1: стабильная сеть"),
        ("exp2_churn", "Эксп. 2: churn"),
        ("exp3_mass_failure", "Эксп. 3: churn + массовый отказ 8%")]
ALGS = [("tapestry", "Tapestry"), ("pingpong", "Ping-pong")]
COL = {"tapestry": "#1f5fa8", "pingpong": "#9a9a9a"}
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "figure.dpi": 130})


def load(exp, alg):
    d = f"results/{exp}"
    r = {k: pd.read_csv(f"{d}/{alg}_{k}.csv") for k in ("lookups", "maint", "samples", "state", "recovery")}
    r["cfg"] = json.load(open(f"config/{exp}.json", encoding="utf-8"))
    return r


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=x.mean(), std=x.std(ddof=1), median=np.median(x), p95=np.percentile(x, 95), max=x.max())


def maint_rate(r):
    cfg = r["cfg"]
    T0, T1 = cfg["warmup_s"], cfg["warmup_s"] + cfg["duration_s"]
    m = r["maint"]
    m = m[(m.t >= T0) & (m.t < T1)]
    s = r["samples"]
    alive = s[(s.t >= T0) & (s.t <= T1)].alive.mean()
    dur = T1 - T0
    out = {c: m[c].sum() / alive / dur for c in ("heartbeat", "repair", "join")}
    out["total"] = sum(out.values())
    return out


def ts(r, width):
    """Временные ряды по окнам ширины width секунд."""
    lk = r["lookups"].copy()
    lk["w"] = (lk.t // width) * width
    g = lk.groupby("w")
    okl = lk[lk.success]
    gs = okl.groupby("w")
    out = pd.DataFrame({"success": g.success.mean(), "n": g.size(),
                        "latency_ms": gs.latency_s.mean() * 1000, "hops": gs.hops.mean(),
                        "msgs": gs.msgs.mean(), "timeouts": g.timeouts.mean()})
    m = r["maint"].copy()
    s = r["samples"].copy()
    s["w"] = (s.t // width) * width
    alive = s.groupby("w").alive.mean()
    stale = s.groupby("w").apply(lambda d: (d.stale / d.entries).mean(), include_groups=False)
    m["w"] = (m.t // width) * width
    mm = m.groupby("w")[["heartbeat", "repair", "join"]].sum().sum(axis=1)
    out["maint_per_node_s"] = (mm / alive / width).reindex(out.index)
    out["stale_share"] = stale.reindex(out.index)
    out["alive"] = alive.reindex(out.index)
    return out


def recovery_exp3(r, alg):
    """Время восстановления после массового отказа по четырём признакам."""
    cfg = r["cfg"]
    tf = cfg["warmup_s"] + cfg["duration_s"] * cfg["mass_failure"]["at_fraction"]
    res = {}
    # 1) успешность поиска, окна 10 с
    w = 10.0
    t = ts(r, w)
    base = t[(t.index >= tf - 600) & (t.index < tf)]
    b = (base.success * base.n).sum() / base.n.sum()
    after = t[t.index >= tf]
    nmean = base.n.mean()
    thr = b - 2 * np.sqrt(max(b * (1 - b), 1e-4) / nmean)
    res["success_base"] = b
    res["success_min_after"] = after.success.iloc[:12].min()
    res["success_recovery_s"] = _first_stable(after.success >= thr, after.index, tf, w)
    # 2) средняя задержка, окна 10 с
    lb = base.latency_ms.mean()
    lsd = base.latency_ms.std()
    res["latency_base_ms"] = lb
    res["latency_peak_ms"] = after.latency_ms.iloc[:12].max()
    res["latency_recovery_s"] = _first_stable(after.latency_ms <= lb + 2 * lsd, after.index, tf, w)
    # 3) доля устаревших записей в таблицах (выборки раз в 5 с)
    s = r["samples"]
    sh = s.stale / s.entries
    sb = sh[(s.t >= tf - 600) & (s.t < tf)]
    sa = s.t >= tf
    res["stale_base"] = sb.mean()
    res["stale_peak"] = sh[sa].max()
    res["stale_recovery_s"] = _first_stable((sh[sa] <= sb.mean() + 2 * sb.std()).values,
                                            s.t[sa].values, tf, 5.0)
    # 4) время, за которое все живые узлы удалили ссылки на жертв отказа
    rec = r["recovery"]
    v = rec[np.isclose(rec.t_fail, tf)]
    res["victims"] = len(v)
    res["victim_refs_purged_s"] = (v.t_done - v.t_fail).max()
    return res


def _first_stable(ok, times, tf, w, k=3):
    ok = np.asarray(ok, dtype=bool)
    times = np.asarray(times, dtype=float)
    if ok[:k].all():
        return 0.0
    for i in range(len(ok) - k + 1):
        if ok[i:i + k].all():
            return float(times[i] - tf)
    return float("nan")


def main():
    R = {(e, a): load(e, a) for e, _ in EXPS for a, _ in ALGS}
    rows = []
    for e, en in EXPS:
        for a, an in ALGS:
            r = R[(e, a)]
            lk = r["lookups"]
            ok = lk[lk.success]
            h, l, m = stats(ok.hops), stats(ok.latency_s * 1000), stats(ok.msgs)
            st = r["state"]
            mr = maint_rate(r)
            rec = r["recovery"]
            rec_nc = rec[~rec.censored]
            row = dict(exp=e, algo=an, lookups=len(lk), success_pct=100 * lk.success.mean(),
                       wrong_root=int((~lk.timed_out & (lk.found != lk.root)).sum()),
                       timed_out=int(lk.timed_out.sum()),
                       hops_mean=h["mean"], hops_std=h["std"], hops_median=h["median"], hops_p95=h["p95"],
                       lat_mean_ms=l["mean"], lat_std_ms=l["std"], lat_median_ms=l["median"], lat_p95_ms=l["p95"],
                       msgs_mean=m["mean"], msgs_std=m["std"], msgs_median=m["median"],
                       timeouts_per_lookup=lk.timeouts.mean(),
                       state_mean=st.entries.mean(), state_std=st.entries.std(),
                       state_primary=st.primary.mean(), backpointers=st.backpointers.mean(),
                       maint_hb=mr["heartbeat"], maint_repair=mr["repair"], maint_join=mr["join"],
                       maint_total=mr["total"])
            if e != "exp1_stable":
                dt = rec_nc.t_done - rec_nc.t_fail
                row.update(purge_mean_s=dt.mean(), purge_median_s=dt.median(), purge_p95_s=dt.quantile(.95),
                           purge_censored_pct=100 * rec.censored.mean(), failures=len(rec))
            if e == "exp3_mass_failure":
                row.update({f"rec_{k}": v for k, v in recovery_exp3(r, a).items()})
            rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv("results/summary.csv", index=False)
    with pd.option_context("display.max_columns", 100, "display.width", 250):
        print(S.round(3).T.to_string())

    # распределения хопов -------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (e, en) in zip(axs, EXPS):
        for k, (a, an) in enumerate(ALGS):
            ok = R[(e, a)]["lookups"].query("success")
            vc = ok.hops.value_counts(normalize=True).sort_index()
            ax.bar(vc.index + (k - 0.5) * 0.4, vc.values * 100, width=0.4, color=COL[a],
                   label=f"{an} (ср. {ok.hops.mean():.2f})")
        ax.set_title(en)
        ax.set_xlabel("число хопов")
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("доля успешных поисков, %")
    fig.tight_layout()
    fig.savefig(f"{FIG}/hops_distribution.png")
    plt.close(fig)

    # boxplot задержки и трафика -----------------------------------------
    for col, fname, ylabel, logy, scale in [("latency_s", "latency_box.png", "задержка поиска, мс", False, 1000),
                                             ("msgs", "msgs_box.png", "сообщений на успешный поиск", True, 1)]:
        fig, ax = plt.subplots(figsize=(9, 3.8))
        data, pos, cols = [], [], []
        for i, (e, en) in enumerate(EXPS):
            for k, (a, an) in enumerate(ALGS):
                ok = R[(e, a)]["lookups"].query("success")
                data.append(ok[col].values * scale)
                pos.append(i * 3 + k)
                cols.append(COL[a])
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                        showmeans=True, meanprops=dict(marker="o", markerfacecolor="white",
                                                       markeredgecolor="black", markersize=4))
        for p, c in zip(bp["boxes"], cols):
            p.set_facecolor(c)
            p.set_alpha(0.85)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticks([0.5, 3.5, 6.5])
        ax.set_xticklabels([en for _, en in EXPS])
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.legend([bp["boxes"][0], bp["boxes"][1]], [an for _, an in ALGS], frameon=False)
        ax.set_title("ящик — квартили, усы — 1,5 IQR, кружок — среднее (выбросы не показаны)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{FIG}/{fname}")
        plt.close(fig)

    # размер таблицы маршрутизации ----------------------------------------
    st_t = R[("exp1_stable", "tapestry")]["state"]
    st_p = R[("exp1_stable", "pingpong")]["state"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    ax = axs[0]
    labels = ["Tapestry:\nосновные", "Tapestry:\nвсе записи\n(с резервными)", "Tapestry:\nобратные\nуказатели",
              "Ping-pong:\nсоседи"]
    vals = [st_t.primary.mean(), st_t.entries.mean(), st_t.backpointers.mean(), st_p.entries.mean()]
    errs = [st_t.primary.std(), st_t.entries.std(), st_t.backpointers.std(), st_p.entries.std()]
    ax.bar(range(4), vals, yerr=errs, capsize=4, color=[COL["tapestry"]] * 3 + [COL["pingpong"]],
           alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + errs[i] + 2, f"{v:.1f}", ha="center")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("записей на узел (среднее ± σ)")
    ax.set_title("Размер состояния узла, эксп. 1")
    ax = axs[1]
    ax.hist(st_t.entries, bins=30, color=COL["tapestry"], alpha=0.85, label="Tapestry, все записи")
    ax.hist(st_p.entries, bins=np.arange(0, st_p.entries.max() + 2) - 0.5, color=COL["pingpong"],
            alpha=0.9, label="Ping-pong, степень узла")
    ax.set_xlabel("записей в таблице узла")
    ax.set_ylabel("число узлов")
    ax.legend(frameon=False)
    ax.set_title("Распределение по узлам")
    fig.tight_layout()
    fig.savefig(f"{FIG}/state_size.png")
    plt.close(fig)

    # свипы ------------------------------------------------------------------
    sb = pd.read_csv("results/exp1_stable/sweep_tapestry_base.csv")
    stl = pd.read_csv("results/exp1_stable/sweep_pingpong_ttl.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    ax = axs[0]
    ax.plot(sb.state_entries, sb.hops_mean, "o-", color=COL["tapestry"])
    for _, r in sb.iterrows():
        ax.annotate(f"B={int(r.base)}, {r.latency_ms:.0f} мс", (r.state_entries, r.hops_mean),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1000"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(15, 2000)
    ax.set_xlabel("записей в таблице узла (с резервными), лог. шкала")
    ax.set_ylabel("среднее число хопов")
    ax.set_title("Tapestry: основание B — компромисс хопы/состояние")
    ax = axs[1]
    ax.plot(stl.ttl, stl.success * 100, "o-", color="black", label="успешность, %")
    ax.set_xlabel("TTL")
    ax.set_ylabel("успешные поиски, %")
    ax2 = ax.twinx()
    ax2.plot(stl.ttl, stl.msgs_mean, "s--", color=COL["pingpong"], label="сообщений на поиск")
    ax2.set_yscale("log")
    ax2.set_ylabel("сообщений на поиск (лог.)")
    ax2.spines["right"].set_visible(True)
    ax.set_title("Ping-pong: TTL — компромисс охват/трафик")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/sweeps.png")
    plt.close(fig)

    # временные ряды всех трёх экспериментов -------------------------------------------
    for e, en in EXPS:
        panels = [("success", "успешные, %", 100, False), ("hops", "хопы, среднее", 1, False),
                  ("latency_ms", "задержка, мс", 1, False), ("msgs", "сообщ./поиск", 1, True),
                  ("maint_per_node_s", "служебн. сообщ.\nна узел в с", 1, False),
                  ("stale_share", "устаревших\nзаписей, %", 100, False)]
        if not R[(e, "tapestry")]["cfg"].get("churn"):
            panels = panels[:-1]          # в стабильной сети устаревших записей нет
        fig, axs = plt.subplots(len(panels), 1, figsize=(10, 2.1 * len(panels)), sharex=True)
        cfg = R[(e, "tapestry")]["cfg"]
        for a, an in ALGS:
            t = ts(R[(e, a)], 60.0)
            t = t[t.index >= cfg["warmup_s"]]
            x = t.index / 60
            for ax, (col, lab, k, logy) in zip(axs, panels):
                ax.plot(x, t[col] * k, color=COL[a], label=an)
        for ax, (col, lab, k, logy) in zip(axs, panels):
            ax.set_ylabel(lab)
            if logy:
                ax.set_yscale("log")
        axs[0].set_ylim(98.9, 100.1)
        axs[-1].set_xlabel("время моделирования, мин (окна 60 с)")
        axs[0].legend(frameon=False, ncol=2, loc="lower left")
        if cfg.get("mass_failure"):
            tf = (cfg["warmup_s"] + cfg["duration_s"] * cfg["mass_failure"]["at_fraction"]) / 60
            for ax in axs:
                ax.axvline(tf, color="#c0392b", lw=1, ls="--")
            axs[0].text(tf, 99.0, " отказ 8% узлов", color="#c0392b", va="bottom", fontsize=8)
        axs[0].set_title(en)
        fig.tight_layout()
        fig.savefig(f"{FIG}/timeseries_{e}.png")
        plt.close(fig)

    # доля неуспешных поисков по экспериментам ---------------------------------------
    fig, ax = plt.subplots(figsize=(9, 3.4))
    labels, vals, cols = [], [], []
    for e, en in EXPS:
        for a, an in ALGS:
            row = S[(S.exp == e) & (S.algo == an)].iloc[0]
            labels.append(f"{an}\n{en.split(':')[0]}")
            vals.append(100 - row.success_pct)
            cols.append(COL[a])
    for e in ("exp2_churn", "exp3_mass_failure"):
        lk = pd.read_csv(f"results/{e}_k1/tapestry_lookups.csv")
        labels.append(f"Tapestry K = 1\n{dict(EXPS)[e].split(':')[0]}")
        vals.append(100 * (1 - lk.success.mean()))
        cols.append("#c0392b")
    ax.bar(range(len(vals)), vals, color=cols)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(0, 10)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.15 + 0.001, f"{v:.3f}%" if v < 1 else f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("неуспешных поисков, % (симлог-шкала)")
    ax.set_title("Доля неуспешных поисков (100 % − Success Rate)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/failure_rate.png")
    plt.close(fig)

    # крупный план восстановления в эксп. 3 ---------------------------------------
    e = "exp3_mass_failure"
    cfg = R[(e, "tapestry")]["cfg"]
    tf = cfg["warmup_s"] + cfg["duration_s"] * cfg["mass_failure"]["at_fraction"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, an in ALGS:
        r = R[(e, a)]
        t = ts(r, 10.0)
        t = t[(t.index >= tf - 180) & (t.index <= tf + 300)]
        axs[0].plot(t.index - tf, t.latency_ms, color=COL[a], label=an)
        axs[1].plot(t.index - tf, t.timeouts, color=COL[a], label=an)
        s = r["samples"]
        s = s[(s.t >= tf - 180) & (s.t <= tf + 300)]
        axs[2].plot(s.t - tf, s.stale / s.entries * 100, color=COL[a], label=an)
    axs[0].set_ylabel("средняя задержка, мс (окна 10 с)")
    axs[1].set_ylabel("тайм-аутов на поиск (окна 10 с)")
    axs[2].set_ylabel("устаревших записей, %")
    for ax in axs:
        ax.axvline(0, color="#c0392b", lw=1, ls="--")
        ax.set_xlabel("секунд от массового отказа")
    axs[0].legend(frameon=False)
    fig.suptitle("Эксп. 3: восстановление после одновременного отказа 108 узлов (8%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIG}/exp3_recovery_zoom.png")
    plt.close(fig)

    # время очистки ссылок на упавший узел (эксп. 2) ------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for a, an in ALGS:
        rec = R[("exp2_churn", a)]["recovery"]
        rec = rec[~rec.censored]
        ax.hist(rec.t_done - rec.t_fail, bins=np.arange(0, 31, 1), alpha=0.75, color=COL[a],
                label=f"{an}: медиана {(rec.t_done - rec.t_fail).median():.1f} с")
    ax.set_xlabel("время до удаления всех ссылок на упавший узел, с")
    ax.set_ylabel("число отказов")
    ax.legend(frameon=False)
    ax.set_title("Эксп. 2: время восстановления таблиц после отказа узла")
    fig.tight_layout()
    fig.savefig(f"{FIG}/exp2_purge_time.png")
    plt.close(fig)

    # стоимость поддержки ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.4))
    xl = []
    i = 0
    for e, en in EXPS:
        for a, an in ALGS:
            row = S[(S.exp == e) & (S.algo == an)].iloc[0]
            bottom = 0
            for cat, c, lab in [("maint_hb", "#5b8fd1", "heartbeat"), ("maint_repair", "#e0a030", "ремонт"),
                                ("maint_join", "#6aa86a", "присоединение")]:
                ax.bar(i, row[cat], bottom=bottom, color=c, label=lab if i == 0 else None)
                bottom += row[cat]
            ax.text(i, bottom + 0.05, f"{bottom:.2f}", ha="center", fontsize=8)
            xl.append(f"{an}\n{en.split(':')[0]}")
            i += 1
    ax.set_xticks(range(i))
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel("служебных сообщений на узел в секунду")
    ax.legend(frameon=False)
    ax.set_title("Стоимость поддержки (Maintenance Overhead)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/maintenance.png")
    plt.close(fig)
    # время восстановления: столбчатая диаграмма ------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 3.4))
    groups = [("Эксп. 2: очистка ссылок\nна упавший узел (среднее)", "exp2_churn", "purge_mean_s"),
              ("Эксп. 3: возврат\nзадержки к норме", "exp3_mass_failure", "rec_latency_recovery_s"),
              ("Эксп. 3: возврат доли\nустаревших записей", "exp3_mass_failure", "rec_stale_recovery_s"),
              ("Эксп. 3: все ссылки\nна 108 упавших удалены", "exp3_mass_failure", "rec_victim_refs_purged_s"),
              ("Эксп. 3: возврат\nуспешности", "exp3_mass_failure", "rec_success_recovery_s")]
    for k, (a, an) in enumerate(ALGS):
        vals = [S[(S.exp == e) & (S.algo == an)].iloc[0][c] for _, e, c in groups]
        xs = np.arange(len(groups)) + (k - 0.5) * 0.38
        ax.bar(xs, vals, width=0.38, color=COL[a], label=an)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.5, f"{v:.0f} с", ha="center", fontsize=8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g for g, _, _ in groups], fontsize=8)
    ax.set_ylabel("время восстановления, с")
    ax.set_ylim(0, 40)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("Время восстановления (Recovery Time) по разным признакам; период heartbeat — 30 с", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/recovery_bars.png")
    plt.close(fig)

    # абляция: Tapestry без резервных соседей (K = 1) ----------------------------------
    rows = []
    for e, en in EXPS[1:]:
        for k, ex in [(3, e), (1, e + "_k1")]:
            lk = pd.read_csv(f"results/{ex}/tapestry_lookups.csv")
            ok = lk[lk.success]
            st = pd.read_csv(f"results/{ex}/tapestry_state.csv")
            r = load(ex, "tapestry") if os.path.exists(f"config/{ex}.json") else None
            rows.append(dict(exp=e, K=k, success_pct=100 * lk.success.mean(),
                             wrong_root=int((~lk.timed_out & (lk.found != lk.root)).sum()),
                             timed_out=int(lk.timed_out.sum()), hops_mean=ok.hops.mean(),
                             lat_mean_ms=ok.latency_s.mean() * 1000, timeouts_per_lookup=lk.timeouts.mean(),
                             state_mean=st.entries.mean(), maint_total=maint_rate(r)["total"]))
    A = pd.DataFrame(rows)
    A.to_csv("results/ablation_k1.csv", index=False)
    print(A.round(3).to_string())
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for k, ex, c in [(3, "exp3_mass_failure", COL["tapestry"]), (1, "exp3_mass_failure_k1", "#c0392b")]:
        r = load(ex, "tapestry")
        cfg = r["cfg"]
        tfm = cfg["warmup_s"] + cfg["duration_s"] * cfg["mass_failure"]["at_fraction"]
        t = ts(r, 60.0)
        ax.plot(t.index / 60, t.success * 100, color=c, label=f"Tapestry, K = {k}")
    ax.axvline(tfm / 60, color="#c0392b", lw=1, ls="--")
    ax.text(tfm / 60, 99.5, " отказ 8% узлов", color="#c0392b", fontsize=8)
    ax.set_ylabel("успешные поиски, % (окна 60 с)")
    ax.set_xlabel("время моделирования, мин")
    ax.set_title("Эксп. 3: роль резервных соседей — без них ≈5% поисков приходят не в тот корень", fontsize=10)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/ablation_k1.png")
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
