"""Запуск эксперимента: python run.py config/exp2_churn.json [--algo tapestry|pingpong|all] [--sweeps]

Результаты пишутся в results/<имя эксперимента>/:
  <algo>_lookups.csv   — по одной строке на поиск
  <algo>_maint.csv     — служебные сообщения по корзинам времени
  <algo>_samples.csv   — число живых узлов и устаревших записей во времени
  <algo>_state.csv     — размер таблицы маршрутизации каждого узла (конец прогона)
  <algo>_recovery.csv  — время очистки ссылок на каждый упавший узел
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd

from sim.engine import Sim
from sim.pingpong import PingPong
from sim.tapestry import Tapestry
from sim.trace import make_trace

ALGOS = {"tapestry": Tapestry, "pingpong": PingPong}


def run_one(cfg, trace, algo_key, outdir, heartbeats=True):
    t0 = time.time()
    sim = Sim(cfg, trace, ALGOS[algo_key], run_heartbeats=heartbeats).run()
    name = algo_key
    lk = pd.DataFrame(sim.lookups, columns=["t", "src", "root", "found", "success", "timed_out",
                                            "hops", "latency_s", "msgs", "timeouts"])
    lk.to_csv(f"{outdir}/{name}_lookups.csv", index=False)
    bins = np.arange(sim.nbins) * sim.bin_w
    m = pd.DataFrame({"t": bins})
    for cat in ("heartbeat", "repair", "join"):
        m[cat] = sim.maint[cat] if cat in sim.maint else 0.0
    m.to_csv(f"{outdir}/{name}_maint.csv", index=False)
    pd.DataFrame(sim.samples, columns=["t", "alive", "entries", "stale"]).to_csv(
        f"{outdir}/{name}_samples.csv", index=False)
    st = sim.algo.state()
    pd.DataFrame(st).to_csv(f"{outdir}/{name}_state.csv", index=False)
    pd.DataFrame(sim.recovery, columns=["node", "inc", "t_fail", "t_done", "censored", "holders0"]).to_csv(
        f"{outdir}/{name}_recovery.csv", index=False)
    print(f"[{cfg['name']}/{name}] {len(lk)} lookups, success={lk.success.mean():.4f}, "
          f"hops={lk.hops[lk.success].mean():.3f}, lat={lk.latency_s[lk.success].mean()*1000:.1f} ms, "
          f"msgs={lk.msgs[lk.success].mean():.1f}, {time.time()-t0:.0f} s", flush=True)
    return sim


def sweeps(cfg, outdir):
    """Доп. анализ для стабильной сети: основание B у Tapestry и TTL у ping-pong."""
    n = cfg["sweep_queries"]
    rows = []
    for b in cfg["sweep_bases"]:
        c = copy.deepcopy(cfg)
        c["tapestry"]["base"] = b
        c["n_queries"] = n
        tr = make_trace(c)
        sim = Sim(c, tr, Tapestry, run_heartbeats=False).run()
        lk = pd.DataFrame(sim.lookups, columns=["t", "src", "root", "found", "success", "timed_out",
                                                "hops", "latency_s", "msgs", "timeouts"])
        st = sim.algo.state()
        rows.append(dict(base=b, success=lk.success.mean(), hops_mean=lk.hops.mean(), hops_std=lk.hops.std(),
                         latency_ms=lk.latency_s.mean() * 1000, msgs_mean=lk.msgs.mean(),
                         state_entries=st["entries"].mean(), state_primary=st["primary"].mean()))
        print("base", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{outdir}/sweep_tapestry_base.csv", index=False)

    c = copy.deepcopy(cfg)
    c["n_queries"] = n
    tr = make_trace(c)
    sim = Sim(c, tr, PingPong, run_heartbeats=False)
    pp = sim.algo
    rows = []
    for ttl in cfg["sweep_ttls"]:
        res = []
        for i in range(n):
            al = sim.alive_list()
            src = int(al[int(tr.q_u[i] * len(al))])
            root = sim.pidx.root(int(tr.q_key[i]))
            res.append(pp.lookup(src, int(tr.q_key[i]), 0.0, root, ttl=ttl))
        df = pd.DataFrame(res)
        ok = df.success
        rows.append(dict(ttl=ttl, success=ok.mean(), msgs_mean=df.msgs.mean(),
                         hops_mean=df.hops[ok].mean(), latency_ms=df.latency[ok].mean() * 1000))
        print("ttl", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{outdir}/sweep_pingpong_ttl.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--algo", default="all")
    ap.add_argument("--sweeps", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    outdir = os.path.join("results", cfg["name"])
    os.makedirs(outdir, exist_ok=True)
    if a.sweeps:
        sweeps(cfg, outdir)
        return
    trace = make_trace(cfg)
    keys = list(ALGOS) if a.algo == "all" else [a.algo]
    for k in keys:
        run_one(cfg, trace, k, outdir)


if __name__ == "__main__":
    main()
