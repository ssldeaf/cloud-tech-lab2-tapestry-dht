"""Дискретно-событийный движок, общий для обоих алгоритмов.

Движок хранит «истину о мире»: кто жив, инкарнации узлов, глобальный
префиксный индекс живых узлов (по нему определяется узел, отвечающий за ключ),
и ведёт учёт метрик. Алгоритм (Tapestry или PingPong) видит мир только через
свои таблицы и узнаёт об отказах только по тайм-аутам и heartbeat-сообщениям.

Допущение: поиск обрабатывается атомарно в момент его запуска (он длится
доли секунды, а характерное время churn — десятки секунд). Задержка поиска
при этом считается честно: сумма задержек хопов, тайм-аутов и ответа.
"""
import heapq
import math
from collections import defaultdict

import numpy as np


class PrefixIndex:
    """Группы живых узлов по префиксу длины l цифр (основание B = 2**bpd)."""

    def __init__(self, ids, bpd):
        self.ids = ids
        self.bpd = bpd
        self.L = 32 // bpd
        self.B = 1 << bpd
        self.groups = [dict() for _ in range(self.L + 1)]

    def pref(self, idv, l):
        return (idv >> (32 - self.bpd * l)) if l else 0

    def add(self, n):
        idv = int(self.ids[n])
        for l in range(self.L + 1):
            self.groups[l].setdefault(self.pref(idv, l), set()).add(n)

    def remove(self, n):
        idv = int(self.ids[n])
        for l in range(self.L + 1):
            p = self.pref(idv, l)
            s = self.groups[l][p]
            s.discard(n)
            if not s:
                del self.groups[l][p]

    def root(self, key):
        """Корень ключа по правилу surrogate routing Tapestry при полном знании."""
        g = self.groups[0].get(0)
        if not g:
            return -1
        p, bpd, mask = 0, self.bpd, self.B - 1
        for l in range(self.L):
            if len(g) == 1:
                break
            kd = (key >> (32 - bpd * (l + 1))) & mask
            for j in range(self.B):
                q = (p << bpd) | ((kd + j) & mask)
                g2 = self.groups[l + 1].get(q)
                if g2:
                    p, g = q, g2
                    break
        return next(iter(g))


class Sim:
    def __init__(self, cfg, trace, algo_cls, run_heartbeats=True):
        self.cfg = cfg
        self.tr = trace
        self.N = trace.N
        self.alive = trace.alive0.copy()
        self.inc = np.zeros(self.N, dtype=np.int64)       # номер инкарнации узла
        bpd = int(round(math.log2(cfg["tapestry"]["base"])))
        self.pidx = PrefixIndex(trace.ids, bpd)
        for n in np.flatnonzero(self.alive):
            self.pidx.add(int(n))

        self.heap = []
        self._seq = 0
        self.t = 0.0
        self.run_heartbeats = run_heartbeats

        self.bin_w = cfg["bin_s"]
        self.nbins = int(math.ceil(trace.T1 / self.bin_w)) + 1
        self.maint = defaultdict(lambda: np.zeros(self.nbins))
        self.lookups = []
        self.samples = []
        self.pending = {}          # (узел, инкарнация) -> [t_fail, множество держателей ссылок]
        self.recovery = []

        self.algo = algo_cls(self)

    # --- служебное -------------------------------------------------------
    def schedule(self, t, kind, payload):
        self._seq += 1
        heapq.heappush(self.heap, (t, self._seq, kind, payload))

    def add_maint(self, t, cat, count):
        self.maint[cat][min(int(t // self.bin_w), self.nbins - 1)] += count

    def alive_list(self):
        return np.flatnonzero(self.alive)

    # учёт времени восстановления ссылок на упавший узел
    def purge(self, holder, x, t, inc_entry=None):
        key = (int(x), int(self.inc[x] if inc_entry is None else inc_entry))
        rec = self.pending.get(key)
        if rec is not None:
            rec[1].discard(int(holder))
            if not rec[1]:
                self._done(key, t, censored=False)

    def _done(self, key, t, censored):
        rec = self.pending.pop(key)
        self.recovery.append((key[0], key[1], rec[0], t, censored, rec[2]))

    # --- основной цикл ----------------------------------------------------
    def run(self):
        tr, cfg = self.tr, self.cfg
        for t, typ, n in tr.events:
            self.schedule(t, typ, n)
        for i in range(len(tr.q_t)):
            self.schedule(float(tr.q_t[i]), "lookup", i)
        hb = cfg["heartbeat_s"]
        rng_hb = np.random.default_rng(cfg["seed"] + 5)
        if self.run_heartbeats:
            for n, ph in enumerate(rng_hb.uniform(0, hb, self.N)):
                self.schedule(float(ph), "hb", n)
        self.schedule(0.0, "sample", None)

        algo = self.algo
        while self.heap:
            t, _, kind, p = heapq.heappop(self.heap)
            if t > tr.T1:
                break
            self.t = t
            if kind == "lookup":
                self._lookup(p, t)
            elif kind == "hb":
                if self.alive[p]:
                    algo.heartbeat(p, t)
                self.schedule(t + hb, "hb", p)
            elif kind == "repair":
                algo.repair(*p, t)
            elif kind == "call":
                p[0](*p[1], t)
            elif kind == "fail":
                self._fail(p, t)
            elif kind == "join":
                self._join(p, t)
            elif kind == "sample":
                ent, stale = algo.sample()
                self.samples.append((t, int(self.alive.sum()), ent, stale))
                self.schedule(t + cfg["sample_s"], "sample", None)
        # незавершённые восстановления — цензурированы концом моделирования
        for key in list(self.pending):
            self._done(key, tr.T1, censored=True)
        return self

    def _lookup(self, i, t):
        tr = self.tr
        al = self.alive_list()
        src = int(al[int(tr.q_u[i] * len(al))])
        key = int(tr.q_key[i])
        root = self.pidx.root(key)
        r = self.algo.lookup(src, key, t, root)
        self.lookups.append((t, src, root, r["found"], r["success"], r["timed_out"],
                             r["hops"], r["latency"], r["msgs"], r["timeouts"]))

    def _fail(self, x, t):
        if not self.alive[x]:
            return
        self.alive[x] = False
        self.pidx.remove(x)
        # держатель ссылки, который сам умер, больше не держит устаревшую ссылку
        for key, rec in list(self.pending.items()):
            if x in rec[1]:
                rec[1].discard(x)
                if not rec[1]:
                    self._done(key, t, censored=False)
        self.algo.on_fail(x, t)
        holders = set(int(h) for h in self.algo.holders(x))
        key = (int(x), int(self.inc[x]))
        self.pending[key] = [t, holders, len(holders)]
        if not holders:
            self._done(key, t, censored=False)

    def _join(self, x, t):
        if self.alive[x]:
            return
        key = (int(x), int(self.inc[x]))
        if key in self.pending and self.algo.revive_same_id:
            # Tapestry: узел вернулся с тем же ID — старые ссылки снова верны
            self._done(key, t, censored=True)
        self.alive[x] = True
        self.inc[x] += 1
        self.pidx.add(x)
        self.algo.on_join(x, t)
