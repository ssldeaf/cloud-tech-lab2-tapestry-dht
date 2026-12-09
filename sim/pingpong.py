"""Базовый алгоритм ping-pong (неструктурированная сеть в духе Gnutella 0.4).

* Оверлей — неориентированный случайный граф: при входе узел открывает
  m соединений к случайным живым узлам (из кэша известных узлов).
* Поддержка: раз в heartbeat_s узел шлёт Ping каждому соседу и ждёт Pong;
  неответивший сосед удаляется; если степень упала ниже min_degree,
  узел находит новых соседей (запрос к кэшу + рукопожатие).
* Поиск: Query рассылается затоплением (flooding) с TTL; каждый узел
  пересылает первую копию всем соседям, кроме отправителя; дубликаты
  отбрасываются. Узел, отвечающий за ключ, шлёт QueryHit обратно по пути,
  которым пришёл запрос.

Расчёт затопления: узел пересылает, если его хоп-расстояние от источника < TTL;
время прихода к цели — кратчайший по задержке путь не длиннее TTL хопов
(Беллман–Форд с ограничением по числу хопов). Сообщения считаются честно:
источник шлёт deg сообщений, каждый пересылающий — deg-1 (включая копии к
уже упавшим соседям и дубликаты).
"""
import numpy as np


class PingPong:
    name = "PingPong"
    revive_same_id = False          # соединение рвётся: при возврате узел — новая инкарнация

    def __init__(self, sim):
        self.sim = sim
        c = sim.cfg["pingpong"]
        self.m, self.min_deg, self.ttl = c["m"], c["min_degree"], c["ttl"]
        self.N = sim.N
        self.adj = [dict() for _ in range(self.N)]   # сосед -> инкарнация соседа при соединении
        self.rng = np.random.default_rng(sim.cfg["seed"] + 101)
        self.dirty = True
        for n in self.rng.permutation(sim.alive_list()):
            self._connect_random(int(n), self.m, 0.0)

    def _connect_random(self, n, k, t):
        sim = self.sim
        A = sim.alive_list()
        made = tries = 0
        while made < k and tries < 100:
            tries += 1
            v = int(A[self.rng.integers(A.size)])
            if v == n or v in self.adj[n]:
                continue
            old = self.adj[v].get(n)
            if old is not None and old != sim.inc[n]:
                sim.purge(v, n, t, inc_entry=old)      # устаревшая ссылка заменена новой
            self.adj[n][v] = int(sim.inc[v])
            self.adj[v][n] = int(sim.inc[n])
            made += 1
        self.dirty = True
        return made

    def _snap(self):
        if not self.dirty:
            return
        sim = self.sim
        alive, inc = sim.alive, sim.inc
        es, ed = [], []
        deg = np.zeros(self.N, dtype=np.int64)
        for y in sim.alive_list().tolist():
            a = self.adj[y]
            deg[y] = len(a)
            for x, i in a.items():
                if alive[x] and inc[x] == i:
                    es.append(y)
                    ed.append(x)
        self.es = np.array(es, dtype=np.int64)
        self.ed = np.array(ed, dtype=np.int64)
        self.ew = sim.tr.lat[self.es, self.ed] + sim.cfg["proc_delay_s"]
        self.deg = deg
        self.dirty = False

    def flood(self, src, ttl):
        """Хоп-расстояния, время прихода и число хопов лучшего пути от src."""
        self._snap()
        N = self.N
        dist = np.full(N, np.inf)
        dist[src] = 0.0
        h = np.full(N, -1, dtype=np.int64)
        h[src] = 0
        bh = np.zeros(N, dtype=np.int64)
        es, ed, ew = self.es, self.ed, self.ew
        for r in range(1, ttl + 1):
            fin = np.isfinite(dist[es])
            if not fin.any():
                break
            s, d = es[fin], ed[fin]
            cand = dist[s] + ew[fin]
            o = np.lexsort((cand, d))
            do = d[o]
            first = np.r_[True, do[1:] != do[:-1]]
            sel = o[first]
            tgt, cv, pre = d[sel], cand[sel], s[sel]
            imp = cv < dist[tgt]
            if not imp.any():
                break
            tgt, cv, pre = tgt[imp], cv[imp], pre[imp]
            nbh = bh.copy()
            nbh[tgt] = bh[pre] + 1
            dist = dist.copy()
            dist[tgt] = cv
            bh = nbh
            newly = tgt[h[tgt] < 0]
            h[newly] = r
        return dist, h, bh

    def lookup(self, src, key, t, root, ttl=None):
        ttl = self.ttl if ttl is None else ttl
        timeout = self.sim.cfg["lookup_timeout_s"]
        if src == root:
            return dict(found=root, success=True, timed_out=False, hops=0, latency=0.0, msgs=0, timeouts=0)
        dist, h, bh = self.flood(src, ttl)
        fwd = (h >= 1) & (h <= ttl - 1)
        msgs = int(self.deg[src]) + int(np.clip(self.deg[fwd] - 1, 0, None).sum())
        reached = h[root] >= 0
        if reached:
            T = 2.0 * dist[root]                 # Query туда + QueryHit обратно тем же путём
            msgs += int(bh[root])
            timed_out = T > timeout
            return dict(found=root, success=not timed_out, timed_out=timed_out, hops=int(bh[root]),
                        latency=float(T), msgs=msgs, timeouts=0)
        return dict(found=-1, success=False, timed_out=True, hops=-1,
                    latency=float(timeout), msgs=msgs, timeouts=0)

    # --- обслуживание ----------------------------------------------------
    def heartbeat(self, y, t):
        sim = self.sim
        a = self.adj[y]
        ok, bad = 0, []
        for x, i in a.items():
            if sim.alive[x] and sim.inc[x] == i:
                ok += 1
            else:
                bad.append((x, i))
        msgs = 2 * ok + len(bad)
        for x, i in bad:
            del a[x]
            sim.purge(y, x, t, inc_entry=i)
        if bad:
            self.dirty = True
        if len(a) < self.min_deg:
            made = self._connect_random(y, self.min_deg - len(a), t)
            msgs += 2 + 2 * made
        sim.add_maint(t, "heartbeat", msgs)

    def repair(self, *a):
        pass

    def on_fail(self, x, t):
        self.dirty = True

    def holders(self, x):
        sim = self.sim
        i = int(sim.inc[x])
        return [y for y in sim.alive_list().tolist() if self.adj[y].get(x) == i]

    def on_join(self, x, t):
        self.adj[x] = {}
        made = self._connect_random(x, self.m, t)
        self.sim.add_maint(t, "join", 2 + 2 * made)

    # --- измерения --------------------------------------------------------
    def sample(self):
        sim = self.sim
        ent = stale = 0
        for y in sim.alive_list().tolist():
            for x, i in self.adj[y].items():
                ent += 1
                if not (sim.alive[x] and sim.inc[x] == i):
                    stale += 1
        return ent, stale

    def state(self):
        A = self.sim.alive_list()
        deg = np.array([len(self.adj[y]) for y in A.tolist()])
        return dict(node=A, entries=deg, primary=deg, backpointers=deg)
