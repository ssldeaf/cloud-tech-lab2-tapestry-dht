"""Модель Tapestry (Zhao, Kubiatowicz, Joseph; 2001/2004).

Что реализовано:
* 32-битные ID, цифры по основанию B (по умолчанию 16), L = 32/log2(B) уровней;
* таблица маршрутизации tbl[n, l, d, :K]: на уровне l, цифра d — до K узлов,
  у которых первые l цифр совпадают с n, а l-я цифра равна d; записи
  упорядочены по задержке (proximity neighbor selection), первая — основная,
  остальные K-1 — резервные (backup neighbors);
* surrogate routing: если слот для нужной цифры пуст, берётся следующая
  цифра по кругу; так любой ключ детерминированно приходит в единственный корень;
* отказоустойчивая маршрутизация: если сосед не отвечает за RTO, узел
  удаляет его и пробует резервного; если слот опустел — surrogate-обход;
* обслуживание: heartbeat-пинг всех соседей из таблицы раз в heartbeat_s,
  ремонт слота (запрос соседям того же уровня) через repair_delay;
* присоединение: построение таблицы (копирование по уровням + поиск
  ближайших соседей), acknowledged multicast узлам с общим префиксом,
  вставка нового узла в таблицы тех, у кого он заполняет слот или ближе
  худшей записи.
Отказы — аварийные (fail-stop), без уведомления.
"""
import math

import numpy as np


class Tapestry:
    name = "Tapestry"
    revive_same_id = True

    def __init__(self, sim):
        self.sim = sim
        c = sim.cfg["tapestry"]
        self.B = c["base"]
        self.bpd = int(round(math.log2(self.B)))
        self.L = 32 // self.bpd
        self.K = c["k"]
        self.rto = c["rto_s"]
        self.repair_delay = c["repair_delay_s"]
        self.join_extra = c["join_multicast_s"]
        tr = sim.tr
        self.N, self.ids, self.lat = tr.N, tr.ids, tr.lat
        shifts = 32 - self.bpd * (np.arange(self.L) + 1)
        self.D = ((self.ids[:, None] >> shifts[None, :]) & (self.B - 1)).astype(np.int64)
        self.tbl = np.full((self.N, self.L, self.B, self.K), -1, dtype=np.int32)
        self.pending_rep = set()
        self.rng = np.random.default_rng(sim.cfg["seed"] + 202)
        for n in np.flatnonzero(sim.alive):
            self.build_node(int(n))

    # --- построение таблицы ---------------------------------------------
    def build_node(self, n):
        """Таблица узла n по живым узлам (результат процедуры join/nearest-neighbor)."""
        tbl, pidx, K = self.tbl, self.sim.pidx, self.K
        tbl[n] = -1
        idn = int(self.ids[n])
        levels = 0
        for l in range(self.L):
            G = pidx.groups[l].get(pidx.pref(idn, l))
            if not G or len(G) <= 1:
                break
            G = np.fromiter(G, dtype=np.int64, count=len(G))
            G = G[G != n]
            dg = self.D[G, l]
            order = np.lexsort((self.lat[n, G], dg))
            G, dg = G[order], dg[order]
            starts = np.r_[0, np.flatnonzero(np.diff(dg)) + 1]
            own = self.D[n, l]
            for s in starts:
                d = dg[s]
                if d == own:
                    continue
                e = s
                while e < len(dg) and dg[e] == d and e - s < K:
                    e += 1
                tbl[n, l, d, : e - s] = G[s:e]
            levels += 1
        return levels

    # --- поиск -----------------------------------------------------------
    def lookup(self, src, key, t, root, dry=False):
        sim = self.sim
        alive, tbl, D, lat = sim.alive, self.tbl, self.D, self.lat
        bpd, mask = self.bpd, self.B - 1
        timeout, proc = sim.cfg["lookup_timeout_s"], sim.cfg["proc_delay_s"]
        cur, hops, T, msgs, tos = src, 0, 0.0, 0, 0
        timed_out = False
        for l in range(self.L):
            kd = (key >> (32 - bpd * (l + 1))) & mask
            own = D[cur, l]
            nxt = -1
            for j in range(self.B):
                d = (kd + j) & mask
                if d == own:
                    break                      # цифра совпала с собственной — уровень пройден локально
                slot = tbl[cur, l, d]
                if slot[0] < 0:
                    continue                   # пустой слот: surrogate — следующая цифра
                for e in slot.tolist():
                    if e < 0:
                        break
                    if alive[e]:
                        nxt = e
                        break
                    if dry:
                        continue
                    msgs += 1                  # сообщение ушло в никуда
                    T += self.rto
                    tos += 1
                    self.remove_entry(cur, l, d, e, t)
                if nxt >= 0:
                    break
            if nxt >= 0:
                msgs += 1
                T += lat[cur, nxt] + proc
                hops += 1
                cur = nxt
            if T > timeout:
                timed_out = True
                break
        if not timed_out and cur != src:
            T += lat[cur, src] + proc          # ответ корня напрямую источнику
            msgs += 1
            timed_out = T > timeout
        found = cur
        success = (not timed_out) and found == root
        return dict(found=found, success=success, timed_out=timed_out, hops=hops,
                    latency=T, msgs=msgs, timeouts=tos)

    # --- обслуживание ----------------------------------------------------
    def remove_entry(self, y, l, d, e, t):
        slot = self.tbl[y, l, d]
        keep = [int(v) for v in slot if v >= 0 and v != e]
        slot[:] = -1
        slot[: len(keep)] = keep
        if not self.sim.alive[e]:
            self.sim.purge(y, e, t)
        key = (y, l, d)
        if key not in self.pending_rep:
            self.pending_rep.add(key)
            self.sim.schedule(t + self.repair_delay, "repair", (y, l, d, int(self.sim.inc[y])))

    def repair(self, y, l, d, inc, t):
        sim = self.sim
        self.pending_rep.discard((y, l, d))
        if not sim.alive[y] or sim.inc[y] != inc:
            return
        slot = self.tbl[y, l, d]
        cur = [int(v) for v in slot if v >= 0]
        need = self.K - len(cur)
        other = int((self.tbl[y, l, :, 0] >= 0).sum())
        sim.add_maint(t, "repair", 2 * min(2, other) if other else 2)   # запрос+ответ 1–2 соседям уровня
        if need <= 0:
            return
        pidx = sim.pidx
        q = (pidx.pref(int(self.ids[y]), l) << self.bpd) | d
        G = pidx.groups[l + 1].get(q)
        if not G:
            return                                   # живых узлов с таким префиксом нет — слот законно пуст
        cs = set(cur)
        cand = np.array([g for g in G if g not in cs], dtype=np.int64)
        if cand.size == 0:
            return
        add = cand[np.argsort(self.lat[y, cand])[:need]]
        allv = np.array(cur + add.tolist(), dtype=np.int64)
        allv = allv[np.argsort(self.lat[y, allv])]
        slot[:] = -1
        slot[: len(allv)] = allv

    def heartbeat(self, y, t):
        T = self.tbl[y]
        m = T >= 0
        ent = T[m]
        if ent.size == 0:
            return
        al = self.sim.alive[ent]
        nd = int((~al).sum())
        self.sim.add_maint(t, "heartbeat", 2 * int(al.sum()) + nd)   # ping+pong живым, ping без ответа мёртвым
        if nd:
            pos = np.argwhere(m)[~al]
            for (l, d, _), e in zip(pos.tolist(), ent[~al].tolist()):
                self.remove_entry(y, l, d, e, t)

    def on_fail(self, x, t):
        pass                                          # аварийный отказ: никто не уведомлён

    def holders(self, x):
        return np.flatnonzero((self.tbl == x).any(axis=(1, 2, 3)) & self.sim.alive)

    def on_join(self, x, t):
        sim = self.sim
        levels = self.build_node(x)
        A = sim.alive_list()
        A = A[A != x]
        if A.size == 0:
            return
        gw = int(A[self.rng.integers(A.size)])
        route = self.lookup(gw, int(self.ids[x]), t, -1, dry=True)
        # x уже знает сеть, но остальные узнают о нём только после
        # acknowledged multicast: маршрут до суррогата + один круг рассылки.
        delay = route["latency"] + self.join_extra
        sim.schedule(t + delay, "call", (self._insert_new, (x, int(sim.inc[x]), route["hops"], levels)))

    def _insert_new(self, x, inc, route_hops, levels, t):
        sim = self.sim
        if not sim.alive[x] or sim.inc[x] != inc:
            return
        A = sim.alive_list()
        A = A[A != x]
        if A.size == 0:
            return
        # в каких таблицах x заполняет слот или оказывается ближе худшей записи
        xor = (self.ids[A] ^ self.ids[x]).astype(np.float64)
        cpl = (32 - np.frexp(xor)[1]) // self.bpd
        dx = self.D[x, cpl]
        S = self.tbl[A, cpl, dx]
        valid = S >= 0
        cnt = valid.sum(1)
        Lent = np.where(valid, self.lat[A[:, None], np.where(valid, S, 0)], -np.inf)
        worst = Lent.max(1)
        lx = self.lat[A, x]
        contains = (S == x).any(1)
        upd = (~contains) & ((cnt < self.K) | (lx < worst))
        for i in np.flatnonzero(upd):
            y, l, d = int(A[i]), int(cpl[i]), int(dx[i])
            slot = self.tbl[y, l, d]
            lst = [int(v) for v in slot if v >= 0] + [x]
            lst.sort(key=lambda v: self.lat[y, v])
            for v in lst[self.K:]:
                if not sim.alive[v]:
                    sim.purge(y, v, t)
            lst = lst[: self.K]
            slot[:] = -1
            slot[: len(lst)] = lst
        notify = int(np.count_nonzero(upd | (cpl == cpl.max())))
        msgs = route_hops + 2 * levels + 2 * self.K * levels + 2 * notify
        sim.add_maint(t, "join", msgs)

    # --- измерения --------------------------------------------------------
    def sample(self):
        A = self.sim.alive
        T = self.tbl[A]
        v = T >= 0
        ent = int(v.sum())
        stale = int((v & ~self.sim.alive[np.where(v, T, 0)]).sum())
        return ent, stale

    def state(self):
        A = self.sim.alive_list()
        T = self.tbl[A]
        entries = (T >= 0).sum(axis=(1, 2, 3))
        primary = (T[:, :, :, 0] >= 0).sum(axis=(1, 2))
        allv = self.tbl[self.sim.alive][self.tbl[self.sim.alive] >= 0]
        bp = np.bincount(allv, minlength=self.N)[A]
        return dict(node=A, entries=entries, primary=primary, backpointers=bp)
