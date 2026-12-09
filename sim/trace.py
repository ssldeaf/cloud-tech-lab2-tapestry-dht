"""Общая трасса эксперимента: узлы, задержки, churn, массовый отказ, поток запросов.

Трасса генерируется один раз из seed и подаётся на вход обоим алгоритмам
(метод общих случайных чисел): Tapestry и ping-pong видят одни и те же
отказы, присоединения и запросы, поэтому различия в метриках объясняются
алгоритмом, а не случайностью.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Trace:
    N: int
    ids: np.ndarray          # int64, 32-битные идентификаторы узлов
    pos: np.ndarray          # координаты узлов в единичном квадрате
    lat: np.ndarray          # односторонняя задержка, с (N x N)
    alive0: np.ndarray       # кто жив в момент t=0
    events: list             # [(t, 'fail'|'join', node)]
    q_t: np.ndarray          # времена запросов
    q_u: np.ndarray          # U(0,1) для выбора узла-источника среди живых
    q_key: np.ndarray        # ключи запросов (32 бита)
    T0: float                # конец разогрева, начало запросов
    T1: float                # конец моделирования
    t_fail: float = None     # момент массового отказа (эксп. 3)
    victims: np.ndarray = field(default=None)


def make_trace(cfg: dict) -> Trace:
    rng = np.random.default_rng(cfg["seed"])
    N = cfg["n_nodes"]

    # уникальные 32-битные идентификаторы (аналог SHA-1, усечённого до 32 бит)
    ids = set()
    while len(ids) < N:
        ids.update(int(v) for v in rng.integers(0, 2**32, N - len(ids), dtype=np.uint64))
    ids = np.array(sorted(ids), dtype=np.int64)
    rng.shuffle(ids)

    # модель задержек: узлы в единичном квадрате, задержка = база + пропорционально расстоянию
    pos = rng.random((N, 2))
    lm = cfg["latency"]
    dist = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
    lat = (lm["base_ms"] + lm["per_unit_ms"] * dist) / 1000.0
    np.fill_diagonal(lat, 0.0)

    T0 = float(cfg["warmup_s"])
    T1 = T0 + float(cfg["duration_s"])

    alive0 = np.ones(N, dtype=bool)
    events = []
    ch = cfg.get("churn")
    if ch:
        life = ch["mean_lifetime_s"]
        f = ch["offline_fraction"]
        down = life * f / (1.0 - f)           # среднее время простоя: доля offline = f
        for n in range(N):
            up = rng.random() >= f            # стационарный старт
            alive0[n] = up
            t, state = 0.0, up
            while True:
                t += rng.exponential(life if state else down)
                if t >= T1:
                    break
                events.append((t, "fail" if state else "join", n))
                state = not state
        events.sort()

    t_fail, victims = None, None
    mf = cfg.get("mass_failure")
    if mf:
        t_fail = T0 + cfg["duration_s"] * mf["at_fraction"]
        alive = alive0.copy()
        for t, typ, n in events:
            if t >= t_fail:
                break
            alive[n] = typ == "join"
        cand = np.flatnonzero(alive)
        k = int(round(mf["fraction"] * N))
        victims = np.sort(rng.choice(cand, k, replace=False))
        vs = set(int(v) for v in victims)
        # жертвы уходят навсегда: их дальнейшие события churn удаляются
        events = [e for e in events if not (e[2] in vs and e[0] >= t_fail)]
        events += [(t_fail, "fail", int(v)) for v in victims]
        events.sort()

    Q = cfg["n_queries"]
    q_t = np.sort(rng.uniform(T0, T1, Q))
    q_u = rng.random(Q)
    q_key = rng.integers(0, 2**32, Q, dtype=np.uint64).astype(np.int64)

    return Trace(N, ids, pos, lat, alive0, events, q_t, q_u, q_key, T0, T1, t_fail, victims)
