# ЛР2. Распределённый поиск: Tapestry vs ping-pong (вариант 44)

Леликов Слободан Сергеевич, группа БПМ-23-ПО-3. Вариант 44: Tapestry, 1350 узлов, 8 % отказов, 19 000 запросов.

Отчёт: [`report/Lelikov_LR2_variant44.pdf`](report/Lelikov_LR2_variant44.pdf).

## Состав

| Путь | Что это |
| --- | --- |
| `sim/trace.py` | общая трасса: ID узлов, задержки, churn, массовый отказ, запросы |
| `sim/engine.py` | дискретно-событийный движок, «истинный» корень ключа, сбор метрик |
| `sim/tapestry.py` | модель Tapestry (B = 16, K = 3, surrogate routing, PNS, heartbeat, ремонт, join) |
| `sim/pingpong.py` | модель ping-pong (Gnutella-подобный flooding с TTL, Ping/Pong) |
| `config/exp1_stable.json` | эксп. 1 — стабильная сеть (+ доп. прогоны по B и TTL) |
| `config/exp2_churn.json` | эксп. 2 — churn: время жизни 450 с, 8 % узлов offline |
| `config/exp3_mass_failure.json` | эксп. 3 — churn + одновременный отказ 8 % узлов на 40-й минуте |
| `config/*_k1.json` | абляция: Tapestry без резервных соседей (K = 1) |
| `run.py` | запуск эксперимента |
| `analyze.py` | сводная таблица `results/summary.csv` и графики `figures/*.png` |
| `results/` | сырые результаты (CSV по каждому поиску, обслуживанию, выборкам) |
| `figures/` | графики из отчёта |
| `report/` | отчёт в PDF |

## Воспроизведение

```bash
pip install numpy pandas matplotlib
python run.py config/exp1_stable.json            # ~3 мин
python run.py config/exp1_stable.json --sweeps   # B = 2, 4, 16, 256 и TTL = 1..7
python run.py config/exp2_churn.json             # ~4 мин
python run.py config/exp3_mass_failure.json      # ~4 мин
python run.py config/exp2_churn_k1.json --algo tapestry
python run.py config/exp3_mass_failure_k1.json --algo tapestry
python analyze.py
```

Все случайные величины задаются `seed` из конфигурации; обе модели получают одну и ту же трассу отказов и запросов.

## Основные результаты (19 000 запросов на конфигурацию)

| | Tapestry, эксп. 1 | Ping-pong, эксп. 1 | Tapestry, эксп. 2 | Ping-pong, эксп. 2 | Tapestry, эксп. 3 | Ping-pong, эксп. 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Успешные поиски, % | 100 | 100 | 99,96 | 100 | 99,93 | 100 |
| Хопы, среднее | 2,69 | 4,97 | 2,65 | 4,98 | 2,63 | 4,95 |
| Задержка, мс | 134 | 352 | 176 | 356 | 177 | 353 |
| Сообщений на поиск | 3,7 | 7367 | 3,7 | 6761 | 3,7 | 6482 |
| Записей в таблице | 93,9 | 6,5 | 93,0 | 6,4 | 91,5 | 6,5 |
| Служебных сообщ./узел/с | 6,26 | 0,43 | 7,00 | 0,47 | 6,96 | 0,47 |

Полная таблица — `results/summary.csv`.
