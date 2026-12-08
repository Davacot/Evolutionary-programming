# ЛР2. Формирование меню на неделю генетическим алгоритмом

Вариант V = 20 (N = 18, группа 517 → Q = 1, Y = 26).  
Задача: выбрать блюда на 7 дней × 4 приёма пищи при ограничениях калорийности, белка, бюджета и разнообразия.

## Установка

Python 3.10+:

```
pip install numpy matplotlib
```

Опционально (эталонный ILP-решатель для сравнения, не часть ГА):

```
pip install scipy
```

## Запуск

Полная серия экспериментов (20 запусков каждой конфигурации, бюджет 20 000 оценок):

```
python run_experiments.py --runs 20 --evals 20000 --seed0 1 --out results
```

Один запуск ГА:

```
python -c "from ga import *; from model import describe; r=run_ga(GAConfig(seed=1)); print(r['best_feasible_rating']); print(describe(r['best_feasible_g']))"
```

Жадная эвристика и точный оптимум (scipy.milp):

```
python -c "from baselines import greedy; from model import describe; g=greedy(); print(g['rating']); print(describe(g['g']))"
python exact.py
```

Сохранить таблицу блюд в CSV:

```
python data.py
```

## Файлы

| Файл | Содержимое |
|---|---|
| `data.py` | 42 блюда, ограничения, запись `data/dishes.csv` |
| `model.py` | оценка, ремонт, вывод меню |
| `ga.py` | ГА: турнир, дневной/одноточечный кроссовер, мутации, ремонт/штрафы |
| `baselines.py` | жадная эвристика и случайный допустимый поиск |
| `exact.py` | эталонный ILP (не часть решения ГА) |
| `run_experiments.py` | серия запусков, CSV, графики |
| `results/` | runs.csv, summary.csv, config.json, графики, примеры |
| `REPORT.md` | отчёт |
