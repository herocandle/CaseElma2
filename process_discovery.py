#!/usr/bin/env python3
"""Восстановление процесса закупки по журналу students.csv.
Запуск: python3 process_discovery.py [путь_к_students.csv]
Результат: variants.csv, student_transitions.csv, dfg_edges_with_counts.csv, checks.txt
"""
import sys, itertools
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/students.csv"
df = pd.read_csv(SRC, encoding="utf-8-sig")
# 1. Группировка по экземпляру, сортировка по ЧИСЛОВОМУ EventIndex
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)
g = df.groupby("ProcessInstanceId")
out = []

# 2. Проверки целостности
out.append(f"Экземпляров: {g.ngroups}, событий: {len(df)}")
out.append("EventIndex непрерывен с 1: " + str(g.EventIndex.apply(lambda s: list(s) == list(range(1, len(s)+1))).all()))
ts = pd.to_datetime(df.Timestamp)
out.append("Время не убывает внутри экземпляра: " + str(ts.groupby(df.ProcessInstanceId).apply(lambda s: s.is_monotonic_increasing).all()))
out.append("Активностей (ActivityName = ActivityId 1:1): " + str(df.ActivityName.nunique()) + " / " + str(df.ActivityId.nunique()))

# 3. Варианты
routes = g.ActivityName.apply(lambda s: " > ".join(s))
vc = routes.value_counts()
N = len(routes)
var = pd.DataFrame({"Route": vc.index, "NumberOfCases": vc.values})
var.insert(0, "Variant", [f"V{i+1}" for i in range(len(var))])
var["Share"] = (var.NumberOfCases / N).round(4)
var.to_csv("variants.csv", index=False, encoding="utf-8")
assert var.NumberOfCases.sum() == N

# 4. Переходы (непосредственно следующие активности)
pairs = []
pairs = pd.DataFrame(
    [(a, b) for _, s in g.ActivityName for a, b in zip(s.iloc[:-1], s.iloc[1:])],
    columns=["SourceActivity", "TargetActivity"])
cnt = pairs.value_counts().reset_index(name="Count")
cnt.to_csv("dfg_edges_with_counts.csv", index=False, encoding="utf-8")
cnt[["SourceActivity", "TargetActivity"]].to_csv("student_transitions.csv", index=False, encoding="utf-8")
out.append("\nПереходы:\n" + cnt.to_string(index=False))

# 5. Проверка правила порога суммы
case = g.agg(route=("ActivityName", lambda s: " > ".join(s)), amount=("Amount", "first"))
case["budget"] = case.route.str.contains("Проверка бюджета")
case["extra"] = case.route.str.contains("Дополнительное согласование")
b = case[case.budget]
out.append(f"\nПосле проверки бюджета: доп.согласование есть у {b.extra.sum()} из {len(b)}")
out.append(f"max Amount без доп.: {b[~b.extra].amount.max()}, min Amount с доп.: {b[b.extra].amount.min()}")
out.append("Правило 'Amount > 150000 <=> доп.согласование' выполняется во всех случаях: " +
           str(((b.amount > 150000) == b.extra).all()))

# 6. Эталонная (ручная) модель как генератор допустимых маршрутов -> воспроизведение журнала
def manual_model_accepts(route, amount):
    """Модель: Рег > ПП > СР { отклонить | отменить | вернуть(<=2) -> Дор > ПП > СР | принять -> ПБ > [ДС если >150000] > ИЗ > Выполнена }"""
    s = route.split(" > ")
    if s[:2] != ["Регистрация заявки", "Первичная проверка"]: return False
    i, returns = 2, 0
    while True:
        if i >= len(s) or s[i] != "Согласование руководителем": 
            return s[i:] == ["Заявка отклонена"] and returns == 0 and i == 2  # отказ на ПП только на 1-м проходе
        i += 1
        if i >= len(s): return False
        if s[i] in ("Заявка отклонена", "Заявка отменена"):
            return i == len(s) - 1 and returns == 0
        if s[i] == "Доработка заявки":
            returns += 1
            if returns > 2 or s[i+1:i+2] != ["Первичная проверка"]: return False
            i += 2; continue
        break
    tail = ["Проверка бюджета"] + (["Дополнительное согласование"] if amount > 150000 else []) + ["Исполнение закупки", "Заявка выполнена"]
    return s[i:] == tail
ok = [manual_model_accepts(r, a) for r, a in zip(case.route, case.amount)]
out.append(f"\nРучная модель воспроизводит {sum(ok)} из {len(ok)} экземпляров")

# 7. Что допускает граф непосредственно следующих действий (DFG) сверх наблюдаемого
succ = {}
for a, b in zip(cnt.SourceActivity, cnt.TargetActivity): succ.setdefault(a, []).append(b)
START, ENDS = "Регистрация заявки", {"Заявка выполнена", "Заявка отклонена", "Заявка отменена"}
obs = set(routes.unique())
def walks(maxlen):
    res, stack = [], [[START]]
    while stack:
        p = stack.pop()
        if p[-1] in ENDS: res.append(" > ".join(p)); continue
        if len(p) >= maxlen: continue
        for n in succ.get(p[-1], []): stack.append(p + [n])
    return set(res)
for L in (10, 14, 18):
    w = walks(L)
    out.append(f"DFG: маршрутов до {L} активностей: {len(w)}, из них не наблюдалось: {len(w - obs)}, наблюдённых в них: {len(w & obs)}")
ex = sorted(walks(12) - obs, key=len)[:6]
out.append("Примеры ненаблюдавшихся, но допускаемых DFG маршрутов:\n  " + "\n  ".join(ex))

# 8. Статистика исходов
m = df[df.ActivityName == "Согласование руководителем"].copy(); m["k"] = m.groupby("ProcessInstanceId").cumcount() + 1
p = df[df.ActivityName == "Первичная проверка"].copy(); p["k"] = p.groupby("ProcessInstanceId").cumcount() + 1
out.append("\nПервичная проверка по номеру прохода:\n" + p.groupby(["k", "Result"]).size().to_string())
out.append("\nСогласование руководителем по номеру прохода:\n" + m.groupby(["k", "Result"]).size().to_string())
rt = df[df.ActivityName == "Доработка заявки"].groupby("ProcessInstanceId").size()
out.append("\nЧисло доработок на экземпляр (среди тех, у кого >=1): " + str(rt.value_counts().sort_index().to_dict()))
open("checks.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
