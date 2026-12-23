import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Лабораторная работа №8 — Онлайн-калькулятор",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Онлайн-калькулятор методов оптимизации")
st.caption("Лабораторная работа №8 «Разработка программных кодов» (Python + Streamlit)")

# Боковая панель навигации
task = st.sidebar.radio(
    "Выберите задачу:",
    [
        "1. Линейное программирование (Симплекс-метод)",
        "2. Транспортная задача",
        "3. «Игра с природой»",
        "4. Динамическое программирование"
    ]
)

def check_input(*tables, nonneg=False):
    """Останавливает расчет, если есть пустые или недопустимые значения."""
    for t in tables:
        values = np.array(t, dtype=float)
        if not np.isfinite(values).all():
            st.error("Заполните все ячейки таблиц числами.")
            st.stop()
        if nonneg and (values < 0).any():
            st.error("Значения не могут быть отрицательными.")
            st.stop()

# ==============================================================================
# ЗАДАЧА 1: ЛИНЕЙНОЕ ПРОГРАММИРОВАНИЕ (СИМПЛЕКС-МЕТОД)
# ==============================================================================
def solve_lp(c, A_ub, b_ub, sense="max"):
    c_vec = -np.array(c, dtype=float) if sense == "max" else np.array(c, dtype=float)
    res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    if res.success:
        opt_val = -res.fun if sense == "max" else res.fun
        return True, res.x, opt_val, res.message
    return False, None, None, res.message

if task == "1. Линейное программирование (Симплекс-метод)":
    st.header("1. Задача линейного программирования (Симплекс-метод)")
    st.markdown(
        "Нахождение оптимального плана выпуска продукции, максимизирующего прибыль "
        "(или минимизирующего затраты) при заданных ограничениях на ресурсы."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        n_vars = st.number_input("Количество переменных (x)", min_value=2, max_value=10, value=2, step=1)
    with col2:
        n_cons = st.number_input("Количество ограничений", min_value=1, max_value=10, value=3, step=1)
    with col3:
        sense = st.selectbox("Направление оптимизации", ["max", "min"], index=0)

    st.subheader("Коэффициенты целевой функции F(x)")
    default_c = [40.0, 30.0] + [10.0] * max(0, n_vars - 2)
    c_df = pd.DataFrame([default_c[:n_vars]], columns=[f"x{i+1}" for i in range(n_vars)])
    c_edited = st.data_editor(c_df, hide_index=True, key="lp_c")

    st.subheader("Матрица ограничений (формат: a1*x1 + ... <= b)")
    st.caption("Ограничение вида ≥ задается умножением всей строки, включая b, на −1. Переменные x ≥ 0.")
    if n_vars == 2 and n_cons == 3:
        default_A = pd.DataFrame(
            [
                [2.0, 1.0, 100.0],
                [1.0, 1.0, 80.0],
                [1.0, 0.0, 40.0],
            ],
            columns=["x1", "x2", "b (правая часть)"],
            index=["Ресурс 1 (Сырье)", "Ресурс 2 (Труд)", "Ресурс 3 (Спрос x1)"]
        )
    else:
        cols = [f"x{i+1}" for i in range(n_vars)] + ["b (правая часть)"]
        data = np.ones((n_cons, n_vars + 1))
        data[:, -1] = 100.0
        default_A = pd.DataFrame(data, columns=cols, index=[f"Ограничение {i+1}" for i in range(n_cons)])

    A_edited = st.data_editor(default_A, key="lp_A")

    if st.button("Решить задачу ЛП", type="primary"):
        c_vals = c_edited.iloc[0].values.astype(float)
        A_vals = A_edited.iloc[:, :-1].values.astype(float)
        b_vals = A_edited.iloc[:, -1].values.astype(float)

        check_input(c_vals, A_vals, b_vals)
        ok, x_opt, f_opt, msg = solve_lp(c_vals, A_vals, b_vals, sense)
        if ok:
            st.success(f"Оптимальное решение найдено! F* = {f_opt:.2f}")
            res_df = pd.DataFrame({
                "Переменная": [f"x{i+1}" for i in range(n_vars)],
                "Оптимальное значение": np.round(x_opt, 4)
            })
            st.table(res_df)

            usage = A_vals @ x_opt
            slack = b_vals - usage
            res_usage = pd.DataFrame({
                "Ограничение": A_edited.index,
                "Использовано": np.round(usage, 2),
                "Лимит (b)": np.round(b_vals, 2),
                "Остаток": np.round(slack, 2)
            })
            st.subheader("Использование ресурсов")
            st.table(res_usage)

            # Визуализация для 2 переменных
            if n_vars == 2:
                fig, ax = plt.subplots(figsize=(6, 4))
                x1_max = max(x_opt[0] * 1.5, 60)
                x1_grid = np.linspace(0, x1_max, 400)
                for i in range(n_cons):
                    a1, a2, b = A_vals[i, 0], A_vals[i, 1], b_vals[i]
                    if abs(a2) > 1e-9:
                        x2_line = (b - a1 * x1_grid) / a2
                        ax.plot(x1_grid, x2_line, label=f"{A_edited.index[i]}")
                    elif abs(a1) > 1e-9:
                        ax.axvline(b / a1, linestyle="--", label=f"{A_edited.index[i]}")
                ax.scatter([x_opt[0]], [x_opt[1]], color="red", s=80, zorder=5, label=f"Оптимум ({x_opt[0]:.1f}, {x_opt[1]:.1f})")
                ax.set_xlim(0, x1_max)
                ax.set_ylim(0, max(x_opt[1] * 1.5, 100))
                ax.set_xlabel("x1")
                ax.set_ylabel("x2")
                ax.set_title("Графическая интерпретация задачи ЛП")
                ax.grid(True, alpha=0.3)
                ax.legend()
                st.pyplot(fig)
        else:
            st.error(f"Решение не найдено: {msg}")

# ==============================================================================
# ЗАДАЧА 2: ТРАНСПОРТНАЯ ЗАДАЧА
# ==============================================================================
def solve_transport(supply, demand, costs):
    supply = np.array(supply, dtype=float)
    demand = np.array(demand, dtype=float)
    costs = np.array(costs, dtype=float)
    m, n = costs.shape

    status_note = "Задача закрытая (сумма запасов равна сумме потребностей)."
    total_s, total_d = supply.sum(), demand.sum()

    if abs(total_s - total_d) > 1e-9:
        if total_s > total_d:
            diff = total_s - total_d
            demand = np.append(demand, diff)
            costs = np.hstack([costs, np.zeros((m, 1))])
            status_note = f"Задача открытая (избыток запасов {diff:.1f}). Добавлен фиктивный потребитель."
        else:
            diff = total_d - total_s
            supply = np.append(supply, diff)
            costs = np.vstack([costs, np.zeros((1, n))])
            status_note = f"Задача открытая (дефицит запасов {diff:.1f}). Добавлен фиктивный поставщик."

    m_new, n_new = costs.shape
    c = costs.flatten()

    # Ограничения равенства: строки = supply, столбцы = demand
    A_eq = []
    b_eq = []
    for i in range(m_new):
        row = np.zeros((m_new, n_new))
        row[i, :] = 1
        A_eq.append(row.flatten())
        b_eq.append(supply[i])
    for j in range(n_new):
        row = np.zeros((m_new, n_new))
        row[:, j] = 1
        A_eq.append(row.flatten())
        b_eq.append(demand[j])

    res = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method="highs")
    if res.success:
        plan = res.x.reshape((m_new, n_new))
        return True, plan, res.fun, status_note, costs
    return False, None, None, res.message, costs

if task == "2. Транспортная задача":
    st.header("2. Транспортная задача")
    st.markdown("Минимизация суммарной стоимости перевозок от поставщиков к потребителям.")

    col1, col2 = st.columns(2)
    with col1:
        m = st.number_input("Количество поставщиков", min_value=2, max_value=8, value=3, step=1)
    with col2:
        n = st.number_input("Количество потребителей", min_value=2, max_value=8, value=4, step=1)

    if m == 3 and n == 4:
        default_costs = np.array([
            [2, 5, 3, 7],
            [4, 2, 6, 3],
            [6, 4, 2, 5]
        ], dtype=float)
        default_s = [100.0, 150.0, 200.0]
        default_d = [80.0, 120.0, 110.0, 140.0]
    else:
        default_costs = np.random.default_rng(42).integers(2, 10, size=(m, n)).astype(float)
        default_s = [100.0] * m
        default_d = [round(100.0 * m / n, 1)] * n

    st.subheader("Матрица тарифов перевозки (руб./ед.)")
    cost_df = pd.DataFrame(
        default_costs,
        index=[f"Поставщик A{i+1}" for i in range(m)],
        columns=[f"Потребитель B{j+1}" for j in range(n)]
    )
    cost_edited = st.data_editor(cost_df, key="tr_cost")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Запасы поставщиков")
        s_df = pd.DataFrame({"Запас": default_s}, index=[f"A{i+1}" for i in range(m)])
        s_edited = st.data_editor(s_df, key="tr_s")
    with c2:
        st.subheader("Потребности потребителей")
        d_df = pd.DataFrame({"Потребность": default_d}, index=[f"B{j+1}" for j in range(n)])
        d_edited = st.data_editor(d_df, key="tr_d")

    if st.button("Найти оптимальный план перевозок", type="primary"):
        check_input(s_edited.values, d_edited.values, nonneg=True)
        check_input(cost_edited.values, nonneg=True)
        ok, plan, total_cost, note, _ = solve_transport(
            s_edited["Запас"].values,
            d_edited["Потребность"].values,
            cost_edited.values
        )
        if ok:
            st.info(note)
            st.success(f"Минимальная стоимость перевозок: {total_cost:.2f} руб.")
            rows = [f"A{i+1}" for i in range(plan.shape[0])]
            cols = [f"B{j+1}" for j in range(plan.shape[1])]
            if plan.shape[0] > m:
                rows[-1] = "Фикт. пост."
            if plan.shape[1] > n:
                cols[-1] = "Фикт. потр."
            plan_df = pd.DataFrame(np.round(plan, 2), index=rows, columns=cols)
            st.subheader("Оптимальная матрица перевозок")
            st.table(plan_df)
        else:
            st.error(f"Ошибка решения: {note}")

# ==============================================================================
# ЗАДАЧА 3: ИГРА С ПРИРОДОЙ
# ==============================================================================
def solve_nature_game(A, alpha=0.6, probs=None):
    A = np.array(A, dtype=float)
    m, n = A.shape

    # 1. Критерий Вальда (максимин)
    wald = A.min(axis=1)
    # 2. Критерий Максимакса
    maximax = A.max(axis=1)
    # 3. Критерий Гурвица
    hurwicz = alpha * maximax + (1 - alpha) * wald
    # 4. Критерий Лапласа
    laplace = A.mean(axis=1)
    # 5. Матрица рисков и критерий Сэвиджа
    col_max = A.max(axis=0)
    risk_matrix = col_max - A
    savage = risk_matrix.max(axis=1)

    results = {
        "Вальда (max)": (wald, int(np.argmax(wald))),
        "Максимакса (max)": (maximax, int(np.argmax(maximax))),
        f"Гурвица (α={alpha:.2f}, max)": (hurwicz, int(np.argmax(hurwicz))),
        "Лапласа (max)": (laplace, int(np.argmax(laplace))),
        "Сэвиджа (min риска)": (savage, int(np.argmin(savage))),
    }

    if probs is not None:
        probs = np.array(probs, dtype=float)
        probs = probs / probs.sum()
        bayes = A @ probs
        bayes_risk = risk_matrix @ probs
        results["Байеса (max выигрыша)"] = (bayes, int(np.argmax(bayes)))
        results["Байеса (min риска)"] = (bayes_risk, int(np.argmin(bayes_risk)))

    return results, risk_matrix

if task == "3. «Игра с природой»":
    st.header("3. «Игра с природой» (полная и частичная неопределенность)")
    st.markdown("Выбор оптимальной стратегии по критериям Вальда, Максимакса, Гурвица, Сэвиджа, Лапласа и Байеса.")

    col1, col2, col3 = st.columns(3)
    with col1:
        m = st.number_input("Количество стратегий (S)", min_value=2, max_value=8, value=4, step=1)
    with col2:
        n = st.number_input("Состояний природы (П)", min_value=2, max_value=8, value=4, step=1)
    with col3:
        alpha = st.slider("Коэффициент оптимизма Гурвица (α)", 0.0, 1.0, 0.6, 0.05)

    if m == 4 and n == 4:
        default_A = np.array([
            [15, 22, 30, 35],
            [10, 28, 34, 38],
            [5,  20, 42, 45],
            [18, 24, 26, 28]
        ], dtype=float)
        default_p = [0.20, 0.35, 0.30, 0.15]
    else:
        default_A = np.random.default_rng(42).integers(10, 50, size=(m, n)).astype(float)
        default_p = [round(1.0 / n, 2)] * n

    st.subheader("Платежная матрица выигрышей")
    A_df = pd.DataFrame(
        default_A,
        index=[f"S{i+1}" for i in range(m)],
        columns=[f"П{j+1}" for j in range(n)]
    )
    A_edited = st.data_editor(A_df, key="game_A")

    use_probs = st.checkbox("Задать вероятности состояний природы (частичная неопределенность)", value=True)
    probs_vals = None
    if use_probs:
        p_df = pd.DataFrame([default_p[:n]], columns=[f"П{j+1}" for j in range(n)])
        p_edited = st.data_editor(p_df, hide_index=True, key="game_p")
        probs_vals = p_edited.iloc[0].values.astype(float)
        if abs(probs_vals.sum() - 1.0) > 1e-3:
            st.warning(f"Сумма вероятностей = {probs_vals.sum():.3f}. При расчете вектор будет нормирован к 1.")

    if st.button("Рассчитать критерии", type="primary"):
        check_input(A_edited.values)
        if probs_vals is not None:
            check_input(probs_vals, nonneg=True)
            if probs_vals.sum() <= 0:
                st.error("Сумма вероятностей должна быть больше нуля.")
                st.stop()
        results, risk_matrix = solve_nature_game(A_edited.values, alpha=alpha, probs=probs_vals)

        st.subheader("Матрица рисков (по Сэвиджу)")
        st.table(pd.DataFrame(np.round(risk_matrix, 2), index=A_edited.index, columns=A_edited.columns))

        st.subheader("Сводная таблица критериев")
        summary_data = {name: np.round(vals, 2) for name, (vals, _) in results.items()}
        summary_df = pd.DataFrame(summary_data, index=A_edited.index)
        st.table(summary_df)

        st.subheader("Рекомендуемые стратегии")
        rec_rows = []
        for name, (vals, best_idx) in results.items():
            rec_rows.append({
                "Критерий": name,
                "Оптимальная стратегия": A_edited.index[best_idx],
                "Значение критерия": round(float(vals[best_idx]), 2)
            })
        st.table(pd.DataFrame(rec_rows))

# ==============================================================================
# ЗАДАЧА 4: ДИНАМИЧЕСКОЕ ПРОГРАММИРОВАНИЕ
# ==============================================================================
def solve_dp_investment(profits_table):
    """
    profits_table: матрица размером (S+1, K),
    где строка s — объем вложений (0..S), столбец k — предприятие (0..K-1).
    """
    profits = np.array(profits_table, dtype=float)
    S = profits.shape[0] - 1
    K = profits.shape[1]

    F = np.zeros((K + 1, S + 1))
    choice = np.zeros((K + 1, S + 1), dtype=int)

    for k in range(1, K + 1):
        for s in range(S + 1):
            best_val = -1e18
            best_x = 0
            for x in range(s + 1):
                val = profits[x, k - 1] + F[k - 1, s - x]
                if val > best_val:
                    best_val = val
                    best_x = x
            F[k, s] = best_val
            choice[k, s] = best_x

    # Обратный ход
    allocation = [0] * K
    rem = S
    for k in range(K, 0, -1):
        x_k = choice[k, rem]
        allocation[k - 1] = int(x_k)
        rem -= x_k

    return F[K, S], allocation, F[1:, :], choice[1:, :]

if task == "4. Динамическое программирование":
    st.header("4. Задача динамического программирования")
    st.markdown("Оптимальное распределение инвестиций между предприятиями (метод Беллмана).")

    col1, col2 = st.columns(2)
    with col1:
        S = st.number_input("Общий объем инвестиций (единиц)", min_value=2, max_value=15, value=5, step=1)
    with col2:
        K = st.number_input("Количество предприятий", min_value=2, max_value=6, value=4, step=1)

    if S == 5 and K == 4:
        default_prof = np.array([
            [0,  0,  0,  0],
            [11, 14, 9,  12],
            [21, 25, 20, 22],
            [30, 32, 31, 29],
            [36, 38, 39, 35],
            [40, 41, 43, 39]
        ], dtype=float)
    else:
        default_prof = np.zeros((S + 1, K))
        rng = np.random.default_rng(42)
        for k in range(K):
            for s in range(1, S + 1):
                default_prof[s, k] = default_prof[s - 1, k] + rng.integers(6, 15)

    st.subheader("Таблица прироста прибыли f_k(x) от вложения x ед. в предприятие k")
    prof_df = pd.DataFrame(
        default_prof,
        index=[f"x = {s}" for s in range(S + 1)],
        columns=[f"Предприятие {k+1}" for k in range(K)]
    )
    prof_edited = st.data_editor(prof_df, key="dp_prof")

    if st.button("Рассчитать оптимальное распределение", type="primary"):
        check_input(prof_edited.values)
        max_profit, alloc, F_table, choice_table = solve_dp_investment(prof_edited.values)
        st.success(f"Максимальная суммарная прибыль: {max_profit:.2f} у.е.")

        alloc_df = pd.DataFrame({
            "Предприятие": [f"Предприятие {k+1}" for k in range(K)],
            "Выделено инвестиций (x*)": alloc,
            "Прибыль предприятия": [prof_edited.values[alloc[k], k] for k in range(K)]
        })
        st.table(alloc_df)

        st.subheader("Таблица условных оптимумов Беллмана F_k(s)")
        bellman_df = pd.DataFrame(
            np.round(F_table.T, 2),
            index=[f"Остаток s={s}" for s in range(S + 1)],
            columns=[f"Шаг {k+1} (F_{k+1})" for k in range(K)]
        )
        st.table(bellman_df)
