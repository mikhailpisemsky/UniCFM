"""Дашборд Streamlit для UniCFM MVP.

Запуск из корня репозитория::

    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unicfm import (  # noqa: E402  (путь к src добавлен выше)
    Critic,
    DifferentiableSTA,
    GateSizingOptimizer,
    GoalSpecification,
    UniCFMAgent,
)
from unicfm.utils import available_benchmarks, load_benchmark_or_default  # noqa: E402

DEFAULT_CLOCKS = {"adder4": 2.2, "simple_test": 10.0, "chain": 3.0}

st.set_page_config(page_title="UniCFM - gate sizing", page_icon="🔬", layout="wide")
st.title("🔬 UniCFM — дифференцируемая оптимизация схем")
st.caption(
    "Level 2: дифференцируемый STA с LSE-аппроксимацией · "
    "Level 3: агент-оркестратор с ReAct-циклом"
)

# --------------------------------------------------------------- боковая панель
st.sidebar.header("Параметры запуска")

benchmark_options = ["adder4"] + [
    name for name in available_benchmarks() if name != "adder4"
] + ["simple_test", "chain"]
benchmark = st.sidebar.selectbox("Бенчмарк", benchmark_options, index=0)

default_clock = DEFAULT_CLOCKS.get(benchmark, 2.5)
clock_period = st.sidebar.number_input(
    "Целевой такт, нс", min_value=0.1, max_value=100.0, value=float(default_clock), step=0.1
)
area_weight = st.sidebar.slider("Вес площади в целевой функции", 0.0, 1.0, 0.1, 0.05)
max_iterations = st.sidebar.slider("Лимит итераций агента", 1, 20, 10)
optimizer_iterations = st.sidebar.slider("Итераций L-BFGS на вызов", 10, 200, 50, 10)
tau = st.sidebar.select_slider("Температура LSE (τ)", options=[50.0, 100.0, 500.0, 1000.0], value=1000.0)

run = st.sidebar.button("🚀 Запустить оптимизацию", type="primary")

# ------------------------------------------------------------ основная область
if not run:
    st.info("Задайте параметры слева и нажмите «Запустить оптимизацию».")
    st.markdown(
        """
        **Что происходит при запуске**

        1. BLIF-файл парсится в граф ячеек.
        2. `DifferentiableSTA` считает arrival/required times, заменяя `max`/`min` на Log-Sum-Exp,
           и отдаёт точные метрики (TNS, WNS) вместе со сглаженными, по которым течёт градиент.
        3. Агент анализирует тайминг и градиенты, выбирает стратегию
           (локальный sizing или сокращение площади) и запускает L-BFGS.
        4. Цикл повторяется до достижения TNS ≤ 0 с минимальной площадью,
           исчерпания итераций или срабатывания tabu-list.
        """
    )
    st.stop()

try:
    graph, resolved = load_benchmark_or_default(benchmark)
except Exception as exc:  # pragma: no cover - защита интерфейса от падения
    st.error(f"Не удалось загрузить бенчмарк: {exc}")
    st.stop()

graph.clock_period = float(clock_period)

with st.spinner("Идёт оптимизация…"):
    sta = DifferentiableSTA(graph, tau=float(tau), clock_period=float(clock_period))
    optimizer = GateSizingOptimizer(sta, area_weight=float(area_weight))
    agent = UniCFMAgent(
        max_iterations=int(max_iterations),
        optimizer_iterations=int(optimizer_iterations),
        verbose=False,
    )
    result = agent.run(
        task=f"Optimise {resolved} for a {clock_period} ns clock period",
        sta=sta,
        optimizer=optimizer,
        encoder=Critic(),
        goal=GoalSpecification(clock_period=float(clock_period)),
    )

initial, final = result["initial"], result["final"]

status = "✅ цель достигнута" if result["success"] else "⚠️ цель не достигнута"
st.subheader(f"{resolved}: {status}")
st.caption(
    f"причина остановки: `{result['reason']}` · итераций: {result['iterations']} · "
    f"ячеек: {graph.num_gates} · связей: {graph.num_edges}"
)

columns = st.columns(5)
for column, key, label, unit in zip(
    columns,
    ("tns", "wns", "delay", "area", "power"),
    ("TNS", "WNS", "Delay", "Area", "Power"),
    ("нс", "нс", "нс", "мкм²", "мВт"),
):
    delta = final[key] - initial[key]
    column.metric(f"{label}, {unit}", f"{final[key]:.4f}", f"{delta:+.4f}")

if result["history"]:
    st.subheader("Динамика метрик по итерациям агента")
    history = pd.DataFrame(result["history"])

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=history["iteration"], y=history["tns"], mode="lines+markers", name="TNS, нс")
    )
    figure.add_trace(
        go.Scatter(
            x=history["iteration"],
            y=history["area"],
            mode="lines+markers",
            name="Area, мкм²",
            yaxis="y2",
        )
    )
    figure.update_layout(
        xaxis_title="Итерация агента",
        yaxis_title="TNS, нс",
        yaxis2={"title": "Area, мкм²", "overlaying": "y", "side": "right"},
        hovermode="x unified",
        height=380,
    )
    st.plotly_chart(figure, use_container_width=True)

    st.dataframe(
        history[["iteration", "strategy", "area_weight", "tau", "tns", "wns", "area", "loss"]],
        use_container_width=True,
        hide_index=True,
    )

left, right = st.columns(2)

with left:
    st.subheader("Распределение размеров ячеек")
    sizes = sta.current_sizes()
    histogram = px.histogram(
        x=sizes, nbins=min(20, max(5, graph.num_gates)), labels={"x": "Размер ячейки", "y": "Количество"}
    )
    histogram.update_layout(height=340, showlegend=False)
    st.plotly_chart(histogram, use_container_width=True)

with right:
    st.subheader("Критический путь")
    path = final.get("critical_path", [])
    st.write(f"Глубина: **{len(path)}** ячеек")
    st.code(" -> ".join(str(gate_id) for gate_id in path), language="text")

with st.expander("Лог рассуждений агента"):
    for line in result["log"]:
        st.text(line)

st.download_button(
    "Скачать историю оптимизации (CSV)",
    data=pd.DataFrame(result["history"]).to_csv(index=False).encode("utf-8"),
    file_name=f"unicfm_{resolved}_history.csv",
    mime="text/csv",
)
