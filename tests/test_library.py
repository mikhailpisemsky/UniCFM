"""Библиотека ячеек: канонизация имён, Liberty-подмножество, хеш и прокидка в граф."""

import numpy as np
import pytest
import torch

from unicfm.level1 import (
    PHYSICAL_COLUMNS,
    PHYSICAL_SCALES,
    Critic,
    dataset_fingerprint,
)
from unicfm.level2 import (
    CANONICAL_FUNCTIONS,
    DEFAULT_CLOCK_NAME,
    LIBRARY_COLUMNS,
    CircuitGraph,
    DelayTable,
    Gate,
    LibraryParseError,
    builtin_library,
    canonical_function,
    delay_table,
    parse_liberty,
    transition_table,
)

# Подмножество Liberty, которое читает парсер: area, pin capacitance,
# константные cell_rise/cell_fall и дуги rising_edge/setup/hold.
_LIBERTY = """
library (demo_lib) {
  cell (AND2_X1) {
    area : 2.0;
    pin (A) { direction : input; capacitance : 0.002; }
    pin (B) { direction : input; capacitance : 0.002; }
    pin (Y) { direction : output; max_capacitance : 0.5; }
  }
  cell (AND2_X4) {
    area : 8.0;
    pin (A) { direction : input; capacitance : 0.008; }
    pin (B) { direction : input; capacitance : 0.008; }
    pin (Y) { direction : output; max_capacitance : 2.0; }
  }
  cell (INV_X1) {
    area : 1.0;
    pin (A) { direction : input; capacitance : 0.001; }
    pin (Y) { direction : output; max_capacitance : 0.3; }
  }
  cell (DFF_X1) {
    area : 6.0;
    pin (D) { direction : input; capacitance : 0.004; }
    pin (CK) { direction : input; capacitance : 0.003; }
    pin (Q) { direction : output; max_capacitance : 0.6; }
    timing () { related_pin : "CK"; timing_type : rising_edge; cell_rise (scalar) { values("0.30"); } }
    timing () { related_pin : "D"; timing_type : setup_rising; rise_constraint (scalar) { values("0.06"); } }
    timing () { related_pin : "D"; timing_type : hold_rising; rise_constraint (scalar) { values("0.03"); } }
  }
}
"""


def _library():
    return parse_liberty(_LIBERTY)


# ------------------------------------------------------------ разбор Liberty


def test_parse_liberty_maps_cells_to_canonical_functions():
    library = _library()

    and_cell = library.cell("AND2_X1")
    assert and_cell is not None
    assert and_cell.function == "AND"
    assert and_cell.area_per_unit == pytest.approx(2.0)
    # c_in — ёмкость одного входа: нагрузка добавляется по каждому ребру.
    assert and_cell.c_in == pytest.approx(0.002)
    assert and_cell.c_out == pytest.approx(0.5)
    assert library.cell("INV_X1").function == "NOT"
    assert library.cell("DFF_X1").function == "DFF"
    assert library.name == "demo_lib"


def test_parse_liberty_reads_register_arcs():
    dff = _library().cell("DFF_X1")

    assert dff.clk_to_q == pytest.approx(0.30)
    assert dff.setup == pytest.approx(0.06)
    assert dff.hold == pytest.approx(0.03)
    # r_on выводится из cell_rise, d_int — остаток задержки после сопротивления.
    assert dff.r_on == pytest.approx(0.30)
    assert dff.d_int == pytest.approx(0.30 - 0.30 * 0.6)


def test_parse_liberty_adds_service_cells():
    library = _library()

    # Служебных функций в Liberty обычно нет, но графу они нужны всегда.
    assert library.find("INPUT") is not None
    assert library.find("CONST") is not None
    assert library.find("LOGIC") is not None


def test_parse_liberty_rejects_text_without_library_group():
    with pytest.raises(LibraryParseError, match="library"):
        parse_liberty("cell (AND2_X1) { area : 1.0; }")


def test_canonical_function_recognizes_names():
    assert canonical_function("AND2_X1") == "AND"
    assert canonical_function("NAND2_X2") == "NAND"
    assert canonical_function("INV_X4") == "NOT"
    assert canonical_function("XNOR2_X1") == "XNOR"
    assert canonical_function("DFF_X1") == "DFF"
    # Ячейка, которую по имени не угадать, закрывается явным overrides.
    assert canonical_function("AOI21_X1", {"AOI21_X1": "LOGIC"}) == "LOGIC"


def test_canonical_function_rejects_unknown_cell():
    with pytest.raises(LibraryParseError, match="overrides"):
        canonical_function("AOI21_X1")


# ------------------------------------------------------- синтетическая библиотека


def test_builtin_library_is_complete_and_positive():
    """Синтетическая библиотека покрывает все функции графа и физически осмысленна."""
    library = builtin_library()

    assert library.functions() == CANONICAL_FUNCTIONS
    for function in library.functions():
        parameters = library.parameters(function)
        assert all(np.isfinite(parameters))
        assert all(value >= 0.0 for value in parameters)
    # DFF — sized-ячейка: у неё есть драйв Q-сети и константы синхронизации.
    dff = library.base("DFF")
    assert dff.r_on > 0.0
    assert dff.clk_to_q > 0.0
    assert dff.setup > 0.0
    assert dff.hold > 0.0


# ------------------------------------------------------------------ хеш и A1


def test_library_hash_is_stable_and_sensitive():
    assert _library().hash == _library().hash
    assert _library().hash != builtin_library().hash
    changed = parse_liberty(_LIBERTY.replace("area : 2.0", "area : 3.0"))
    assert changed.hash != _library().hash


def test_interpolated_parameters_follow_drive_strength():
    library = _library()

    weakest = library.interpolated_parameters("AND", 0.5)
    strongest = library.interpolated_parameters("AND", 4.0)
    middle = library.interpolated_parameters("AND", 2.25)

    assert weakest[1] == pytest.approx(0.002)  # c_in слабейшего варианта
    assert strongest[1] == pytest.approx(0.008)  # c_in сильнейшего варианта
    assert middle[1] == pytest.approx(0.005)  # середина размера — середина ёмкости
    # Один вариант на функцию: параметры не смешиваются, размер работает как раньше.
    assert library.interpolated_parameters("NOT", 4.0) == library.parameters("NOT")


# --------------------------------------------------------- прокидка в граф


def test_graph_uses_library_for_gate_parameters():
    graph = CircuitGraph(name="c")

    assert graph.gate_parameters("AND") == builtin_library().parameters("AND")
    # Неизвестный тип — запасной LOGIC библиотеки.
    assert graph.gate_parameters("MUX") == builtin_library().parameters("LOGIC")

    graph.library = _library()
    assert graph.gate_parameters("AND")[1] == pytest.approx(0.002)


def test_tensor_data_takes_register_timing_from_library():
    graph = CircuitGraph(name="reg")
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.add_gate(Gate(id=1, type="DFF", name="q", clock=DEFAULT_CLOCK_NAME))
    graph.add_edge(0, 1)

    before = graph.tensor_data()

    # Кэш различает библиотеки: числа пересчитаны по дугам Liberty.
    graph.library = _library()
    after = graph.tensor_data()

    assert float(after["clk_to_q"][1]) != pytest.approx(float(before["clk_to_q"][1]))
    assert float(after["clk_to_q"][1]) == pytest.approx(0.30, rel=1e-5)
    assert float(after["setup"][1]) == pytest.approx(0.06, rel=1e-5)
    assert float(after["hold"][1]) == pytest.approx(0.03, rel=1e-5)


def test_dataset_fingerprint_follows_library():
    graph = CircuitGraph(name="c")
    graph.add_gate(Gate(id=0, type="AND", name="g"))

    base = dataset_fingerprint([graph], samples_per_graph=1)
    graph.library = _library()

    # Иначе кэш выборки отдал бы цели, посчитанные по прежней библиотеке.
    assert dataset_fingerprint([graph], samples_per_graph=1) != base


# --------------------------------------------- признаки критика из физики ячейки


def _physics_graph():
    """Схема из двух ячеек: AND питает NOT (у NOT есть потребитель-выход)."""
    graph = CircuitGraph(name="physics")
    graph.add_gate(Gate(id=0, type="AND", name="and0"))
    graph.add_gate(Gate(id=1, type="NOT", name="inv0"))
    graph.add_edge(0, 1)
    graph.mark_primary_output(1)
    return graph


def test_node_features_are_cell_physics():
    """Столбцы физики — параметры ячейки, нормированные опорными масштабами."""
    graph = _physics_graph()
    graph.library = _library()

    features = Critic._node_features(graph)
    # c_wire в признаки не входит: модель выводит ёмкость провода своей головой.
    # Столбцы выбираются по имени из LIBRARY_COLUMNS: c_wire стоит между c_out и
    # d_int, поэтому срез по позиции дал бы сдвинутые величины.
    parameters = graph.cell_for("AND").parameters()
    expected = np.array(
        [parameters[LIBRARY_COLUMNS.index(column)] for column in PHYSICAL_COLUMNS]
    ) / np.array(PHYSICAL_SCALES)

    assert features.shape == (graph.num_gates, Critic().node_feature_dim)
    assert features[0, : len(PHYSICAL_COLUMNS)] == pytest.approx(expected, rel=1e-6)


def test_node_features_change_with_library():
    """Смена библиотеки меняет вход модели: one-hot от библиотеки не зависел."""
    graph = _physics_graph()

    before = Critic._node_features(graph)
    graph.library = _library()
    after = Critic._node_features(graph)

    assert not np.allclose(before, after)


def test_model_predicts_second_library_zero_shot():
    """Обученные веса считают новую библиотеку без переобучения и без падений."""
    graph = _physics_graph()
    model = Critic(hidden_dim=8, num_layers=1)
    sizes = np.ones(graph.num_gates)

    baseline = model.predict(graph, sizes)
    graph.library = _library()
    swapped = model.predict(graph, sizes)

    assert all(np.isfinite(value) for value in swapped.values())
    # Физика ячеек другая, поэтому и прогноз другой: сеть смотрит на параметры.
    assert swapped["area"] != pytest.approx(baseline["area"])


# ------------------------------------------------------------- NLDM-таблицы

# Liberty с таблицами: index_1 — входной фронт, index_2 — нагрузка.
_TABLE_LIBERTY = """
library (table_lib) {
  cell (AND2_X1) {
    area : 2.0;
    pin (A) { direction : input; capacitance : 0.002; }
    pin (Y) { direction : output; max_capacitance : 0.5; }
    timing () {
      related_pin : "A";
      timing_type : rising_edge;
      cell_rise (delay_template) {
        index_1 ("0.01, 0.10");
        index_2 ("0.5, 1.0");
        values ("0.10, 0.20", "0.12, 0.24");
      }
      rise_transition (delay_template) {
        index_1 ("0.01, 0.10");
        index_2 ("0.5, 1.0");
        values ("0.05, 0.07", "0.06, 0.09");
      }
    }
  }
}
"""


def test_parse_liberty_reads_nldm_tables():
    cell = parse_liberty(_TABLE_LIBERTY).cell("AND2_X1")

    assert cell.cell_rise.shape == (2, 2)
    assert cell.cell_rise.slew == (0.01, 0.10)
    assert cell.cell_rise.load == (0.5, 1.0)
    assert cell.cell_rise.values[1] == (0.12, 0.24)
    # Таблица фронта тоже прочитана, а cell_fall в файле нет — падение без таблицы.
    assert cell.rise_transition is not None
    assert cell.cell_fall is None
    # Выбор таблицы для расчёта: rise, при отсутствии — fall.
    assert delay_table(cell) is cell.cell_rise
    assert transition_table(cell) is cell.rise_transition


def test_cell_without_tables_falls_back_to_elmore():
    """Liberty без таблиц (только скаляры) остаётся на модели Элмора."""
    cell = _library().cell("AND2_X1")

    assert cell.cell_rise is None
    assert delay_table(cell) is None
    assert transition_table(cell) is None


def test_builtin_tables_grow_with_load_and_ignore_slew():
    """Таблица синтетики зависит от нагрузки и не зависит от фронта."""
    cell = builtin_library().base("BUF")
    table = delay_table(cell)

    assert table.is_constant_in_slew()
    # Нагрузки между узлами сетки: проверяется интерполяция, а не попадание в узел.
    delays = table.evaluate(np.array([0.05, 0.05]), np.array([0.05, 0.5]))
    assert delays[1] > delays[0] > 0.0
    # Slew-ось есть, но на значения не влияет: фронт меняется, задержка — нет.
    assert table.evaluate(np.array([0.001]), np.array([0.5])) == pytest.approx(
        table.evaluate(np.array([1.0]), np.array([0.5])), rel=1e-12
    )


def test_delay_table_torch_matches_numpy():
    table = builtin_library().base("BUF").cell_rise
    slew = np.array([0.03, 0.4])
    load = np.array([0.3, 3.0])

    torch_value = table.evaluate_torch(
        torch.as_tensor(slew), torch.as_tensor(load)
    ).numpy()

    assert np.allclose(torch_value, table.evaluate(slew, load), rtol=1e-6)


def test_delay_table_rejects_broken_grid():
    with pytest.raises(ValueError, match="strictly increasing"):
        DelayTable(slew=(0.1, 0.1), load=(1.0,), values=((0.1,), (0.2,)))
    with pytest.raises(ValueError, match="rows"):
        DelayTable(slew=(0.1, 0.2), load=(1.0,), values=((0.1,),))


def test_library_hash_follows_tables():
    """Смена таблицы меняет хеш: кэши целей не должны пережить подмену библиотеки."""
    base = parse_liberty(_TABLE_LIBERTY)
    changed = parse_liberty(_TABLE_LIBERTY.replace("0.12, 0.24", "0.13, 0.25"))

    assert base.hash == parse_liberty(_TABLE_LIBERTY).hash
    assert changed.hash != base.hash

