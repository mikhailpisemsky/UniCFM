"""Тесты парсера BLIF."""

import pytest

from unicfm.utils import load_benchmark, parse_blif_text


ADDER_NETS = {"p0", "s0", "g0", "t0", "c1"}


def test_parse_adder4_structure():
    graph, name = load_benchmark("adder4")

    assert name == "adder4"
    assert graph.num_gates == 29  # 9 входов + 20 логических ячеек
    assert len(graph.primary_inputs) == 9
    assert len(graph.primary_outputs) == 5  # s0..s3, cout
    assert graph.num_edges > 0


def test_parse_adder4_gate_types():
    graph, _ = load_benchmark("adder4")
    by_name = {gate.name: gate.type for gate in graph.gates.values()}

    assert by_name["p0"] == "XOR"
    assert by_name["g0"] == "AND"
    assert by_name["t0"] == "AND"
    assert by_name["c1"] == "OR"
    assert by_name["cout"] == "OR"
    assert ADDER_NETS.issubset(by_name)


def test_parse_adder4_is_a_dag():
    graph, _ = load_benchmark("adder4")
    order = graph.topological_order

    assert len(order) == graph.num_gates
    position = {gate_id: index for index, gate_id in enumerate(order)}
    for gate in graph.gates.values():
        for fanin_id in gate.fanin:
            assert position[fanin_id] < position[gate.id]


def test_parse_primary_input_used_as_output_gets_a_buffer():
    text = """
.model passthrough
.inputs a
.outputs a
.end
"""
    graph = parse_blif_text(text)

    assert graph.num_gates == 2
    assert len(graph.primary_outputs) == 1
    output_gate = graph.gates[graph.primary_outputs[0]]
    assert output_gate.type == "BUF"
    assert output_gate.fanin == [0]


def test_parse_constant_and_dangling_nets_are_materialised():
    text = """
.model consts
.inputs a
.outputs y
.names 1 y
1 1
.names a z
1 1
.end
"""
    graph = parse_blif_text(text)

    types = {gate.type for gate in graph.gates.values()}
    assert "CONST" in types
    assert "BUF" in types
    graph.topological_order  # не должно бросить исключение


def test_parse_detects_cycles():
    text = """
.model cyc
.inputs a
.outputs y
.names y n1
1 1
.names n1 y
1 1
.end
"""
    with pytest.raises(ValueError):
        parse_blif_text(text)


# ------------------------------------------------------------------ регистры


def test_parse_latch_creates_dff_and_breaks_feedback():
    """Обратная связь через .latch разрешена: D-пин не выход, Q-сеть не вход."""
    text = """
.model reg_fb
.inputs a
.outputs y
.names a q n1
11 1
.latch n1 q re clk 2
.names q y
1 1
.end
"""
    graph = parse_blif_text(text)

    assert graph.num_gates == 4
    dff = next(gate for gate in graph.gates.values() if gate.type == "DFF")
    assert dff.name == "q"
    assert dff.clock == "clk"
    assert dff.is_sequential
    by_name = {gate.name: gate for gate in graph.gates.values()}
    assert dff.fanin == [by_name["n1"].id]  # D-сеть
    # Q-сеть питает и обратную связь (n1), и выход (y): разрез только тайминговый.
    assert sorted(dff.fanout) == sorted([by_name["n1"].id, by_name["y"].id])
    assert graph.primary_inputs == [by_name["a"].id]
    assert graph.primary_outputs == [by_name["y"].id]
    # Разрез D→Q делает граф ациклическим: обход существует и покрывает всё.
    order = graph.topological_order
    assert sorted(order) == list(range(graph.num_gates))
    assert order.index(dff.id) < order.index(by_name["y"].id)


def test_parse_default_clock_follows_clock_period():
    """Клок "clk" не регистрируется: его период следует за clock_period схемы."""
    text = """
.model reg_clk
.inputs a
.outputs y
.names a d
1 1
.latch d q re clk 2
.names q y
1 1
.end
"""
    graph = parse_blif_text(text)

    assert "clk" not in graph.clocks
    graph.clock_period = 2.2
    assert graph.clock_for("clk").period == 2.2


def test_parse_named_clock_is_registered():
    """Именованный клок — явная сущность со своим периодом."""
    text = """
.model reg_mc
.inputs a
.outputs y
.names a d
1 1
.latch d q re fast 2
.names q y
1 1
.end
"""
    graph = parse_blif_text(text)

    assert "fast" in graph.clocks
    assert graph.clocks["fast"].period == graph.clock_period
    dff = next(gate for gate in graph.gates.values() if gate.type == "DFF")
    assert dff.clock == "fast"


def test_parse_latch_requires_type_and_control():
    text = """
.model bad_latch
.inputs a
.outputs y
.names a d
1 1
.latch d q
.end
"""
    with pytest.raises(ValueError, match="control"):
        parse_blif_text(text)


def test_parse_latch_rejects_non_rising_edge():
    text = """
.model bad_edge
.inputs a
.outputs y
.names a d
1 1
.latch d q fe clk 2
.end
"""
    with pytest.raises(ValueError, match="re"):
        parse_blif_text(text)


def test_parse_latch_init_value_is_ignored():
    """Начальное состояние (0/1/2/3) в тайминговом MVP не моделируется."""
    for init in ("0", "1", "2", "3"):
        text = f"""
.model reg_init
.inputs a
.outputs y
.names a d
1 1
.latch d q re clk {init}
.names q y
1 1
.end
"""
        graph = parse_blif_text(text)
        assert any(gate.type == "DFF" for gate in graph.gates.values())


def test_parse_d_net_that_is_also_output_needs_no_buffer():
    """D-сеть, объявленная выходом: драйвер — PO, D-пин регистра её потребляет."""
    text = """
.model dpo
.inputs a
.outputs d
.names a d
1 1
.latch d q re clk 2
.names q y
1 1
.end
"""
    graph = parse_blif_text(text)
    by_name = {gate.name: gate for gate in graph.gates.values()}

    assert by_name["d"].is_primary_output
    dff = by_name["q"]
    assert dff.fanin == [by_name["d"].id]
    assert "d__po" not in by_name


def test_parse_q_net_that_is_also_output_marks_dff_as_output():
    text = """
.model qpo
.inputs a
.outputs q
.names a d
1 1
.latch d q re clk 2
.end
"""
    graph = parse_blif_text(text)
    dff = next(gate for gate in graph.gates.values() if gate.type == "DFF")

    assert dff.is_primary_output
    assert graph.primary_outputs == [dff.id]


def test_parse_combinational_cycle_still_rejected_with_latch_present():
    """Регистр рвёт только свой цикл: комбинационная петля рядом — по-прежнему ошибка."""
    text = """
.model mixed
.inputs a
.outputs y
.names y n1
1 1
.names n1 y
1 1
.latch a q re clk 2
.end
"""
    with pytest.raises(ValueError, match="cycle"):
        parse_blif_text(text)
