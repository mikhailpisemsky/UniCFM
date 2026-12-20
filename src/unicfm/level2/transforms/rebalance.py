"""Ребалансировка цепочек ассоциативных операций в сбалансированные деревья.

AND/OR/XOR ассоциативны (XOR — по модулю 2), поэтому цепочку глубины k
над n листьями можно перестроить в дерево глубины ceil(log2(n)) без
изменения функции. Кластер собирается от корня вниз по вентилам того же
типа с единственным потребителем; общие подвыражения и выходы схемы
листьями не всасываются. Латентность не меняется.
"""

from __future__ import annotations

from typing import Dict, List, Set

from ..graph import CircuitGraph
from .editor import GraphEditor, TransformResult, make_result

_ASSOCIATIVE = frozenset({"AND", "OR", "XOR"})


def rebalance_trees(graph: CircuitGraph) -> List[TransformResult]:
    """Один кандидат со всеми выгодными перестройками (или пустой список)."""
    editor = GraphEditor(graph)
    topo = list(graph.topological_order)
    position = {gate_id: index for index, gate_id in enumerate(topo)}
    absorbed: Set[int] = set()
    rebuilt = 0

    # От выходов к входам: родитель успевает поглотить цепочку раньше,
    # чем её промежуточные вентили будут рассмотрены как отдельные корни.
    for root in reversed(topo):
        gate = graph.gates[root]
        if root in absorbed or gate.type not in _ASSOCIATIVE:
            continue

        members: Set[int] = set()
        leaves: List[int] = []
        seen_leaves: Set[int] = set()
        stack = [root]
        while stack:
            current = stack.pop()
            members.add(current)
            for src in graph.gates[current].fanin:
                src_gate = graph.gates[src]
                if (
                    src_gate.type == gate.type
                    and len(src_gate.fanout) == 1
                    and src not in absorbed
                    and src not in members
                    and not src_gate.is_primary_output
                ):
                    stack.append(src)
                elif src not in seen_leaves:
                    leaves.append(src)
                    seen_leaves.add(src)

        if len(leaves) < 3:
            continue

        depth: Dict[int, int] = {}

        def cluster_depth(node: int) -> int:
            if node not in members:
                return 0
            if node not in depth:
                depth[node] = 1 + max(
                    (cluster_depth(src) for src in graph.gates[node].fanin),
                    default=0,
                )
            return depth[node]

        current_depth = cluster_depth(root)
        target_depth = (len(leaves) - 1).bit_length()  # ceil(log2(n))
        if current_depth <= target_depth:
            continue

        # Сбалансированное дерево: пары листьев сворачиваются по уровням,
        # непарный остаток переносится наверх; корень кластера становится
        # корнем дерева и сохраняет id, имя, геометрию и флаг выхода.
        level = list(leaves)
        counter = 0
        while len(level) > 2:
            parents: List[int] = []
            for index in range(0, len(level) - 1, 2):
                node = editor.add_gate(
                    gate.type,
                    fanin=(level[index], level[index + 1]),
                    name=f"{gate.name or root}_bal{counter}",
                    geometry_from=root,
                )
                counter += 1
                parents.append(node)
            if len(level) % 2:
                parents.append(level[-1])
            level = parents
        editor.set_fanin(root, level)
        # Старые промежуточные вентили удаляются от корня вниз: у каждого
        # к моменту удаления уже не осталось потребителей.
        for member in sorted(members - {root}, key=lambda m: position[m], reverse=True):
            editor.remove_gate(member)
        absorbed |= members - {root}
        rebuilt += 1

    if not rebuilt:
        return []
    return [
        make_result(
            editor,
            "rebalance_trees",
            details=f"перестроено деревьев: {rebuilt}",
        )
    ]
