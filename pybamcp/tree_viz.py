from __future__ import annotations

from collections import deque, defaultdict
from itertools import count
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import networkx as nx

from .bamcp import VNode, QNode


def render_tree_pdf(
    root: VNode,
    max_nodes: int,
    out_path: Union[str, Path],
    *,
    root_label: str = "root",
    state_formatter: Optional[Callable[[int], str]] = None,
    action_formatter: Optional[Callable[[int], str]] = None,
) -> Path:
    """Render a portion of the BAMCP search tree to a PDF.

    Args:
        root: The root `VNode` to visualize.
        max_nodes: Maximum number of nodes (V + Q) to include in the snapshot.
        out_path: Destination PDF path. Parent directories will be created.
        root_label: Optional string that will be used to annotate the root node.
        state_formatter: Optional callable to convert state indices to display strings.
        action_formatter: Optional callable to convert action indices to display strings.

    Returns:
        Path to the written PDF file.
    """
    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive")

    fmt_state = state_formatter or (lambda s: str(s))
    fmt_action = action_formatter or (lambda a: str(a))

    queue: Deque[dict] = deque()
    nodes: Dict[str, dict] = {}
    queue.append(
        {
            "node": root,
            "type": "v",
            "depth": 0,
            "parent": None,
            "edge_label": None,
            "state_label": root_label,
            "state_index": None,
            "action_label": None,
            "action_index": None,
            "order": 0,
        }
    )
    order_counter = count(start=1)

    while queue and len(nodes) < max_nodes:
        item = queue.popleft()
        key = f"{item['type']}_{id(item['node'])}"
        if key in nodes:
            continue
        nodes[key] = item

        if item["type"] == "v":
            _enqueue_q_children(
                queue,
                item,
                key,
                order_counter,
                fmt_action,
            )
        else:
            _enqueue_v_children(
                queue,
                item,
                key,
                order_counter,
                fmt_state,
            )

    graph = nx.DiGraph()
    for key, data in nodes.items():
        label = _format_node_label(data)
        color = "#fde0dc" if data["type"] == "v" else "#d6f5d6"
        graph.add_node(key, label=label, color=color, depth=data["depth"], order=data["order"])

    for key, data in nodes.items():
        parent = data["parent"]
        if parent is not None and parent in nodes:
            graph.add_edge(parent, key, label=data.get("edge_label"))

    positions = _compute_layout(graph)
    node_colors = [graph.nodes[n]["color"] for n in graph.nodes]
    node_labels = {n: graph.nodes[n]["label"] for n in graph.nodes}
    edge_labels = {(u, v): d["label"] for u, v, d in graph.edges(data=True) if d.get("label")}

    depth_levels = defaultdict(list)
    for n in graph.nodes:
        depth_levels[graph.nodes[n]["depth"]].append(n)
    max_width = max((len(nodes_at_depth) for nodes_at_depth in depth_levels.values()), default=1)
    max_depth = max(depth_levels.keys(), default=0)
    fig_width = max(6.0, min(24.0, 1.5 * max_width))
    fig_height = max(4.0, 2.0 * (max_depth + 1))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    nx.draw_networkx(
        graph,
        pos=positions,
        labels=node_labels,
        node_color=node_colors,
        node_size=2800,
        node_shape="s",
        font_color="black",
        font_size=10,
        font_weight="bold",
        edge_color="#555555",
        linewidths=1.2,
        arrows=False,
        ax=ax,
    )
    if edge_labels:
        nx.draw_networkx_edge_labels(graph, pos=positions, edge_labels=edge_labels, font_size=9, ax=ax)
    ax.set_axis_off()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.25)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def _enqueue_q_children(queue, item, parent_key, order_counter, fmt_action):
    vnode: VNode = item["node"]
    ranked = _rank_children_by_visits(enumerate(vnode.children))
    depth = item["depth"] + 1
    for action, _, qnode in ranked:
        queue.append(
            {
                "node": qnode,
                "type": "q",
                "depth": depth,
                "parent": parent_key,
                "edge_label": None,
                "state_label": None,
                "state_index": None,
                "action_label": fmt_action(action),
                "action_index": action,
                "order": next(order_counter),
            }
        )


def _enqueue_v_children(queue, item, parent_key, order_counter, fmt_state):
    qnode: QNode = item["node"]
    depth = item["depth"] + 1
    ranked = _rank_children_by_visits(
        ((state_idx, child) for state_idx, child in enumerate(qnode.children) if child is not None)
    )
    for state_idx, _, vnode in ranked:
        label = fmt_state(state_idx)
        queue.append(
            {
                "node": vnode,
                "type": "v",
                "depth": depth,
                "parent": parent_key,
                "edge_label": label,
                "state_label": label,
                "state_index": state_idx,
                "action_label": None,
                "action_index": None,
                "order": next(order_counter),
            }
        )


def _rank_children_by_visits(children):
    ranked: List[Tuple[int, int, Union[VNode, QNode]]] = []
    for idx, child in children:
        if child is None:
            continue
        visits = getattr(child.value, "count", 0)
        ranked.append((idx, visits, child))
    if not ranked:
        return []
    ranked.sort(key=lambda entry: (-entry[1], entry[0]))
    return ranked


def _format_node_label(data: dict) -> str:
    stat = data["node"].value
    value_str = f"V={stat.value:.3f}\nN={stat.count}"
    if data["type"] == "v":
        prefix = f"V[{data['state_label']}]" if data.get("state_label") else "V"
    else:
        prefix = f"Q[{data['action_label']}]" if data.get("action_label") else "Q"
        value_str = f"Q={stat.value:.3f}\nN={stat.count}"
    return f"{prefix}\n{value_str}"


def _compute_layout(graph: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
    levels: Dict[int, List[str]] = defaultdict(list)
    for node in graph.nodes:
        depth = graph.nodes[node]["depth"]
        order = graph.nodes[node]["order"]
        levels[depth].append((order, node))

    positions: Dict[str, Tuple[float, float]] = {}
    for depth in sorted(levels.keys()):
        nodes_at_depth = [node for _, node in sorted(levels[depth])]
        width = len(nodes_at_depth)
        if width == 1:
            positions[nodes_at_depth[0]] = (0.0, -depth)
            continue
        for idx, node in enumerate(nodes_at_depth):
            x = idx - (width - 1) / 2
            positions[node] = (x, -depth)
    return positions
