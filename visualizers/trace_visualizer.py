from __future__ import annotations

from typing import TYPE_CHECKING

from pyvis.network import Network  # type: ignore

if TYPE_CHECKING:
    from models.mlp import MLP


def _pyvis_options():
    return """
        {
          "physics": {"enabled": false},
          "interaction": {"hover": true, "dragNodes": true, "dragView": true, "zoomView": true},
          "layout": {"improvedLayout": false},
          "edges": {
            "smooth": false,
            "arrows": {"to": {"enabled": true, "scaleFactor": 1}}
          }
        }
        """


def _format_scalar(g) -> tuple[str, str]:
    v = getattr(g, "data", g)
    gv = getattr(g, "grad", 0.0)
    val_str = f"{v:.4g}" if isinstance(v, (int, float)) else str(v)
    grad_str = f"{gv:.4g}" if isinstance(gv, (int, float)) else str(gv)
    return val_str, grad_str


def print_network(mlp: MLP, out_path: str = "network_graph.html") -> None:
    """Visualize MLP structure: one node per neuron, listing all weights and bias as GradScalars."""
    net = Network(height="900px", width="100%", directed=True, notebook=False)
    net.set_options(_pyvis_options())

    X_SPACING = 320
    Y_SPACING = 220

    # Nodes: layer columns, neurons stacked vertically within each layer.
    for li, layer in enumerate(mlp.layers):
        n_neurons = len(layer.neurons)
        offset = (n_neurons - 1) / 2.0
        for ni, neuron in enumerate(layer.neurons):
            x = li * X_SPACING
            y = (ni - offset) * Y_SPACING
            nid = str(id(neuron))

            lines = [f"L{li} N{ni}"]
            for wi, w in enumerate(neuron.w):
                vs, gs = _format_scalar(w)
                lines.append(f"w{wi} val={vs} grad={gs}")
            vb, gb = _format_scalar(neuron.b)
            lines.append(f"b  val={vb} grad={gb}")
            label = "\n".join(lines)

            title_parts = [f"Layer {li}, neuron {ni}", "<br/>"]
            for wi, w in enumerate(neuron.w):
                vs, gs = _format_scalar(w)
                title_parts.append(f"w{wi}: val={w.data} grad={w.grad}<br/>")
            title_parts.append(f"b: val={neuron.b.data} grad={neuron.b.grad}")
            title = "".join(title_parts)

            net.add_node(
                nid,
                label=label,
                title=title,
                shape="box",
                font={"size": 14, "align": "left", "multi": True},
                x=x,
                y=y,
            )

    # Fully-connected edges between adjacent layers (structural).
    for li in range(len(mlp.layers) - 1):
        for n1 in mlp.layers[li].neurons:
            for n2 in mlp.layers[li + 1].neurons:
                net.add_edge(str(id(n1)), str(id(n2)), arrows="to")

    net.write_html(out_path)
    print(f"Network graph written to {out_path}")


def print_trace(node):
    nodes = []
    visited = set()

    def collect(v):
        if v in visited:
            return
        visited.add(v)
        for child in v._children:
            collect(child)
        nodes.append(v)

    collect(node)

    short_id = {n: f"n{i}" for i, n in enumerate(nodes)}

    net = Network(height="750px", width="100%", directed=True, notebook=False)
    # Manual left-to-right placement.
    # `hierarchical` layout can constrain dragging (e.g. x locked), so we compute x/y ourselves.
    from functools import lru_cache

    node_index = {n: i for i, n in enumerate(nodes)}

    @lru_cache(maxsize=None)
    def level(v):
        # Leaves are 0; parents increase as you go "up" via children.
        if not v._children:
            return 0
        return 1 + max(level(child) for child in v._children)

    levels_to_nodes = {}
    for n in nodes:
        levels_to_nodes.setdefault(level(n), []).append(n)
    for lvl_nodes in levels_to_nodes.values():
        lvl_nodes.sort(key=lambda x: node_index[x])  # stable ordering

    X_SPACING = 260
    Y_SPACING = 180
    pos = {}
    for lvl, lvl_nodes in sorted(levels_to_nodes.items()):
        offset = (len(lvl_nodes) - 1) / 2.0
        for i, n in enumerate(lvl_nodes):
            x = lvl * X_SPACING
            y = (i - offset) * Y_SPACING
            pos[n] = (x, y)

    net.set_options(_pyvis_options())
    for n in nodes:
        op = getattr(n, "_op", "") or ""
        name = getattr(n, "_label", "") or short_id[n]
        val_str = f"{n.data:.4g}" if isinstance(n.data, (int, float)) else str(n.data)
        grad_str = f"{n.grad:.4g}" if isinstance(getattr(n, "grad", 0.0), (int, float)) else str(getattr(n, "grad", 0.0))
        
        label = f"{name}\nval={val_str}\ngrad={grad_str}"
        title = f"{name}<br/>val={n.data}<br/>grad={n.grad}"
        if op:
            title += f"<br/>op={op}"
        net.add_node(
            str(id(n)),
            label=label,
            title=title,
            shape="box",
            font={"size": 16, "align": "center", "multi": True},
            x=pos[n][0],
            y=pos[n][1],
        )

    for parent in nodes:
        for child in parent._children:
            # Arrow direction should be operand -> result (child -> parent).
            # Put the parent operation on the edge.
            edge_op = getattr(parent, "_op", "") or ""
            if edge_op:
                net.add_edge(
                    str(id(child)),
                    str(id(parent)),
                    arrows="to",
                    label=edge_op,
                    font={"size": 20, "align": "middle"},
                )
            else:
                net.add_edge(str(id(child)), str(id(parent)), arrows="to")

    out_path = "computation_graph.html"
    net.write_html(out_path)
    print(f"Graph written to {out_path}")