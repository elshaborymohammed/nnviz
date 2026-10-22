"""Draw what is inside attention and feed-forward blocks (optional).

By default an attention module is one box (``Multi-Head Attention``) and a
feed-forward branch is one box (``Feed Forward``).  With
``NNVisualizer(model, expand=...)`` they are drawn open instead, each as a
labelled box around its parts:

* **attention**: the ``Q`` / ``K`` / ``V`` projections (a fused ``QKV``
  projection is split into three ``Q`` ``K`` ``V`` taps), ``RoPE`` where
  rotary embeddings are applied, ``Scaled Dot-Product Attention`` (with its
  head count and head size) and the output projection.  ``nn.MultiheadAttention``
  runs as one fused kernel, so its parts are rebuilt from its weights.
* **sdpa**: additionally opens ``Scaled Dot-Product Attention`` into
  ``MatMul → Scale → Mask → Softmax → MatMul`` (implies ``attention``).
* **ffn**: the layers of the feed-forward branch: ``Linear → GELU → Linear``,
  or the gate / up / down projections of SwiGLU-style FFNs.

Hand-written ("eager") attention, ``matmul → softmax → matmul``, is folded into
the same ``Scaled Dot-Product Attention`` block, so every model reads the same.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Set, Union

from torch import nn

from .analysis import adjacency
from .graph import Graph, Node, in_scope
from .style import categorize
from .tracer import count_params
from .transforms import extra_label, ffn_bodies, width_detail

EXPANDABLE = ("attention", "ffn", "sdpa")
_ALIASES = {
    "attention": "attention", "attn": "attention", "mha": "attention",
    "ffn": "ffn", "mlp": "ffn", "feed_forward": "ffn", "feedforward": "ffn",
    "sdpa": "sdpa", "scaled_dot_product_attention": "sdpa",
}
ExpandSpec = Union[bool, str, Iterable[str], None]


def parse_expand(expand: ExpandSpec) -> frozenset:
    """Normalise the ``expand`` option to a set of block kinds.

    ``True`` → attention and FFN; ``"all"`` → also the inside of scaled
    dot-product attention; a string (``"attention"``, ``"ffn,sdpa"``) or an
    iterable of names picks kinds one by one.
    """
    if not expand:
        return frozenset()
    if expand is True:
        return frozenset({"attention", "ffn"})
    items = re.split(r"[,\s]+", expand) if isinstance(expand, str) else list(expand)
    kinds: Set[str] = set()
    for item in filter(None, items):
        key = str(item).lower().replace("-", "_")
        if key == "all":
            kinds |= set(EXPANDABLE)
        elif key in _ALIASES:
            kinds.add(_ALIASES[key])
        else:
            raise ValueError(f"expand: unknown block {item!r}; use True, 'all' or any of "
                             f"{', '.join(EXPANDABLE)}")
    if "sdpa" in kinds:
        kinds.add("attention")
    return frozenset(kinds)


_ATTENTION_CLASS = re.compile(r"attention|attn", re.I)
_FFN_CLASS = re.compile(r"mlp|feed_?forward|ffn|intermediate|dense_?(relu|act|gated)", re.I)


def expand_rule(kinds: Iterable[str]) -> Callable[[str, nn.Module], Optional[str]]:
    """``(name, module) -> kind`` for modules to keep open while collapsing."""
    kinds = set(kinds)

    def rule(name: str, module: nn.Module) -> Optional[str]:
        cls = type(module).__name__
        if "attention" in kinds and _ATTENTION_CLASS.search(cls):
            return "attention"
        if "ffn" in kinds and _FFN_CLASS.search(cls):
            return "ffn"
        return None
    return rule


# -------------------------------------------------------------------- helpers
def _groups(graph: Graph) -> Dict[str, dict]:
    return graph.meta.setdefault("groups", {})


def _members(graph: Graph, gid: str) -> List[Node]:
    return sorted((n for n in graph.nodes.values() if n.meta.get("group") == gid),
                  key=lambda n: n.sort_key)


def _merge(graph: Graph, ids: Set[str], node: Node) -> Node:
    """``graph.merge`` that remembers where the merged ids went."""
    remap = graph.meta.setdefault("remap", {})
    for i in ids:
        remap[i] = node.id
    return graph.merge(ids, node)


def _resolve(graph: Graph, nid: Optional[str]) -> Optional[str]:
    """Follow merges / dissolves from a traced node id to the node now standing for it."""
    remap, seen = graph.meta.get("remap", {}), set()
    while nid is not None and nid not in graph.nodes and nid in remap and nid not in seen:
        seen.add(nid)
        nid = remap[nid]
    return nid if nid in graph.nodes else None


def _fold_dropout(graph: Graph, gid: str) -> None:
    """Draw dropout inside an open block as a line on the block before it."""
    for n in _members(graph, gid):
        if categorize(n) != "dropout":
            continue
        preds = graph.preds(n.id)
        if len(preds) != 1 or graph.nodes[preds[0]].meta.get("group") != gid:
            continue
        graph.nodes[preds[0]].meta.setdefault("extras", []).append(extra_label(n))
        graph.meta.setdefault("remap", {})[n.id] = preds[0]
        graph.dissolve(n.id)


def _rename(node: Node, label: str, category: Optional[str] = None) -> None:
    node.label = label
    node.meta["class_name"] = ""      # the title already says what it is
    if category:
        node.category = category


def _shape(graph: Graph, src: str, dst: str):
    return next((e.shape for e in graph.edges if e.src == src and e.dst == dst), None)


# ------------------------------------------------------- nn.MultiheadAttention
def synthesize_mha(graph: Graph) -> None:
    """Replace each ``nn.MultiheadAttention`` node by its parts.

    It runs as one fused kernel, so nothing inside it can be traced; the parts
    (Q / K / V projections, scaled dot-product attention, output projection)
    are rebuilt from the module's weights and the inputs it was called with.
    """
    for n in list(graph.nodes.values()):
        m = n.meta.get("module")
        if n.kind != "module" or not isinstance(m, nn.MultiheadAttention):
            continue
        scope, order = n.path, n.order
        E, H = m.embed_dim, m.num_heads
        args, kwargs = n.meta.get("arg_srcs") or [], n.meta.get("kwarg_srcs") or {}
        srcs = [args[i] if len(args) > i else kwargs.get(k)
                for i, k in enumerate(("query", "key", "value"))]
        srcs = [s if s in graph.nodes else None for s in srcs]
        in_edges, out_edges = graph.in_edges(n.id), graph.out_edges(n.id)
        shape_of = {e.src: e.shape for e in in_edges}
        bias = E if m.in_proj_bias is not None else 0

        projs = []
        for i, (role, dim) in enumerate(zip("QKV", (E, m.kdim, m.vdim))):
            projs.append(Node(
                f"{n.id}/{role.lower()}_proj", "module", "Linear",
                name=f"{n.name}.{role.lower()}_proj", path=scope,
                params=E * dim + bias, order=order - 0.5 + 0.01 * i,
                detail=f"{dim} → {E}", meta={"synth": True}))
        core = Node(f"{n.id}/sdpa", "op", "scaled_dot_product_attention",
                    name=f"{n.name}.sdpa", path=scope, order=order - 0.2,
                    meta={"arg_srcs": [p.id for p in projs], "masked": n.meta.get("masked"),
                          "heads": H, "d_head": E // H})
        out = Node(f"{n.id}/out_proj", "module", "Linear", name=f"{n.name}.out_proj",
                   path=scope, params=count_params(m.out_proj), order=order,
                   meta={"module": m.out_proj, "synth": True})

        graph.remove_node(n.id)
        for node in (*projs, core, out):
            graph.add_node(node)
        if any(srcs):
            for p, src in zip(projs, srcs):
                if src:
                    graph.add_edge(src, p.id, shape_of.get(src))
            for e in in_edges:          # e.g. a mask computed from the inputs
                if e.src not in srcs:
                    graph.add_edge(e.src, core.id, e.shape)
        else:
            for e in in_edges:
                for p in projs:
                    graph.add_edge(e.src, p.id, e.shape)
        for p, src in zip(projs, srcs):
            graph.add_edge(p.id, core.id, shape_of.get(src))
        graph.add_edge(core.id, out.id, n.meta.get("out_shape"))
        for e in out_edges:
            graph.add_edge(out.id, e.dst, e.shape, e.kind)
        graph.meta.setdefault("expanded_scopes", {})[scope] = "attention"


def mark_attention_groups(graph: Graph) -> None:
    """Tag every node of each open attention module with its group id."""
    groups = _groups(graph)
    for scope in sorted(graph.meta.get("expanded_scopes", {}), key=len):
        gid = f"attention:{scope}"
        members = [n for n in graph.nodes.values()
                   if n.kind in ("module", "op", "param") and in_scope(n.path, scope)
                   and not n.meta.get("group")]
        if not members:
            continue      # a repeated layer folded into the first one
        for n in members:
            n.meta["group"] = gid
        groups[gid] = {"kind": "attention", "scope": scope}


# ---------------------------------------------------------------- attention
_ROPE_FN = re.compile(r"rotary|rotate|(^|_)rope", re.I)
_ROPE_PARAM = re.compile(r"freq|cos|sin|rope|rotary|theta", re.I)
_ELEMENTWISE = {"add", "sub", "mul", "div", "neg", "cat", "stack", "view_as_complex",
                "view_as_real", "polar", "flip", "roll", "complex"}
_CORE_OPS = {"scaled_dot_product_attention", "matmul", "softmax"}


def expand_attention(graph: Graph, sdpa: bool = False) -> None:
    """Tidy and label the inside of every open attention module."""
    for gid, info in list(_groups(graph).items()):
        if info["kind"] != "attention":
            continue
        scope = info["scope"]
        _merge_rope(graph, gid, scope)
        core = _find_core(graph, gid, scope)
        _fold_dropout(graph, gid)
        if core is None:
            continue
        entries = _label_projections(graph, gid, scope, core)
        _infer_kv_heads(graph, gid, core)
        _label_output(graph, gid, scope, core)
        _label_core(core)
        _label_biases(graph, gid)
        info["core"] = core.id
        info.update({k: core.meta[k] for k in ("heads", "kv_heads") if core.meta.get(k)})
        if sdpa and all(r in entries for r in "QKV"):
            info["core"] = _open_sdpa(graph, gid, scope, core, entries)


def _merge_rope(graph: Graph, gid: str, scope: str) -> None:
    """Fold the element-wise ops that apply rotary embeddings (``q * cos +
    rotate_half(q) * sin``, complex multiplies, ...) into one ``RoPE`` block
    per rotated tensor."""
    preds, succs = adjacency(graph)
    ops = {n.id for n in _members(graph, gid) if n.kind == "op" and n.type not in _CORE_OPS}

    def positional(p: str) -> bool:
        q = graph.nodes[p]
        if q.meta.get("attention_bias"):
            return False      # T5's relative position bias is added to the scores, not rotated in
        return categorize(q) == "positional" or (q.kind == "param" and bool(_ROPE_PARAM.search(q.name)))

    rope = {i for i in ops
            if any(_ROPE_FN.search(f) for f in graph.nodes[i].meta.get("fn", ()))
            or any(positional(p) for p in preds[i])}
    if not rope:
        return
    changed = True
    while changed:    # grow over glue ops (rotate_half's cat, the final add, ...)
        changed = False
        for i in sorted(ops - rope):
            if graph.nodes[i].type not in _ELEMENTWISE:
                continue
            ins = [p for p in preds[i] if graph.nodes[p].meta.get("group") == gid]
            outs = succs[i]
            if (ins and all(p in rope for p in ins)) or (outs and all(s in rope for s in outs)):
                rope.add(i)
                changed = True
    seen: Set[str] = set()
    for start in sorted(rope, key=lambda i: graph.nodes[i].sort_key):
        if start in seen:
            continue
        comp = _component(start, rope, preds, succs)
        seen |= comp
        _merge(graph, comp, Node(
            f"rope_{min(comp)}", "op", "RoPE", name="rope", path=scope,
            order=max(graph.nodes[i].order for i in comp), label="RoPE", category="rope",
            meta={"group": gid, "rope": True}))


def _component(start: str, allowed: Set[str], preds, succs) -> Set[str]:
    comp, stack = {start}, [start]
    while stack:
        cur = stack.pop()
        for nb in preds[cur] + succs[cur]:
            if nb in allowed and nb not in comp:
                comp.add(nb)
                stack.append(nb)
    return comp


def _find_core(graph: Graph, gid: str, scope: str) -> Optional[Node]:
    """The attention computation itself: an SDPA call, or the eager
    ``matmul → (scale, mask) → softmax → (dropout) → matmul`` folded into one."""
    members = _members(graph, gid)
    for n in members:
        if n.kind == "op" and n.type == "scaled_dot_product_attention":
            q, k = ((n.meta.get("arg_shapes") or []) + [None, None])[:2]
            if q and len(q) == 4:
                n.meta.setdefault("heads", q[-3])
                n.meta.setdefault("d_head", q[-1])
            if k and len(k) == 4:
                n.meta.setdefault("kv_heads", k[-3])
            return n

    ids = {n.id for n in members}
    preds, succs = adjacency(graph)

    def search(start: str, nxt) -> Optional[str]:
        frontier, seen = [start], {start}
        for _ in range(4):
            frontier = [x for f in frontier for x in nxt[f] if x in ids and x not in seen
                        and graph.nodes[x].kind == "op"]
            seen.update(frontier)
            hit = next((x for x in frontier if graph.nodes[x].type == "matmul"), None)
            if hit:
                return hit
        return None

    for sm in (n for n in members if n.kind == "op" and n.type == "softmax"):
        scores, value = search(sm.id, preds), search(sm.id, succs)
        if not (scores and value):
            continue
        region = ({scores, value} | (graph.descendants(scores) & graph.ancestors(value))) & ids
        s_node, v_node = graph.nodes[scores], graph.nodes[value]
        s_args, v_args = s_node.meta.get("arg_srcs") or [], v_node.meta.get("arg_srcs") or []
        if len(s_args) < 2 or len(v_args) < 2:
            continue
        v_src = v_args[1] if _resolve(graph, v_args[0]) in region else v_args[0]
        shapes = s_node.meta.get("arg_shapes") or []
        meta = {"group": gid, "arg_srcs": [s_args[0], s_args[1], v_src],
                "masked": any(graph.nodes[i].meta.get("masked") for i in region),
                "mask_applied": any(graph.nodes[i].type in ("add", "sub", "where", "masked_fill")
                                    for i in region),
                "extras": [x for i in sorted(region, key=lambda i: graph.nodes[i].sort_key)
                           for x in graph.nodes[i].meta.get("extras", [])]}
        q, k = [*shapes, None, None][:2]
        if q and len(q) == 4:
            meta.update(heads=q[-3], d_head=q[-1])
        if k and len(k) == 4:
            meta["kv_heads"] = k[-3]
        if any(categorize(graph.nodes[i]) == "dropout" for i in region):
            meta["extras"].append("Dropout")
        return _merge(graph, region, Node(
            f"sdpa_{scores}", "op", "scaled_dot_product_attention", name="attention",
            path=scope, order=v_node.order, meta=meta))
    return None


def _chain_to_projection(graph: Graph, start: str, gid: str, preds) -> Optional[List[str]]:
    """Walk back from an attention input (through RoPE, q/k norms, ...) to the
    linear layer that produced it: ``[start, ..., projection]``."""
    chain, cur = [start], start
    for _ in range(8):
        if categorize(graph.nodes[cur]) == "linear":
            return chain
        cands = [p for p in preds[cur] if graph.nodes[p].meta.get("group") == gid]
        linear = [p for p in cands if categorize(graph.nodes[p]) == "linear"]
        cands = linear or [p for p in cands if categorize(graph.nodes[p]) != "positional"]
        if len(cands) != 1:
            return None
        cur = cands[0]
        chain.append(cur)
    return None


def _label_projections(graph: Graph, gid: str, scope: str, core: Node) -> Dict[str, str]:
    """Title the projections ``Q / K / V Projection`` (or ``QKV Projection`` with
    ``Q`` ``K`` ``V`` taps when fused).  Returns, per role, the node feeding the core."""
    preds, _ = adjacency(graph)
    args, kwargs = core.meta.get("arg_srcs") or [], core.meta.get("kwarg_srcs") or {}
    raw = {role: args[i] if len(args) > i else kwargs.get(name)
           for i, (role, name) in enumerate(zip("QKV", ("query", "key", "value")))}
    entries: Dict[str, str] = {}
    by_proj: Dict[str, List[tuple]] = {}
    for role, src in raw.items():
        src = _resolve(graph, src)
        if src is None or src not in preds[core.id]:
            continue
        entries[role] = src
        chain = _chain_to_projection(graph, src, gid, preds)
        for step in (chain or [])[:-1]:     # RoPE / q-k norms: keep them in Q, K order too
            node = graph.nodes[step]
            node.meta.setdefault("role_rank", "QKV".index(role))
            node.meta.setdefault("role_tier", node.type)
        if chain:
            nxt = chain[-2] if len(chain) > 1 else core.id
            by_proj.setdefault(chain[-1], []).append((role, nxt))
    for proj_id, roles in by_proj.items():
        proj = graph.nodes[proj_id]
        names = "".join(r for r, _ in roles)
        _rename(proj, f"{names} Projection", "linear")
        proj.meta["role"] = names
        proj.meta["role_rank"] = "QKV".index(names[0])
        if len(roles) < 2:
            continue
        # Fused projection: one tap per role, so Q, K and V still read separately.
        targets = {nxt for _, nxt in roles}
        shapes = {nxt: _shape(graph, proj_id, nxt) for nxt in targets}
        for i, (role, nxt) in enumerate(roles):
            tap = graph.add_node(Node(
                f"{proj_id}/{role}", "op", "split", name=role, path=scope,
                order=proj.order + 0.01 * (i + 1), label=role,
                meta={"group": gid, "circle": role, "role_rank": "QKV".index(role),
                      "role_tier": "tap"}))
            graph.add_edge(proj_id, tap.id, shapes[nxt])
            graph.add_edge(tap.id, nxt, shapes[nxt])
            if nxt == core.id:
                entries[role] = tap.id
        graph.edges = [e for e in graph.edges if not (e.src == proj_id and e.dst in targets)]
    return entries


def _infer_kv_heads(graph: Graph, gid: str, core: Node) -> None:
    """Grouped-query attention: eager code repeats K / V to every head before the
    matmul (``repeat_kv``), so read the KV head count off the projection widths."""
    heads = core.meta.get("heads")
    width = {}
    for n in _members(graph, gid):
        m = n.meta.get("module")
        if n.meta.get("role") in ("Q", "K") and isinstance(m, nn.Linear):
            width[n.meta["role"]] = m.out_features
    if heads and len(width) == 2 and width["K"] < width["Q"] and width["Q"] % width["K"] == 0:
        core.meta["kv_heads"] = heads * width["K"] // width["Q"]


def _label_output(graph: Graph, gid: str, scope: str, core: Node) -> None:
    """Title the linear layer after the core ``Output Projection``.  When it sits
    in a sibling module (BERT's ``attention.output.dense``) it joins the box."""
    _, succs = adjacency(graph)
    parent = scope.rsplit(".", 1)[0] if "." in scope else ""
    cur = core.id
    for _ in range(4):
        nxt = succs.get(cur, [])
        if len(nxt) != 1:
            return
        n = graph.nodes[nxt[0]]
        inside = n.meta.get("group") == gid
        if not inside and (n.meta.get("group") or not parent or not in_scope(n.path, parent)):
            return
        if categorize(n) == "linear":
            _rename(n, "Output Projection", "linear")
            if not inside:
                n.meta["group"] = gid
                # dropout right after it joins too, drawn as a line on the block
                after = succs.get(n.id, [])
                if len(after) == 1 and categorize(graph.nodes[after[0]]) == "dropout" \
                        and in_scope(graph.nodes[after[0]].path, parent):
                    graph.nodes[after[0]].meta["group"] = gid
                    _fold_dropout(graph, gid)
            return
        if not inside:
            return
        cur = n.id


def _label_core(core: Node) -> None:
    heads, kv, dh = (core.meta.get(k) for k in ("heads", "kv_heads", "d_head"))
    parts = [f"heads={heads}"] if heads else []
    if kv and heads and kv != heads:
        parts.append(f"kv_heads={kv}")
    if dh:
        parts.append(f"d_k={dh}")
    _rename(core, "Scaled Dot-Product\nAttention", "attention")
    core.detail = ", ".join(parts) or None
    if core.meta.get("masked"):
        extras = core.meta.setdefault("extras", [])
        if "Causal mask" not in extras:
            extras.insert(0, "Causal mask")


def _label_biases(graph: Graph, gid: str) -> None:
    for n in _members(graph, gid):
        if n.kind == "module" and not n.label and re.search(r"relative.*bias|position_bias|alibi",
                                                             n.name, re.I):
            _rename(n, "Relative Position\nBias", "positional")
            n.meta["attention_bias"] = True


def _open_sdpa(graph: Graph, gid: str, scope: str, core: Node, entries: Dict[str, str]) -> str:
    """``Scaled Dot-Product Attention`` → ``MatMul → Scale → Mask → Softmax → MatMul``."""
    in_shape = {e.src: e.shape for e in graph.in_edges(core.id)}
    out_edges = graph.out_edges(core.id)
    others = [e.src for e in graph.in_edges(core.id) if e.src not in entries.values()]
    masked = bool(core.meta.get("masked"))
    dh = core.meta.get("d_head")
    q_shape, k_shape = in_shape.get(entries["Q"]), in_shape.get(entries["K"])

    def step(suffix, typ, label, detail=None, category=None, k=0):
        return Node(f"{core.id}/{suffix}", "op", typ, name=typ, path=scope,
                    order=core.order - 0.1 + 0.01 * k, label=label, detail=detail,
                    category=category, meta={"group": gid, "class_name": ""})

    steps = [step("qk", "MatMul", "MatMul", "Q · Kᵀ", "merge", 0),
             step("scale", "Scale", "Scale", f"÷ √{dh}" if dh else "÷ √d_k", None, 1)]
    mask = None
    if masked or others or core.meta.get("mask_applied"):
        label = "Mask" if not others else "Add Mask / Bias"
        mask = step("mask", "Mask", label, "causal" if masked else None, None, 2)
        mask.meta["masked"] = masked      # keeps the "Masked … Attention" title / decoder detection
        steps.append(mask)
    softmax = step("softmax", "softmax", "Softmax", None, "softmax", 3)
    extras = [x for x in core.meta.get("extras", []) if x != "Causal mask"]
    if extras:
        softmax.meta["extras"] = extras
    steps += [softmax, step("av", "MatMul", "MatMul", "· V", "merge", 4)]

    scores = None
    if q_shape and k_shape and len(q_shape) == len(k_shape) == 4:
        scores = (*q_shape[:2], q_shape[2], k_shape[2])
    graph.remove_node(core.id)
    for s in steps:
        graph.add_node(s)
    graph.add_edge(entries["Q"], steps[0].id, q_shape)
    graph.add_edge(entries["K"], steps[0].id, k_shape)
    for a, b in zip(steps, steps[1:]):
        graph.add_edge(a.id, b.id, scores)
    graph.add_edge(entries["V"], steps[-1].id, in_shape.get(entries["V"]))
    for src in others:
        graph.add_edge(src, mask.id, in_shape.get(src))
    for e in out_edges:
        graph.add_edge(steps[-1].id, e.dst, e.shape, e.kind)
    graph.meta.setdefault("remap", {})[core.id] = steps[-1].id
    return steps[-1].id


# ------------------------------------------------------------- feed forward
_GLU_NAMES = {"silu": "SwiGLU", "swish": "SwiGLU", "gelu": "GeGLU", "relu": "ReGLU",
              "sigmoid": "GLU"}


def expand_feed_forward(graph: Graph) -> None:
    """Draw each feed-forward branch open: its linear layers and activations
    in a ``Feed Forward`` box (instead of one merged block)."""
    groups = _groups(graph)
    for ids, _ in list(ffn_bodies(graph)):
        if any(graph.nodes.get(i) is None or graph.nodes[i].meta.get("group") for i in ids):
            continue
        gid = f"ffn:{min(ids)}"
        groups[gid] = {"kind": "ffn", "detail": width_detail(graph, ids)}
        for i in ids:
            graph.nodes[i].meta["group"] = gid
        _fold_dropout(graph, gid)
        glu = _label_gated(graph, gid)
        groups[gid]["title"] = f"Feed Forward ({glu})" if glu else "Feed Forward"


def _label_gated(graph: Graph, gid: str) -> Optional[str]:
    """Name the gate / up / down projections of a gated FFN (``down(act(gate(x)) * up(x))``)."""
    preds, succs = adjacency(graph)
    ids = {n.id for n in _members(graph, gid)}
    for m in (graph.nodes[i] for i in ids):
        if m.kind != "op" or m.type != "mul":
            continue
        ins = [p for p in preds[m.id] if p in ids]
        if len(ins) != 2:
            continue
        gate = up = act = None
        for p in ins:
            pn = graph.nodes[p]
            if categorize(pn) == "activation":
                lin = [q for q in preds[p] if q in ids and categorize(graph.nodes[q]) == "linear"]
                if len(lin) == 1:
                    gate, act = lin[0], pn
            elif categorize(pn) == "linear":
                up = p
        if not (gate and up):
            continue
        if gate == up:
            _rename(graph.nodes[gate], "Gate & Up Projection")
        else:
            _rename(graph.nodes[gate], "Gate Projection")
            _rename(graph.nodes[up], "Up Projection")
        cur = m.id
        for _ in range(3):
            nxt = [s for s in succs[cur] if s in ids]
            if len(nxt) != 1:
                break
            cur = nxt[0]
            if categorize(graph.nodes[cur]) == "linear":
                _rename(graph.nodes[cur], "Down Projection")
                break
        kind = next((v for k, v in _GLU_NAMES.items() if k in act.type.lower()), "GLU")
        return kind
    return None


# ------------------------------------------------------------------ titles
def label_groups(graph: Graph, architecture: str) -> None:
    """Titles and parameter counts of the open boxes (run after ``assign_labels``)."""
    for gid, info in list(_groups(graph).items()):
        members = _members(graph, gid)
        if not members:
            del _groups(graph)[gid]
            continue
        info["params"] = sum(n.params for n in members)
        if info["kind"] != "attention":
            info.setdefault("title", "Feed Forward")
            continue
        ids = {n.id for n in members}
        projections = {n.id for n in members if n.meta.get("role")}
        sources = {e.src for e in graph.edges
                   if e.dst in ids and e.src not in ids and (e.dst in projections or not projections)
                   and categorize(graph.nodes[e.src]) not in ("positional", "rope", "param")}
        core = graph.nodes.get(info.get("core"))
        heads, kv = info.get("heads"), info.get("kv_heads")
        kind = "Multi-Head"
        if heads and kv and kv < heads:
            kind = "Multi-Query" if kv == 1 else "Grouped-Query"
        scope = info["scope"]
        masked = any(n.meta.get("masked") for n in members) or architecture == "decoder-only" \
            or (architecture == "encoder-decoder" and re.search(r"(^|\.)decoder", scope) is not None)
        if len(sources) >= 2:
            info["title"] = f"{kind} Cross-Attention"
        elif masked:
            info["title"] = f"Masked {kind} Attention"
        else:
            info["title"] = f"{kind} Attention"
        if core is not None and masked and len(sources) < 2 and "Causal mask" not in \
                core.meta.get("extras", []) and core.type == "scaled_dot_product_attention":
            core.meta.setdefault("extras", []).insert(0, "Causal mask")
