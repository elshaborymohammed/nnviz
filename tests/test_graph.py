from nnviz.graph import Edge, Graph, Node, common_scope, in_scope


def chain(*ids: str) -> Graph:
    g = Graph()
    for i, nid in enumerate(ids):
        g.add_node(Node(nid, "op", "add", order=i))
    for a, b in zip(ids, ids[1:]):
        g.add_edge(a, b)
    return g


def test_add_edge_merges_duplicates_and_keeps_first_shape():
    g = chain("a", "b")
    g.add_edge("a", "b", (1, 2))
    g.add_edge("a", "b", (3, 4))
    assert len(g.edges) == 1 and g.edges[0].shape == (1, 2)
    g.add_edge("a", "a")
    assert len(g.edges) == 1, "self loops are ignored"


def test_edges_setter_reindexes():
    g = chain("a", "b", "c")
    g.edges = [Edge("a", "c"), Edge("a", "c")]
    assert [(e.src, e.dst) for e in g.edges] == [("a", "c")]
    assert g.has_edge("a", "c") and not g.has_edge("a", "b")


def test_dissolve_and_merge_rewire():
    g = chain("a", "b", "c", "d")
    g.dissolve("b")
    assert g.preds("c") == ["a"]
    g.merge({"c", "d"}, Node("cd", "op", "merged"))
    assert g.succs("a") == ["cd"] and set(g.nodes) == {"a", "cd"}


def test_reachability_and_prune():
    g = chain("a", "b", "c")
    g.add_node(Node("x", "op", "dead"))
    g.add_edge("a", "x")
    g.add_node(Node("out", "output", "Output", order=9))
    g.add_edge("c", "out")
    assert g.ancestors("c") == {"a", "b"} and g.descendants("a") == {"b", "c", "x", "out"}
    g.prune_to_outputs()
    assert "x" not in g.nodes and not any("x" in (e.src, e.dst) for e in g.edges)


def test_sort_key_breaks_ties_by_id():
    g = Graph()
    for nid in ("b", "a", "c"):
        g.add_node(Node(nid, "op", "t", order=1))
    assert [n.id for n in g.sorted_nodes()] == ["a", "b", "c"]


def test_scope_helpers():
    assert in_scope("a.b.c", "a.b") and in_scope("a", "a")
    assert not in_scope("ab", "a")
    assert common_scope(["x.y.z", "x.y.w", "x.y"]) == "x.y"
    assert common_scope(["a", "b"]) == ""
