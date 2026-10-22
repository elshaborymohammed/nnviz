"""``expand=``: drawing the inside of attention and feed-forward blocks."""
import pytest
from models import TinyGPT, TinyLlama, TinySeq2Seq, tokens

from nnviz import NNVisualizer
from nnviz.expand import parse_expand
from nnviz.tracer import count_params


def build(model, data, expand):
    v = NNVisualizer(model, data)
    v.build(expand)
    return v


def groups(v, kind=None):
    return [g for g in v.graph.meta["groups"].values() if kind in (None, g["kind"])]


def by_title(v, title):
    return [n for n in v.graph.nodes.values() if n.title == title]


# --------------------------------------------------------------- options
@pytest.mark.parametrize("spec, kinds", [
    (None, set()), (False, set()), (True, {"attention", "ffn"}),
    ("all", {"attention", "ffn", "sdpa"}), ("sdpa", {"attention", "sdpa"}),
    ("attn, mlp", {"attention", "ffn"}), (["FFN"], {"ffn"}),
])
def test_parse_expand(spec, kinds):
    assert parse_expand(spec) == kinds


def test_parse_expand_rejects_unknown_kind():
    with pytest.raises(ValueError, match="bogus"):
        parse_expand("attention,bogus")


def test_expand_is_a_render_argument_not_a_constructor_one():
    with pytest.raises(TypeError, match="draw"):
        NNVisualizer(TinyGPT(), tokens(), expand=True)


def test_views_are_cached_and_independent():
    v = NNVisualizer(TinyGPT(), tokens())
    plain = v.to_dot()
    opened = v.to_dot(expand=True)
    assert opened != plain and "Q Projection" not in plain and "QKV Projection" in opened
    assert v.to_dot() == plain
    assert len(v._built) == 2


# ------------------------------------------------------------- attention
def test_fused_qkv_projection_is_split_into_taps():
    v = build(TinyGPT(), tokens(), "attention")
    (att,) = groups(v, "attention")
    assert att["title"] == "Masked Multi-Head Attention"
    (proj,) = by_title(v, "QKV Projection")
    taps = sorted(v.graph.succs(proj.id), key=lambda i: v.graph.nodes[i].meta["role_rank"])
    assert [v.graph.nodes[t].label for t in taps] == ["Q", "K", "V"]
    (core,) = by_title(v, "Scaled Dot-Product\nAttention")
    assert core.detail == "heads=4, d_k=8" and "Causal mask" in core.meta["extras"]
    assert by_title(v, "Output Projection")


def test_llama_rope_gqa_and_eager_core():
    v = build(TinyLlama(), tokens(), "attention")
    (att,) = groups(v, "attention")
    assert att["title"] == "Grouped-Query Attention"   # this toy model applies no causal mask
    assert {n.title for n in v.graph.nodes.values()} >= {"Q Projection", "K Projection", "V Projection",
                                                         "Output Projection"}
    ropes = by_title(v, "RoPE")
    assert len(ropes) == 2, "one RoPE block for Q and one for K"
    roles = {v.graph.nodes[p].title for r in ropes for p in v.graph.preds(r.id)}
    assert {"Q Projection", "K Projection"} <= roles
    (core,) = by_title(v, "Scaled Dot-Product\nAttention")
    assert "kv_heads=2" in core.detail
    assert not [n for n in v.graph.nodes.values() if n.type in ("softmax", "matmul")], \
        "eager matmul/softmax folded into the core"


def test_multihead_attention_is_rebuilt_from_its_weights():
    model = TinySeq2Seq()
    v = build(model, (tokens(), tokens(7)), "attention")
    titles = sorted(g["title"] for g in groups(v, "attention"))
    assert titles == ["Masked Multi-Head Attention", "Multi-Head Attention", "Multi-Head Cross-Attention"]
    mha = model.transformer.encoder.layers[0].self_attn
    (enc,) = [g for g in groups(v, "attention") if g["title"] == "Multi-Head Attention"]
    assert enc["params"] == count_params(mha)
    cross = next(g for g in groups(v, "attention") if "Cross" in g["title"])
    members = [n for n in v.graph.nodes.values() if n.meta.get("group") == f"attention:{cross['scope']}"]
    k_proj = next(n for n in members if n.title == "K Projection")
    q_proj = next(n for n in members if n.title == "Q Projection")
    assert v.graph.preds(k_proj.id) != v.graph.preds(q_proj.id), "K / V read the encoder memory"


def test_sdpa_opens_into_its_steps():
    v = build(TinyGPT(), tokens(), "sdpa")
    assert v.architecture == "decoder-only"
    steps = [n for n in v.graph.nodes.values() if n.id.split("/")[-1] in ("qk", "scale", "mask", "softmax", "av")]
    assert [n.title for n in sorted(steps, key=lambda n: n.order)] == \
        ["MatMul", "Scale", "Mask", "Softmax", "MatMul"]
    assert not by_title(v, "Scaled Dot-Product\nAttention")


def test_open_blocks_stay_inside_their_repeat_and_sublayer():
    v = NNVisualizer(TinyGPT(layers=3), tokens())
    dot = v.to_dot(expand="all")
    assert dot.count('cluster_block_') == 2
    assert [r["count"] for r in v.graph.meta["repeats"].values()] == [3]


# ------------------------------------------------------------ feed forward
def test_plain_ffn_keeps_its_activation():
    v = build(TinyGPT(), tokens(), "ffn")
    (ffn,) = groups(v, "ffn")
    assert ffn["title"] == "Feed Forward" and ffn["detail"] == "32 → 128 → 32"
    assert by_title(v, "GELU") and not by_title(v, "Feed Forward")


def test_swiglu_ffn_names_gate_up_down():
    v = build(TinyLlama(), tokens(), "ffn")
    (ffn,) = groups(v, "ffn")
    assert ffn["title"] == "Feed Forward (SwiGLU)"
    for title in ("Gate Projection", "Up Projection", "Down Projection", "SiLU"):
        assert by_title(v, title), title
