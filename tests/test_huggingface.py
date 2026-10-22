"""HuggingFace architectures from tiny configs (no downloads). Skipped without transformers."""
import pytest

transformers = pytest.importorskip("transformers")

from nnviz import NNVisualizer  # noqa: E402


def attention_titles(model, expand="attention"):
    v = NNVisualizer(model)
    v.build(expand)
    return sorted(g["title"] for g in v.graph.meta["groups"].values() if g["kind"] == "attention")


@pytest.mark.parametrize("impl", ["sdpa", "eager"])
def test_llama(impl):
    cfg = transformers.LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, vocab_size=100,
                                   attn_implementation=impl)
    assert attention_titles(transformers.LlamaForCausalLM(cfg)) == ["Masked Grouped-Query Attention"]


def test_gpt2_fused_projection():
    m = transformers.GPT2LMHeadModel(transformers.GPT2Config(n_embd=64, n_layer=2, n_head=4))
    v = NNVisualizer(m)
    v.build(True)
    assert any(n.title == "QKV Projection" for n in v.graph.nodes.values())


def test_bert_output_dense_joins_the_attention_box():
    cfg = transformers.BertConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                                  intermediate_size=128)
    v = NNVisualizer(transformers.BertModel(cfg))
    v.build("attention")
    (gid,) = v.graph.meta["groups"]
    out = next(n for n in v.graph.nodes.values() if n.title == "Output Projection")
    assert out.meta["group"] == gid and out.name.endswith("attention.output.dense")


def test_t5_relative_bias_is_not_mistaken_for_rope():
    cfg = transformers.T5Config(d_model=64, d_ff=128, num_layers=2, num_heads=4, d_kv=16)
    v = NNVisualizer(transformers.T5ForConditionalGeneration(cfg))
    v.build(True)
    assert not [n for n in v.graph.nodes.values() if n.type == "RoPE"]
    titles = [g["title"] for g in v.graph.meta["groups"].values() if g["kind"] == "attention"]
    assert "Multi-Head Cross-Attention" in titles
