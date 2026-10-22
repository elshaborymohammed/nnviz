"""The default (collapsed) pipeline: tracing, rewrites, labels and rendering."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from conftest import requires_graphviz
from models import TinyGPT, TinyLlama, TinyResNet, TinySeq2Seq, tokens
from torch import nn

from nnviz import NNVisualizer, draw_model


def titles(v: NNVisualizer) -> list:
    return sorted(n.title for n in v.graph.nodes.values())


def test_mlp_is_generic_with_fused_activations():
    mlp = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
    v = NNVisualizer(mlp)
    v.build()
    assert v.architecture == "generic"
    first = next(n for n in v.graph.nodes.values() if n.detail == "10 → 20")
    assert first.meta["extras"] == ["ReLU"]


def test_gpt_collapses_repeats_and_merges_ffn():
    v = NNVisualizer(TinyGPT(layers=3), tokens())
    v.build()
    assert v.architecture == "decoder-only"
    assert [r["count"] for r in v.graph.meta["repeats"].values()] == [3]
    assert len(v.residuals) == 2
    t = titles(v)
    assert "Masked Multi-Head\nAttention" in t and "Feed Forward" in t


def test_seq2seq_encoder_decoder_labels():
    v = NNVisualizer(TinySeq2Seq(), (tokens(), tokens(7)))
    v.build()
    assert v.architecture == "encoder-decoder"
    t = titles(v)
    assert t.count("Add & Norm") == 5
    assert "Multi-Head Cross-Attention" in t and "Output\nprobabilities" in t


def test_llama_rotary_embedding_stays_out_of_the_layer():
    v = NNVisualizer(TinyLlama(), tokens())
    v.build()
    assert [r["count"] for r in v.graph.meta["repeats"].values()] == [2]
    assert "Feed Forward" in titles(v)


def test_resnet_projection_shortcut_is_a_residual():
    v = NNVisualizer(TinyResNet(), torch.randn(1, 3, 16, 16))
    v.build()
    assert len(v.residuals) == 2


def test_dot_output_is_deterministic_across_hash_seeds():
    """Set iteration order must never leak into the drawing."""
    script = ("import sys, torch; sys.path[:0] = [{tests!r}, {root!r}]\n"
              "from models import TinyResNet, TinyGPT, tokens\n"
              "from nnviz import NNVisualizer\n"
              "torch.manual_seed(0)\n"
              "print(NNVisualizer(TinyResNet(), torch.randn(1, 3, 16, 16)).to_dot())\n"
              "print(NNVisualizer(TinyGPT(), tokens()).to_dot(expand='all'))\n")
    here = Path(__file__).parent
    code = script.format(tests=str(here), root=str(here.parent))
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout
            for seed in ("1", "2", "3")}
    assert len(outs) == 1


def test_unknown_render_option_is_rejected():
    with pytest.raises(TypeError):
        NNVisualizer(TinyGPT(), tokens(), not_an_option=True)


def test_title_is_not_written_back_into_options():
    v = NNVisualizer(TinyGPT(), tokens())
    assert "TinyGPT" in v.to_dot()
    assert v.options.title is None


@requires_graphviz
@pytest.mark.parametrize("ext", ["png", "svg", "pdf", "dot"])
def test_draw_writes_each_format(tmp_path, ext):
    path = draw_model(TinyGPT(), tmp_path / f"model.{ext}", tokens())
    assert path.exists() and path.stat().st_size > 0


@requires_graphviz
def test_to_bytes_png_signature():
    assert NNVisualizer(TinyGPT(), tokens()).to_bytes("png").startswith(b"\x89PNG")


def test_draw_creates_missing_folders_for_every_format(tmp_path):
    v = NNVisualizer(TinyGPT(), tokens())
    out = v.draw(tmp_path / "a" / "b" / "model.dot")
    assert out.read_text().startswith("digraph")
