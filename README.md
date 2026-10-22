# nnviz

Draw any PyTorch model as a block diagram in the style of the classic Transformer
figure: bottom-to-top flow, `N ×` stacks, shaded sublayers, residual arrows,
`Add & Norm`, a ⊕ for positional encoding, and parameter counts on every block.
Optionally open up attention (Q / K / V, RoPE, scaled dot-product attention) and
feed-forward blocks to see what is inside.

- Works on raw `nn.Module`s: your own models, `torch.nn` (`nn.Transformer`, ...) and
  HuggingFace (BERT, GPT-2, T5, Llama, ViT, ...). No tracing-friendly code needed:
  Python control flow is fine.
- Finds residual connections, repeated layers, encoder / decoder stacks, masked and
  cross attention by itself.
- Outputs `.png`, `.svg`, `.pdf`, `.dot`, raw bytes, or shows the diagram in Jupyter /
  matplotlib.
- Deterministic: the same model and options always give the same drawing.

**Contents:** [Install](#install) · [Quick start](#quick-start) · [Getting help](#getting-help) ·
[Inputs](#inputs) · [Output](#output) · [Seeing inside blocks](#seeing-inside-blocks-expand) ·
[Options](#options) · [Themes](#themes) · [Recipes](#recipes) ·
[Troubleshooting](#troubleshooting) · [How it works](#how-it-works) · [Development](#development)

## Install

```bash
brew install graphviz            # the `dot` renderer (Linux: apt install graphviz)
pip install -e .                 # core: torch only
pip install -e ".[plot]"         # + matplotlib, for plot() outside Jupyter
pip install -e ".[hf]"           # + transformers, for the HuggingFace examples
pip install -e ".[dev]"          # + pytest, ruff, transformers, matplotlib
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.1. `.dot` output and `to_dot()` work without Graphviz.

## Quick start

```python
import torch
from nnviz import NNVisualizer

v = NNVisualizer(model, torch.randint(0, 1000, (1, 16)), theme="color")

v.draw("model.png")                      # attention / feed-forward as single boxes
v.draw("inside.png", expand=True)        # same model: attention and FFN drawn open
v.draw("deep.svg", expand="all")         # ... and the attention maths too
print(v.summary())                       # text overview
```

Or in one line:

```python
from nnviz import draw_model, plot_model

draw_model(model, "model.svg")                  # input is guessed
draw_model(model, "inside.svg", expand=True)
plot_model(model, theme="color")                # show it, no file written
```

## Getting help

Every option, with its default and meaning, is built in:

```python
import nnviz

nnviz.help()                  # everything
nnviz.help("render")          # one section: constructor, render, expand, methods, themes
nnviz.help("show_shapes")     # one option
NNVisualizer.help("expand")   # same, from the class
text = nnviz.help_text()      # as a string
```

```bash
python -m nnviz               # the full reference in the terminal
python -m nnviz expand        # one section or option
```

## Inputs

`NNVisualizer(model, input_data)` runs one real forward pass, so it needs an example
input that the model accepts:

| `input_data` | Called as |
|---|---|
| a tensor | `model(x)` |
| a tuple / list | `model(*args)`, e.g. `(src, tgt)` |
| a dict | `model(**kwargs)`, e.g. `{"input_ids": ids, "decoder_input_ids": ids}` |
| omitted | guessed: HuggingFace configs (token ids, `pixel_values`, encoder–decoder ids), `nn.Transformer`, or the first layer (`Embedding` → token ids, `Linear` → features, `Conv2d` → images, `LSTM`, ...) |

If no input can be guessed you get a `ValueError` asking for `input_data`. Small inputs
(batch 1, a few tokens) are enough and keep tracing fast. Attention-mask inputs are not
drawn (`hide_inputs="mask"`).

## Output

| Call | Result |
|---|---|
| `v.draw("model.png")` | Writes a file; the format follows the extension: `.png`, `.svg`, `.pdf`, `.dot`. Returns the `Path`. Parent folders are created. |
| `v.plot()` | Shows the diagram: inline in Jupyter, otherwise in a matplotlib window. |
| `v.plot(ax=axes[0])` | Draws onto an existing matplotlib axes (e.g. side-by-side comparisons). `figsize=`, `show=False` also accepted. |
| `v` (last line of a notebook cell) | Renders itself inline. |
| `v.to_bytes("svg")` | Raw `png` / `svg` / `pdf` bytes, no file written (web apps, reports). |
| `v.to_dot()` | Graphviz DOT source as a string, for your own tooling. |
| `v.summary()` | Text: architecture, parameter count, repeated layers, residuals, open blocks. |
| `v.build()` | The analysed `Graph` (nodes, edges, metadata) for custom inspection. |

Every one of these takes `expand=` (see below). After `build()` / any render,
`v.architecture` is one of `encoder-decoder`, `decoder-only`, `encoder-only`, `generic`,
and `v.residuals` lists the detected skip connections.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 10))
v.plot(ax=axes[0], show=False)
v.plot(ax=axes[1], show=False, expand=True)
plt.show()
```

## Seeing inside blocks (`expand`)

By default attention and feed-forward blocks are single boxes, as in the paper
figure. Pass `expand=` to `draw()` / `plot()` / `to_bytes()` / `to_dot()` /
`summary()` (or to `draw_model` / `plot_model`) to draw them open, each as a labelled
box around its parts. It is chosen per call, so one visualizer draws both views;
each view is traced once and cached.

| `expand=` | Draws |
|---|---|
| `None` / `False` | Default: one box per attention / feed-forward block. |
| `"attention"` | **Q / K / V Projection** (a fused `QKV` projection is split into `Q` `K` `V` taps), **RoPE** where rotary embeddings are applied, **Scaled Dot-Product Attention** (heads, KV heads for GQA / MQA, `d_k`, causal mask) and **Output Projection**. The box is titled *Multi-Head*, *Grouped-Query* or *Multi-Query*, *Masked* or *Cross-* attention. |
| `"ffn"` | The feed-forward layers: `Linear → GELU → Linear`, or **Gate / Up / Down Projection** of SwiGLU / GeGLU FFNs. |
| `"sdpa"` | Also opens scaled dot-product attention into `MatMul (Q·Kᵀ) → Scale (÷√d_k) → Mask → Softmax → MatMul (·V)`. Implies `"attention"`. |
| `True` | `"attention"` + `"ffn"` |
| `"all"` | `"attention"` + `"ffn"` + `"sdpa"` |

Combine kinds with a comma-separated string or a list: `expand="attention,sdpa"`,
`expand=["ffn"]` (aliases: `attn`, `mha`, `mlp`, `feed_forward`). Unknown names raise
`ValueError`.

Parts are found from the traced data flow, not from layer names, so this works for
HuggingFace models (SDPA or eager attention), `nn.MultiheadAttention` (rebuilt from
its weights, since it runs as one fused kernel) and hand-written attention alike
(e.g. Meta-style complex-number RoPE with `wq / wk / wv / wo`).

## Options

All of these are keyword arguments of `NNVisualizer(model, input_data, ...)` (and of
`draw_model` / `plot_model`). `nnviz.help()` prints the same list.

### What to draw and how to simplify it

| Option | Default | What it does |
|---|---|---|
| `theme` | `'paper'` | `'paper'` (monochrome, like the classic figure), `'color'`, or a `Theme(...)` instance. See [Themes](#themes). |
| `collapse` | `None` | Regex on module class names to draw as single boxes, or a callable `(qualified_name, module) -> bool`. Default: `attention\|mlp\|feed_forward\|ffn\|intermediate\|embedding\|positional\|rotary`. |
| `max_depth` | `None` | Also collapse every module at this nesting depth (`1` = only top-level children). |
| `collapse_repeats` | `True` | Fold identical stacked layers (`layers.0 … layers.N`) into one `N ×` block. |
| `merge_ffn` | `True` | Merge `Linear → activation → Linear` residual branches into one **Feed Forward** block. |
| `merge_add_norm` | `True` | Fuse `x + sublayer(x) → LayerNorm` into one **Add & Norm** block. |
| `fuse_activations` | `True` | Draw the activation / dropout after a Linear as a line inside its block (`ReLU · Dropout p=0.2`) instead of separate blocks. |
| `hide_dropout` | `False` | Remove Dropout layers from the drawing (Identity layers are always removed). |
| `hide_inputs` | `'mask'` | Regex of model input names not to draw (attention masks by default); `None` shows all. |
| `group_pattern` | `r'(^\|\.)(encoder\|decoder)$'` | Regex of module names boxed as labelled groups (encoder / decoder by default); `None` disables the boxes. |
| `show_sublayers` | `True` | Shade each residual sublayer and label it (*First sublayer*, …). |
| `leaf_types` | `()` | Extra module classes to treat as atomic when tracing (drawn as one block). |
| `extra_passes` | `()` | Your own graph rewrites `f(graph) -> None`, run after the built-in passes. |

### Rendering

| Option | Default | What it does |
|---|---|---|
| `direction` | `'BT'` | Flow of the diagram: `'BT'` (bottom → top, like the paper), `'TB'`, `'LR'` or `'RL'`. |
| `splines` | `'ortho'` | Edge routing: `'ortho'` (right angles), `'spline'`, `'polyline'` or `'line'`. |
| `show_params` | `True` | Parameter count on every block (and on open attention / FFN boxes). |
| `show_details` | `True` | Hyper-parameter line on blocks: `512 → 2048`, `heads=8`, `p=0.1`, … |
| `show_shapes` | `False` | Tensor shapes on the arrows (e.g. `1×10×512`). |
| `show_names` | `False` | The module's qualified name (`encoder.layers.0.linear1`) under each title. |
| `show_sublayer_labels` | `True` | The *First / Second sublayer* captions beside shaded sublayers. |
| `residual_junctions` | `True` | Start each residual arrow from a junction dot on the main line. |
| `uniform_width` | `True` | Give every block the width of the widest one so the column lines up. |
| `align_lanes` | `True` | Draw each data path as a straight, centred column. |
| `title` | `None` | Diagram title (Graphviz HTML-like label). `None`: model class, architecture and size. |
| `dpi` | `150` | Resolution of PNG output. |
| `nodesep` | `0.45` | Horizontal gap between blocks, in inches. |
| `ranksep` | `0.32` | Vertical gap between rows of blocks, in inches. |

Unknown keyword arguments raise `TypeError`. `expand` is not a constructor option:
pass it to `draw()` / `plot()`.

## Themes

`theme="paper"` (default) is the monochrome look of the original figure;
`theme="color"` colour-codes blocks (attention orange, FFN blue, linear purple, norm
yellow, embedding red, RoPE pink). Make your own by changing any field:

```python
import dataclasses
from nnviz import COLORFUL, NNVisualizer

mine = dataclasses.replace(
    COLORFUL,
    font="Arial", font_size=14,
    fills={**COLORFUL.fills, "attention": "#ffd6a5", "ffn": "#bde0fe", "norm": "#e9edc9"},
    block_fills={**COLORFUL.block_fills, "attention": "#fff8ee"},
)
NNVisualizer(model, theme=mine).draw("mine.png", expand=True)
```

Block fills are light by design, so keep `text_color` dark; a dark `background`
only suits diagrams without filled blocks.

<details>
<summary>All <code>Theme</code> fields</summary>

| Field | `paper` default | What it sets |
|---|---|---|
| `font` | `'Helvetica'` | Font family. |
| `font_size` | `13` | Block title size (pt). |
| `small_font_size` | `9` | Detail / parameter line size (pt). |
| `text_color` | `'#111111'` | Title colour. |
| `muted_color` | `'#666666'` | Detail line colour. |
| `param_color` | `'#2b6f8a'` | Parameter count colour. |
| `extras_color` | `'#8a4b2b'` | Folded activation / dropout line colour. |
| `edge_color` | `'#222222'` | Arrow colour. |
| `residual_color` | `'#222222'` | Residual arrow colour. |
| `node_border` | `'#111111'` | Block border colour. |
| `background` | `'white'` | Page background. |
| `repeat_border` | `'#333333'` | `N ×` box border. |
| `repeat_fill` | `'white'` | `N ×` box fill. |
| `sublayer_fills` | `('#eef9f6', '#e3f5f0', '#d3efe7')` | Fills of 1st, 2nd, 3rd sublayers. |
| `sublayer_label_color` | `'#4fbfaa'` | Sublayer caption colour. |
| `module_fill` | `'#f7f7f7'` | Not used by the renderer (encoder / decoder boxes are transparent). |
| `module_border` | `'#bbbbbb'` | Encoder / decoder box border. |
| `fills` | `{'default': 'white'}` | Block fill per category (`attention`, `ffn`, `linear`, `norm`, `embedding`, `rope`, …). |
| `sublayer_node_fill` | `'#e9f8f4'` | Fill of plain blocks inside a sublayer (`''` to keep their own). |
| `block_fills` | `{'default': 'white'}` | Fill of open attention / FFN boxes, per kind (`attention`, `ffn`). |
| `block_border` | `'#8c8c8c'` | Border of open attention / FFN boxes. |

</details>

## Recipes

**HuggingFace model from a config (no download)**

```python
from transformers import LlamaConfig, LlamaForCausalLM
from nnviz import NNVisualizer

m = LlamaForCausalLM(LlamaConfig(hidden_size=128, intermediate_size=344, num_hidden_layers=4,
                                 num_attention_heads=4, num_key_value_heads=2, vocab_size=1000))
v = NNVisualizer(m, theme="color")          # input_ids are guessed from the config
v.draw("llama.png")
v.draw("llama_inside.png", expand=True)     # GQA, RoPE, SwiGLU gate / up / down
```

**Pretrained checkpoints** work the same way (`AutoModel.from_pretrained(...)`); only the
architecture is drawn, so a small config is just as informative and much faster.

**`nn.Transformer` / encoder–decoder with your own inputs**

```python
v = NNVisualizer(seq2seq_model, (src_ids, tgt_ids))
v.draw("seq2seq.svg", expand="attention")   # self-, masked- and cross-attention opened
```

**Left-to-right with tensor shapes**

```python
NNVisualizer(model, x, direction="LR", show_shapes=True).draw("model_lr.pdf")
```

**Every layer instead of `N ×`, no dropout, module names**

```python
NNVisualizer(model, x, collapse_repeats=False, hide_dropout=True, show_names=True).draw("full.png")
```

**Control what is a single box**

```python
NNVisualizer(model, x, collapse=r"Attention|MLP|MyBlock")          # regex on class names
NNVisualizer(model, x, collapse=lambda name, m: name.startswith("encoder."))
NNVisualizer(model, x, max_depth=1)                                 # only top-level modules
NNVisualizer(model, x, leaf_types=[MyFusedKernel])                  # never look inside these
```

**CNNs and other models** are drawn too: residual (including projection) shortcuts
become *residual blocks*, e.g. `NNVisualizer(resnet, torch.randn(1, 3, 224, 224))`.

**Custom rewrite pass**

```python
def hide_norms(graph):
    for node in list(graph.nodes.values()):
        if "Norm" in node.type:
            graph.dissolve(node.id)            # remove, wiring inputs to outputs

NNVisualizer(model, x, extra_passes=[hide_norms]).draw("no_norms.png")
```

**Embed in a web page or report**

```python
svg = NNVisualizer(model, x).to_bytes("svg", expand=True).decode()
```

**Examples in this repo**

```bash
python examples/demo.py                  # custom models → out/ (PNG + SVG, plus expanded views)
python examples/demo.py mini_gpt mlp     # only these
python examples/hf_demo.py               # BERT, GPT-2, T5, Llama, ViT
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `RuntimeError: Graphviz is not installed` | `brew install graphviz` / `apt install graphviz`, or save as `.dot` / use `to_dot()`. |
| `ValueError: Cannot guess an input for …` | Pass `input_data=` (tensor, tuple of args or dict of kwargs). |
| `ImportError: plot() outside Jupyter needs matplotlib` | `pip install "nnviz[plot]"`, or use `draw()`. |
| `TypeError: expand is chosen per render` | Move `expand=` from `NNVisualizer(...)` to `draw()` / `plot()`. |
| A part of the model is missing or merged oddly | Try `collapse_repeats=False`, `max_depth=`, a custom `collapse=`, or `show_names=True` to see which module is which. Enable `logging.getLogger("nnviz.tracer").setLevel(logging.DEBUG)` to see ops the tracer could not record. |
| A causal mask is not shown | Masks built as constants inside `forward` are invisible to the tracer; masks passed as `is_causal=True` or `attn_mask=` are detected. |

## How it works

Pipeline: **trace → rewrite passes → residual / architecture analysis → clustering →
Graphviz**. Each stage is replaceable (override `NNVisualizer.passes()` or add
`extra_passes`).

| Module | Role |
|---|---|
| `tracer.py` | Runs one real forward pass with module hooks plus a `TorchFunctionMode`, so functional ops such as `x + sublayer(x)` (residuals), `torch.cat` and `F.softmax` are captured, with which input fed which argument. Works with Python control flow and HuggingFace models. |
| `transforms.py` | Rewrite passes: drop Dropout/Identity, collapse modules (attention, MLP, embeddings), fold `layers.0…N` into `N ×`, merge `Linear→act→Linear` into **Feed Forward**, fuse `add→LayerNorm` into **Add & Norm**, assign labels (masked / cross attention). |
| `expand.py` | Passes for `expand=`: keep attention / FFN modules open, fold RoPE ops into **RoPE** blocks, find the attention core (SDPA or eager `matmul → softmax → matmul`), name Q / K / V / output projections, rebuild `nn.MultiheadAttention`, label gated FFNs. |
| `analysis.py` | Residual detection (identity and projection shortcuts) and architecture detection (encoder-only / decoder-only / encoder-decoder / generic). |
| `render.py` | Nested clusters (encoder/decoder ⊇ `N ×` ⊇ sublayers ⊇ open blocks) and Graphviz output: `.png`, `.svg`, `.pdf` or `.dot`. |
| `style.py` | Categories, display names, hyper-parameter details and themes (`paper`, `color`). |
| `graph.py` | The `Graph` / `Node` / `Edge` data structure every stage works on. |
| `inputs.py` | Best-effort example inputs when none is given. |
| `reference.py` | The built-in option reference (`nnviz.help()`, `python -m nnviz`). |

## Development

```bash
pip install -e ".[dev]"
pytest                 # unit, pipeline, expand, help tests; HuggingFace tests run when transformers is installed
ruff check .
```

Drawings are deterministic: the same model and options always give the same DOT
source, whatever the Python hash seed (`tests/test_pipeline.py` checks this). The tests
also fail if an option is added without a description in `nnviz/reference.py`, so
`nnviz.help()` and this README stay complete.
