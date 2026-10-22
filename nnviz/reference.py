"""Built-in reference of every option: ``nnviz.help()`` / ``python -m nnviz``.

Defaults are read from the real signatures and dataclasses, so they cannot go
stale; the descriptions below are checked by the tests to cover every option.
"""
from __future__ import annotations

import dataclasses
import inspect
import shutil
import textwrap
from typing import Optional

from .render import RenderOptions
from .style import THEMES, Theme

CONSTRUCTOR = {
    "model": "The nn.Module to draw: your own, torch.nn (nn.Transformer, ...) or HuggingFace.",
    "input_data": "Example input: a tensor, a tuple of positional args or a dict of kwargs "
                  "(e.g. {'input_ids': ids}). Guessed when omitted (HuggingFace configs, first layer).",
    "theme": "'paper' (monochrome, like the classic figure), 'color', or a Theme(...) instance.",
    "collapse": "Regex on module class names to draw as single boxes, or a callable "
                "(qualified_name, module) -> bool. Default: attention | mlp | feed_forward | ffn | "
                "intermediate | embedding | positional | rotary.",
    "max_depth": "Also collapse every module at this nesting depth (1 = only top-level children).",
    "collapse_repeats": "Fold identical stacked layers (layers.0 ... layers.N) into one 'N ×' block.",
    "merge_ffn": "Merge Linear → activation → Linear residual branches into one 'Feed Forward' block.",
    "merge_add_norm": "Fuse x + sublayer(x) → LayerNorm into one 'Add & Norm' block.",
    "fuse_activations": "Draw the activation / dropout after a Linear as a line inside its block "
                        "('ReLU · Dropout p=0.2') instead of separate blocks.",
    "hide_dropout": "Remove Dropout layers from the drawing (Identity layers are always removed).",
    "hide_inputs": "Regex of model input names not to draw (attention masks by default); None shows all.",
    "group_pattern": "Regex of module names boxed as labelled groups (encoder / decoder by default); "
                     "None disables the boxes.",
    "show_sublayers": "Shade each residual sublayer and label it ('First sublayer', ...).",
    "leaf_types": "Extra module classes to treat as atomic when tracing (drawn as one block).",
    "extra_passes": "Your own graph rewrites f(graph) -> None, run after the built-in passes.",
}

RENDER = {
    "direction": "Flow of the diagram: 'BT' (bottom → top, like the paper), 'TB', 'LR' or 'RL'.",
    "splines": "Edge routing: 'ortho' (right angles), 'spline', 'polyline' or 'line'.",
    "show_params": "Parameter count on every block (and on open attention / FFN boxes).",
    "show_details": "Hyper-parameter line on blocks: '512 → 2048', 'heads=8', 'p=0.1', ...",
    "show_shapes": "Tensor shapes on the arrows (e.g. '1×10×512').",
    "show_names": "The module's qualified name (encoder.layers.0.linear1) under each title.",
    "show_sublayer_labels": "The 'First / Second sublayer' captions beside shaded sublayers.",
    "residual_junctions": "Start each residual arrow from a junction dot on the main line.",
    "uniform_width": "Give every block the width of the widest one so the column lines up.",
    "align_lanes": "Draw each data path as a straight, centred column.",
    "title": "Diagram title (Graphviz HTML-like label). None: model class, architecture and size.",
    "dpi": "Resolution of PNG output.",
    "nodesep": "Horizontal gap between blocks, in inches.",
    "ranksep": "Vertical gap between rows of blocks, in inches.",
}

EXPAND = {
    "None / False": "Default. Attention and feed-forward blocks drawn as single boxes.",
    "'attention'": "Open attention: Q / K / V Projection (a fused QKV projection split into Q, K, V "
                   "taps), RoPE, Scaled Dot-Product Attention (heads, kv_heads, d_k, causal mask), "
                   "Output Projection. Works for SDPA, eager attention and nn.MultiheadAttention.",
    "'ffn'": "Open feed-forward: Linear → activation → Linear, or Gate / Up / Down Projection "
             "of SwiGLU / GeGLU.",
    "'sdpa'": "Also open scaled dot-product attention into MatMul (Q·Kᵀ) → Scale (÷√d_k) → Mask → "
              "Softmax → MatMul (·V). Implies 'attention'.",
    "True": "'attention' + 'ffn'.",
    "'all'": "'attention' + 'ffn' + 'sdpa'.",
    "combined": "A comma-separated string or a list: 'attention,sdpa', ['ffn'].",
}

METHODS = {
    "draw(path='model.png', expand=None)": "Render to a file; the format follows the extension: "
                                           ".png, .svg, .pdf or .dot. Returns the Path.",
    "plot(ax=None, figsize=None, show=True, expand=None)": "Show without saving: inline in Jupyter, "
                                                           "otherwise a matplotlib figure (or onto ax).",
    "to_bytes(fmt='png', expand=None)": "Rendered bytes in memory: 'png', 'svg' or 'pdf'.",
    "to_dot(expand=None)": "Graphviz DOT source as a string (no Graphviz needed).",
    "summary(expand=None)": "Text overview: architecture, parameters, repeated layers, open blocks.",
    "build(expand=None)": "The analysed Graph (cached per expand setting); also sets .architecture "
                          "and .residuals.",
    "help(topic=None)": "This reference. Topics: constructor, render, expand, methods, themes, or "
                        "any option name.",
}

FUNCTIONS = {
    "draw_model(model, path='model.png', input_data=None, expand=None, **options)":
        "One-liner: NNVisualizer(model, input_data, **options).draw(path, expand=expand).",
    "plot_model(model, input_data=None, ax=None, expand=None, **options)":
        "One-liner: NNVisualizer(model, input_data, **options).plot(ax=ax, expand=expand).",
}

THEME = {
    "font": "Font family.", "font_size": "Block title size (pt).",
    "small_font_size": "Detail / parameter line size (pt).", "text_color": "Title colour.",
    "muted_color": "Detail line colour.", "param_color": "Parameter count colour.",
    "extras_color": "Folded activation / dropout line colour.", "edge_color": "Arrow colour.",
    "residual_color": "Residual arrow colour.", "node_border": "Block border colour.",
    "background": "Page background.", "repeat_border": "'N ×' box border.",
    "repeat_fill": "'N ×' box fill.", "sublayer_fills": "Fills of 1st, 2nd, 3rd sublayers.",
    "sublayer_label_color": "Sublayer caption colour.", "module_fill": "Not used by the renderer (encoder / decoder boxes are transparent).",
    "module_border": "Encoder / decoder box border.",
    "fills": "Block fill per category (attention, ffn, linear, norm, embedding, rope, ...).",
    "sublayer_node_fill": "Fill of plain blocks inside a sublayer ('' to keep their own).",
    "block_fills": "Fill of open attention / FFN boxes, per kind.",
    "block_border": "Border of open attention / FFN boxes.",
}

SECTIONS = ("constructor", "render", "expand", "methods", "themes")


def _width() -> int:
    return max(60, min(shutil.get_terminal_size((100, 20)).columns, 110))


def _rows(items, width: int, indent: int = 2) -> list[str]:
    """``name  default`` on one line, the description wrapped under it."""
    out = []
    for name, default, text in items:
        head = " " * indent + name + (f"  = {default}" if default is not None else "")
        out.append(head)
        out += textwrap.wrap(text, width, initial_indent=" " * (indent + 4),
                             subsequent_indent=" " * (indent + 4))
    return out


def _fmt(value) -> str:
    if value is inspect.Parameter.empty:
        return "(required)"
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, tuple) and not value:
        return "()"
    return repr(value)


def _constructor_items():
    from .visualizer import NNVisualizer
    params = inspect.signature(NNVisualizer.__init__).parameters
    for name, p in params.items():
        if name == "self" or p.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        yield name, _fmt(p.default), CONSTRUCTOR.get(name, "")


def _render_items():
    for f in dataclasses.fields(RenderOptions):
        yield f.name, _fmt(f.default), RENDER.get(f.name, "")


def _theme_items():
    for f in dataclasses.fields(Theme):
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        shown = _fmt(default) if not isinstance(default, dict) else "{...}"
        yield f.name, shown, THEME.get(f.name, "")


def _section(topic: str, width: int) -> list[str]:
    if topic == "constructor":
        return (["NNVisualizer(model, input_data=None, **options)  — what to draw and how to simplify it", "", *_rows(_constructor_items(), width)])
    if topic == "render":
        return (["Render options  — also keyword arguments of NNVisualizer(...), stored in v.options", "", *_rows(_render_items(), width)])
    if topic == "expand":
        return (["expand=  — argument of draw() / plot() / to_bytes() / to_dot() / summary(), " "draw_model(), plot_model()", "", *_rows(((k, None, v) for k, v in EXPAND.items()), width)])
    if topic == "methods":
        return (["Methods of NNVisualizer", "", *_rows(((k, None, v) for k, v in METHODS.items()), width), "", "Functions", "", *_rows(((k, None, v) for k, v in FUNCTIONS.items()), width)])
    if topic == "themes":
        names = ", ".join(repr(n) for n in THEMES)
        return ([f"Themes  — theme={names} or Theme(field=...) (dataclasses.replace(nnviz.PAPER, ...))", "", *_rows(_theme_items(), width)])
    raise ValueError(topic)


def _lookup(name: str, width: int) -> Optional[list[str]]:
    """Help on a single option, whichever section it belongs to."""
    for title, items in (("NNVisualizer option", _constructor_items), ("Render option", _render_items),
                         ("Theme field", _theme_items)):
        for item in items():
            if item[0] == name:
                return [title, *_rows([item], width)]
    if name == "expand":
        return _section("expand", width)
    for table in (METHODS, FUNCTIONS):
        for sig, text in table.items():
            if sig.split("(")[0] == name:
                return _rows([(sig, None, text)], width)
    return None


def help_text(topic: Optional[str] = None) -> str:
    """The reference as a string; ``topic`` narrows it to a section or one option."""
    width = _width()
    if topic is None:
        lines = ["nnviz — draw PyTorch models as Transformer-paper-style block diagrams", "",
                 "    v = NNVisualizer(model, input_data, **options)",
                 "    v.draw('model.png')                 # blocks as single boxes",
                 "    v.draw('inside.png', expand=True)   # attention / FFN drawn open", ""]
        for s in SECTIONS:
            lines += [*_section(s, width), ""]
        lines.append("nnviz.help('<topic or option>') for one part, e.g. nnviz.help('show_shapes').")
        return "\n".join(lines)
    key = topic.strip().lower()
    aliases = {"options": "constructor", "init": "constructor", "theme": "themes",
               "method": "methods", "functions": "methods", "rendering": "render"}
    key = aliases.get(key, key)
    if key in SECTIONS:
        return "\n".join(_section(key, width))
    found = _lookup(topic.strip(), width)
    if found is None:
        known = sorted({*CONSTRUCTOR, *RENDER, *THEME, "expand"})
        raise ValueError(f"no help for {topic!r}. Topics: {', '.join(SECTIONS)}; "
                         f"options: {', '.join(known)}")
    return "\n".join(found)


def help(topic: Optional[str] = None) -> None:
    """Print every nnviz option with its default and meaning.

        nnviz.help()               # everything
        nnviz.help("render")       # one section: constructor, render, expand, methods, themes
        nnviz.help("show_shapes")  # one option
    """
    print(help_text(topic))
