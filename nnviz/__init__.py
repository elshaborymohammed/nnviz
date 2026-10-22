"""nnviz — draw PyTorch models (Transformers and beyond) as block diagrams.

    from nnviz import NNVisualizer, draw_model
    draw_model(model, "model.svg")                 # one-liner
    v = NNVisualizer(model, inputs, theme="color")
    v.draw("model.png")                            # attention / FFN as single boxes
    v.draw("inside.png", expand=True)              # ... or drawn open
    nnviz.help()                                   # every option, with defaults
"""
from .analysis import detect_architecture, find_residuals
from .expand import parse_expand
from .graph import Edge, Graph, Node
from .reference import help as help  # re-exported, but not in __all__: it would shadow the builtin
from .reference import help_text
from .render import GraphvizRenderer, RenderOptions
from .style import COLORFUL, PAPER, THEMES, Theme
from .tracer import Tracer
from .visualizer import NNVisualizer, draw_model, plot_model

__version__ = "0.2.0"

__all__ = [
    "COLORFUL",
    "PAPER",
    "THEMES",
    "Edge",
    "Graph",
    "GraphvizRenderer",
    "NNVisualizer",
    "Node",
    "RenderOptions",
    "Theme",
    "Tracer",
    "__version__",
    "detect_architecture",
    "draw_model",
    "find_residuals",
    "help_text",
    "parse_expand",
    "plot_model",
]
