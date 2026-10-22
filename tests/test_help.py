"""The built-in option reference must describe every option the code accepts."""
import dataclasses
import inspect
import subprocess
import sys

import pytest

import nnviz
from nnviz import NNVisualizer, RenderOptions, Theme
from nnviz import reference as H


def test_every_constructor_parameter_is_described():
    params = [n for n, p in inspect.signature(NNVisualizer.__init__).parameters.items()
              if n != "self" and p.kind is not inspect.Parameter.VAR_KEYWORD]
    assert set(params) == set(H.CONSTRUCTOR)


def test_every_render_option_and_theme_field_is_described():
    assert {f.name for f in dataclasses.fields(RenderOptions)} == set(H.RENDER)
    assert {f.name for f in dataclasses.fields(Theme)} == set(H.THEME)


def test_every_public_method_is_listed():
    public = {n for n, _ in inspect.getmembers(NNVisualizer, callable)
              if not n.startswith("_") and n not in ("trace", "passes")}
    listed = {sig.split("(")[0] for sig in H.METHODS}
    assert public == listed


def test_full_reference_shows_real_defaults():
    text = H.help_text()
    for line in ("direction  = 'BT'", "collapse_repeats  = True", "dpi  = 150", "'sdpa'"):
        assert line in text


@pytest.mark.parametrize("topic, needle", [
    ("render", "show_shapes"), ("expand", "'all'"), ("themes", "block_border"),
    ("methods", "to_bytes"), ("show_shapes", "Tensor shapes"), ("expand", "Implies 'attention'"),
    ("theme", "'paper'"), ("draw", "Returns the"),
])
def test_topics(topic, needle):
    assert needle in H.help_text(topic)


def test_unknown_topic_lists_choices():
    with pytest.raises(ValueError, match="Topics: constructor"):
        H.help_text("nope")


def test_entry_points(capsys):
    nnviz.help("dpi")
    NNVisualizer.help("dpi")
    out = capsys.readouterr().out
    assert out.count("Resolution of PNG output") == 2


def test_python_dash_m():
    out = subprocess.run([sys.executable, "-m", "nnviz", "expand"], capture_output=True, text=True,
                         check=True).stdout
    assert "MatMul" in out
    bad = subprocess.run([sys.executable, "-m", "nnviz", "nope"], capture_output=True, text=True)
    assert bad.returncode == 2
