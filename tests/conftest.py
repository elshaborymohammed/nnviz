import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))

requires_graphviz = pytest.mark.skipif(shutil.which("dot") is None,
                                       reason="Graphviz `dot` is not installed")


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
