"""Read local numeric run artifacts with an explicit class/function allowlist.

Unlike unrestricted pickle loading, serialized globals are never imported or
called unless they are the exact NumPy reconstruction helpers or NetworkX graph
types used by this repository's writers. Extension and persistent-ID opcodes
are rejected before loading. This reader is for the existing local run format;
JSON and CSV remain the preferred formats for newly written analysis evidence.
"""

from contextlib import contextmanager
import io
from pathlib import Path
import pickle
import pickletools
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
from numpy._core import multiarray, numeric


_ALLOWED_GLOBALS = {
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("networkx.classes.graph", "Graph"): nx.Graph,
    ("networkx.classes.digraph", "DiGraph"): nx.DiGraph,
}
for _prefix in ("numpy.core", "numpy._core"):
    _ALLOWED_GLOBALS[(_prefix + ".multiarray", "_reconstruct")] = multiarray._reconstruct
    _ALLOWED_GLOBALS[(_prefix + ".multiarray", "scalar")] = multiarray.scalar
    _ALLOWED_GLOBALS[(_prefix + ".numeric", "_frombuffer")] = numeric._frombuffer


class _RunArtifactUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return _ALLOWED_GLOBALS[(module, name)]
        except KeyError as exc:
            raise pickle.UnpicklingError(
                f"Run artifact requests an unsupported global: {module}.{name}"
            ) from exc

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent references are not supported in run artifacts.")


def load_graph_bytes(data):
    """Load one saved NetworkX graph, rejecting other root object types."""
    value = loads_artifact(data)
    if type(value) not in (nx.Graph, nx.DiGraph):
        raise ValueError("Expected a plain NetworkX graph in this HDF5 row.")
    return value


def loads_artifact(data):
    """Decode the fixed local numeric/graph format without arbitrary globals."""
    data = bytes(data)
    rejected = {"EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID", "INST", "OBJ"}
    for opcode, _, _ in pickletools.genops(data):
        if opcode.name in rejected:
            raise pickle.UnpicklingError(f"Unsupported run-artifact opcode: {opcode.name}")
    return _RunArtifactUnpickler(io.BytesIO(data)).load()


def load_result(path):
    """Read the repository's result dictionary through the restricted reader."""
    value = loads_artifact(Path(path).read_bytes())
    if type(value) is not dict:
        raise ValueError("Expected a plain run-result dictionary.")
    return value


@contextmanager
def restricted_graph_readers():
    """Use existing dataset extraction with a module-local restricted reader.

    Replacing each data module's pickle *reference* avoids changing Python's
    global pickle implementation or any torch checkpoint reader.
    """
    from MLP import data as pointwise_data
    from MLP.stencil import data as stencil_data

    reader = SimpleNamespace(loads=load_graph_bytes, UnpicklingError=pickle.UnpicklingError)
    with patch.object(pointwise_data, "pickle", reader), patch.object(stencil_data, "pickle", reader):
        yield
