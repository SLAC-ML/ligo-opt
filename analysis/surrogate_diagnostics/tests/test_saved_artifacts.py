"""Check restricted numeric/graph reads and rejection of other globals."""

from pathlib import Path
import pickle
import tempfile
import unittest

import networkx as nx
import numpy as np

from analysis.surrogate_diagnostics.saved_artifacts import (
    load_graph_bytes, load_result, loads_artifact, restricted_graph_readers,
)


class SavedArtifactTests(unittest.TestCase):
    def test_numeric_result_round_trip(self):
        value = {'params': np.array([[-1934., 2245.]]),
                 'costs': [np.float64(.0025)], 'settings': {'round': 1}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.pkl'
            path.write_bytes(pickle.dumps(value))
            result = load_result(path)
        np.testing.assert_array_equal(result['params'], value['params'])
        self.assertEqual(result['settings'], value['settings'])
        self.assertEqual(result['costs'], value['costs'])

    def test_plain_graph_round_trip(self):
        graph = nx.DiGraph()
        graph.add_node('ITM.p1.i', Rc=-1934., pd=np.float64(282.09))
        graph.add_edge('ITM.p1.i', 'ETM.p1.i', length=3994.47)
        restored = load_graph_bytes(pickle.dumps(graph))
        self.assertEqual(type(restored), nx.DiGraph)
        self.assertEqual(dict(restored.nodes(data=True)), dict(graph.nodes(data=True)))
        self.assertEqual(list(restored.edges(data=True)), list(graph.edges(data=True)))

    def test_unsupported_global_and_reference_opcodes_are_rejected(self):
        # Even benign builtins outside the artifact schema must not be resolved.
        with self.assertRaisesRegex(pickle.UnpicklingError, 'unsupported global'):
            loads_artifact(pickle.dumps(complex(1, 2)))
        with self.assertRaisesRegex(pickle.UnpicklingError, 'opcode'):
            loads_artifact(b'\x80\x02\x82\x01.')
        with self.assertRaisesRegex(pickle.UnpicklingError, 'opcode'):
            loads_artifact(b'Pexternal-reference\n.')

    def test_expected_root_types_are_checked(self):
        with self.assertRaisesRegex(ValueError, 'graph'):
            load_graph_bytes(pickle.dumps({'not': 'a graph'}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.pkl'
            path.write_bytes(pickle.dumps([1, 2]))
            with self.assertRaisesRegex(ValueError, 'dictionary'):
                load_result(path)

    def test_reader_context_is_local_and_restores_modules(self):
        from MLP import data as pointwise_data
        from MLP.stencil import data as stencil_data
        original = pickle.loads
        with restricted_graph_readers():
            self.assertIs(pickle.loads, original)
            self.assertIs(pointwise_data.pickle.loads, load_graph_bytes)
            self.assertIs(stencil_data.pickle.loads, load_graph_bytes)
        self.assertIs(pointwise_data.pickle, pickle)
        self.assertIs(stencil_data.pickle, pickle)


if __name__ == '__main__':
    unittest.main()
