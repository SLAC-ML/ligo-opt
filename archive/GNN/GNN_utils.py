import numpy as np
import finesse
import networkx as nx
import h5py
import pickle

from utils.cavity_geometry import kat_manipulation

def model_to_nx_port(model, pd_names=None, powers=None, q_names=None, q_values=None):
    '''Builds the nx.DiGraph of a finesse model's optical network -- the node/edge
    feature vectors the GNN trains and infers on. This does NOT run the finesse
    simulation itself: pass pd_names/powers and q_names/q_values
    (finesse_sim(model)'s return value, see oracles.py) when you need real pd/q
    labels, e.g. to build training data. Leave them unset when you only need the
    graph's static geometry (Rc/R/alpha/edges), e.g. for GNN inference -- pd and q
    default to 0 and the expensive simulation is skipped entirely.
    '''
    power_by_name = dict(zip(pd_names, powers)) if pd_names is not None else {}
    q_by_name = dict(zip(q_names, q_values)) if q_names is not None else {}

    finesse_g = model.optical_network
    g = nx.DiGraph()

    for node in finesse_g.nodes():
        name = node.replace('.', '_')
        opt = node.split('.')[0]
        pd = power_by_name.get(f'p_{name}', 0)
        q_re = np.real(q_by_name.get(f'q_{name}', 0))
        q_im = np.imag(q_by_name.get(f'q_{name}', 0))

        if isinstance(getattr(model, opt), finesse.components.mirror.Mirror):
             # Make sure that the attributes are evaluated to floats if they are not already (if the value is not specified in the kat script, it might be a symbolic expression that needs to be evaluated)
            _Rc = getattr(model, opt).Rcx.value.eval() if not isinstance(getattr(model, opt).Rcx.value, float) else getattr(model, opt).Rcx.value
            _R = getattr(model, opt).R.value.eval() if not isinstance(getattr(model, opt).R.value, float) else getattr(model, opt).R.value

            # Create feature vector
            g.add_node(node, Rc=_Rc, R = _R,
                       pd=pd, q_re=q_re, q_im=q_im)

        else:
            g.add_node(node, Rc=0, R = 0,
                       pd=pd, q_re=q_re, q_im=q_im)

    # Access edge attributes
    for i, edge in enumerate(finesse_g.edges().data()):
        dat = list(finesse_g.edges().data())[i][2]['owner']()
        if not isinstance(dat, finesse.components.space.Space):
            g.add_edge(str(edge[0]), str(edge[1]), length=0, nr=1)
        else:
            g.add_edge(str(edge[0]), str(edge[1]), length=dat.L.value if not isinstance(dat.L.value, finesse.symbols.Symbol) else dat.L.value.eval(), nr=dat.nr.value if not hasattr(dat.nr.value, 'eval') else dat.nr.value.eval())

    return g


def append_graph_to_h5(graph, path):
    '''Appends a single nx.DiGraph to an h5 file, in the same sim_{i}/pickled format
    fabry_perot.py writes its training data in -- so the file can be used directly as
    fine-tune round data. Safe to call repeatedly on the same path: each call adds one
    more entry, indexed off however many are already in the file (creates the file if
    it doesn't exist yet).
    '''
    with h5py.File(path, 'a') as f:
        i = len(f.keys())
        f.create_dataset(f'sim_{i}', data=np.void(pickle.dumps(graph)))
