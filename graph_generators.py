"""
graph_generators.py
===================
Two network topology generators for power grid inference benchmarks.

1. Connected Erdős–Rényi  (ER)  — sparse baseline, guaranteed connected
2. Schultz et al. 2014 spatial growth model — realistic transmission grid
   https://doi.org/10.1140/epjst/e2014-02279-6


All generators share a common signature:
    A = generate_*(n, rng, **kwargs)
    A : (n, n) symmetric float adjacency matrix, diagonal zero, values in {0,1}
    networkx.is_connected is verified internally; RuntimeError raised on failure.

Usage in nodewise_sindy_hpc.py:
    from graph_generators import generate_schultz, generate_er_connected
    A = generate_schultz(n, rng, m_extra=2, gamma=2.0)
    B_true = B_scale * A
"""

import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist


# ============================================================
# Utility
# ============================================================

def _adj_from_nx(G):
    """Return symmetric float numpy adjacency matrix from a NetworkX graph."""
    A = nx.to_numpy_array(G)
    A = np.clip(A + A.T, 0, 1)        # force symmetry, binary
    np.fill_diagonal(A, 0)
    return A.astype(float)


def _assert_connected(A, label="graph"):
    G = nx.from_numpy_array(A)
    if not nx.is_connected(G):
        raise RuntimeError(f"{label} is not connected — check generator logic.")
    return G


# ============================================================
# 1. Connected Erdős–Rényi
# ============================================================

def generate_er_connected(n, rng, p=0.05, max_attempts=5000):
    """
    Erdős–Rényi G(n, p) conditioned on connectivity.
    Rejects and redraws until a connected graph is obtained.

    Note: for small n with p < ln(n)/n the expected fraction of
    connected graphs is low; max_attempts guards against infinite loops.
    A safer alternative for small n is to use p = max(p, 1.5*log(n)/n).
    """
    p_safe = max(p, 1.5 * np.log(n) / n)   # automatic floor for connectivity
    if p_safe > p:
        import warnings
        warnings.warn(
            f"ER: p={p:.4f} is below the connectivity threshold "
            f"ln(n)/n={np.log(n)/n:.4f} for n={n}. "
            f"Using p_safe={p_safe:.4f} instead.",
            RuntimeWarning, stacklevel=2
        )

    for attempt in range(max_attempts):
        upper = rng.random((n, n)) < p_safe
        upper = np.triu(upper, 1)
        A = (upper + upper.T).astype(float)
        if nx.is_connected(nx.from_numpy_array(A)):
            return A

    raise RuntimeError(
        f"Could not generate a connected ER graph after {max_attempts} attempts "
        f"(n={n}, p={p_safe:.4f})."
    )


# ============================================================
# 2. Schultz et al. 2014 — Spatial Random Growth Model
# ============================================================

import numpy as np
from scipy.spatial.distance import cdist
from igraph import Graph
from scipy.sparse import dok_matrix

def generate_schultz(n, rng, m_extra=2, gamma=2.0, max_attempts=200):
    """
    Spatially embedded random growth model for power grid topologies.
    
    Reference:
        Schultz, P., Heitzig, J., & Kurths, J. (2014).
        "A random growth model for power grids and other spatially
        embedded infrastructure networks."
        Eur. Phys. J. Special Topics 223, 2593–2610.
    
    Parameters
    ----------
    n        : number of nodes 
    rng      : numpy Generator 
    m_extra  : control the extra edge
    gamma    : control space decay, larger gamma means more local connections
    max_attempts : maximum number of attempts to generate a valid graph
    
    Returns
    -------
    A : (n, n) numpy array, adjacency matrix (0/1)
    """
    
    try:
        # set random seed for reproducibility
        seed = rng.integers(0, 2**32)
    except AttributeError:
        
        seed = rng.randint(0, 2**32)
    np.random.seed(seed)
    
    # parameter mapping from Schultz model to original RpgAlgorithm parameters
    # n0: initial seed nodes, usually set to ~10% of n, but
    # capped at 20 for small networks
    n0 = max(5, min(int(n * 0.1), 20))
    
    # p: probability of new node gaining an extra edge
    # 
    #
    # we want each node to have on average m_extra extra edges
    # set p + q ≈ 2 * m_extra / n * something
    # but the original model adds extra edges during growth, not per node
    # simplified approach: make p and q proportional to m_extra
    p = min(0.5, m_extra * 0.05)
    q = min(0.5, m_extra * 0.05)
    
    # r: controls the spatial decay of edge probability; larger r means more local connections
    # mapping: r = 1/gamma (approximate)
    # the original model's r is the penalty exponent, larger values favor local connections
    # mapping: r = 1/gamma (approximate)
    r = 1.0 / gamma if gamma > 0 else 0.33
    
    # s: edge splitting probability, fixed at 0.1
    s = 0.1
    
    # --- Use the original algorithm ---
    class RpgAlgorithmAdapter:
        """ Adapter class to implement Schultz et al. 2014 algorithm in Python."""
        
        def __init__(self, n, n0, p, q, r, s):
            self.n = n
            self.n0 = n0
            self.p = p
            self.q = q
            self.r = r
            self.s = s
            
            # internal state
            self.lat = []
            self.lon = []
            self.distance = {}
            self.added_nodes = 0
            self.added_edges = 0
            self.adjacency = None
            self.rng = rng
            
            # default parameters
            self.distance_measure = "euclidean"
            self.sampling = "uniform"
            self.low_memory = True
            self.debug = False
        
        def _uniformunitsquare(self):
            """ Return a random point in the unit square [0,1] x [0,1]. """
            return self.rng.uniform(size=2)
        
        def _euclidean(self, u, v):
            """Calculate Euclidean distance between nodes u and v."""
            x = np.array([self.lat[u], self.lon[u]])
            y = np.array([self.lat[v], self.lon[v]])
            return np.sqrt(np.sum((x - y)**2))
        
        def _update_distance(self):
            """Update the distance matrix."""
            N = len(self.lat)
            for v in range(N):
                for u in range(v):
                    self.distance[(u, v)] = self._euclidean(u, v)
        
        def _s(self, tup):
            """Normalize edge tuple (ensure u < v)."""
            if tup[0] < tup[1]:
                return tup
            else:
                return (tup[1], tup[0])
        
        def _get_mst(self):
            """Calculate the minimum spanning tree."""
            full_graph = Graph.Full(self.n0)
            # Use distance as weights
            weights = [self.distance[self._s((edge.source, edge.target))] for edge in full_graph.es]
            G = full_graph.spanning_tree(weights).as_undirected()
            return G.get_edgelist()
        
        def _initialise(self):
            """Initialize phase - corresponds to the original code's initialise()"""
            # I1: Place n0 random nodes
            for _ in range(self.n0):
                pos = self._uniformunitsquare()
                self.lat.append(pos[0])
                self.lon.append(pos[1])
            self._update_distance()
            self.added_nodes = self.n0
            
            # I2: Construct MST
            adjacency = np.zeros([self.n0, self.n0])
            mst_edges = self._get_mst()
            for edge in mst_edges:
                adjacency[edge[0], edge[1]] = adjacency[edge[1], edge[0]] = 1
                self.added_edges += 1
            self.adjacency = dok_matrix(adjacency)
            
            # I3: add extra edges to the initial graph
            # compute the maximum number of extra edges that can be added without exceeding the total possible edges
            max_extra = min(int(np.floor(self.n0 * (1 - self.s) * (self.p + self.q))), 
                           self.n0 * (self.n0 - 1) // 2 - (self.n0 - 1))
            m = max_extra
            
            if m > 0 and self.r > 0:
                # Compute the distance matrix for the initial graph
                elist = sorted(set([self._s(key) for key in self.adjacency.keys()]))
                G = Graph(self.n0)
                G.add_edges(elist)
                dGmatrix = np.array(G.shortest_paths())
                onesquare = np.ones([self.n0, self.n0])
                
                # check if there are any candidates for extra edges
                candidates = {}
                for (u, v) in self.distance.keys():
                    if self.adjacency[u, v] == 0:
                        candidates[(u, v)] = self.distance[(u, v)]
                
                # Add m extra edges based on the distance and the current graph structure
                for _ in range(m):
                    if len(candidates) == 0:
                        break
                    # compute the score for each candidate edge based on distance and graph distance
                    for (u, v) in candidates.keys():
                        candidates[(u, v)] = self.distance[(u, v)] / (1. + dGmatrix[u, v])**self.r
                    # choose the edge with the minimum score
                    a, b = min(candidates, key=candidates.get)
                    self.adjacency[a, b] = self.adjacency[b, a] = 1
                    candidates.pop((a, b), None)
                    # update the graph distance matrix after adding the new edge
                    dGmatrix = np.minimum(
                        np.minimum(dGmatrix, 
                                  dGmatrix[:, [a]] + onesquare + dGmatrix[[b], :]),
                        dGmatrix[:, [b]] + onesquare + dGmatrix[[a], :]
                    )
                    self.added_edges += 1
        
        def _get_closest_connected_node(self, source, connected):
            """Find the closest connected node to the source node."""
            min_dist = np.inf
            target = source
            for node in range(connected):
                if source == node:
                    continue
                if self.adjacency[source, node] == 0:
                    d = self._euclidean(node, source)
                    if d < min_dist:
                        min_dist = d
                        target = node
            return target
        
        def _grow(self):
            """Growth phase - corresponds to the original code's grow()"""
            # Extend the adjacency matrix to accommodate new nodes
            self.adjacency._shape = (self.n, self.n)
            
            # Add new nodes one by one
            for node in range(self.n0, self.n):
                self.added_nodes += 1
                
                # G1: Place new node randomly in the unit square
                pos = self._uniformunitsquare()
                self.lat.append(pos[0])
                self.lon.append(pos[1])
                
                
                # G2: Connect new node to the closest existing connected node
                target = self._get_closest_connected_node(node, self.added_nodes - 1)
                self.adjacency[node, target] = self.adjacency[target, node] = 1
                self.added_edges += 1
                
                # G3: Randomly add an extra edge from the new node to an existing node with probability p
                if self.rng.random() < self.p:
                    candidates = {}
                    for v in range(node):
                        if self.adjacency[v, node] == 0:
                            candidates[(v, node)] = self._euclidean(v, node)
                    if len(candidates) > 0:
                        a, b = min(candidates, key=candidates.get)
                        self.adjacency[a, b] = self.adjacency[b, a] = 1
                        self.added_edges += 1
                
                # G4: Randomly add an extra edge between two existing nodes with probability q
                if self.rng.random() < self.q:
                    i2 = self.rng.integers(0, node)
                    candidates = {}
                    for v in range(node):
                        if v == i2:
                            continue
                        if self.adjacency[v, i2] == 0:
                            candidates[(v, i2)] = self._euclidean(v, i2)
                    if len(candidates) > 0:
                        a, b = min(candidates, key=candidates.get)
                        self.adjacency[a, b] = self.adjacency[b, a] = 1
                        self.added_edges += 1
        
        def run(self):
            """Execute the complete algorithm and return the adjacency matrix."""
            self._initialise()
            self._grow()
            # convert to dense numpy array
            dense = self.adjacency.toarray()
            return dense
    
    # --- Execute algorithm ---
    for attempt in range(max_attempts):
        try:
            # set random seed for reproducibility
            if attempt > 0:
                seed = rng.integers(0, 2**32)
                np.random.seed(seed)
            
            adapter = RpgAlgorithmAdapter(n, n0, p, q, r, s)
            A = adapter.run()
            
            # ensure symmetry and binary
            A = np.clip(A + A.T, 0, 1).astype(float)
            np.fill_diagonal(A, 0)
            
            # check connectivity
            if Graph.Adjacency((A > 0).tolist()).is_connected():
                return A
        except Exception as e:
            if attempt == max_attempts - 1:
                raise RuntimeError(f"Schultz generator failed after {max_attempts} attempts (n={n}). Error: {e}")
            continue
    
    raise RuntimeError(f"Schultz generator failed after {max_attempts} attempts (n={n}).")


GENERATORS = {
    "ER":          lambda n, rng: generate_er_connected(n, rng, p=4.0/(max(n-1,1))),
    "Schultz":     lambda n, rng: generate_schultz(n, rng, m_extra=2, gamma=2.0),   
}
 
 
def graph_stats(A):
    G = nx.from_numpy_array(A)
    n = A.shape[0]
    edges = G.number_of_edges()
    density = nx.density(G)
    avg_deg = 2 * edges / n
    avg_clust = nx.average_clustering(G)
    avg_path = nx.average_shortest_path_length(G)
    return dict(n=n, edges=edges, density=f"{density:.4f}",
                avg_degree=f"{avg_deg:.2f}",
                avg_clustering=f"{avg_clust:.3f}",
                avg_path_length=f"{avg_path:.3f}")
    
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 40

    print(f"{'Model':<14} {'edges':>6} {'density':>8} {'avg_deg':>8} "
          f"{'clustering':>12} {'avg_path':>10}")
    print("-" * 62)
    for name, gen in GENERATORS.items():
        A = gen(n, rng)
        s = graph_stats(A)
        G = nx.from_numpy_array(A)
        assert nx.is_connected(G), f"{name} not connected!"
        print(f"{name:<14} {s['edges']:>6} {s['density']:>8} "
              f"{s['avg_degree']:>8} {s['avg_clustering']:>12} "
              f"{s['avg_path_length']:>10}")