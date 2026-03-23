import os
import glob
import json
import numpy as np
import networkx as nx
import nibabel as nib
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt, find_objects, binary_closing
from tqdm import tqdm

# configuration/ hyperparameters

# file paths
OUTPUT_DIR  = os.path.expanduser('~/group/donut/centerlines')
INPUT_DIR   = os.path.expanduser('~/data/training_data')
GRAPH_DIR   = os.path.join(OUTPUT_DIR, 'graphs')
os.makedirs(GRAPH_DIR, exist_ok=True)

# preprocessing & graph building
MORPH_KERNEL_SIZE       = 3             # size of structuring element for binary closing
MORPH_ITERATIONS        = 2             # number of closing iterations
KDTREE_RADIUS_FACTOR    = np.sqrt(3)    # connection radius for skeleton voxels
EPSILON                 = 1e-6

# root finding/ graph separation
ROOT_CANDIDATE_LIMIT    = 15            # top-Z nodes to consider as root candidates
ROOT_HEIGHT_WEIGHT      = 0.1           # weight applied to Z-coordinate when scoring candidates
ROOT_REACH_SEARCH_LIMIT = 2             # top N connected components to search for roots
DUMMY_ROOT_OFFSET       = 100.0         # y-offset when synthesising a missing second root
DUMMY_ROOT_RADIUS       = 0.1
SEPARATION_REMOVAL_RAD  = 1.0           # radius for node removal during tree separation
SEPARATION_MAX_ITER     = 10            # max iterations for separation loop

# pruning params
MIN_BRANCH_LENGTH_MM          = 8.0     # Pprune side branches shorter than this
MIN_COMPONENT_NODES           = 10      # drop disconnected fragments below this node count
MIN_ISOLATED_COMPONENT_LEN_MM = 30.0    # drop floating components shorter than this (mm)
MAX_DEPTH_MM                  = 500.0   # global depth limit (reserved for future use)
PRUNE_ITERATION_LIMIT         = 100     # max iterations for iterative pruning loop

# stitching params
MAX_STITCH_GAP_MM       = 20.0          # max distance to bridge floating islands
STITCH_ANGLE_THRESHOLD  = -0.5          # cosine threshold to reject backward-pointing connections

# artefact removal params
MAX_HARD_LIMIT_MM           = 250.0     # hard length limit for unbranched tails
TAPER_CHECK_THRESHOLD_MM    = 150.0     # start tapering check beyond this length
TAPER_RATIO_LIMIT           = 1.2       # distal/proximal radius ratio that flags tapering
TAPER_SAMPLE_SIZE           = 5         # nodes sampled for proximal/distal radius average


# main extraction logic

def build_graph_kdtree(skeleton_coords, world_coords, radii):
    """
    Transform raw skeleton pixels into tree. KD-tree computationally efficient by partitioning search space into neighbouring regions.
    """
    if len(skeleton_coords) == 0:
        return nx.Graph()

    tree = cKDTree(skeleton_coords)
    pairs = tree.query_pairs(r=KDTREE_RADIUS_FACTOR + EPSILON, output_type='ndarray')

    G = nx.Graph()
    c_tuples = [tuple(c) for c in skeleton_coords]

    G.add_nodes_from(
        (c_tuples[i], {'world_x': world_coords[i, 0], 'world_y': world_coords[i, 1],
                        'world_z': world_coords[i, 2], 'radius': radii[i]})
        for i in range(len(skeleton_coords))
    )
    G.add_weighted_edges_from(
        (c_tuples[i], c_tuples[j], np.linalg.norm(world_coords[i] - world_coords[j]))
        for i, j in pairs
    )
    return G


def find_roots(G):
    """
    Find roots of given graph G. Uses scoring approach of:
    1.) Total reachable path length from the node (roots should connect to the whole tree)
    2.) World z-coordinates (roots should be at the top of the heart)
    3.) Radius at the node (widest at the roots)
    Returns indices of highest scoring node candidates on the two components.
    """
    root_indices = []

    # Search all components above minimum size, not just top-N, to avoid
    # missing the true second root if a noisy fragment is temporarily larger
    comps = [
        c for c in sorted(nx.connected_components(G), key=len, reverse=True)
        if len(c) >= MIN_COMPONENT_NODES
    ]

    for comp_nodes in comps:
        if len(root_indices) >= 2:
            break

        subgraph   = G.subgraph(comp_nodes)
        candidates = list(comp_nodes)

        radii  = np.array([G.nodes[n].get('radius', 0.0)  for n in candidates])
        z_vals = np.array([G.nodes[n].get('world_z', 0.0) for n in candidates])

        # Total reachable path length: sum of all shortest-path distances from n.
        # This rewards nodes that are genuinely central to the whole tree, unlike
        # max() which can be gamed by a single long outlier branch.
        reach = np.array([
            sum(nx.single_source_dijkstra_path_length(subgraph, n, weight='weight').values())
            for n in candidates
        ])

        def norm(x):
            r = x.max() - x.min()
            return (x - x.min()) / r if r > 0 else np.zeros_like(x)

        radius_score = norm(radii)
        z_score      = norm(z_vals)
        reach_score  = norm(reach)

        scores = (
            radius_score * 0.6 +
            z_score      * ROOT_HEIGHT_WEIGHT + 
            reach_score  * (1.0 - 0.6 - ROOT_HEIGHT_WEIGHT)
        )

        best_idx = np.argmax(scores)
        root_indices.append(candidates[best_idx])

    root_indices.sort(key=lambda n: G.nodes[n]['world_y'], reverse=True)
    return root_indices


def force_separate_trees(G, roots, removal_radius=SEPARATION_REMOVAL_RAD, max_iter=SEPARATION_MAX_ITER):
    """
    Separates erroneously joined coronary trees by iteratively cutting
    the minimum-weight bridge on the shortest path between the two roots.
    Falls back to edge betweenness centrality if no roots available.
    """
    root_set = set(roots) if roots else set()
    r1, r2 = (roots[0], roots[1]) if len(roots) >= 2 else (None, None)

    for _ in range(max_iter):
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        if len(comps) >= 2 and len(comps[1]) > MIN_COMPONENT_NODES:
            break

        # Fallback: no roots available, cut highest-betweenness edge
        if r1 is None or r2 is None or r1 not in G or r2 not in G:
            if G.number_of_edges() == 0:
                break
            centrality = nx.edge_betweenness_centrality(G, weight='weight')
            G.remove_edge(*max(centrality, key=centrality.get))
            continue

        try:
            path = nx.shortest_path(G, r1, r2, weight='weight')
        except nx.NetworkXNoPath:
            break

        if len(path) < 2:
            break

        # Find bridge node: non-root path node with lowest sum of adjacent edge weights
        candidates = [n for n in path if n not in root_set]
        if not candidates:
            break
        bridge = min(candidates, key=lambda n: G.nodes[n].get('radius', 100.0))

        # Remove bridge node and all non-root nodes within removal_radius in 3D space
        cx, cy, cz = G.nodes[bridge]['world_x'], G.nodes[bridge]['world_y'], G.nodes[bridge]['world_z']
        to_remove = [
            n for n in G.nodes
            if n not in root_set
            and ((G.nodes[n]['world_x'] - cx) ** 2 +
                 (G.nodes[n]['world_y'] - cy) ** 2 +
                 (G.nodes[n]['world_z'] - cz) ** 2) ** 0.5 <= removal_radius
        ]
        if not to_remove:
            break
        G.remove_nodes_from(to_remove)

    return G


def stitch_floating_islands(G, roots):
    """
    Fixes graphs broken by stenosis/ thrombosis. 
    Attaches floating island components to the nearest root territory,
    Includes safety preventing one root from absorbing the other's subtree.
    """
    if not roots:
        return G

    # --- Build territory maps ---
    connected_to_root = {r: [] for r in roots}

    for comp in nx.connected_components(G):
        owner = next((r for r in roots if r in comp), None)
        if owner:
            connected_to_root[owner].extend(comp)

    island_comps = [
        list(comp) for comp in nx.connected_components(G)
        if not any(r in comp for r in roots)
    ]
    if not island_comps:
        return G

    # --- KD-tree per territory ---
    def _build_territory_tree(r):
        nodes  = connected_to_root[r] or [r]
        coords = np.array([[G.nodes[n]['world_x'], G.nodes[n]['world_y'], G.nodes[n]['world_z']]
                           for n in nodes])
        return {'tree': cKDTree(coords), 'nodes': nodes}

    # Use territory data
    trees = {r: _build_territory_tree(r) for r in roots}
    edges_to_add = []

    for island in island_comps:
        island_coords = np.array([[G.nodes[n]['world_x'], G.nodes[n]['world_y'], G.nodes[n]['world_z']]
                                  for n in island])

        # Choose the closest root territory
        best_root  = min(roots, key=lambda r: np.min(trees[r]['tree'].query(island_coords)[0]))
        min_root_dist = np.min(trees[best_root]['tree'].query(island_coords)[0])

        if min_root_dist > MAX_STITCH_GAP_MM:
            continue

        d, idx = trees[best_root]['tree'].query(island_coords)

        for i in np.argsort(d):
            dist = d[i]
            if dist > MAX_STITCH_GAP_MM:
                break

            src = island[i]
            tgt = trees[best_root]['nodes'][idx[i]]

            # Angle check: reject backward-pointing connections
            neighbors = list(G.neighbors(src))
            if not neighbors:
                edges_to_add.append((src, tgt, dist))
                break

            p_src = np.array([G.nodes[src]['world_x'], G.nodes[src]['world_y'], G.nodes[src]['world_z']])
            neighbor_coords = np.array([[G.nodes[n]['world_x'], G.nodes[n]['world_y'], G.nodes[n]['world_z']]
                                         for n in neighbors])
            p_prev = neighbor_coords.mean(axis=0)  # centroid of all neighbors
            p_tgt  = np.array([G.nodes[tgt]['world_x'], G.nodes[tgt]['world_y'], G.nodes[tgt]['world_z']])

            v_vessel = p_src - p_prev
            v_stitch = p_tgt - p_src
            nv, ns   = np.linalg.norm(v_vessel), np.linalg.norm(v_stitch)

            if nv > 0 and ns > 0 and np.dot(v_vessel, v_stitch) / (nv * ns) < STITCH_ANGLE_THRESHOLD:
                continue

            edges_to_add.append((src, tgt, dist))
            break

    for u, v, dist in edges_to_add:
        G.add_edge(u, v, weight=dist)

    return G


def extract_graph(filepath):
    """
    Main graph extraction logic that combines puts everything together, pre-processing, tree building, pruning.
    Returns final graph and roots.
    """
    img  = nib.load(filepath)
    mask = (img.get_fdata() > 0).astype(np.uint8)
    if not np.any(mask):
        return None, None

    # create bounding box for efficiency - no point computing entire input image
    bbox = find_objects(mask)[0]
    struct = np.ones((MORPH_KERNEL_SIZE,) * 3)
    cropped_mask = binary_closing(mask[bbox], structure=struct, iterations=MORPH_ITERATIONS)

    thick_cropped = distance_transform_edt(cropped_mask) # needed for radius computation
    skel_cropped  = skeletonize(cropped_mask) # centerline extraction

    coords = np.column_stack(np.nonzero(skel_cropped))
    world_coords = nib.affines.apply_affine(img.affine, coords + [b.start for b in bbox])
    radii = thick_cropped[skel_cropped > 0]

    G = build_graph_kdtree(coords, world_coords, radii)
    if G.number_of_nodes() < 2:
        return None, None

    # topology cleanup (no cycle breaking yet - preserves structure for root finding)
    G = remove_small_floating_components(G)

    # root detection on raw skeleton (degree-1 nodes more meaningful before MST conversion)
    roots = find_roots(G)

    # check if need to separate trees
    if nx.number_connected_components(G) < 2:
        G = force_separate_trees(G, roots)

    # safety to ensure no cycles present
    G = break_cycles(G)

    # re-validate roots after structural changes
    roots = [r for r in roots if r in G]
    if len(roots) < 2:
        roots = find_roots(G)

    # pruning
    G = prune_graph_by_mm(G, protected_nodes=roots)
    G = prune_unbranched_tails(G, roots)
    G = remove_small_floating_components(G, protected_nodes=roots)

    # fixing thrombosis/ stenosis caused fragmentation to graph if present
    valid_nodes = [n for comp in nx.connected_components(G)
                   if len(comp) > MIN_COMPONENT_NODES or set(roots) & comp
                   for n in comp]
    G = G.subgraph(valid_nodes).copy()

    current_roots = [r for r in roots if r in G]
    if current_roots:
        G = stitch_floating_islands(G, current_roots)

    roots = [r for r in roots if r in G]
    if len(roots) < 2:
        roots = find_roots(G)

    G = simplify_graph(G, roots)

    return G, roots


# pruning functions

def prune_graph_by_mm(G, protected_nodes=None):
    """
    Function to remove insignificant, tiny branches by removing everything shorter than mm_threshold.
    """
    protected = set(protected_nodes) if protected_nodes else set() # dont want to remove roots

    for _ in range(PRUNE_ITERATION_LIMIT):
        leaves = [n for n, d in G.degree() if d == 1 and n not in protected]
        if not leaves:
            break

        to_remove = set()
        for leaf in leaves:
            neighbor = list(G.neighbors(leaf))[0]
            if G[leaf][neighbor]['weight'] < MIN_BRANCH_LENGTH_MM:
                to_remove.add(leaf)

        if not to_remove:
            break
        G.remove_nodes_from(to_remove)

    return G


def remove_small_floating_components(G, protected_nodes=None, min_len_mm=MIN_ISOLATED_COMPONENT_LEN_MM):
    """
    There can be quite a bit of noise that can be picked up as part of the arteries by the segmentation process. 
    Important to remove this, if it is only small. If larger than min_len_mm, could be genuine parts of
    the coronary arteries that are cut off either due to model error or stenosis/ thrombosis. We want to keep those.
    """
    protected    = set(protected_nodes) if protected_nodes else set()
    to_remove    = []

    for comp in nx.connected_components(G):
        if protected & comp:
            continue

        total_len = sum(G.edges[u, v].get('weight', 0.0) 
                        for u, v in G.edges(comp))

        if total_len < min_len_mm:
            to_remove.extend(comp)

    if to_remove:
        G.remove_nodes_from(to_remove)
    return G


def prune_unbranched_tails(G, root_indices):
    """
    Remove excessively long or wrongly shaped (getting thicker not thinner) unbranched terminal segments.
    """
    if G.number_of_nodes() < 2:
        return G

    valid_roots  = [r for r in root_indices if r in G]
    if not valid_roots:
        return G

    to_remove = set()
    leaves = [n for n, d in G.degree() if d == 1 and n not in valid_roots]

    for leaf in leaves:
        branch  = []
        curr = leaf
        branch_dist = 0.0

        while True:
            branch.append(curr)
            next_nodes = [n for n in G.neighbors(curr) if n not in branch]
            if not next_nodes:
                break
            nxt = next_nodes[0]
            branch_dist += G[curr][nxt]['weight']
            if G.degree(nxt) > 2 or nxt in valid_roots:
                break
            curr = nxt

        should_prune = False
        if branch_dist > MAX_HARD_LIMIT_MM:
            should_prune = True
        elif branch_dist > TAPER_CHECK_THRESHOLD_MM:
            n_samples = min(TAPER_SAMPLE_SIZE, len(branch))
            radius_distal = np.mean([G.nodes[n]['radius'] for n in branch[:n_samples]])
            radius_proximal = np.mean([G.nodes[n]['radius'] for n in branch[-n_samples:]])
            taper_ratio = radius_distal / (radius_proximal + EPSILON)
            if taper_ratio > TAPER_RATIO_LIMIT:
                should_prune = True

        if should_prune:
            to_remove.update(branch)

    if to_remove:
        G.remove_nodes_from(to_remove)
    return G


def simplify_graph(G, root_indices):
    """
    Collapse all degree-2 non-root nodes by merging their adjacent edges.
    """
    simplified  = G.copy()
    protected   = set(root_indices)
    to_contract = [n for n, d in simplified.degree() if d == 2 and n not in protected]

    for n in to_contract:
        if n not in simplified:
            continue
        nbrs = list(simplified.neighbors(n))
        if len(nbrs) == 2:
            u, v = nbrs
            new_weight = simplified[u][n]['weight'] + simplified[n][v]['weight']
            simplified.add_edge(u, v, weight=new_weight)
            simplified.remove_node(n)

    return simplified

# safety backup functions

def enforce_two_roots(G, roots):
    """
    Safety function that enforces two roots by adding dummy root to prevent evaluation script from crashing.
    """
    if len(roots) >= 2:
        return roots[:2]
    if not roots:
        return []

    r1 = roots[0]
    dummy_y = (G.nodes[r1]['world_y'] - DUMMY_ROOT_OFFSET
               if G.nodes[r1]['world_y'] > 0
               else G.nodes[r1]['world_y'] + DUMMY_ROOT_OFFSET)
    d_node = ("dummy", "root")
    G.add_node(d_node, world_x=0.0, world_y=dummy_y,
               world_z=G.nodes[r1]['world_z'], radius=DUMMY_ROOT_RADIUS)
    return [r1, d_node]


def break_cycles(G):
    """
    Safety function to prevent cycles which can mess up evaluation criteria. 
    """
    if G.number_of_edges() == 0:
        return G

    result = nx.Graph()
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp).copy()
        if sub.number_of_nodes() < 2:
            result.add_nodes_from(sub.nodes(data=True))
            continue
        mst = nx.minimum_spanning_tree(sub, weight='weight')
        result.add_nodes_from(mst.nodes(data=True))
        result.add_edges_from(mst.edges(data=True))

    return result

def export_graph_to_json(G, roots, path):
    """
    Convert nx Graph to JSON for export and evaluation.
    """
    node_map = {n: i for i, n in enumerate(G.nodes())}
    edges_list = []

    for u, v, d in G.edges(data=True):
        length = float(d['weight'])
        edges_list.append({"source": node_map[u], "target": node_map[v], "length": length})

    out = {
        "nodes": [
            {"id": node_map[n], "pos": [G.nodes[n]['world_x'], G.nodes[n]['world_y'], G.nodes[n]['world_z']],
             "is_root": n in roots}
            for n in G.nodes()
        ],
        "edges": edges_list,
    }
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)



if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(INPUT_DIR, '*.label.nii.gz')))

    with tqdm(total=len(files), desc="Processing Graphs") as pbar:
        for fpath in files:
            pid  = os.path.basename(fpath).split('.')[0]
            G, roots = extract_graph(fpath)

            if G is None or not roots:
                pbar.update(1)
                continue

            if len(roots) == 1:
                roots = enforce_two_roots(G, roots)

            export_graph_to_json(G, roots, os.path.join(GRAPH_DIR, f"{pid}.graph.json"))
            pbar.update(1)