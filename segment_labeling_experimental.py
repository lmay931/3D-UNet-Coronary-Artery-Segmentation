import os
import glob
import pickle
import numpy as np
import networkx as nx
from scipy.spatial.distance import euclidean


# PLEASE NOTE: This is work in progress, did not realise this was not required so focussed on other parts once I realised this.


# config
INPUT_GRAPH_DIR = os.path.expanduser('~/group/donut/centerlines/graph_extraction/centerline_data/graphs')
OUTPUT_LABEL_DIR = os.path.join(INPUT_GRAPH_DIR, 'labeled')
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

# tree cleanup params
SEARCH_DEPTH_MM = 30.0        # candidates must be within top 30mm of z-coordinates
MIN_OSTIUM_SEPARATION_MM = 40.0     # min distance between LCA and RCA roots
DEFAULT_EDGE_RADIUS = 10.0          # fallback radius value if missing (for cutting logic)
STITCHING_THRESHOLD_GAP = 3.0

# lca heuristics
MAX_LM_LENGTH_MM = 100.0            # Max length to trace Left Main before forced stop
MIN_VALID_BRANCH_NODES = 5          # Min nodes for a branch to be considered a real vessel

# rca heuristics
RCA_PROX_LIMIT = 0.33               # Segment < 33% length is Proximal
RCA_MID_LIMIT = 0.66                # Segment < 66% length is Mid (rest is Distal)

# graph params
MIN_COMPONENT_NODES = 20            # Drop disconnected fragments smaller than this
MIN_RCA_SIZE_DOMINANCE = 50         # RCA must have >50 nodes to be considered for Left vs Right Dominance logic
EPSILON = 1e-9                      # Float safety buffer

# utils
def component_size_without_edge(G, u, v, start):
    """
    Returns the size of the connected component reachable from `start`
    if edge (u, v) were removed, WITHOUT copying the graph.
    """
    visited = {u}
    stack = [start]
    size = 0

    while stack:
        n = stack.pop()
        if n in visited:
            continue
        visited.add(n)
        size += 1

        for nbr in G.neighbors(n):
            # Skip the cut edge
            if (n == u and nbr == v) or (n == v and nbr == u):
                continue
            if nbr not in visited:
                stack.append(nbr)

    return size


def stitch_graph_gaps(G, gap_threshold_mm=STITCHING_THRESHOLD_GAP):
    """
    Heals disconnected vessel segments. 
    Finds leaf nodes (degree 1) and connects them to the nearest 
    non-neighbor node if within 'gap_threshold_mm'.
    """
    # identify "Dead Ends" (Leaf nodes)
    # We only care about leaves that are NOT the main roots
    leaves = [n for n in G.nodes() if G.degree(n) == 1]
    
    # Sort leaves by Z so we don't accidentally stih roots
    leaves.sort(key=lambda n: G.nodes[n].get('world_z', 0), reverse=True)
    potential_stitches = leaves[2:] # Skip the top 2 (likely roots)
    
    count = 0
    
    for leaf in potential_stitches:
        p1 = np.array([G.nodes[leaf]['world_x'], G.nodes[leaf]['world_y'], G.nodes[leaf]['world_z']])
        
        # search for the nearest neighbor in the rest of the graph
        min_dist = float('inf')
        target = None
        
        # We only check nodes that are not already connected to this leaf
        existing_neighbors = set(G.neighbors(leaf))
        
        for candidate in G.nodes():
            if candidate == leaf or candidate in existing_neighbors:
                continue
                
            p2 = np.array([G.nodes[candidate]['world_x'], G.nodes[candidate]['world_y'], G.nodes[candidate]['world_z']])
            dist = np.linalg.norm(p1 - p2)
            
            if dist < min_dist:
                min_dist = dist
                target = candidate
        
        # 3. Create Edge if valid
        if target and min_dist < gap_threshold_mm:
            # print(f"   > Stitching gap: {leaf} -> {target} (Dist: {min_dist:.2f}mm)")
            
            # Add edge with distance as weight
            G.add_edge(leaf, target, weight=min_dist, radius=G.nodes[target].get('radius', 1.0))
            count += 1
        
    return G

def determine_dominance_geometric(lca_tree, rca_tree):
    """
    Determines dominance using a HYBRID approach:
    1. PATH LENGTH: Very long/short RCAs are classified by size.
    2. GEOMETRY: Ambiguous cases are checked against the OSTIAL MIDLINE.
    """
    # --- 1. Sanity Checks ---
    if rca_tree is None or len(rca_tree) < 5: return "Left"
    if lca_tree is None: return "Right"

    # --- 2. Find Roots (Ostia) ---
    # We use the node with the highest Z (closest to Aorta top) as the root
    lca_nodes = list(lca_tree.nodes(data=True))
    rca_nodes = list(rca_tree.nodes(data=True))
    
    # Safety if empty
    if not lca_nodes or not rca_nodes: return "Left"

    lca_root_id = max(lca_tree.nodes(), key=lambda n: lca_tree.nodes[n].get('world_z', -9999))
    rca_root_id = max(rca_tree.nodes(), key=lambda n: rca_tree.nodes[n].get('world_z', -9999))
    
    lca_root = lca_tree.nodes[lca_root_id]
    rca_root = rca_tree.nodes[rca_root_id]

    # --- 3. Measure RCA Length (Geodesic) ---
    # Find furthest node from RCA root to get the "Max Reach"
    try:
        lengths = nx.single_source_dijkstra_path_length(rca_tree, rca_root_id, weight='weight')
        max_dist_mm = max(lengths.values())
        distal_node_id = max(lengths, key=lengths.get)
    except:
        # Fallback if weights missing
        return "Right" if len(rca_tree) > 100 else "Left"

    # --- 4. Logic A: The "Obvious" Cases (Length Heuristics) ---
    # A generic Dominant RCA is usually >100mm. A Non-Dominant is usually <60mm.
    # These thresholds override geometry to prevent artifacts from weird angles.
    if max_dist_mm > 140.0: return "Right"  # Huge RCA -> Dominant
    if max_dist_mm < 60.0:  return "Left"   # Tiny RCA -> Recessive

    # --- 5. Logic B: Geometric Reach (The "Middle" Cases) ---
    # Check if the distal tip crosses the midline defined by the OSTIA.
    
    lca_x = lca_root.get('world_x', 0)
    rca_x = rca_root.get('world_x', 0)
    
    # The true anatomical midline is halfway between the two ostia
    ostial_midline = (lca_x + rca_x) / 2.0
    
    distal_x = rca_tree.nodes[distal_node_id].get('world_x', 0)
    
    # Buffer: The PDA groove is roughly central. We allow the tip to be 
    # slightly short of the strict mathematical line.
    BUFFER_MM = 5.0 

    if lca_x > rca_x:
        # Standard RAS: LCA is Left (+), RCA is Right (-)
        # Dominant RCA tip must reach towards the midline (increase in X)
        if distal_x > (ostial_midline - BUFFER_MM):
            return "Right"
    else:
        # Flipped/LPS: LCA is Right (-), RCA is Left (+)
        if distal_x < (ostial_midline + BUFFER_MM):
            return "Right"
            
    return "Left"

def get_longest_path_from_root(G, root):
    """Robustly finds the furthest node from root."""
    if len(G) < 2: return [root]
    try:
        dists = nx.single_source_dijkstra_path_length(G, root, weight='weight')
        furthest_node = max(dists, key=dists.get)
        return nx.shortest_path(G, root, furthest_node, weight='weight')
    except nx.NetworkXError as e:
        print(f"[WARN] Longest path failed at root {root}: {e}")
        return [root]

def label_subtree(G, parent, start_node, label_name, labels):
    """
    Efficiently labels a subtree by traversing 'downstream' from start_node.
    'parent' is marked as visited immediately to block upstream traversal.
    """
    # safety check: Ensure the connection actually exists
    if not G.has_edge(parent, start_node):
        return

    # initialise stack for DFS
    stack = [start_node]
    
    # block the path back to the parent so we only go down the branch
    visited = {parent} 
    
    while stack:
        n = stack.pop()
        
        if n in visited:
            continue
            
        visited.add(n)
        labels[n] = label_name
        
        # Add unvisited neighbors to stack
        for nbr in G.neighbors(n):
            if nbr not in visited:
                stack.append(nbr)

                
def disconnect_tree(G):
    """
    Note: Function assumes trees were joined at roots (parts of Aorta remained). This might not be the case 
    we realised later so this logic might have to be updated.
    
    Finds the two highest points. If they are connected,
    finds the path between them and cuts the thinnest edge (min radius).
    """
    # get High-Z Candidates
    z_coords = [G.nodes[n].get('world_z', 0) for n in G.nodes()]
    if not z_coords: return G
    max_z = max(z_coords)
    
    # Candidates in top region
    candidates = [n for n in G.nodes() if G.nodes[n].get('world_z', 0) > max_z - SEARCH_DEPTH_MM]
    if len(candidates) < 2: return G

    # find the two most distant candidates (likely feft and right roots)
    best_pair = None
    max_dist = 0
    
    root_1 = max(candidates, key=lambda n: G.nodes[n]['world_z'])
    p1 = np.array([G.nodes[root_1]['world_x'], G.nodes[root_1]['world_y'], G.nodes[root_1]['world_z']])
    
    for n in candidates:
        if n == root_1: continue
        p2 = np.array([G.nodes[n]['world_x'], G.nodes[n]['world_y'], G.nodes[n]['world_z']])
        dist = np.linalg.norm(p1 - p2)
        if dist > MIN_OSTIUM_SEPARATION_MM: 
            if dist > max_dist:
                max_dist = dist
                best_pair = (root_1, n)
    
    if not best_pair: return G # already disconnected or too close

    # cut bridge
    u, v = best_pair
    try:
        path = nx.shortest_path(G, u, v, weight='weight')
        
        # Find the thinnest edge in the path (smallest average radius)
        min_rad = float('inf')
        edge_to_cut = None
        
        for i in range(len(path)-1):
            n1, n2 = path[i], path[i+1]
            r1 = G.nodes[n1].get('radius', DEFAULT_EDGE_RADIUS)
            r2 = G.nodes[n2].get('radius', DEFAULT_EDGE_RADIUS)
            avg_rad = (r1 + r2) / 2.0
            
            if avg_rad < min_rad:
                min_rad = avg_rad
                edge_to_cut = (n1, n2)
        
        if edge_to_cut and G.has_edge(*edge_to_cut):
            G.remove_edge(*edge_to_cut)
            
    except nx.NetworkXNoPath:
        pass # already separated
        
    return G

# tree classificaition

def identify_trees_with_safety(G, roots):
    """
    Identifies LCA vs RCA using Centroid X, with safety swap.
    If the 'LCA' candidate doesn't branch, we assume we flipped them.
    """
    if not roots: return None, None
    
    # sort by Centroid X (High X = Left in RAS)
    roots.sort(key=lambda x: x['cx'], reverse=True)
    
    lca_cand = None
    rca_cand = None
    
    if len(roots) == 2:
        lca_cand = roots[0]
        rca_cand = roots[1]
    elif len(roots) == 1:
        if roots[0]['cx'] > 0: lca_cand = roots[0]
        else: rca_cand = roots[0]
        
    return lca_cand, rca_cand

def verify_and_swap(G, lca_pkg, rca_pkg, labels):
    """
    Runs a 'Test Labeling'. 
    If LCA labeling produces < 2 segments, it assumes a mistake and SWAPS them.
    """
    dom = "Right"
    
    # --- try assuming current assignment is correct ---
    lca_score = 0
    if lca_pkg:
        # Dry run LCA labeler
        temp_labels = {}
        label_lca_tree(G, lca_pkg['tree'], lca_pkg['root'], temp_labels, lcx_has_pda=False)
        lca_score = len(temp_labels)
        
    # if LCA score is terrible, swap 
    if lca_pkg and lca_score < 2:
        
        # Swap packages
        lca_pkg, rca_pkg = rca_pkg, lca_pkg
        
        # --- dominance logic ---
    dom = "Right" # Default
    
    if not rca_pkg:
        dom = "Left"
    elif not lca_pkg:
        dom = "Right"
    else:
        # have both trees. check geometry.
        dom = determine_dominance_geometric(lca_pkg['tree'], rca_pkg['tree'])
        
    return lca_pkg, rca_pkg, dom

# labeling functions

def label_vessel_trunk(G, tree, parent, start_node, labels, trunk_labels, branch_labels):
    """Generic trunk labeler."""
    tree_copy = tree.copy()
    if tree_copy.has_edge(parent, start_node):
        tree_copy.remove_edge(parent, start_node)
    
    if start_node not in tree_copy: return
    
    sub_comp = list(nx.node_connected_component(tree_copy, start_node))
    sub_G = tree.subgraph(sub_comp)
    path = get_longest_path_from_root(sub_G, start_node)
    path_set = set(path)
    
    # Lengths
    lens = [0.0]
    for i in range(1, len(path)):
        w = tree[path[i-1]][path[i]].get('weight', 1.0)
        lens.append(lens[-1] + w)
    total = lens[-1] + EPSILON
    
    junctions = [n for n in path if tree.degree(n) > 2]
    b_idx = 0
    
    for i, node in enumerate(path):
        frac = lens[i] / total
        idx = min(int(frac * len(trunk_labels)), len(trunk_labels)-1)
        labels[node] = trunk_labels[idx]
        
        if node in junctions:
            nbrs = [n for n in tree.neighbors(node) if n not in path_set and n != parent]
            for nbr in nbrs:
                lbl = branch_labels[b_idx] if b_idx < len(branch_labels) else "Side_Branch"
                label_subtree(G, node, nbr, lbl, labels)
                b_idx += 1

def get_vector(G, n_start, n_end):
    """Calculates normalized vector between two nodes."""
    p1 = np.array([G.nodes[n_start]['world_x'], G.nodes[n_start]['world_y'], G.nodes[n_start]['world_z']])
    p2 = np.array([G.nodes[n_end]['world_x'], G.nodes[n_end]['world_y'], G.nodes[n_end]['world_z']])
    vec = p2 - p1
    norm = np.linalg.norm(vec)
    return vec / (norm + 1e-9)

def component_stats_without_edge(G, u, v, start):
    visited = {u}
    stack = [start]
    size = 0
    min_z = float('inf')

    while stack:
        n = stack.pop()
        if n in visited:
            continue
        visited.add(n)
        size += 1
        min_z = min(min_z, G.nodes[n].get('world_z', 0))

        for nbr in G.neighbors(n):
            if (n == u and nbr == v) or (n == v and nbr == u):
                continue
            if nbr not in visited:
                stack.append(nbr)

    return size, min_z

def label_lca_tree(G, tree, root, labels, lcx_has_pda):
    labels[root] = "Seg_5_LM"
    lm_path = [root]
    curr = root
    bifurcation = None
    lm_len = 0.0
    
    # trace LM
    while lm_len < MAX_LM_LENGTH_MM: 
        nbrs = [n for n in tree.neighbors(curr) if n not in lm_path]
        if not nbrs: break 
        
        # Filter for valid vessel candidates
        valid_branches = []
        for n in nbrs:
            if component_size_without_edge(tree, curr, n, n) > MIN_VALID_BRANCH_NODES:
                valid_branches.append(n)

        if len(valid_branches) >= 2:
            bifurcation = curr
            break
        
        if len(valid_branches) == 1:
            nxt = valid_branches[0]
            lm_len += tree[curr][nxt].get('weight', 1.0)
            lm_path.append(nxt)
            labels[nxt] = "Seg_5_LM"
            curr = nxt
        else:
            break
            
    if not bifurcation: return 

    # discriminate Branches (LAD vs LCx vs Ramus)
    branches = [n for n in tree.neighbors(bifurcation) if n not in lm_path]
    cands = []
    
    # calculate LM direction vector (last 5 nodes or fewer)
    start_vec_node = lm_path[-5] if len(lm_path) > 5 else lm_path[0]
    vec_lm = get_vector(tree, start_vec_node, bifurcation)

    for bn in branches:
        # Size + depth test
        size, min_z = component_stats_without_edge(tree, bifurcation, bn, bn)

        if size < MIN_VALID_BRANCH_NODES:
            continue

        # Direction vector for this branch
        path_down = get_longest_path_from_root(tree, bn)
        if len(path_down) < 2:
            continue

        target_idx = min(5, len(path_down) - 1)
        vec_branch = get_vector(tree, bn, path_down[target_idx])

        alignment = np.dot(vec_lm, vec_branch)

        cands.append({
            'n': bn,
            'z': min_z,
            'alignment': alignment,
            'size': size
        })

        
    if len(cands) < 2: return 
    
    # scoring: Normalize Z and Alignment to pick LAD
    # LAD is usually "Deepest" (Min Z) and "Straighter" (High Alignment)
    
    # Sort by Z (original robust logic for standard orientation)
    cands.sort(key=lambda x: x['z']) 
    
    lad = cands[0] # Lowest Z
    
    # If we have 3 branches, the middle one (by Z or geometry) might be Ramus
    lcx = None
    ramus = None
    
    if len(cands) >= 3:
        # Simplest Ramus logic: It's the one that isn't LAD (deepest) or LCx (highest/most posterior)
        lcx = cands[-1] # Highest Z
        ramus = cands[1] # Middle
    else:
        lcx = cands[1]

    # 3. Label LAD
    label_vessel_trunk(G, tree, bifurcation, lad['n'], labels,
                       ["Seg_6_Prox_LAD", "Seg_7_Mid_LAD", "Seg_8_Dist_LAD"],
                       ["Seg_9_D1", "Seg_10_D2"])
                       
    # 4. Label LCx (And fix Left Dominance)
    # Define LCx segments based on dominance
    if lcx_has_pda:
        # If Left Dominant, Distal LCx becomes PDA logic
        label_vessel_trunk(G, tree, bifurcation, lcx['n'], labels,
                           ["Seg_11_Prox_LCx", "Seg_13_Dist_LCx", "Seg_15_Post_Desc_LCx"], # Added PDA-like segment
                           ["Seg_12_OM1", "Seg_14_OM2"])
    else:
        label_vessel_trunk(G, tree, bifurcation, lcx['n'], labels,
                           ["Seg_11_Prox_LCx", "Seg_13_Dist_LCx"],
                           ["Seg_12_OM1", "Seg_14_OM2"])

    # 5. Label Ramus (if exists)
    if ramus:
        label_vessel_trunk(G, tree, bifurcation, ramus['n'], labels,
                           ["Seg_14a_Ramus"], [])
    
def label_rca_tree(G, tree, root, labels, has_pda):
    """RCA Labeler."""
    path = get_longest_path_from_root(tree, root)
    path_set = set(path)
    lens = [0.0]
    for i in range(1, len(path)):
        w = tree[path[i-1]][path[i]].get('weight', 1.0)
        lens.append(lens[-1] + w)
    total = lens[-1] + EPSILON
    
    for i, node in enumerate(path):
        frac = lens[i] / total
        if frac < RCA_PROX_LIMIT: labels[node] = "Seg_1_Prox_RCA"
        elif frac < RCA_MID_LIMIT: labels[node] = "Seg_2_Mid_RCA"
        else: labels[node] = "Seg_3_Dist_RCA"
        
        if tree.degree(node) > 2:
            nbrs = [n for n in tree.neighbors(node) if n not in path_set]
            for nbr in nbrs:
                # Simple check for PDA (goes down)
                if has_pda and labels[node] == "Seg_3_Dist_RCA":
                     if G.nodes[nbr].get('world_z', 0) < G.nodes[node].get('world_z', 0):
                         label_subtree(G, node, nbr, "Seg_4_PDA", labels)
                     else:
                         label_subtree(G, node, nbr, "Seg_16_PLB", labels)
                else:
                    label_subtree(G, node, nbr, "RCA_Side_Branch", labels)

# main loop

def label_patient_graph(G_raw):
    # repair graph (stenosis/ thrombosis)
    G = stitch_graph_gaps(G_raw.copy(), gap_threshold_mm=5.0)
    
    # separate tree if joint to one
    G = disconnect_tree(G)
    labels = {n: "Undefined" for n in G.nodes()}
    
    # get roots
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    roots = []
    for c in comps[:2]: 
        if len(c) < MIN_COMPONENT_NODES: continue
        sub = G.subgraph(c).copy()
        r = max(sub.nodes(), key=lambda n: sub.nodes[n].get('world_z', -9999))
        xs = [sub.nodes[n].get('world_x', 0) for n in sub.nodes()]
        roots.append({'root': r, 'tree': sub, 'cx': np.mean(xs)})
        
    if not roots: return G
    
    # initial guess for left/ right dominance
    lca_pkg, rca_pkg = identify_trees_with_safety(G, roots)
    
    # dominance check/ swap if wrong
    lca_pkg, rca_pkg, dom = verify_and_swap(G, lca_pkg, rca_pkg, labels)
    
    G.graph['dominance'] = dom
    
    # final labeling
    if lca_pkg:
        label_lca_tree(G, lca_pkg['tree'], lca_pkg['root'], labels, lcx_has_pda=(dom=="Left"))
    if rca_pkg:
        label_rca_tree(G, rca_pkg['tree'], rca_pkg['root'], labels, has_pda=(dom=="Right"))

    nx.set_node_attributes(G, labels, 'label')
    return G

if __name__ == "__main__":
    files = glob.glob(os.path.join(INPUT_GRAPH_DIR, '*_graph.pkl'))
    print(f"{'ID':<10} | {'Dominance':<10} | {'Status'}")
    print("-" * 65)
    
    for fpath in files:
        pid = os.path.basename(fpath).split('_')[0]
        with open(fpath, 'rb') as f:
            G = pickle.load(f)
            
        G_labeled = label_patient_graph(G)
        
        # Validation
        ls = set(nx.get_node_attributes(G_labeled, 'label').values())
        ls.discard("Undefined")
        
        has_lm = "Seg_5_LM" in ls
        has_rca = "Seg_1_Prox_RCA" in ls
        
        if has_lm and has_rca: status = "VALID"
        elif has_lm: status = "LCA_ONLY"
        elif has_rca: status = "RCA_ONLY"
        else: status = "FAILED"
        
        dom = G_labeled.graph.get('dominance', '?')
        print(f"{pid:<10} | {dom:<10} | {status} ({len(ls)} unique labels)")
        
        with open(os.path.join(OUTPUT_LABEL_DIR, f"{pid}_labeled.pkl"), 'wb') as f:
            pickle.dump(G_labeled, f)