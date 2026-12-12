# ─────────────────────────────────────────────────────────────
#   Imports
# ─────────────────────────────────────────────────────────────

import scipy 
import numpy as np
from joblib import Parallel, delayed

# ─────────────────────────────────────────────────────────────
#   Functions
# ─────────────────────────────────────────────────────────────

def random_walk(
        start_idx:  int,
        adj:        np.array,
        ts_ind:     list,
        n_iter:     int = 1000,
        max_steps:  int = 300,
    ):
    '''
    Perform random walks from initial cell. Walks are terminated when a cell marked as terminal is visited.

    Parameters
    ----------
    start_idx :     int
        Index of starting cell
    adj :           np.array
        Updated adjacency matrix returned by Moirai
    ts_ind :        list
        Flattened list of all terminal cells 
    n_iter :        int
        Number of random walks to perform
    max_steps :     int
        Maximum number of steps to perform per random walk

    Returns
    ---------
    walk :          list
        Nested list of random walks
    '''

    walk = []

    for j in range(0,n_iter):

        # Do not append cell to list if random initiated from a terminal cell state
        if start_idx not in ts_ind:
            walk.append([start_idx])

        # Perform random walk
        for i in range(0, max_steps):
            if i == 0:
                 next_cell = np.where(adj[start_idx,:] == np.random.choice(adj[start_idx,:], None, True, adj[start_idx,:]))[0][0]
                 cur_cell = next_cell
                 walk[j].append(cur_cell)
            else:
                try:
                    next_cell = np.where(adj[cur_cell,:] == np.random.choice(adj[cur_cell,:], None, True, adj[cur_cell,:]))[0][0]
                    
                    if next_cell in ts_ind:
                        walk[j].append(next_cell)
                        break
                    else:
                        cur_cell = next_cell
                        walk[j].append(cur_cell)
                except:
                    break

    return walk

def lineage_walk(
        walk:   list,
        term_f: list,
    ):
    '''
    Determine visit frequency of terminal states over all random walks per starting cell.

    Parameters
    ----------
    walk :      list
        Nested list of random walks
    term_f :    list
        Nested list of terminal cells associated with a single lineage

    Returns
    ----------
    visit :     list
        Nested list of terminal cell visit frequencies per starting cell
    '''
    visit = [0] * len(term_f)

    for w in walk:
        for i in range(0, len(term_f)):
            if len(np.intersect1d(w, term_f[i])) > 0:
                visit[i] += 1
            else:
                continue
    
    return visit

def lin_entropy(
        N:          int,
        adj:        np.array,
        term_f:     list,
    ):
    '''
    Compute entropy over lineage bias

    Parameters
    ----------
    N :         int
        Number of cells in dataset
    adj :       np.array
        Updated adjacency matrix returned by Moirai
    term_f :    list
        Nested list of terminal cells associated with a single lineage

    Returns
    ---------
    entropy :   list
        Entropy over lineage assignment
    visits :    list
        Nested list of terminal cell visit frequencies per starting cell 
    '''

    # Flatten list of terminal cells
    all_tc = []
    [all_tc.extend(t) for t in term_f]

    # Get all starting cells 
    cells = list(range(0, N))

    # Perform random walks, initialized from all cells in the graph
    walks = Parallel(n_jobs=-1)(delayed(random_walk)(c, adj, all_tc) for c in cells)

    # Get visit frequency of terminal cell states per starting cell
    visits = Parallel(n_jobs=-1)(delayed(lineage_walk)(walk, term_f) for walk in walks)

    # Compute entropy
    entropy = scipy.stats.entropy(visits, axis=1)

    return entropy, visits