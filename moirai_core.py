# ─────────────────────────────────────────────────────────────
#   Imports
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import palantir
import scanpy as sc
from itertools import groupby, chain
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import FastICA
from scipy.sparse import csgraph, csr_matrix
from anndata import AnnData
from tqdm import tqdm
from joblib import Parallel, delayed
from typing import Literal


# ─────────────────────────────────────────────────────────────
#   Helper functions
# ─────────────────────────────────────────────────────────────

def scale(
        adj:        np.array
    ):
    '''
    Scale adjacency matrix rows so that rowwise it sums to 1.

    Parameters
    ----------
    adj :   np.array
        Adjacency matrix, either dense (N x N) or in neighbor-list form (N x k)

    Returns
    ----------
    adj_s : np.array
        Scaled adjacency matrix
    '''

    adj_s = adj / adj.sum(axis=1).reshape((-1,1))

    return adj_s


def autocorr_cols(
        X:      np.array,
        lag:    int = 2,
    ):
    '''
    Compute the lag autocorrelation of every column of X at once. Equivalent to
    calling pd.Series(X[:, g]).autocorr(lag) for every column g (i.e., the Pearson
    correlation between the column and its lagged self).

    Parameters
    ----------
    X :     np.array
        Matrix (L x G) with the ordered observations along the rows
    lag :   int, optional
        Lag argument for autocorrelation

    Returns
    ----------
    ac :    np.array
        Autocorrelation per column (G), NaN where it is not defined
    '''

    X = np.asarray(X, dtype=float)
    lag = abs(lag)
    n = X.shape[0]

    # Pair each observation with its lagged self
    a = X[lag:]
    b = X[:n-lag]

    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)

    # Pearson correlation, NaN for constant dynamics (as in pandas)
    with np.errstate(divide='ignore', invalid='ignore'):
        ac = (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))

    return np.clip(ac, -1, 1)


def shift_autocorr(
        gene_c:     np.array,
        gene_s:     np.array,
        shift:      int = 40,
        lag:        int = 2,
    ):
    '''
    Compute the autocorrelation of the aggregated gene dynamics of a random walk and a seed,
    for every shift of the random walk relative to the seed in range(-shift, shift).

    Parameters
    ----------
    gene_c :    np.array
        Gene dynamics along the random walk to be aligned
    gene_s :    np.array
        Gene dynamics along the seed
    shift :     int, optional
        Integer indicating the shift range with which two random walks can be aligned
    lag :       int, optional
        Lag argument for autocorrelation

    Returns
    ----------
    ac :        np.array
        Autocorrelation per shift (2 * shift)
    '''

    upper_c = len(gene_c)
    upper_s = len(gene_s)
    shifts = np.arange(-shift, shift)
    gene_cs = np.concat((gene_c, gene_s))

    # Positions of the random walk (per shift) and seed cells in the aggregated dynamics (2 * shift x L)
    pt_c = np.arange(0, upper_c).reshape((1,-1)) + shifts.reshape((-1,1))
    pt_s = np.broadcast_to(np.arange(0, upper_s), (len(shifts), upper_s))

    # Order the aggregated dynamics for every shift. Note: ties between walk and seed
    # positions are ordered by numpy's default (unstable) argsort, as in the original implementation
    order = np.concat((pt_c, pt_s), axis=1).argsort(axis=1)
    agg = gene_cs[order]

    return autocorr_cols(agg.T, lag)


def filter_cycles(
        walk:      list,
    ):
    '''
    Remove cycling segments from the random walk sequence. Because it is likely that
    within a cycle multiple cells get revisited, the distance between revisits is considered.
    Larger cycles are then removed first, which should be a more efficient approach.

    Parameters
    ----------
    walk : list
        List of cell indices visited during the random walks
    '''

    # Get the cell indices that appear twice or more often in random walk
    u, c = np.unique(walk, return_counts = True)
    u = u[c>=2]

    # Initialize list to store distance between revisits (i.e., cycle length)
    dist = []

    # For each revisited cell, infer the number of cells visited between revisits
    for cell in u:
        p1 = np.where(walk == cell)[0][0]
        p2 = np.where(walk == cell)[0][-1]
        dist.append(p2 - p1)
    
    # Sort revisited cell indices based on revisit distance
    cyc = u[np.array(dist).argsort()[::-1]]

    # Iterate over revisited cells and remove cycling sections from random walk
    for c in cyc:
        try:
            p1, p2 = np.where(walk == c)[0]
            walk = walk[:p1] + walk[p2:]
        except:
            continue

    return walk


def select_seed(
        seeds:      dict,
        gene_id:    int,
        best:       bool = True,
        seeds_sel:  list | None = None,
    ):
    '''
    Select a seed (random walk) given the seeds nested dictionary and the gene. 

    Parameters
    ----------
    seeds :     dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    gene_id :   int
        Integer indicator of gene ID (column index)
    best :      bool, optional
        Boolean indicating whether the best random walk should be taken as seed
    seeds_sel : list, optional
        List of seed keys that have already been selected for alignment

    Returns
    ---------
    rws :       list
        Cell index array of random walk used as seed to align gene dynamics
    seed :      set
        Key of selected seed
    '''
    
    if best:
        # Get seed with most captured smooth dynamics
        subs = seeds[gene_id]
        nsd = [key[0] for key in subs.keys()]
        max_loc = np.where(nsd == np.max(nsd))[0]
        if max_loc.shape[0] > 1:
            # If multiple found, select one of the longest
            lens = [key[1] for key in subs.keys()]
            seed = list(subs.keys())[np.where(lens == np.max(lens))[0][0]]
            rws = seeds[gene_id][seed]
        else:
            seed = list(subs.keys())[max_loc[0]]
            rws = seeds[gene_id][seed]        
    else:
        # Select a seed that has not been used for alignment so far
        subs = seeds[gene_id]
        not_selec = list(set(subs.keys()).difference(seeds_sel))
        seed = not_selec[0]
        rws = seeds[gene_id][seed]        

    return rws, seed


def compare_seeds(
        seeds:      dict,
        al_seeds:   dict,
        cand_s:     list,
        gene_id:    int,
        expr:       np.array,
        nsd_seed:   int,
        len_seed:   int,
        seed_upd:   list,
        shift:      int = 40,
        lag:        int = 2,
        thres_ac2:  float = 0.7,
    ):
    '''
    Compare seed to existing seeds, if seed can be aligned, an existing seed is selected,
    else seed is added to dictionary and the best seed is selected as initial seed for alignment.

    Parameters
    ----------
    seeds :     dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    al_seeds :  dict
        Nested dictionary storing seed ID with ordered cell index array used for pseudotemporal ordering
    cand_s :    list
        List of cell indices of random walk selected as candidate seed
    gene_id :   int
        Integer indicator of gene ID (column index)
    expr :      np.array
        Gene expression matrix (cells x genes)
    nsd_seed :  int
        Number of smooth gene dynamics captured in candidate seed
    len_seed :  int
        Length of candidate seed (number of cells visited in random walk)
    seed_upd :  list
        Nested list storing the pairs of previous seeds with the seeds they were replaced by
    shift :     int, optional
        Integer indicating the shift range with which two random walks can be aligned
    lag :       int, optional
        Lag argument for autocorrelation
    thres_ac2 : float, optional
        Threshold for autocorrelation of aggregated gene dynamics from alignment

    Returns
    ----------
    seeds :     dict
        Updated seeds dictionary
    selec_seed: list
        List of cell indices visited in random walk selected as seed
    seed_key :  set
        Key ID of seed
    '''

    not_aligned = True
    i_aligned = None

    # Obtain nested list of current seeds
    cur_seeds = list(seeds[gene_id].values())

    # Obtain gene dynamics of candidate seed
    gene_s = expr[cand_s, gene_id]

    for i in range(0, len(cur_seeds)):
        if not_aligned:

            # Get gene dynamics for existing seed
            gene_c = expr[cur_seeds[i], gene_id]

            # Align at possible shifts
            ac_shifts = shift_autocorr(gene_c, gene_s, shift, lag)
            for ac in ac_shifts:
                # Evaluate if autocorrelation is higher than threshold
                if ac > thres_ac2:
                    # Just important if they can align - if they do, alignment can be fully terminated
                    i_aligned = i
                    not_aligned = False
        else:
            break
    
    if not_aligned:
        # Add new seed to the dictionary and select a seed from there
        random_id = np.random.randn(1)[0]
        seeds[gene_id][nsd_seed, len_seed, random_id] = cand_s
        al_seeds[gene_id][nsd_seed, len_seed, random_id] = cand_s
        selec_seed, seed_key = select_seed(seeds, gene_id)
    else:
        # Compare the candidate seed to the seed against which it was aligned
        selec_key = list(seeds[gene_id].keys())[i_aligned]
        if selec_key[0] >= nsd_seed and selec_key[1] >= len_seed:
            seed_key = selec_key
            selec_seed = seeds[gene_id][selec_key]
        else:
            random_id = np.random.randn(1)[0]
            seed_key = (nsd_seed, len_seed, random_id)
            selec_seed = cand_s

            # Update seeds dictionary
            seeds[gene_id][seed_key] = cand_s
            al_seeds[gene_id][seed_key] = cand_s          
            seeds[gene_id].pop(selec_key)
            seed_upd.append([selec_key, [seed_key], gene_id])

    return seeds, selec_seed, seed_key


def align_dyn(
      wc:          list,
      expr:        np.array,
      walk:        list,
      gene_id:     int, 
      seed:        list,
      seed_key:    set,
      gw_ids:      dict,  
      align:       dict,
      shift:       int = 40,
      thres_ac2:   float = 0.7,
      lag:         int = 2,
    ):
    '''
    Align random walk-generated gene dynamics against seed optimally through shifts.

    Parameters
    ----------
    wc :        list
        List containing the walk IDs to be aligned
    expr :      np.array
        Gene expression matrix (cells x genes)
    walk :      list
        Nested list of cell indices visited during the random walks
    gene_id :   int
        Integer indicator of gene ID (column index)
    seed :      list
        List of random walk-generated cell indices used as seed for alignment
    seed_key :   set
        Key ID of seed
    gw_ids :    dict
        Dictionary storing the cell indices that should be updated with the gene ID of the smooth dynamics (reset every iteration)
    align :     dict
        Dictionary storing the seed ID, shift, gene ID, and cell indices of an alignment, this is used later for pseudotemporal ordering of cells
    shift :     int, optional
        Integer indicating the shift range with which two random walks can be aligned
    thres_ac2 : float, optional
        Threshold for autocorrelation of aggregated gene dynamics from alignment
    lag :       int, optional
        Lag argument for autocorrelation

    Returns
    ----------
    gw_ids :    dict
        Updated dictionary storing cell indices to be updated with corresponding gene ID
    align :     dict
        Updated dictionary with aligned cell indices with corresponding shift and gene ID
    '''

    # Check if gene_id already exists, if not add 
    if gene_id not in align.keys():
        align[gene_id] = dict()

    # Initialize gw_ids dict entry for current gene
    gw_ids[gene_id] = set()

    # Obtain seeds expression dynamics
    gene_s = expr[seed, gene_id]

    # Iterate through all random walks to be aligned
    for w in wc:
        max = 0
        max_i = -shift - 10

        gene_c = expr[walk[w], gene_id]

        # Align at possible shifts
        ac_shifts = shift_autocorr(gene_c, gene_s, shift, lag)
        for i, ac in zip(range(-shift, shift), ac_shifts):
            # Evaluate if autocorrelation is higher than threshold and current highest score
            if ac > max and ac > thres_ac2:
                max = ac
                max_i = i

                # Store walk ID for transition matrix updating  
                gw_ids[gene_id].add(w)
        
        # Check if dynamics were aligned, if so, store alignment
        if max_i > -shift:
            if seed_key not in align[gene_id].keys():
                align[gene_id][seed_key] = []
                align[gene_id][seed_key].append([max_i, walk[w]])
            else:
                align[gene_id][seed_key].append([max_i, walk[w]])

    return gw_ids, align


def filter_zero_expr(
        expr:       np.array,
        w:          list,
        g:          int,
        min_cells:  int = 10,
    ):
    '''
    Filter out the subsequences of zero expression that are at least min_cells long

    Parameters
    ----------
    expr :      np.array
        Gene expression matrix (cells x genes)
    w :         list
        List of cell indices visited during the random walk
    g :         int
        Integer indicator of gene ID (column index)
    min_cells : int, optional
        Minimum number of consecutive cells to have nonzero expression for updating edges
    
    Returns
    ----------
    w :         list
        List of cell indices visited during random walk with zero segments set to NaN
    '''
    
    # Initialize the list to store cell indices part of long zero expression regions
    zero_id = list()

    # Get binary representation of gene dynamics for walk
    expr_bin = np.sign(expr[w, g])

    # Get lower bound value to give unique, positive IDs to zero entries
    # these IDs correspond to their index (location)
    max_id = -1*(len(w)+2)

    # Get list with values to use for grouping
    it = list(range(0,len(w))) + (expr_bin * max_id)
    
    # Group cells by expression sign, due to ID zero entries have a value > 0
    gr = groupby(it, key = lambda x: x >=0)
    sublists = [list(group) for key, group in gr if key]
    
    # Filter sublists on length
    [zero_id.append(i) for i in sublists if len(i) >= min_cells]

    # Unlist nested list with IDs of cells part of long zero expression regions
    walk_idz = list(chain(*zero_id))

    # Using unique ID, set cell IDs part of long zero expression regions to NaN
    w = np.array(w, dtype = float)
    w[list(map(int, walk_idz))] = np.nan

    return w


def get_transitions(
        walk_idg:       list,
        walks:          list,
        gene_id:        int,
        nbr:            np.array,
        expr:           np.array,
        min_cells:      int = 10,
    ):
    '''
    Get transitions from list of visited cell indices

    Parameters
    ----------
    walk_idg :      list
        Indices of random walks for which smooth dynamics were found of gene g
    walks :         list
        Nested list of cell indices visited during the random walks
    g :             int
        Integer indicator of gene ID (column index)
    nbr :           np.array
        Indices of the neighbors of each cell (N x k)
    expr :          np.array
        Gene expression matrix (cells x genes)
    min_cells :     int, optional
        Minimum number of consecutive cells to have nonzero expression for updating edges

    Returns
    ----------
    transitions :   np.array
        Sorted, unique flat indices (row * k + neighbor position) of the transitions in the
        N x k transition matrix that should be updated
    '''

    # Filter random walks to remove long zero expression regions
    walk_fil = [filter_zero_expr(expr, walks[w], gene_id, min_cells) for w in walk_idg]

    tr_idx = [[],[]]

    # Iterate over random walks
    for w in walk_fil:
        row_ind = w[0:-1]
        col_ind = w[1:]

        tr_idx[0].extend(row_ind)
        tr_idx[1].extend(col_ind)

    # Filter out transitions part of long zero expression regions
    tr_drop = np.union1d(np.where(np.isnan(tr_idx[0])), np.where(np.isnan(tr_idx[1])))
    row_upd = np.delete(np.array(tr_idx[0]), tr_drop)
    col_upd = np.delete(np.array(tr_idx[1]), tr_drop)

    row_upd = row_upd.astype(int)
    col_upd = col_upd.astype(int)

    # Locate each transition among the neighbors of its origin cell
    hit = nbr[row_upd] == col_upd.reshape((-1,1))
    is_edge = hit.any(axis=1)

    # Encode transitions as flat indices into the N x k transition matrix
    transitions = np.unique(row_upd[is_edge] * nbr.shape[1] + hit[is_edge].argmax(axis=1))

    return transitions


# ─────────────────────────────────────────────────────────────
#   Main functions
# ─────────────────────────────────────────────────────────────

def adj_constr(
        data:           AnnData,
        start_cell:     list,
        reduced:        pd.DataFrame | Literal['UMAP', 'diffusion', 'ICA'] = 'UMAP',
        metric:         str = 'euclidean',
        n_comp_emb:     int = 5,
        nn_adj:         int = 15,
        nn_emb:         int = 30,
                
    ):
    '''
    Compute biased adjacency matrix using shortest-path distance 
    to encourage graph traversal along pseudotime.

    Parameters
    ----------
    data :           AnnData
        Input data for which to find smooth gene dynamics
    start_cell :    list
        List of user-defined starting cells (most pluripotent cells in the population)
    reduced :       pd.DataFrame | string,
        Coordinates of data in embedded space, or string indicating dimensionality reduction that should be used
    metric :        str, optional
        Metric to use for distance computation to construct UMAP
    n_comp_emb :    int, optional
        Number of components for diffusion map
    nn_adj :        int, optional
        Number of neighbors for graph
    nn_emb :        int, optional
        Number of neighbors for diffusion map / scanpy neighbors (UMAP)

    Returns
    ----------
    nbr :   np.array
        Indices of the neighbors of each cell, sorted by cell index (N x k)
    adj_w : np.array
        Shortest-path distance biased transition probabilities from each cell to the
        neighbors in nbr (N x k)
    '''

    if type(reduced) == str:
        if reduced == 'UMAP':
            if 'X_pca' not in data.obsm:
                sc.pp.pca(data)
                sc.pp.neighbors(data, nn_emb, metric=metric)
            elif 'connectivities' not in data.obsp:
                sc.pp.neighbors(data, metric=metric)
            
            # Get UMAP and construct graph from embedding
            sc.tl.umap(data, n_components=n_comp_emb, key_added='DR_umap')
            X_UMAP = data.obsm['DR_umap']

            nbrs = NearestNeighbors(n_neighbors=nn_adj, metric = 'euclidean', n_jobs=-1).fit(X_UMAP)
            adj = nbrs.kneighbors_graph(mode='distance')

        elif reduced == 'diffusion':
            # Perform PCA followed by diffusion
            if 'X_pca' not in data.obsm:
                sc.pp.pca(data)
            
            palantir.utils.run_diffusion_maps(data, n_components=n_comp_emb, knn=nn_emb)
            palantir.utils.determine_multiscale_space(data)

            # Getting the graph from the diffusion map
            eigvec_key = "DM_EigenVectors_multiscaled"
            ms_data = pd.DataFrame(data.obsm[eigvec_key], index = data.obs_names)

            nbrs = NearestNeighbors(n_neighbors=nn_adj, metric = 'euclidean', n_jobs=-1).fit(ms_data)
            adj = nbrs.kneighbors_graph(mode='distance')

        elif reduced == 'ICA':
            # Perform ICA and get graph from embedding
            ica = FastICA(n_components=n_comp_emb)
            data = data.to_df()
            ica_data = ica.fit_transform(data)

            nbrs = NearestNeighbors(n_neighbors=nn_adj, metric = 'euclidean', n_jobs=-1).fit(ica_data)
            adj = nbrs.kneighbors_graph(mode='distance')
        else:
            raise NameError(f"Dimensionality reduction {reduced} not supported.")
    else:
        nbrs = NearestNeighbors(n_neighbors=nn_adj, metric = 'euclidean', n_jobs=-1).fit(reduced)
        adj = nbrs.kneighbors_graph(mode='distance')

        # Make sure graph is connected
        # adj = palantir.core._connect_graph(adj, pd.DataFrame(reduced, index = data.obs_names), start_cell[0])

    # Computing shortest path distances from user-defined starting cell(s)
    sps = np.zeros((adj.shape[0],len(start_cell)))

    for i, start in enumerate(start_cell):
        sp = csgraph.dijkstra(adj, False, start)
        sps[:,i] = sp

    # Bias adjacency matrix
    #   1. Set zero values to NaN so these are not taken along for the average (zero is only for start-cells; a distance of a cell to itself is zero)
    sps[np.where(sps==0)] = np.nan

    #   2. Compute the mean of shortest path distances
    av_sp = np.nanmean(sps, 1)

    #   3. Using the mean shortest-path distance, bias the adjacency matrix
    #   3a. Fill a N x k matrix with the cell's neighbors shortest path distance (mtx_1)
    #       and subtract that cell's shortest path distance (mtx_2)
    adj_bin = adj.sign()
    ind = adj_bin.nonzero()

    N = av_sp.shape[0]
    knn = nn_adj 
    
    mtx_1 = av_sp[ind[1]].reshape((N, knn))
    mtx_2 = av_sp.reshape((-1,1)).repeat(knn, axis=1)
    adj_sp = mtx_1 - mtx_2 
    
    #   3b. Compute standard deviation over rows and divide
    adj_b = adj_sp / np.std(adj_sp, axis=1).reshape((-1,1))

    #   3c. Softmax
    adj_s = np.exp(adj_b)
    x_sum = np.sum(adj_s, axis=1).reshape((-1,1))
    adj_s = adj_s / x_sum

    #   4. Store as neighbor list (N x k) instead of a dense N x N matrix. Neighbors are
    #      ordered by cell index, as in the rows of a dense adjacency matrix, so random
    #      walks draw the same neighbor as they would from the dense matrix
    nbr = ind[1].reshape((N, knn)).astype(np.int64)
    order = np.argsort(nbr, axis=1, kind='stable')
    nbr = np.take_along_axis(nbr, order, axis=1)
    adj_w = np.take_along_axis(adj_s, order, axis=1)

    return nbr, adj_w

   
def walk_step(
        cell:       int,
        nbr:        np.array,
        adj_1:      np.array,
    ):
    '''
    Draw the next cell of a random walk from the neighbors of the current cell.

    Parameters
    ----------
    cell :      int
        Index of current cell
    nbr :       np.array
        Indices of the neighbors of each cell (N x k)
    adj_1 :     np.array
        Transition probabilities from each cell to its neighbors (N x k)

    Returns
    ----------
    next_cell : int
        Index of next cell
    '''

    p = adj_1[cell,:]
    next_cell = nbr[cell, np.where(p == np.random.choice(p, None, True, p))[0][0]]

    return next_cell


def random_walk(
        start_idx:  int,
        nbr:        np.array,
        adj_1:      np.array,
        n_iter:     int = 50,
        max_steps:  int = 250,
        thres_rev:  int = 1,
        ):
    '''
    Perform random walk on weighted graph.

    Parameters
    ----------
    start_idx : int
        Index of cell from which to initate the random walks
    nbr :       np.array
        Indices of the neighbors of each cell (N x k)
    adj_1 :     np.array
        Transition probabilities from each cell to its neighbors (N x k), weighted based on
        pseudotime difference between cell and its neighbors
    n_iter :    int
        Number of random walks to perform per iteration
    max_steps : int
        Max number of cells to visit during random walk
    thres_rev : int
        Maximum number of times a cell can be revisited within a single random walk

    Returns
    ----------
    walk:       list
        Nested list of cell indices visted during the random walks
    '''
    
    walk = []
    for j in range(0,n_iter):
        # Initiate random walk from starting cell
         walk.append([start_idx])
         for i in range(0, max_steps):
            if i == 0:
                 next_cell = walk_step(start_idx, nbr, adj_1)
                 cur_cell = next_cell
                 walk[j].append(cur_cell)
            else:
                try:
                    next_cell = walk_step(cur_cell, nbr, adj_1)
                    
                    # Check if cell has already been visited thres_rev times 
                    if len(np.where(walk[j] == next_cell)[0]) > thres_rev:
                        break
                    else:
                        cur_cell = next_cell
                        walk[j].append(cur_cell)
                except:
                    break

    return walk


def autocor(
        expr :  np.array,
        w :     list,
        lag:    int = 2,
    ):
    '''
    Compute autocorrelation of gene dynamics along random walk.

    Parameters
    ----------
    expr :      np.array
        Gene expression matrix (cells x genes)
    walk :      list
        List of cell indices visited during the random walks
    lag :       int
        Lag argument for autocorrelation

    Returns
    ----------
    ac_w :      np.array
        Autocorrelation for each gene along the random walk (G)
    '''

    # Compute autocorrelation for all genes at once
    ac_w = autocorr_cols(expr[w], lag)

    return ac_w


def rw_alignment(
        ac_w:       np.array,
        expr:       np.array, 
        walks:      list,
        seeds:      dict,
        al_seeds:   dict,
        seed_upd:   list,
        align:      dict,
        thres_ac1:  float = 0.8,
        thres_ac2:  float = 0.7,
        thres_rw1:  int = 5,
        thres_rw2:  int = 2, 
        thres_de:   int = 10,
        shift:      int = 40,
        lag:        int = 2,
        fix_new_seeds: bool = False,
    ):
    '''
    Align random walks to seed. Doing this gives some confidence about the observed
    smooth dynamics. In addition, through alignment a pseudo-temporal ordering of the
    cells is obtained. 

    Parameters
    ----------
    ac_w :      list
        Nested list of autocorrelation for each gene per random walk (W x G)
    expr :      np.array
        Gene expression matrix (cells x genes)
    walks :     list
        Nested list of cell indices visited during the random walks
    seeds :     dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    al_seeds :  dict
        Nested dictionary storing seed ID with ordered cell index array used for pseudotemporal ordering
    seed_upd :  list
        Nested list storing the pairs of previous seeds with the seeds they were replaced by
    align :     dict
        Dictionary storing the seed ID, shift, gene ID, and cell indices of an alignment, this is used later for pseudotemporal ordering of cells
    thres_ac1 :  float, optional
        Threshold for autocorrelation of gene dynamics
    thres_ac2 :     float, optional
        Threshold for autocorrelation of aggregated gene dynamics from alignment
    thres_rw1 : int, optional
        Minimum number of random walks with smooth dynamics for gene to be considered for alignment
    thres_rw2 : int, optional
        Minimum number of smooth gene dynamics for random walk to be included in alignment
    thres_de :   int, optional
        Threshold number of cells with nonzero expression for smooth gene dynamic to be aligned
    shift :     int, optional
        Integer indicating the shift range with which two random walks can be aligned
    lag :       int, optional
        Lag argument for autocorrelation
    fix_new_seeds : bool, optional
        Accept a new seed for walks not aligned to existing seeds when more than thres_rw1 walks align
        to it (the rule described in the paper). False keeps the original check, which compares the
        number of genes in the alignment (always 1) to thres_rw2 and so never accepts a new seed

    Returns
    ----------
    gw_ids :    dict
        Dictionary storing cell indices to be updated with corresponding gene ID
    align :     dict
        Updated dictionary storing alignment information
    '''

    # Filter for gene dynamics with high autocorrelation
    walk_idx, gene_idx = np.where(ac_w > thres_ac1)

    # Find genes with smooth dynamics across random walks (u = unique, c = count)
    #   1. Get all unique gene indices and their count
    u, c = np.unique(gene_idx, return_counts=True)
    #   2. Obtain gene indices for genes with at least thres_rw smooth random walks
    gene_thres = u[c >= thres_rw1]

    # Get the number of smooth genes per random walk and their ID
    u, c = np.unique(walk_idx, return_counts=True)
    # Filter for random walks that capture at smooth gene dynamics for at least two genes
    #   1. Get all walk IDS
    walks_thres = u[c >= thres_rw2]
    #   2. Get the number of smooth gene dynamics found for these random walks
    walks_size = c[c >= thres_rw2]

    # Initialize dictionary to store the walk ids (for updating)
    gw_ids = dict()

    for gene_id in gene_thres:
        # Get walks capturing smooth dynamics for the current gene
        walk_ids = walk_idx[np.where(gene_idx == gene_id)]

        # Keep only walks that passed earlier thresholds
        walks_fil = np.intersect1d(walk_ids, walks_thres)

        # Filter random walks once more for dynamic expression
        walks_fil = [w for w in walks_fil if np.sign(expr[walks[w], gene_id]).sum() > thres_de]
        walks_fil = np.array(walks_fil)
        wc = walks_fil

        # Ensure that after filtering at least 2 random walks are left
        if len(walks_fil) < thres_rw1:
            continue
        else:
            # Get indices of random walks that passed filters
            idx_fil = [np.where(walks_thres == w)[0][0] for w in walks_fil]

            seed = walks_fil[np.where(walks_size[idx_fil] == walks_size[idx_fil].max())[0]]

            # From seed candidates pick longest random walk
            if seed.shape[0] > 1:
                len_w = [len(walks[s]) for s in seed]
                seed = seed[np.where(len_w == np.max(len_w))][0]
            else:
                seed = seed[0]

            nsd_seed = walks_size[idx_fil].max()     
            len_seed = len(walks[seed])

            # Compare to existing seeds
            if gene_id in seeds.keys():
                seeds, seed, seed_key = compare_seeds(seeds, al_seeds, walks[seed], gene_id, expr, nsd_seed, len_seed, seed_upd, shift, lag, thres_ac2)
            else:
                random_id =  np.random.randn(1)[0]
                seed_key = (nsd_seed, len_seed, random_id)
                seeds[gene_id] = {seed_key : walks[seed]}
                al_seeds[gene_id] = {seed_key : walks[seed]}
                wc = np.delete(wc, np.where(wc == seed))
                seed = walks[seed]

            gw_ids, align = align_dyn(wc, expr, walks, gene_id, seed, seed_key, gw_ids, align, shift, thres_ac2, lag)

            # Check if any walks were not aligned
            not_align = np.setdiff1d(wc, list(gw_ids[gene_id]))

            # Get number of possible seeds
            avail_seeds = len(seeds[gene_id]) - 1

            while len(not_align) >= thres_rw1 and avail_seeds >= 1:
                # Select a new seed
                seeds_sel = [seed_key]
                seed, seed_key = select_seed(seeds, gene_id, False, seeds_sel)
                seeds_sel.append(seed_key)
                
                # Align to new seed 
                gw_ids_ad = dict()
                gw_ids_ad, align = align_dyn(not_align, expr, walks, gene_id, seed, seed_key, gw_ids_ad, align, shift, thres_ac2, lag)
                
                # Append newly aligned walk IDs to object
                gw_ids[gene_id].update(gw_ids_ad[gene_id])

                # Get (remaining) walks that were not aligned
                not_align = np.setdiff1d(wc, list(gw_ids[gene_id]))

                # Update number of available seeds 
                avail_seeds -= 1

            if len(not_align) > thres_rw1:
                # Get indices of random walks that were not aligned
                idx_nal = [np.where(walks_thres == w)[0][0] for w in not_align]

                # Select a potential new seed
                new_seed = not_align[np.where(walks_size[idx_nal] == walks_size[idx_nal].max())[0]]
                if new_seed.shape[0] > 1:
                    len_w = [len(walks[s]) for s in new_seed]
                    new_seed = new_seed[np.where(len_w == np.max(len_w))][0]
                else:
                    new_seed = new_seed[0]
                
                nsd_seed = walks_size[idx_nal].max()     
                len_seed = len(walks[new_seed])
                random_id =  np.random.randn(1)[0]

                seed_key = (nsd_seed, len_seed, random_id)

                # Create a mock-align dictionary
                align_nal = dict()
                gw_ids_nal = dict()

                seed = walks[new_seed]

                # Align mock (with the fix, the new seed is not aligned to itself, as for the first seed)
                if fix_new_seeds:
                    not_align = np.delete(not_align, np.where(not_align == new_seed))
                gw_ids_nal, align_nal = align_dyn(not_align, expr, walks, gene_id, seed, seed_key, gw_ids_nal, align_nal, shift, thres_ac2, lag)

                if fix_new_seeds:
                    accept = len(align_nal[gene_id].get(seed_key, [])) > thres_rw1
                else:
                    accept = len(align_nal.values()) > thres_rw2

                if accept:
                    gw_ids[gene_id].update(gw_ids_nal[gene_id])
                    align[gene_id].update(align_nal[gene_id])
                    al_seeds[gene_id][seed_key] = seed
                    if fix_new_seeds:
                        # Store the seed for alignment in subsequent passes
                        seeds[gene_id][seed_key] = seed

    return gw_ids, align, seeds, al_seeds, seed_upd      


def edge_update(
        gw_ids:     dict,
        walks:      list,
        expr:       np.array,
        nbr:        np.array,
        adj_upd:    np.array,
        updated_t:  dict,
        alpha:      float = 0.05,
        min_cells:  int = 10,
    ):
    '''
    Update edge weights given cluster confidence

    Parameters
    ----------
    gw_ids :    dict
        Dictionary storing cell indices to be updated with corresponding gene ID
    walks :     list
        Nested list of cell indices visited during the random walks
    expr :      np.array
        Gene expression matrix (cells x genes)
    nbr :       np.array
        Indices of the neighbors of each cell (N x k)
    adj_upd :   np.array
        Biased transition probabilities to update (N x k)
    updated_t : dict
        Dictionary mapping gene ID to the flat indices of the transitions already updated for this gene
    alpha :     float, optional
        Value to update edge weight with
    min_cells :     int, optional
        Minimum number of consecutive cells to have nonzero expression for updating edges

    Returns
    ----------
    adj_s :     np.array
        Updated transition probabilities (N x k)
    updated_t : dict
        Updated dictionary of transitions updated per gene
    '''

    # Number of genes for which each transition is updated
    upd = np.zeros(adj_upd.size)

    for g in gw_ids.keys():
        walk_idg = list(gw_ids[g])

        # Find transitions that have not yet been updated for this gene
        transitions = get_transitions(walk_idg, walks, g, nbr, expr, min_cells)
        updated_g = updated_t.get(g, np.array([], dtype=np.int64))
        transitions_new = np.setdiff1d(transitions, updated_g, assume_unique=True)
        upd[transitions_new] += 1

        # Update transition matrix
        updated_t[g] = np.union1d(updated_g, transitions_new)

    # Let update magnitude depend on number of smooth dynamics the transition was part of
    upd_w = upd.reshape(adj_upd.shape) * alpha
    upd_w += np.sign(upd_w)
    upd_w[np.where(upd_w == 0)] = 1

    adj_upd = adj_upd * upd_w

    # Re-scale adjacency matrix so that edge weights represent transition probabilities
    adj_new = scale(adj_upd)

    return adj_new, updated_t


def run_moirai(
        ad:             AnnData,
        start_cell:     list,
        normalize:      bool,
        log_transform:  bool,
        n_comp_emb:     int = 5,
        n_top_genes:    int = 1500,
        highly_var:     bool = True,
        reduced:        pd.DataFrame | Literal['UMAP', 'diffusion', 'ICA'] = 'UMAP',
        metric:         str = 'euclidean',
        nn_adj:         int = 15,
        nn_emb:         int = 30,
        n_passes:       int = 10,
        n_iter:         int = 50,
        max_steps:      int = 250,
        thres_wl:       int = 15,
        thres_rev:      int = 1,
        thres_ac1:      float = 0.8,
        thres_ac2:      float = 0.7,
        thres_rw1:      int = 5,
        thres_rw2:      int = 2,
        thres_de:       int = 10,
        shift:          int = 40,
        lag:            int = 2,
        alpha:          float = 0.1,
        min_cells:      int = 10,
        n_jobs:         int = -1,
        fix_new_seeds:  bool = False,
    ):
    '''
    Given input AnnData:
        1. Construct a kNN graph from reduced space
        2. Perform random walks on this graph
        3. Given the random walks:

            a. Find smooth gene dynamics
            b. Align random walks based on smooth gene dynamics 
            c. Update edge weights to increasingly bias random walks towards smooth gene dynamics
    
    Parameters
    ----------
    ad :            AnnData
        Input data for which to find smooth gene dynamics
    start_cell :    list
        Indices of starting cell population
    normalize :     bool
        True if data should be normalized
    log_transform : bool
        True if data should be log-transformed 
    n_comp_emb :    int, optional
        Number of components for diffusion map 
    n_top_genes :   int, optional
        Number of highly variable genes to consider for smooth gene dynamics
    highly_var :    bool, optional
        True if smooth dynamics are only considered for highly variable genes
    reduced :       pd.DataFrame | string,
        Coordinates of data in embedded space, or string indicating dimensionality reduction that should be used
    metric :        str, optional
        Metric to use for distance computation to construct UMAP
    nn_adj :        int, optional
        Number of neighbors for graph
    nn_emb :        int, optional
        Number of neighbors for diffusion map / scanpy neighbors (UMAP)
    n_passes :      int, optional
        Number of updates for adjacency graph
    n_iter :        int, optional
        Number of random walks to perform per iteration
    max_steps :     int, optional
        Max number of cells to visit during random walk
    thres_wl :      int, optional
        Minimum length of random walk
    thres_rev :     int, optional
        Maximum number of times a cell can be revisited within a single random walk
    thres_ac1 :      float, optional
        Threshold for autocorrelation of gene dynamics
    thres_ac2 :     float, optional
        Threshold for autocorrelation of aggregated gene dynamics from alignment
    thres_rw1 :     int, optional
        Minimum number of random walks with smooth dynamics for gene to be considered for alignment
    thres_rw2 :     int, optional
        Minimum number of smooth gene dynamics for random walk to be included in alignment
    thres_de :   int, optional
        Threshold number of cells with nonzero expression for smooth gene dynamic to be aligned
    shift :         int, optional
        Integer indicating the shift range with which two random walks can be aligned
    lag :           int, optional
        Lag argument for autocorrelation
    alpha :         float, optional
        Value to update edge weight with 
    min_cells :     int, optional
        Minimum number of consecutive cells to have nonzero expression for updating edges
    n_jobs :        int, optional
        Number of parallel jobs for the random walks (-1 uses all available cores)
    fix_new_seeds : bool, optional
        Accept new seeds for walks not aligned to existing seeds as described in the paper (see rw_alignment);
        False reproduces the original implementation, which never accepts them

    Returns
    ----------
    adj_upd :       scipy.sparse.csr_matrix
        Updated adjacency matrix (N x N, with k nonzero entries per row)
    align :         dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    al_seeds :      dict
        Nested dictionary storing seed ID with ordered cell index array used for pseudotemporal ordering
    seeds :         dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    seed_upd :      list
        Nested list storing the pairs of previous seeds with the seeds they were replaced by
    '''
    
    # Initialize dictionaries to store seeds
    seeds = dict()
    al_seeds = dict()

    # Initialize list to store mapping between a previous seed and its replacement
    seed_upd = list()

    # Initialize dictionary to store pseudotemporal ordering of cells
    align = dict()

    # Data pre-processing
    if normalize:
        sc.pp.normalize_total(ad)
    if log_transform:
        palantir.preprocess.log_transform(ad)
    
    # Get gene expression matrix (only densify the genes that are used)
    if highly_var:
        sc.pp.highly_variable_genes(ad, n_top_genes=n_top_genes, flavor="cell_ranger")
        genes = np.where(ad.var['highly_variable'] == True)[0]
    else:
        genes = np.arange(ad.shape[1])

    expr = ad[:, genes].to_df().to_numpy()

    # Initialize dictionary to store updated transitions per gene
    N = ad.shape[0]
    updated_t = dict()

    # Adjacency matrix to update (neighbor list, N x k)
    nbr, adj_upd = adj_constr(ad, start_cell, reduced, metric, n_comp_emb, nn_adj, nn_emb)

    for p in tqdm(range(0, n_passes)):
        # Per pass:
        #   1a. Perform random walk
        p_walk = Parallel(n_jobs=n_jobs)(delayed(random_walk)(s, nbr, adj_upd, n_iter, max_steps, thres_rev) for s in start_cell)
        #   1b. Unlist nested list of random walks
        p_walk = list(chain(*p_walk))
        #   1c. Filter for random walks of at least thres_wl cells
        p_walk = [w for w in p_walk if len(w) > thres_wl]
        #   1d. Filter out cycles from random walks
        p_walk = [filter_cycles(w) for w in p_walk]
        #   1e. Final filter to remove short random walks
        p_walk = [w for w in p_walk if len(w) > thres_wl]

        #   2. Compute autocorrelation for each gene-walk combination
        p_ac = [autocor(expr, w, lag) for w in p_walk]
        p_ac = np.array(p_ac)

        #   3. Align smooth gene dynamics of two random walks
        p_gwids, align, seeds, al_seeds, seed_upd = rw_alignment(p_ac, expr, p_walk, seeds, al_seeds, seed_upd, align, thres_ac1, thres_ac2, thres_rw1, thres_rw2, thres_de, shift, lag, fix_new_seeds)

        #   4. Update edges
        adj_upd, updated_t = edge_update(p_gwids, p_walk, expr, nbr, adj_upd, updated_t, alpha, min_cells)

    # Return the updated adjacency matrix as sparse N x N matrix
    k = nbr.shape[1]
    adj_upd = csr_matrix((adj_upd.ravel(), nbr.ravel(), np.arange(0, N * k + 1, k)), shape=(N, N))

    return adj_upd, align, al_seeds, seeds, seed_upd