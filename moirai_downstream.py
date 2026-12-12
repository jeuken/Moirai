# ─────────────────────────────────────────────────────────────
#   Imports
# ─────────────────────────────────────────────────────────────

import numpy as np
import random
from scipy.sparse import issparse, csr_matrix
from tqdm import tqdm
from itertools import combinations, product
from joblib import Parallel, delayed
from difflib import SequenceMatcher
from collections import ChainMap, Counter

# ─────────────────────────────────────────────────────────────
#   Helper functions
# ─────────────────────────────────────────────────────────────

def filter_seeds(
        align:      dict,
        al_seeds:   dict,
        seeds:      dict,
        thres_al:   int = 5,
    ):
    '''
    Filter dictionaries for alignments with minimum number of random walks

    Parameters
    ----------
    align :     dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    al_seeds :  dict
        
    seeds :     dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    thres_al :  int, optional
        Minimum number of random walks aligned to seed

    Returns
    ----------
    align :     dict
        Updated align dictionary
    seeds :     dict
        Updated seeds dictionary
    al_seeds :  dict
        Updated seeds dictionary
    max_n :     int
        Maximum number of random walks aligned to any seed (nrow for seed-wise alignment matrix)
    '''

    max_n = 0 
    # Iterate over genes in dictionary
    for k1 in al_seeds.copy():
        # Iterate over seeds in dictionary
        for k2 in al_seeds[k1].copy():
            if k2 in align[k1].keys():
                # Get number of random walks
                n = len(align[k1][k2])

                if n < thres_al:
                    align[k1].pop(k2)
                    al_seeds[k1].pop(k2)
                    seeds[k1].pop(k2, None)
                elif n > max_n:
                    max_n = n

            else:
                al_seeds[k1].pop(k2)  
                seeds[k1].pop(k2, None)

        if len(align[k1]) < 1:
            align.pop(k1)
            al_seeds.pop(k1)
            seeds.pop(k1)
        
        elif len(seeds[k1]) < 1:
            align.pop(k1)
            al_seeds.pop(k1)
            seeds.pop(k1)

    return align, seeds, al_seeds, max_n


def pseut_helper(
        pseud:      np.array,
        cell:       int,
        pt_dict:    dict,
    ):
    '''
    Helper function to predict pseudotime as average position in alignment.

    Parameters
    ----------
    pseud :     np.array
        Array to store pseudotime prediction
    cell :      int
        Integer ID of cell
    pt_dict :   dict
        Dictionary mapping a cell ID to its positions in the total alignment
    '''
    
    if len(pt_dict[cell]) > 0:
        pseud[int(cell)] = np.mean(pt_dict[cell])

def std_helper(
        pseud:      np.array,
        cell:       int,
        pt_dict:    dict,
    ):
    '''
    Helper function to predict std over position in alignment.

    Parameters
    ----------
    pseud :     np.array
        Array to store pseudotime prediction
    cell :      int
        Integer ID of cell
    pt_dict :   dict
        Dictionary mapping a cell ID to its positions in the total alignment
    '''
    
    if len(pt_dict[cell]) > 0:
        pseud[int(cell)] = np.std(pt_dict[cell])


def knn_impute(
        pseud_norm:     np.array,
        adj:            np.array,
    ):
    '''
    Predict pseudotime of cells not included in final alignment based on kNN imputation.
    For this, all neighbors of the cells based on the adjacency matrix are used.

    Parameters
    ----------
    pseud_norm :    np.array
        Scaled pseudotime prediction of cells that were aligned [0,1]
    adj :           np.array | scipy.sparse matrix
        Biased adjacency matrix as returned by Moirai

    Returns
    ----------
    pseud_norm_imp: np.array
        Imputed, scaled pseudotime prediction [0,1]
    '''
    # Get indices of cells with no pseudotime prediction
    no_pseut = np.where(np.isnan(pseud_norm))[0]

    # Initialize array to store imputed pseudotime
    pseud_norm_imp = pseud_norm.copy()

    if issparse(adj):
        adj = csr_matrix(adj)

        for cell in no_pseut:
            # Neighbors are the columns with positive edge weight
            row = slice(adj.indptr[cell], adj.indptr[cell+1])
            neighbs = np.sort(adj.indices[row][adj.data[row] > 0])
            pseut_cell = np.nanmean(pseud_norm[neighbs])
            pseud_norm_imp[cell] = pseut_cell
    else:
        # Turn adjacency matrix into binary matrix
        adj = np.sign(adj)

        for cell in no_pseut:
            neighbs = np.where(adj[cell,:] == 1)
            pseut_cell = np.nanmean(pseud_norm[neighbs])
            pseud_norm_imp[cell] = pseut_cell

    return pseud_norm_imp

class AlignMatrix:
    '''
    Seed-wise alignment matrix (G x N x L: seeds x rows x columns), stored without padding. Row 0 of each
    seed is the seed walk, the following rows are the walks aligned to it; each row is stored as its first
    column and its cell indices. Equivalent to a dense matrix padded with -1, whose size is set by the seed
    with the most aligned walks and would mostly consist of padding.
    '''

    def __init__(
            self,
            nsed:   int,
            nrow:   int,
            ncol:   int,
        ):
        self.shape = (nsed, nrow + 1, ncol)
        self.rows = [[] for _ in range(nsed)]

    def add(
            self,
            i:      int,
            lower:  int,
            cells:  list,
        ):
        '''Append a row to seed i, starting at column lower.'''
        cells = np.asarray(cells, dtype=np.int64)
        if lower < 0 or lower + len(cells) > self.shape[2] or len(self.rows[i]) >= self.shape[1]:
            raise ValueError('row does not fit in the alignment matrix')
        self.rows[i].append((int(lower), cells))

    def row_sums(self):
        '''Sum of the cell indices per row (seeds x rows), 0 for empty rows.'''
        sums = np.zeros(self.shape[:2], dtype=np.int64)
        for i, rows in enumerate(self.rows):
            for j, (_, cells) in enumerate(rows):
                sums[i, j] = cells.sum()
        return sums

    def entries(
            self,
            i:      int,
        ):
        '''Cell indices and their columns for seed i, in row-major order.'''
        rows = self.rows[i]
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        cells = np.concatenate([c for _, c in rows])
        cols = np.concatenate([np.arange(lower, lower + len(c)) for lower, c in rows])
        return cells, cols

    def has_padding(
            self,
            i:      int,
        ):
        '''True if the dense matrix of seed i would contain empty entries.'''
        rows = self.rows[i]
        return len(rows) < self.shape[1] or any(lower != 0 or len(c) != self.shape[2] for lower, c in rows)


def get_pos(
        s:          tuple,
        i:          int,
        pt_dict:    dict,
        gw_al:      AlignMatrix,
        mapping:    dict,
    ):
    '''
    Retrieve positions of all cells in the gw_al matrix of a seed, in a single pass over the matrix.

    Parameters
    ----------
    s :         tuple
        Key of seed
    i :         int
        Integer index of seed
    pt_dict :   dict
        Dictionary mapping a cell ID to its positions in the total alignment
    gw_al :     AlignMatrix
        Seed-wise alignment matrix (G x N x L)
    mapping :   dict
        Dictionary of gene IDs whose alignment matrices could be aligned to that of other genes
    '''

    # Cell indices and positions of all entries, in row-major order
    cells, cols = gw_al.entries(i)

    # Group positions by cell (stable sort keeps the row-major order within each cell)
    order = np.argsort(cells, kind='stable')
    cells = cells[order]
    pos = cols[order] + int(mapping[s])
    u, first = np.unique(cells, return_index=True)
    pos = np.split(pos, first[1:])

    # Without padding, the original implementation (np.unique(...)[:-1] to drop NaN) skips the last cell
    if not gw_al.has_padding(i):
        u, pos = u[:-1], pos[:-1]

    for c, p in zip(u, pos):
        pt_dict[c].extend(p)

# ─────────────────────────────────────────────────────────────
#   Functions
# ─────────────────────────────────────────────────────────────

def genew_align(
        nrow:       int,
        shift:      int,
        max_steps:  int,
        align:      dict,
        al_seeds:   dict,
    ):
    '''
    Align the random walks to their seed and store the result in a 3D matrix

    Parameters
    ----------
    nrow :      int
        Number of rows in matrix which equals the maximum number of random walks over all genes
    shift :     int
        Integer indicating the shift range with which two random walks can be aligned
    max_steps : int
        Max number of cells to visit during random walk
    align :     dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    al_seeds :  dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    
    Returns
    ----------
    gw_al :     AlignMatrix
        Seed-wise alignment matrix (G x N x L), with G number of seeds, N rows for storing the random
        walks, and L columns which should equal 2 * shift + max_steps
    gm_id :     list
        List of gene-ID - seed-ID pair keys for locating the pairs of seeds to align
    '''

    ncol = max_steps + 2 * shift
    nsed = sum([len(align[g]) for g in align.keys()])

    gw_al = AlignMatrix(nsed, nrow, ncol)

    # Initialize list to store ID for seeds stored along third axis
    gm_id = []

    # Initialize index for storing the seedwise alignments along third axis
    gs = 0 

    for gene in align.keys():
        for se in align[gene].keys():

            # Enter seed as first row in matrix
            seed = al_seeds[gene][se]

            gw_al.add(gs, shift, seed)

            for j, w in enumerate(align[gene][se]):
                j+= 1

                # Get shift and walk array
                shift_w = w[0]
                walk = w[1]

                lower = shift + shift_w

                # Enter random walk at appropriate position relative to seed
                gw_al.add(gs, lower, walk)

            
            gm_id.append((gene, se))
            gs += 1
        
    return gw_al, gm_id


def get_exact_match(
       gw_al:   AlignMatrix,
       gm_id:   list,
       align:   dict, 
    ):
    '''
    Get matching between random walks of different genes based on exact matching (i.e., common random walks)

    Parameters
    ----------
    gw_al :     AlignMatrix
        Seed-wise alignment matrix (G x N x L)
    gm_id :     list
        List of gene-ID - seed-ID pair keys for locating the pairs of seeds to align
    align :     dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    
    Returns
    ----------
    ex_match :  dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the common random walks
    '''

    # Compute rowwise sums per seed
    sums = gw_al.row_sums()

    # Get unique counts 
    u, c = np.unique(sums, return_counts=True)

    # Filter for those that appear at least twice
    ws = u[c>1][1]

    # Initialize dictionary to store matches
    ex_match = dict()

    # Iterate over all (putative) common rows (i.e., random walks)
    for ws in u[c > 1]:
        # Skip zero sums, these rows arise from padding
        if ws == 0:
            continue
        else:
            # Get indices of matching row sums
            m_ind = np.where(sums == ws)
            combs_s = list(combinations(m_ind[0], r=2))
            combs_r = list(combinations(m_ind[1], r=2))

            for (s1, s2), (r1, r2) in zip(combs_s, combs_r):
                # Check that rows come from unique seeds
                if len(set((s1, s2))) == 2:
                    # Verify that rows are identical 
                    if align[gm_id[s1][0]][gm_id[s1][1]][r1-1][1] == align[gm_id[s2][0]][gm_id[s2][1]][r2-1][1]:
                        # Retrieve keys from gm_id (key = (gene, seed ID))
                        key1 = gm_id[s1]
                        key2 = gm_id[s2]

                        if (key1, key2) in ex_match.keys(): 
                            ex_match[key1, key2].append([r1-1, r2-1])
                            
                        else:
                            ex_match[key1, key2] = [[r1-1, r2-1]]    
                else:
                    continue

    return ex_match


def get_approx_match(
        m:              set,
        nm:             set,
        align:          dict,
        ax_match:       dict,
        found_match:    set,
        thres_ol:       int = 10,
    ):
    '''
    Get matching between random walks of different genes based on longest-subsequence overlap

    Parameters
    ----------
    align :         dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    not_aligned :   list
        List of seed IDs that were not aligned based on common random walks
    mapped :        list
        List of seed IDs that were aligned based on common random walks
    thres_ol :      int, optional
        Threshold for overlap between two random walks to be used for alignment
        
    Returns
    ---------
    ax_match :      dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the aligned random walks,
        the start position of the longest-subsequence for these random walks, and the size of the longest-subsequence
    '''
    
    # Obtain list of random walks from mapped and non-mapped seeds
    walks1 = [w[1] for w in align[m[0]][m[1]]]
    walks2 = [w[1] for w in align[nm[0]][nm[1]]]

    # Get all unique combinations of random walks to compare
    w_comps = list(product(list(range(0,len(walks1))), list(range(0, len(walks2)))))

    # Randomize order
    random.shuffle(w_comps)

    # Iterate over random walks to compare
    for w1, w2 in w_comps:
        walk1 = walks1[w1]
        walk2 = walks2[w2]

        lss = SequenceMatcher(None, walk1, walk2).find_longest_match()

        size = lss[2]

        if size > thres_ol:
            ax_match[m, nm] = [w1, w2, lss[0], lss[1], size]
            found_match.add(nm)

            # Stop searching when an approximate match is found
            break
        else:
            continue
        
   
def get_mapping(
        gene_r:         int,
        gene_a:         int,
        exact:          bool,
        align:          dict,
        mapping:        dict,
        not_aligned:    list | None = None,
        ex_match:       dict | None = None,
        ax_match:       dict | None = None,
    ):
    '''
    Get index for final alignment matrix (left column index) using random walk similarity

    Parameters
    ----------
    gene_r :        int
        Integer ID of gene used as reference (already mapped)
    gene_a :        int
        Integer ID of gene to be aligned
    exact :         bool
        Boolean indicating if alignment can be done on exact mapping (True) or not (False)
    mapping :       dict
        Dictionary of gene IDs whose alignment matrices could be aligned to that of other genes
    not_aligned :   list
        List of seed IDs that were not aligned based on common random walks
    ex_match :      dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the common random walks
    ax_match :      dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the aligned random walks,
        the start position of the longest-subsequence for these random walks, and the size of the longest-subsequence
    
    Returns
    ----------
    mapping :   dict
        Updated mapping dictionary
    '''
    
    if gene_a in not_aligned:
        if exact:
            try:
                # Check if the pair of seeds can be aligned
                if (gene_r, gene_a) in ex_match.keys():
                    wr, wa = ex_match[gene_r, gene_a]
                elif (gene_a, gene_r) in ex_match.keys():
                    wa, wr = ex_match[gene_a, gene_r]

                # Retrieve the respective shifts of the common random walks
                shiftr = align[gene_r[0]][gene_r[1]][wr][0]
                shifta = align[gene_a[0]][gene_a[1]][wa][0]

                # Compute the left column index needed to align the identical random walks
                lower = mapping[gene_r] + shiftr - shifta

                # Save the index in the mapping dictionary
                mapping[gene_a] = lower

                # Update list of non-aligned seeds
                not_aligned.remove(gene_a)
            except:
                # If not return the unchanged mapping dictionary
                mapping = mapping

        elif not exact:
            try:
                wr, wa, i_r, i_a, _ = ax_match[gene_r, gene_a]

                shiftr = align[gene_r[0]][gene_r[1]][wr][0]
                shifta = align[gene_a[0]][gene_a[1]][wa][0]

                lower = mapping[gene_r] + (shiftr - shifta) + (i_r - i_a)

                mapping[gene_a] = lower

                # Update list of non-aligned seeds
                not_aligned.remove(gene_a)
            except:
                mapping = mapping
    else:
        mapping = mapping

    return mapping, not_aligned

def get_al_mtx(
      align:        dict,
      gw_al:        AlignMatrix,
      gm_id:        list,
      shift:        int,
      max_steps:    int, 
      ex_match:     dict,
      nrow:         int,
      N:            int,
      out_file:     str,
      margin:       int = 300,
      thres_ol:     int = 10,
    ):
    '''
    Align all random walks using random walk similarity for seeding

    Parameters 
    ----------
    align :     dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    gw_al :     AlignMatrix
        Seed-wise alignment matrix (G x N x L)
    gm_id :     list
        List of gene-ID - seed-ID pair keys for locating the pairs of seeds to align    
    shift :     int
        Integer indicating the shift range with which two random walks can be aligned
    max_steps : int
        Max number of cells to visit during random walk
    ex_match :  dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the common random walks
    nrow :      int
        Maximum number of random walks aligned to any seed (nrow for seed-wise alignment matrix)
    N :         int
        Number of cells in dataset
    margin :    int, optional
        Margin set in final matrix to accomodate shifts needed to align the different random walks
    thres_ol :  int, optional
        Threshold for overlap between two random walks to be used for alignment

    Returns 
    ----------
    pt_dict :       dict
        Dictionary mapping a cell ID to its positions in the total alignment
    not_aligned :   list
        List of seed IDs that were not aligned
    '''

    # Initialize dictionary storing alignment indices
    mapping = dict()

    # Initialize alignment with seed ID sharing the most random walks with others
    seed_keys = list(sum(list(ex_match.keys()), ()))
    uc = Counter(seed_keys)
    u = list(uc.keys())
    c = np.array(list(uc.values()))
    seed_max = u[np.where(c == max(c))[0][0]]

    lower = margin - np.ceil(gw_al.shape[2]/2)
    mapping[seed_max] = lower

    # Align remaining genes based on common random walks
    updated = True
    old_mapping = mapping.copy()
    
    with open(out_file, 'a') as f:
        print('Mapping based on exact matches.', file=f)
    
    while updated:
        not_aligned = [gi for gi in gm_id if gi not in list(mapping.keys())]
        comps_1 = list(product(mapping.keys(), not_aligned))
        comps_2 = list(product(not_aligned, mapping.keys()))

        # Filter comparisons for those with exact matches
        emts = list(ex_match.keys())
        comps_f1 = [list(item) for item in set(map(tuple, emts)) & set(map(tuple, comps_1))]
        comps_f2 = [list(item) for item in set(map(tuple, emts)) & set(map(tuple, comps_2))]

        comps_f = comps_f1 + [(r, a) for a, r in comps_f2]

        # Randomize order so alignment is non-deterministic
        random.shuffle(comps_f)

        for gene_r, gene_a in comps_f:
            mapping, not_aligned = get_mapping(gene_r, gene_a, True, align, mapping, not_aligned, ex_match)

        if old_mapping == mapping:
            updated = False
        else:
            old_mapping = mapping.copy()
    
    with open(out_file, 'a') as f:
        print('Moving to approximate matching.', file=f)

    # Try to align left-over genes based on approximate overlap
    if len(not_aligned) > 0:
        updated = True
    
    old_mapping = mapping.copy()
    found_match = set()

    while updated:
        try:
            # Find seed most similar to other non-aligned seeds
            # 1. Get all combinations of non-aligned seeds
            na_combs = list(combinations(not_aligned, 2))
            na_combs.extend([(b, a) for a, b in na_combs])
            # 2. Filter those that have exact matches
            comps_na_f = [tuple(item) for item in set(map(tuple, emts)) & set(map(tuple, na_combs))]
            # 3. Find seed with most exact matches to other seeds
            seed_keys = list(sum(comps_na_f, ()))
            uc = Counter(seed_keys)
            u = list(uc.keys())
            c = np.array(list(uc.values()))
            seed_max = u[np.where(c == max(c))[0][0]]
            
            # Get approximate matches between aligned seeds and selected seed
            comps = list(product(list(mapping.keys()), [seed_max]))
            ax_match = dict()
            Parallel(n_jobs=-1, backend='threading')(delayed(get_approx_match)(m, nm, align, ax_match, found_match, thres_ol) for m, nm in comps if nm not in found_match)
        
            # Randomly pick an approximate match 
            if len(ax_match.keys()) > 0:
                gene_r, gene_a = list(ax_match.keys())[np.random.choice(range(len(ax_match.keys())))]
                mapping, not_aligned = get_mapping(gene_r, gene_a, False, align, mapping, not_aligned, None, ax_match)

            # Try to perform exact matching based on newly added alignment
            comps_1 = list(product([seed_max], not_aligned))
            comps_2 = list(product(not_aligned, [seed_max]))

            comps_f1 = [list(item) for item in set(map(tuple, emts)) & set(map(tuple, comps_1))]
            comps_f2 = [list(item) for item in set(map(tuple, emts)) & set(map(tuple, comps_2))]

            comps_f = comps_f1 + [(r, a) for a, r in comps_f2]

            # Randomize order so alignment is non-deterministic
            random.shuffle(comps_f)
            for gene_r, gene_a in comps_f:
                mapping, not_aligned = get_mapping(gene_r, gene_a, True, align, mapping, not_aligned, ex_match)
        except:
            # Get approximate matches
            comps = list(product(list(mapping.keys()), not_aligned))
            ax_match = dict()
            Parallel(n_jobs=-1, backend='threading')(delayed(get_approx_match)(m, nm, align, ax_match, found_match, thres_ol) for m, nm in comps if nm not in found_match)

            # Get ID of seeds that have not been aligned
            not_aligned = [gi for gi in gm_id if gi not in list(mapping.keys())]
            comps = list(product(mapping.keys(), not_aligned))

            # Filter comparisons for those with approximate matches
            amts = list(ax_match.keys())
            comps_f = [list(item) for item in set(map(tuple, amts)) & set(map(tuple, comps))]

            # Randomize order so alignment is non-deterministic 
            random.shuffle(comps_f)
            for gene_r, gene_a in comps_f:
                mapping, not_aligned = get_mapping(gene_r, gene_a, False, align, mapping, not_aligned, None, ax_match)

        if old_mapping == mapping:
            updated = False
        else:
            old_mapping = mapping.copy()
    
    with open(out_file, 'a') as f:
        print('Done with approximate matching.', file=f)

    pt_dict = {key:[] for key in range(0, N)}

    for i, s in enumerate(gm_id):
        if s in mapping.keys():
            get_pos(s, i, pt_dict, gw_al, mapping)

    return pt_dict, not_aligned


def get_pseudotime(
      shift:        int,
      max_steps:    int,
      align:        dict,
      gw_al:        AlignMatrix,
      gm_id:        list,
      ex_match:     dict,
      N:            int,
      nrow:         int,
      out_file:     str,
      margin:       int = 300,
      thres_ol:     int = 10,
    ):
    '''
    Predict pseudotime from alignment matrix as the average position of a cell along the random walk

    Parameters
    ----------
    shift :         int
        Integer indicating the shift range with which two random walks can be aligned
    max_steps :     int
        Max number of cells to visit during random walk
    align :         dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    gw_al :         AlignMatrix
        Seed-wise alignment matrix (G x N x L)
    gm_id :         list
        List of gene-ID - seed-ID pair keys for locating the pairs of seeds to align
    ex_match :      dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the common random walks
    N :             int
        Number of cells in dataset
    nrow :          int
        Maximum number of random walks aligned to any seed (nrow for seed-wise alignment matrix)
    margin :    int, optional
        Margin set in final matrix to accomodate shifts needed to align the different random walks
    thres_ol :      int, optional
        Threshold for overlap between two random walks to be used for alignment

    Returns
    ----------
    pseudotime :    np.array
        Unscaled pseudotime prediction of cells that were aligned
    not_aligned :   list
        List of seed IDs that were not aligned
    '''

    with open(out_file, 'a') as f:
        print('Moving to get_al_mtx.', file=f)
    pt_dict, not_aligned = get_al_mtx(align, gw_al, gm_id, shift, max_steps, ex_match, nrow, N, out_file, margin, thres_ol)
    with open(out_file, 'a') as f:
        print('Done with aligning.', file=f)
     
    # Get unique cell IDs
    cell_idx = list(pt_dict.keys())

    # Initialize array to store pseudotime
    pseudotime = np.zeros(N)
    pseudotime[:] = np.nan

    # Initialize array to store standard deviation
    std = np.zeros(N)
    std[:] = np.nan

    with open(out_file, 'a') as f:
        print('Predicting final pseudotime.', file=f)
    
    # Predict pseudotime as average position in alignment
    Parallel(n_jobs=-1, backend='threading')(delayed(pseut_helper)(pseudotime, cell, pt_dict) for cell in cell_idx)

    # Predict std over position in alignment
    Parallel(n_jobs=-1, backend='threading')(delayed(std_helper)(std, cell, pt_dict) for cell in cell_idx)

    return pseudotime, std, not_aligned

def pseudotime_pred(
        shift:      int,
        max_steps:  int,
        align:      dict,
        seeds:      dict,
        al_seeds:   dict,
        N:          int,
        m_match:    int,
        out_file:   str,
        margin:     int = 300,
        thres_al:   int = 5,
        thres_ol:   int = 10,
    ):
    '''
    Predict pseudotime from alignment matrix as the average position of a cell along the random walk. Pseudotime predictions
    are averaged from alignments based on different shared random walks. 

    Parameters
    ----------
    shift :         int
        Integer indicating the shift range with which two random walks can be aligned
    max_steps :     int
        Max number of cells to visit during random walk
    align :         dict
        Dictionary mapping gene ID to random walks with smooth dynamics for this gene
    seeds :         dict
        Nested dictionary storing seed ID with ordered cell index array corresponding to the random walk
    al_seeds :      dict
        Nested dictionary storing seed ID with ordered cell index array used for pseudotemporal ordering
    ex_match :      dict
        Dictionary mapping the aligned set of gene IDs together with the integer indicator of the common random walks
    N :             int
        Number of cells in dataset
    m_match :       int
        Number of times to run pseudotime prediction with unique set of exact matches
    margin :        int, optional
        Margin set in final matrix to accomodate shifts needed to align the different random walks
    thres_al :      int, optional
        Minimum number of random walks aligned to a seed for it to be considered in alignment
    thres_ol :      int, optional
        Threshold for overlap between two random walks to be used for alignment
    
    Returns
    ----------
    final_pseud :   np.array
        Unscaled pseudotime prediction of cells that were aligned
    pseud_norm :    np.array
        Scaled pseudotime prediction of cells that were aligned [0,1]
    pseud_std :     np.array
        Standard deviation over pseudotime (based on deviation in cell position)
    not_aligned :   list
        List of seed IDs that were not aligned
    '''

    max_steps += 1

    # Filter based on minimum number of aligned random walks
    align, seeds, al_seeds, nrow = filter_seeds(align, al_seeds, seeds, thres_al)
    
    # Get gene-wise alignments
    gw_al, gm_id = genew_align(nrow, shift, max_steps, align, al_seeds)
    print('Performed seed-wise alignment.')
    # Get exact random walk matches
    ex_matches = get_exact_match(gw_al, gm_id, align)
    print('Obtained exact matches.')
    # Initialize list to store ex_match objects
    ex_match = []

    # Get possible random walks to be used for alignment
    for i in range(0, int(m_match)):
        keys = []
        values = []
        for key in ex_matches.keys():
            # If only a single match exists between two seeds, this should not be removed
            # to ensure that alignment has sufficient exact matches, 
            if len(ex_matches[key]) == 1:
                v = random.choice(ex_matches[key])

                keys.append(key)
                values.append(v)
            
            else:
                v = random.choice(ex_matches[key])
                ex_matches[key].remove(v)

                keys.append(key)
                values.append(v)

        ex_match.append(dict(zip(keys, values)))

    # Ensure all sets of exact matches (ex_match[0] etc.) are unique 
    double = {}
    keep = []
    for i, em in enumerate(ex_match.copy()):
        if em in double.values():
            continue
        else:
            double[i] = em
            keep.append(i)
    ex_match = [ex_match[k] for k in keep]

    del(double)

    # Perform alignment  
    print('Going into for-loop.')
    
    pseudotime_estm = Parallel(n_jobs=-1, backend='threading')(delayed(get_pseudotime)(shift, max_steps, align, gw_al, gm_id, em, N, nrow, out_file, margin, thres_ol) for em in ex_match)

    pseud_all = np.zeros((int(m_match), N))
    na_all = []
    std_all = np.zeros((int(m_match), N))
    
    for i, pseud_est in enumerate(pseudotime_estm):
        pseud_all[i,:] = pseud_est[0]
        std_all[i,:] = pseud_est[1]
        na_all.append(pseud_est[2])
    
    # Determine final pseudotime as average position over all alignments
    final_pseud = np.nanmean(pseud_all, axis=0)
    pseud_std = np.nanstd(pseud_all, axis=0)
    pseud_std_mean = np.nanmean(std_all, axis=0)

    pseud_norm = (final_pseud - np.nanmin(final_pseud)) / (np.nanmax(final_pseud) - np.nanmin(final_pseud))
    
    return final_pseud, pseud_norm, pseud_std, pseud_std_mean, na_all