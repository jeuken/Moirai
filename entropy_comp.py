# ─────────────────────────────────────────────────────────────
#   Imports
# ─────────────────────────────────────────────────────────────

import scipy.stats
import numpy as np
from scipy.sparse import csr_matrix, identity, issparse
from scipy.sparse.linalg import splu

# ─────────────────────────────────────────────────────────────
#   Helper functions
# ─────────────────────────────────────────────────────────────

def absorption_probabilities(
        P:          csr_matrix,
        R:          np.array,
        terminal:   np.array,
    ):
    '''
    Probability that a random walk without step limit from each non-terminal cell is absorbed in the
    terminal cells of each lineage, by solving (I - Q) X = S, with Q the transitions between non-terminal
    cells and S the one-step transitions into each lineage's terminal cells.

    Cells from which no terminal cell can be reached are excluded from the system (which would otherwise
    be singular) and get zero probability; transitions into them count as never absorbed.

    Parameters
    ----------
    P :         csr_matrix
        Transition matrix (N x N)
    R :         np.array
        Lineage membership of the terminal cells (N x L)
    terminal :  np.array
        Boolean indicator of terminal cells (N)

    Returns
    ----------
    f :         np.array
        Absorption probability per lineage (N x L); zero for terminal cells
    '''

    N, L = R.shape

    # Cells from which a terminal cell can be reached (reverse breadth-first search)
    reach = terminal.copy()
    while True:
        new = reach | ((P @ reach.astype(float)) > 0)
        if (new == reach).all():
            break
        reach = new

    T = np.where(reach & ~terminal)[0]
    Q = P[T][:, T]
    S = P[T] @ R

    f = np.zeros((N, L))
    if len(T):
        f[T] = splu((identity(len(T), format='csc') - Q).tocsc()).solve(S)

    return f


# ─────────────────────────────────────────────────────────────
#   Functions
# ─────────────────────────────────────────────────────────────

def fate_probabilities(
        adj:        np.array,
        term_f:     list,
        max_steps:  int | None = 300,
    ):
    '''
    Compute the probability that a random walk from each cell reaches the terminal cells of each
    lineage. Walks are terminated when a terminal cell is visited, or after max_steps steps.

    This is the exact value of the visit frequencies obtained by performing (infinitely) many random
    walks from every cell: the probability of reaching lineage l within t steps, f_t, follows
    f_t = P (R + (1 - T) f_{t-1}), with P the transition matrix, R the (N x L) lineage membership of
    the terminal cells and T the indicator of terminal cells. Without step limit, the absorption
    probabilities are computed directly (absorption_probabilities).

    Parameters
    ----------
    adj :           np.array | scipy.sparse matrix
        Updated adjacency matrix returned by Moirai (rows sum to 1)
    term_f :        list
        Nested list of terminal cells associated with a single lineage
    max_steps :     int | None
        Maximum number of steps to perform per random walk. None: no limit (absorption probabilities).
        Note that biased transition matrices can contain regions that walks enter easily but leave only
        through many unlikely steps; without a limit these cells still count as (eventually) absorbed,
        so a finite horizon is usually more meaningful

    Returns
    ----------
    probs :         np.array
        Probability of committing to each lineage (N x L), given that a terminal cell is reached. Terminal
        cells commit to their own lineage. NaN for cells from which no terminal cell is reached.
    absorbed :      np.array
        Probability that a walk from each cell reaches any terminal cell within max_steps (N)
    '''

    P = csr_matrix(adj) if issparse(adj) else csr_matrix(np.asarray(adj))
    N = P.shape[0]
    L = len(term_f)

    # Lineage membership of terminal cells
    R = np.zeros((N, L))
    for l, cells in enumerate(term_f):
        R[np.asarray(cells, dtype=int), l] = 1
    terminal = R.sum(axis=1) > 0

    if max_steps is None:
        # Absorption probabilities (no step limit)
        f = absorption_probabilities(P, R, terminal)
    else:
        # Probability of reaching each lineage within t steps
        f = np.zeros((N, L))
        for t in range(0, max_steps):
            f = P @ np.where(terminal.reshape((-1,1)), R, f)

    # Walks initiated from a terminal cell commit to its own lineage
    f[terminal] = R[terminal]

    absorbed = f.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        probs = f / absorbed.reshape((-1,1))

    return probs, absorbed


def lin_entropy(
        N:          int,
        adj:        np.array,
        term_f:     list,
        max_steps:  int | None = 300,
    ):
    '''
    Compute entropy over lineage bias

    Parameters
    ----------
    N :         int
        Number of cells in dataset
    adj :       np.array | scipy.sparse matrix
        Updated adjacency matrix returned by Moirai
    term_f :    list
        Nested list of terminal cells associated with a single lineage
    max_steps : int | None
        Maximum number of steps to perform per random walk (None: no limit)

    Returns
    ---------
    entropy :   np.array
        Entropy over lineage assignment (N)
    probs :     np.array
        Probability of committing to each lineage per starting cell (N x L)
    '''

    probs, _ = fate_probabilities(adj, term_f, max_steps)
    assert probs.shape[0] == N, f'adjacency matrix has {probs.shape[0]} cells, expected {N}'

    # Compute entropy
    entropy = scipy.stats.entropy(probs, axis=1)

    return entropy, probs
