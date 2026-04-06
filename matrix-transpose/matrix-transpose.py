import numpy as np

def matrix_transpose(A):
    """
    Return the transpose of matrix A (swap rows and columns).
    """
    A = np.array(A)
    N, M = A.shape
    res = np.zeros((M, N))
    for i in range(N):
        for j in range(M):
            res[j, i] = A[i, j]
    return res
