import numpy as np

def pad_sequences(seqs, pad_value=0, max_len=None):
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code
    if max_len is None:
        max_len = max([len(seq) for seq in seqs])
    seqs = [np.array(seq) for seq in seqs]
    seqs = [np.pad(seq, pad_width=(0, max(max_len - len(seq), 0)), constant_values=pad_value) for seq in seqs]
    seqs = [seq[:min(max_len, len(seq))] for seq in seqs]
    seqs = np.stack(seqs, axis=0)
    return seqs