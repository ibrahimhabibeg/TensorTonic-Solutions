import numpy as np

def dice_loss(p, y, eps=1e-8):
    """
    Compute Dice Loss for segmentation.
    """
    # Write code here
    p = np.array(p)
    y = np.array(y)
    dice = (2 * (p * y).sum() + eps) / (p.sum() + y.sum() + eps)
    return (1 - dice).tolist()