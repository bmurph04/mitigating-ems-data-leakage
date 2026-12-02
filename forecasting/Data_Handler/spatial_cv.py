import numpy as np

def get_spatial_blocks(n_rows: int = 11, n_cols: int = 6, n_splits: int = 4):
    """
    Splits a (n_rows, n_cols) spatial grid into n_splits contiguous blocks.
    For n_splits=4, this divides the grid into 4 geographic quadrants:
        - Block 0: north-west
        - Block 1: north-east
        - Block 2: south-west
        - Blcok 3: south-east

    Args:
        n_rows (int, optional): Number of rows of the grid. Defaults to 11.
        n_cols (int, optional): Number of cols of the grid. Defaults to 6.
        n_splits (int, optional): Number of splits to the grid. Defaults to 4.
        
    Returns:
        folds: lists of dicts with:
            'fold': fold idx (0 to 3)
            'train_mask': (n_rows, n_cols) array with 1 for training, 0 for test
            'test_mask': (n_rows, n_cols) array with 1 for test, 0 for training
            'block_map': (n_rows, n_cols) array with quadrant IDs
    """
    row_mid = n_rows // 2
    col_mid = n_cols // 2
    
    block_map = np.zeros((n_rows, n_cols), dtype=int)
    block_map[:row_mid, :col_mid] = 0 # north-west
    block_map[:row_mid, col_mid:] = 1 # north-east
    block_map[row_mid:, :col_mid] = 2 # south-west
    block_map[row_mid:, col_mid:] = 3 # south-east
    
    folds = []
    for k in range(n_splits):
        test_mask = (block_map == k).astype(np.float32)
        train_mask = (block_map != k).astype(np.float32)
        folds.append({
            'fold': k,
            'train_mask': train_mask,
            'test_mask': test_mask,
            'block_map': block_map,
        })
    
    return folds