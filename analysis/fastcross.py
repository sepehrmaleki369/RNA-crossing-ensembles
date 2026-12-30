import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import numpy as np
def crossing_set_np(pairs):
    """pairs that cross >=1 other pair. Vectorised; identical to rnacore.crossing_set."""
    if len(pairs) < 2: return set()
    arr = np.fromiter((x for p in pairs for x in p), dtype=np.int32, count=2*len(pairs)).reshape(-1,2)
    i = arr[:,0][:,None]; j = arr[:,1][:,None]
    k = arr[:,0][None,:]; l = arr[:,1][None,:]
    cross = ((i < k) & (k < j) & (j < l)) | ((k < i) & (i < l) & (l < j))
    hit = cross.any(axis=1)
    return {tuple(x) for x in arr[hit]}
