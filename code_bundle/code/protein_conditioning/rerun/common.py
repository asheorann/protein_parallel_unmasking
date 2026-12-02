"""New protocol: never write into the original result stages."""
import json
import os
from pathlib import Path
import numpy as np
from protein_conditioning.alphabet import AA_IDX
from protein_conditioning import paths

ROOT = Path(paths.ROOT)
OUT = Path(os.environ.get('RERUN_OUT', str(ROOT / 'results' / 'rerun_v3'))).resolve()
MASK25 = 'fraction25_random_block1_family'

def read(p):
    return json.loads(Path(p).read_text())

def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)); tmp.replace(p)

def refs(pilot=False):
    return read(paths.PILOT_REFERENCES if pilot else paths.REFERENCES)['references']

def pattern(ref, masks, fraction):
    L = ref['length']; fam = np.array(ref['family'], dtype=np.int64)
    aa = np.array([AA_IDX[x] for x in ref['sequence']], dtype=np.int64)
    key = f'fraction{fraction}_random_block1_family'
    if key in masks['masks']:
        rec = masks['masks'][key][ref['reference_id']]
        pos = rec['selected_positions']
        if fam[pos].tolist() != rec['supplied_family_labels']:
            raise ValueError('stored family labels differ from reference')
    else:
        # Interpolate between saved nested masks, never discard a lower mask
        # or escape an upper one. Use a stable reference-specific permutation.
        import hashlib
        seed = int.from_bytes(hashlib.sha256(ref['reference_id'].encode()).digest()[:8], 'little')
        saved = {0: [], 100: list(range(L))}
        for f in (10,25,50):
            k = f'fraction{f}_random_block1_family'
            if k in masks['masks']:
                saved[f] = masks['masks'][k][ref['reference_id']]['selected_positions']
        target = round(L*fraction/100)
        lo = max(f for f in saved if f <= fraction)
        hi = min(f for f in saved if f >= fraction)
        lower, upper = saved[lo], saved[hi]
        if not set(lower)<=set(upper): raise ValueError('non-nested saved masks')
        rest = np.setdiff1d(upper, lower)
        pos = list(lower) + np.random.default_rng(seed).permutation(rest)[:target-len(lower)].tolist()
    if len(set(pos)) != len(pos) or len(pos) != round(L*fraction/100) or any(i<0 or i>=L for i in pos):
        raise ValueError(f'wrong mask count or indices for {ref["reference_id"]} at {fraction}%: {len(pos)}')
    given = np.zeros(L, bool); given[pos] = True
    return fam, given, aa
