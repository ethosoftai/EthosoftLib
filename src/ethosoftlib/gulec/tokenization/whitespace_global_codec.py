"""One factored ASCII-space bit per global unit. V1 native transport retained.
Surface units with internal paired-space IDs split losslessly at that boundary.
A valid V4 morphological stem cannot contain internal whitespace; fail closed
for malformed morph programs, never discard bytes or accept invalid morphology.
"""
from .whitespace_codec import SpaceCodec

def normalize_units(units,codec):
    out=[]
    for r,m in units:
        if not r:raise ValueError("empty root")
        cuts=[i for i in range(1,len(r)) if codec.flags[r[i]]]
        if cuts and m:raise ValueError("invalid morphological stem: internal paired space; use verified surface lexical fallback at encoding")
        if not cuts:out.append((tuple(r),tuple(m)));continue
        starts=[0,*cuts];ends=[*cuts,len(r)]
        out.extend((tuple(r[a:b]),()) for a,b in zip(starts,ends))
    return out

def factor_global(units,codec):
    return [(tuple(codec.old_to_new[i] for i in r),codec.flags[r[0]],tuple(m))
            for r,m in normalize_units(units,codec)]

def restore_global(units,codec):
    out=[]
    for r,b,m in units:
        if not r or b not in (0,1):raise ValueError("invalid global factor")
        out.append((tuple(codec.restore_id(i,b if j==0 else 0) for j,i in enumerate(r)),tuple(m)))
    return out
