"""Lossless V4 transport adapter: compact canonical lexical ID + binary space.
Only unique exact b' '+piece pairs; retain every unpaired token and special ID.
No source bytes or retokenization necessary on decode.
"""
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class SpaceCodec:
    old_to_new:list
    flags:list
    bare:list
    spaced:list
    pairs:list
    @classmethod
    def from_pieces(cls,pieces):
        assert len(pieces)==32000
        by=defaultdict(list)
        for i in range(3,len(pieces)):by[pieces[i]].append(i)
        pairs={}
        for raw,ids in by.items():
            if not raw or raw[:1] in b" \t\r\n\v\f" or len(ids)!=1:continue
            other=by.get(b" "+raw,())
            if len(other)==1:pairs[ids[0]]=other[0]
        removed=set(pairs.values())
        assert not removed.intersection(pairs)
        keep=[i for i in range(len(pieces)) if i not in removed]
        old_to_new=[-1]*len(pieces);flags=[0]*len(pieces);spaced=[-1]*len(keep)
        for j,i in enumerate(keep):old_to_new[i]=j
        for i,k in pairs.items():
            j=old_to_new[i];old_to_new[k]=j;flags[k]=1;spaced[j]=k
        obj=cls(old_to_new,flags,keep,spaced,sorted(pairs.items()))
        for i in range(len(pieces)):assert obj.restore_id(*obj.factor_id(i))==i
        return obj
    def factor_id(self,i):
        if not 0<=i<len(self.old_to_new):raise ValueError("invalid lexical id")
        return self.old_to_new[i],self.flags[i]
    def restore_id(self,i,b):
        if not 0<=i<len(self.bare) or b not in (0,1):raise ValueError("bad factor")
        k=self.spaced[i] if b else self.bare[i]
        if k<0:raise ValueError("space flag not available for root")
        return k
    def factor(self,units):
        return [(tuple(self.old_to_new[i] for i in r),tuple(self.flags[i] for i in r),tuple(m)) for r,m in units]
    def restore(self,units):
        out=[]
        for r,b,m in units:
            if len(r)!=len(b) or not r:raise ValueError("bad unit")
            out.append((tuple(self.restore_id(i,s) for i,s in zip(r,b)),tuple(m)))
        return out
