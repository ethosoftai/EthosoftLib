import unittest
import pytest
pytest.importorskip("torch")
import torch
from ethosoftlib.gulec import OrderedComposer, RaggedBatch
from ethosoftlib.gulec.tokenization.whitespace_codec import SpaceCodec
from ethosoftlib.gulec.tokenization.mixed_v4_stream import flatten, parse
from ethosoftlib.gulec.tokenization.whitespace_global_codec import normalize_units


def codec():
    pieces = [b"", b"", b""] + [("x%d" % i).encode() for i in range(3, 32000)]
    pieces[4] = b" " + pieces[3]
    return SpaceCodec.from_pieces(pieces)


class ComposerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.c = codec()
        self.m = OrderedComposer(12, self.c)
        with torch.no_grad():
            self.m.space_embedding.normal_()

    def reference(self, docs):
        out = []
        for doc in docs:
            for r, morph in normalize_units(doc, self.c):
                vectors = []
                for i in r:
                    y, b = self.c.factor_id(i)
                    vectors.append(self.m.lexical.weight[y] +
                        ((b - .5) if self.c.spaced[y] >= 0 else 0.) * self.m.space_embedding)
                x = sum(v * (1+j/16) for j,v in enumerate(vectors))/len(r)**.5
                x = self.m.root_norm(x)
                if morph:
                    s = sum(self.m.morph.weight[i]*(1+j/16)
                            for j,i in enumerate(morph))/len(morph)**.5
                    x = self.m.morph_norm(x+s)
                out.append(x)
        return torch.stack(out)

    def test_forward_gradient(self):
        docs = [[((3,),()), ((4,5),(0,2,0)), ((5,4),())],
                [((6,7),(2,0)), (tuple([5]*70), tuple([1]*41))]]
        b = RaggedBatch.from_documents(docs,self.c)
        self.assertEqual(b.doc_offsets.tolist(), [0,4,6])
        x = self.m(b)
        y = self.reference(docs)
        torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-5)
        grad = torch.randn_like(x)
        gx = torch.autograd.grad(x,list(self.m.parameters()),grad)
        gy = torch.autograd.grad(y,list(self.m.parameters()),grad)
        for a,b in zip(gx,gy):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)

    def test_order_and_empty(self):
        docs = [[((3,5),(0,1)),((5,3),(0,1)),((3,5),(1,0))]]
        x = self.m(RaggedBatch.from_documents(docs,self.c))
        self.assertFalse(torch.allclose(x[0],x[1]))
        self.assertFalse(torch.allclose(x[0],x[2]))
        b = RaggedBatch.from_documents([[((3,),())],[]],self.c)
        y = self.m(b)
        torch.testing.assert_close(y,self.reference([[((3,),())]]))
        y.sum().backward()
        self.assertEqual(self.m.morph.weight.grad.abs().sum().item(),0.)
        with self.assertRaises(ValueError):
            RaggedBatch.from_documents([[]],self.c)
        with self.assertRaises(ValueError):
            RaggedBatch.from_documents([[((3,4),(1,))]],self.c)

    def test_transport(self):
        units = [((3,),()),((4,5),(0,336))]
        self.assertEqual(parse(flatten(units)), units)
        for i in range(32000):
            self.assertEqual(self.c.restore_id(*self.c.factor_id(i)),i)
        with self.assertRaises(ValueError):
            RaggedBatch.from_documents([[((3,),(337,))]],self.c)

if __name__ == "__main__":
    unittest.main()
