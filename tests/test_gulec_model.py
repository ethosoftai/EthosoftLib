import unittest
import pytest
pytest.importorskip("torch")
import torch
from ethosoftlib.gulec import EncoderConfig, EncoderBatch, GulecEncoder
from test_gulec_composer import codec

A = ((3,), ())
B = ((5,), (1,))
C = ((6, 7), (0, 2))


class EncoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.codec = codec()
        self.cfg = EncoderConfig(dim=32, layers=2, heads=4, ff=64, max_positions=16)
        self.model = GulecEncoder(self.cfg, self.codec)

    def batch(self, docs, **kw):
        return EncoderBatch.from_documents(docs, self.codec, max_positions=16, **kw)

    def test_padding_and_document_isolation(self):
        p = self.batch([[A, B], [A, C, B]])
        result = self.model(p)
        self.assertEqual(result.last_hidden_state.shape, (2, 3, 32))
        self.assertEqual(result.attention_mask.tolist(), [[True, True, False], [True]*3])
        self.assertEqual(result.last_hidden_state[0, 2].abs().sum().item(), 0.)
        torch.testing.assert_close(result.last_hidden_state[0, :2],
                                   self.model(self.batch([[A, B]])).last_hidden_state[0],
                                   atol=1e-5, rtol=1e-5)
        changed = self.model(self.batch([[A, B], [C, C, C]])).last_hidden_state
        torch.testing.assert_close(result.last_hidden_state[0], changed[0])
        right = self.model(self.batch([[A, C]])).last_hidden_state
        self.assertFalse(torch.allclose(right[0, 0], result.last_hidden_state[0, 0]))

    def test_specials_and_pool(self):
        p = self.batch([[A, "[MASK]", B], ["[MASK]"]], add_cls=True, add_sep=True)
        self.assertEqual(p.content_mask.tolist(), [[False, True, False, True, False],
                                                  [False]*5])
        self.assertEqual(p.programs.morphs.tolist(), [1])
        out = self.model(p)
        pool = out.mean_pool()
        torch.testing.assert_close(pool[0].norm(), torch.tensor(1.))
        self.assertEqual(pool[1].abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            self.batch([[]])
        with self.assertRaises(ValueError):
            self.batch([[A]*17])
        with self.assertRaises(ValueError):
            self.batch([[((-1,), ())]])
        with self.assertRaises(ValueError):
            self.batch([["[PAD]"]])

    def test_bag_reference_and_backward(self):
        p = self.batch([[A, B, C], [C, A]], add_cls=True)
        a = self.model(p, cst_mode="reference").last_hidden_state
        b = self.model(p, cst_mode="bag").last_hidden_state
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
        upstream = torch.randn_like(a)
        params = tuple(self.model.parameters())
        ga = torch.autograd.grad(a, params, upstream)
        gb = torch.autograd.grad(b, params, upstream)
        for x,y in zip(ga,gb):
            self.assertTrue(torch.isfinite(x).all())
            torch.testing.assert_close(x,y,atol=1e-4,rtol=1e-3)
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        loss = self.model(p).mean_pool().square().sum()
        loss.backward()
        opt.step()
        self.assertTrue(all(torch.isfinite(x).all() for x in params))

    def test_state_and_capacity(self):
        other = GulecEncoder(self.cfg, self.codec)
        other.load_state_dict(self.model.state_dict(), strict=True)
        p = self.batch([[A, B]])
        torch.testing.assert_close(other(p).last_hidden_state,
                                   self.model(p).last_hidden_state)
        short = GulecEncoder(EncoderConfig(dim=32,layers=2,heads=4,ff=64,
                                            max_positions=1), self.codec)
        with self.assertRaises(ValueError):
            short(p)


if __name__ == "__main__":
    unittest.main()
