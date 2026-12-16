import numpy as np
import torch

from pcw import seqmodel, tta, whorl


def test_flip_ra_reverses_sectors_of_every_band_and_leaves_the_features():
    n_feat, bands, length = 3, 2, 5
    x = torch.arange(n_feat + bands * whorl.N_SECT, dtype=torch.float32)[None, :, None]
    x = x.repeat(1, 1, length)
    y = tta.flip_ra(x, n_feat)
    assert torch.equal(y[:, :n_feat], x[:, :n_feat])
    ra = x[0, n_feat:, 0].reshape(bands, whorl.N_SECT)
    assert torch.equal(y[0, n_feat:, 0].reshape(bands, whorl.N_SECT), ra.flip(1))
    assert torch.equal(tta.flip_ra(y, n_feat), x)  # twice is the identity


def test_flip_img_reverses_azimuth_only():
    img = torch.arange(2 * 4 * whorl.N_AZ, dtype=torch.float32).reshape(1, 2, 4, whorl.N_AZ)
    f = tta.flip_img(img)
    assert torch.equal(f[..., 0], img[..., -1]) and torch.equal(tta.flip_img(f), img)


def test_average_views_only_touches_the_unrotated_rows():
    n_rows, n = 2 * seqmodel.N_VIEWS, 6
    ph, po = np.ones((n_rows, n)), np.zeros((n_rows, n))
    mh, mo = np.zeros((seqmodel.N_VIEWS, n)), np.full((seqmodel.N_VIEWS, n), 2.0)
    h, o = tta.average_views(ph, po, mh, mo)
    assert np.all(h[0::2] == 0.5) and np.all(h[1::2] == 1.0)
    assert np.all(o[0::2] == 1.0) and np.all(o[1::2] == 0.0)
    assert np.all(ph == 1.0)  # the inputs are not changed


def test_mirror_forward_feeds_the_net_the_reversed_input_and_returns_heat_and_offset():
    seen = {}

    class Net:
        device, n_feat = "cpu", 2

        def _norm_img(self, img):
            return img

        def net(self, x, img):
            seen["x"], seen["img"] = x, img
            out = torch.zeros(1, 2, x.shape[2])
            out[:, 1] = 0.5
            return out

    x = np.random.default_rng(0).normal(size=(7, 2 + 12)).astype(np.float32)
    img = np.random.default_rng(1).normal(size=(2, 4, whorl.N_AZ)).astype(np.float32)
    h, o = tta.mirror_forward(Net(), x, img)
    assert np.allclose(h, 0.5) and np.allclose(o, 0.5) and h.shape == (7,)
    assert torch.equal(seen["x"][0, 2:], torch.from_numpy(x.T[2:]).reshape(1, 12, 7).flip(1)[0])
    assert torch.equal(seen["img"], torch.from_numpy(img[None]).flip(3))


def test_install_twice_averages_the_mirror_views_once(monkeypatch):
    from pcw import seqmodel, tta
    calls = []
    monkeypatch.setattr(seqmodel.SeqNet, "cached_views",
                        lambda self, tid, source: (np.ones((2 * seqmodel.N_VIEWS, 4)),
                                                   np.zeros((2 * seqmodel.N_VIEWS, 4))))
    monkeypatch.setattr(tta, "mirror_views", lambda self, tid, source: (
        calls.append(tid) or np.full((seqmodel.N_VIEWS, 4), 3.0), np.zeros((seqmodel.N_VIEWS, 4))))
    tta.install()
    tta.install()
    h, _ = seqmodel.SeqNet.cached_views(None, "t", "FI")
    assert calls == ["t"] and np.allclose(h[0], 2.0) and np.allclose(h[1], 1.0)
