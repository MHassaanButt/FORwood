import numpy as np
import pandas as pd
import pytest
import torch

from pcw import seqmodel, whorl


def test_thinning_keeps_counts_when_p_is_one_and_halves_on_average():
    rng = np.random.default_rng(0)
    a = np.full((200, 5), 40, np.int32)
    assert seqmodel.thin_counts(a, 1.0, rng) is a
    t = seqmodel.thin_counts(a, 0.5, rng)
    assert abs(t.mean() - 20) < 1 and (t <= a).all()


def test_targets_peak_at_labels_and_offsets_point_to_them():
    heat, off, has = seqmodel.targets(300, [1.003], sigma=0.02, reach=3)
    i = int(1.003 / whorl.DZ)
    assert heat[i] == pytest.approx(1.0, abs=0.01)
    assert has[i - 3:i + 3].sum() == 6 and has[i + 3] == 0  # bin i+3 is 3.2 bins away
    assert off[i - 2] > 0 and off[i + 2] < 0
    assert abs((i - 2 + 0.5 + off[i - 2]) * whorl.DZ - 1.003) < 1e-6


def test_rotate_ra_rolls_only_the_sector_axis():
    n_feat = 3
    x = torch.arange(2 * (n_feat + seqmodel.N_RA) * 4, dtype=torch.float32).reshape(2, -1, 4)
    r = seqmodel.rotate_ra(x, n_feat, 1)
    assert torch.equal(r[:, :n_feat], x[:, :n_feat])
    ra = x[:, n_feat:].reshape(2, -1, whorl.N_SECT, 4)
    assert torch.equal(r[:, n_feat:].reshape(2, -1, whorl.N_SECT, 4), torch.roll(ra, 1, dims=2))
    assert torch.equal(seqmodel.rotate_ra(x, n_feat, 0), x)


@pytest.mark.parametrize("n", [1, 37, 256, 1001])
def test_unet_keeps_the_sequence_length(n):
    net = seqmodel.UNet1D(10, width=(8, 8, 16, 16)).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 10, n))
    assert out.shape == (2, 2, n)


@pytest.mark.slow
def test_seqnet_learns_synthetic_spikes_and_reuses_its_checkpoint(tmp_path):
    rng = np.random.default_rng(0)
    n, n_feat = 800, 4
    inputs, rows, src = {}, [], {}
    for k in range(6):
        t = f"t{k}"
        lab = np.sort(rng.choice(np.arange(50, 750), 15, replace=False)) * whorl.DZ + 0.005
        x = rng.normal(0, 1, (n, n_feat + seqmodel.N_RA)).astype(np.float32)
        x[(lab / whorl.DZ).astype(int), 0] += 6.0
        x[:, 1] = 0.0  # log density column
        inputs[t] = [x]
        src[t] = "FI"
        rows.append(pd.DataFrame({"TreeID": t, "Z": lab}))
    br = pd.concat(rows)
    cfg = {"steps": 150, "batch": 8, "window": 256, "lr": 3e-3}
    net = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", **cfg).fit(list(inputs), src, br, inputs)
    x = (inputs["t0"][0] - net.mu) / net.sd
    with torch.no_grad():
        out = net.net(torch.from_numpy(x.T[None].astype(np.float32)))[0, 0].numpy()
    lab = br[br.TreeID == "t0"].Z.to_numpy()
    at = out[(lab / whorl.DZ).astype(int)]
    assert np.median(at) > np.median(out) + 2.0
    assert len(list(tmp_path.glob("*.pt"))) == 1
    again = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", **cfg).fit(list(inputs), src, br,
                                                                         inputs)
    for a, b in zip(net.net.state_dict().values(), again.net.state_dict().values()):
        assert torch.equal(a, b)


def _toy(n_trees=3, n=300, n_feat=4, seed=0):
    rng = np.random.default_rng(seed)
    inputs, rows, src = {}, [], {}
    for k in range(n_trees):
        t = f"t{k}"
        lab = np.sort(rng.choice(np.arange(30, 270), 8, replace=False)) * whorl.DZ + 0.005
        inputs[t] = [rng.normal(0, 1, (n, n_feat + seqmodel.N_RA)).astype(np.float32)]
        src[t] = "FI"
        rows.append(pd.DataFrame({"TreeID": t, "Z": lab}))
    return inputs, src, pd.concat(rows)


@pytest.mark.slow
def test_retraining_with_the_same_seed_gives_identical_weights_even_after_other_use(tmp_path):
    # regression: the network was built before the seed was set, so weights differed run to run
    inputs, src, br = _toy()
    cfg = {"steps": 20, "batch": 4, "window": 128}
    torch.manual_seed(123)
    torch.rand(5)  # other use of the global generator between the two fits
    a = seqmodel.SeqNet(cache_dir=tmp_path / "a", device="cpu", **cfg).fit(list(inputs), src, br,
                                                                           inputs)
    torch.rand(17)
    b = seqmodel.SeqNet(cache_dir=tmp_path / "b", device="cpu", **cfg).fit(list(inputs), src, br,
                                                                           inputs)
    for x, y in zip(a.net.state_dict().values(), b.net.state_dict().values()):
        assert torch.equal(x, y)
    c = seqmodel.SeqNet(cache_dir=tmp_path / "c", device="cpu", seed=1, **cfg).fit(
        list(inputs), src, br, inputs)
    assert any(not torch.equal(x, y) for x, y in zip(a.net.state_dict().values(),
                                                     c.net.state_dict().values()))


def test_net_cache_key_depends_on_trees_settings_net_version_and_data_version(monkeypatch):
    from pcw import dataversion
    net = seqmodel.SeqNet(device="cpu", steps=5)
    base = net._key(["a", "b"])
    assert net._key(["b", "a"]) == base
    assert net._key(["a", "c"]) != base
    assert seqmodel.SeqNet(device="cpu", steps=6)._key(["a", "b"]) != base
    monkeypatch.setattr(seqmodel, "NET_VERSION", "other")
    assert net._key(["a", "b"]) != base
    monkeypatch.undo()
    monkeypatch.setattr(dataversion, "data_version", lambda root=None: "another")
    assert net._key(["a", "b"]) != base


TINY = {"steps": 3, "batch": 2, "window": 64}


def _with_inputs(monkeypatch, inputs):
    for t, xs in inputs.items():
        monkeypatch.setitem(seqmodel._INPUTS, (t, 1.0, 0), xs[0])


def test_a_net_loaded_from_the_cache_predicts_like_the_trained_net(tmp_path, monkeypatch):
    # regression: a loaded net stayed in training mode, so dropout was on when predicting
    inputs, src, br = _toy()
    _with_inputs(monkeypatch, inputs)
    a = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", **TINY).fit(list(inputs), src, br, inputs)
    b = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", **TINY).fit(list(inputs), src, br, inputs)
    assert not a.net.training and not b.net.training
    for k in range(2):
        np.testing.assert_array_equal(a.predict("t0", "FI")[k], b.predict("t0", "FI")[k])


def test_finetune_copies_the_net_trains_it_further_and_caches_it(tmp_path, monkeypatch):
    inputs, src, br = _toy()
    _with_inputs(monkeypatch, inputs)
    base = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", **TINY).fit(list(inputs), src, br,
                                                                         inputs)
    before = {k: v.clone() for k, v in base.net.state_dict().items()}
    ft = base.finetune(["t0", "t1"], src, br, steps=2, lr=1e-3, inputs=inputs)
    assert all(torch.equal(before[k], v) for k, v in base.net.state_dict().items())
    assert any(not torch.equal(before[k], v) for k, v in ft.net.state_dict().items())
    assert ft.mu is base.mu and not ft.net.training
    assert (tmp_path / f"{ft.key}.pt").exists() and ft.key != base.key
    again = base.finetune(["t1", "t0"], src, br, steps=2, lr=1e-3, inputs=inputs)
    for x, y in zip(ft.net.state_dict().values(), again.net.state_dict().values()):
        assert torch.equal(x, y)
    assert base.finetune(["t0"], src, br, steps=2, lr=1e-3, inputs=inputs).key != ft.key


def test_netset_without_options_uses_the_plain_net_cache_key():
    # existing cached nets stay valid: NetSet() trains exactly SeqNet() with seed 0
    plain = seqmodel.SeqNet(device="cpu")
    assert plain._key(["a"]) == seqmodel.SeqNet(device="cpu", seed=0)._key(["a"])
    ns = seqmodel.NetSet(device="cpu", steps=5)
    assert ns.seeds == [0] and ns.cfg == {"steps": 5}


def test_netset_filters_training_sources_averages_seeds_and_uses_finetuned_nets(tmp_path,
                                                                                monkeypatch):
    inputs, src, br = _toy(n_trees=6)
    src.update({"t3": "SE", "t4": "SE", "t5": "SE", "t2": "NO"})
    _with_inputs(monkeypatch, inputs)
    ns = seqmodel.NetSet(seeds=[0, 1], train_sources=["FI", "SE"], cache_dir=tmp_path,
                         device="cpu", finetune={"sources": ["SE"], "steps": 2}, **TINY)
    ns.fit(list(inputs), src, br, inputs)
    want = seqmodel.SeqNet(device="cpu", **TINY)._key(["t0", "t1", "t3", "t4", "t5"])
    assert ns.base[0].key == want and len(ns.base) == 2 and len(ns.ft["SE"]) == 2
    heat, off = ns.predict("t0", "FI")
    (h0, o0), (h1, o1) = ns.base[0].predict("t0", "FI"), ns.base[1].predict("t0", "FI")
    np.testing.assert_allclose(heat, (h0 + h1) / 2, rtol=1e-6)
    np.testing.assert_allclose(off, (o0 + o1) / 2, rtol=1e-5, atol=1e-6)
    se = ns.predict("t3", "SE")[0]
    f0, f1 = ns.ft["SE"][0].predict("t3", "SE")[0], ns.ft["SE"][1].predict("t3", "SE")[0]
    np.testing.assert_allclose(se, (f0 + f1) / 2, rtol=1e-6)


def _img_dict(n=50, seed=0):
    rng = np.random.default_rng(seed)
    cnt = rng.poisson(2.0, (n, whorl.N_AZ, len(whorl.IMG_EDGES) - 1)).astype(np.int32)
    far = cnt[..., 1:].sum(-1)
    smax = np.where(far > 0, rng.uniform(0.02, 1.2, (n, whorl.N_AZ)), 0).astype(np.float32)
    return {"img_cnt": cnt, "img_smax": smax, "img_ssum": (smax * far * 0.5).astype(np.float32)}


def test_img_input_channels_and_empty_bins():
    d = _img_dict()
    d["img_cnt"][3, 5] = 0
    d["img_smax"][3, 5] = d["img_ssum"][3, 5] = 0.0
    x = seqmodel.img_input(d, np.full(50, 2.0))
    assert x.shape == (50, whorl.N_AZ, seqmodel.N_IMG) and x.dtype == np.float32
    np.testing.assert_allclose(x[..., 0], np.log1p(d["img_cnt"][..., 0] / 2.0 * 10.0), rtol=1e-6)
    assert (x[3, 5] == 0).all()
    far = d["img_cnt"][..., 1:].sum(-1)
    m = far > 0
    np.testing.assert_allclose(x[..., -1][m], 3.0 * d["img_ssum"][m] / far[m], rtol=1e-5)
    thin = seqmodel.img_input(d, np.full(50, 2.0), p=0.25, seed=1)
    assert (thin[..., :-2] <= x[..., :-2] + 1e-6).all() and (thin[..., :-2] < x[..., :-2]).any()


def test_rotating_the_cloud_by_one_sector_rolls_ra_by_one_and_the_image_by_its_share():
    from pcw import geometry
    from test_geometry import _tree
    x, y, z = _tree(seed=3, lean=(0.0, 0.0))
    geo = geometry.stem_geometry(x, y, z)
    ax, ay, _ = geometry.axis_radius_at(geo, z)
    a = 2 * np.pi / whorl.N_SECT + 1e-4  # off the bin edges
    xr = ax + np.cos(a) * (x - ax) - np.sin(a) * (y - ay)
    yr = ay + np.sin(a) * (x - ax) + np.cos(a) * (y - ay)
    ra0, ra1 = whorl.ra_histogram(x, y, z, geo), whorl.ra_histogram(xr, yr, z, geo)
    im0, im1 = whorl.img_histogram(x, y, z, geo), whorl.img_histogram(xr, yr, z, geo)
    assert np.abs(np.roll(ra0, 1, axis=2) - ra1).sum() <= 0.002 * ra0.sum()
    c0, c1 = im0["img_cnt"], im1["img_cnt"]
    assert np.abs(np.roll(c0, seqmodel.AZ_PER_SECT, axis=1) - c1).sum() <= 0.002 * c0.sum()
    t = torch.from_numpy(c0.transpose(2, 0, 1)[None].astype(np.float32))
    r = seqmodel.rotate_img(t, 1)[0].numpy().transpose(1, 2, 0)
    np.testing.assert_array_equal(r, np.roll(c0, seqmodel.AZ_PER_SECT, axis=1))


def test_image_encoder_keeps_the_length_and_ignores_azimuth_rolls():
    torch.manual_seed(0)
    net = seqmodel.ImgUNet(6, seqmodel.N_IMG).eval()
    x = torch.randn(2, 6, 77)
    img = torch.randn(2, seqmodel.N_IMG, 77, whorl.N_AZ)
    with torch.no_grad():
        out = net(x, img)
        e0, e1 = net.enc(img), net.enc(torch.roll(img, 5, dims=3))
    assert out.shape == (2, 2, 77)
    torch.testing.assert_close(e0, e1, rtol=1e-4, atol=1e-5)


def _with_views(monkeypatch, inputs, img=False):
    """Fake view data: view j of a tree is its toy input plus j / 10."""
    _with_inputs(monkeypatch, inputs)
    imgs = {t: [seqmodel.img_input(_img_dict(len(xs[0]), k), np.ones(len(xs[0])))]
            for k, (t, xs) in enumerate(inputs.items())}
    if img:
        for t, v in imgs.items():
            monkeypatch.setitem(seqmodel._INPUTS, (t, 1.0, 0, "img"), v[0])
    monkeypatch.setattr(whorl, "view_data", lambda tid, j=0, cache_dir=None, img=False:
                        {"x": inputs[tid][0] + j / 10, "ra": None, "tid": tid})
    monkeypatch.setattr(seqmodel, "seq_input", lambda d, ra, source, p=1.0, seed=0: d["x"])
    monkeypatch.setattr(seqmodel, "img_input", lambda d, dens, p=1.0, seed=0:
                        imgs[d["tid"]][0] if "tid" in d else _img_dict()["img_cnt"])
    return imgs


def test_view_predictions_average_rotations_and_axis_views_and_are_cached(tmp_path, monkeypatch):
    inputs, src, br = _toy()
    _with_views(monkeypatch, inputs)
    net = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", **TINY).fit(list(inputs), src, br,
                                                                        inputs)
    h, o = net.view_preds("t0", "FI")
    assert h.shape == (2 * seqmodel.N_VIEWS, 300) and o.shape == h.shape
    plain = net.predict("t0", "FI")
    np.testing.assert_allclose(h[0], plain[0], rtol=1e-5, atol=1e-6)
    x = ((inputs["t0"][0] + 0.2 - net.mu) / net.sd).astype(np.float32)
    rots = net._forward(x, None, tuple(range(whorl.N_SECT)))[0]
    np.testing.assert_allclose(h[5], rots.mean(axis=0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(net.predict("t0", "FI", "shift")[0], h[0::2].mean(axis=0),
                               rtol=1e-6)
    np.testing.assert_allclose(net.predict("t0", "FI", "both")[0], h[1::2].mean(axis=0),
                               rtol=1e-6)
    np.testing.assert_allclose(net.predict("t0", "FI", "rot")[0], h[1], rtol=1e-6)
    cached = net.predict("t0", "FI", "both", cache=True)
    assert net._pred_file("t0").exists()
    np.testing.assert_allclose(cached[0], h[1::2].mean(axis=0), rtol=1e-6)
    with pytest.raises(ValueError):
        net.predict("t0", "FI", "flip")


def test_lazy_netset_reads_cached_predictions_without_building_a_net(tmp_path, monkeypatch):
    inputs, src, br = _toy()
    _with_views(monkeypatch, inputs)
    a = seqmodel.NetSet(seeds=[0, 1], cache_dir=tmp_path, device="cpu", tta="rot",
                        pred_cache=True, **TINY).fit(list(inputs), src, br, inputs)
    assert all(n.net is None for n in a.base)
    first = a.predict("t1", "FI")
    assert all(n.net is not None for n in a.base)
    b = seqmodel.NetSet(seeds=[0, 1], cache_dir=tmp_path, device="cpu", tta="rot",
                        pred_cache=True, **TINY).fit(list(inputs), src, br, inputs)
    again = b.predict("t1", "FI")
    assert all(n.net is None for n in b.base)
    np.testing.assert_array_equal(first[0], again[0])
    other = seqmodel.NetSet(seeds=[0], cache_dir=tmp_path, device="cpu", pred_cache=True,
                            **TINY).fit(["t0", "t1"], src, br, inputs)
    assert other.base[0]._pred_file("t1") != a.base[0]._pred_file("t1")
    with pytest.raises(ValueError):
        seqmodel.NetSet(tta="flip")


def test_image_net_trains_predicts_and_keeps_plain_cache_keys(tmp_path, monkeypatch):
    inputs, src, br = _toy()
    imgs = _with_views(monkeypatch, inputs, img=True)
    net = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", img=True, **TINY).fit(
        list(inputs), src, br, inputs, imgs=imgs)
    assert isinstance(net.net, seqmodel.ImgUNet) and not net.net.training
    h, o = net.predict("t0", "FI")
    assert h.shape == o.shape == (300,) and ((h > 0) & (h < 1)).all()
    plain = seqmodel.SeqNet(device="cpu", **TINY)
    assert plain._key(["a"]) != seqmodel.SeqNet(device="cpu", img=True, **TINY)._key(["a"])
    assert "img" not in plain.cfg
    with pytest.raises(ValueError):
        net.finetune(["t0"], src, br)


@pytest.mark.parametrize("kind", ["gru", "tf"])
def test_sequence_heads_keep_the_length_and_use_context(kind):
    torch.manual_seed(0)
    net = seqmodel.ImgUNet(6, seqmodel.N_IMG, head=kind).eval()
    assert isinstance(net.unet, seqmodel.SeqHead)
    x = torch.randn(2, 6, 77)
    img = torch.randn(2, seqmodel.N_IMG, 77, whorl.N_AZ)
    with torch.no_grad():
        out = net(x, img)
        x2 = x.clone()
        x2[:, :, 70:] += 5.0  # a change far above bin 0 reaches it through the sequence model
        far = net(x2, img)
    assert out.shape == (2, 2, 77)
    assert not torch.allclose(out[:, :, 0], far[:, :, 0])


def test_sequence_head_nets_train_and_get_their_own_cache_key(tmp_path, monkeypatch):
    inputs, src, br = _toy()
    imgs = _with_views(monkeypatch, inputs, img=True)
    net = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", img=True, head="gru", **TINY).fit(
        list(inputs), src, br, inputs, imgs=imgs)
    assert isinstance(net.net.unet, seqmodel.SeqHead)
    h, o = net.predict("t0", "FI")
    assert h.shape == o.shape == (300,) and np.isfinite(h).all()
    unet = seqmodel.SeqNet(device="cpu", img=True, **TINY)
    assert unet._key(["a"]) != seqmodel.SeqNet(device="cpu", img=True, head="gru",
                                               **TINY)._key(["a"])
    with pytest.raises(ValueError):
        seqmodel.SeqNet(device="cpu", head="tf")
    with pytest.raises(ValueError):
        seqmodel.SeqHead(4, "lstm")


def _frames(monkeypatch, inputs, n=300):
    """Fake frames: the toy input of a tree repeated to the stretched length, plus j / 10."""
    def frame(tid, j, scale, cache_dir=None):
        m = round(n * scale)
        idx = np.minimum((np.arange(m) / scale).astype(int), n - 1)
        return {"x": inputs[tid][0][idx] + j / 10, "ra": None, "tid": tid, "scale": scale,
                **_img_dict(m), "rel_cnt": np.ones((m, whorl.N_AZ), np.int32),
                "rel_sum": np.zeros((m, whorl.N_AZ), np.float32)}
    monkeypatch.setattr(whorl, "frame_data", frame)
    monkeypatch.setattr(whorl, "whorl_data", lambda tid, cache_dir=None:
                        {"hist_s": np.zeros((n, 3)), "x": inputs[tid][0]})
    monkeypatch.setattr(whorl, "seq_data", lambda tid, cache_dir=None: None)
    monkeypatch.setattr(seqmodel, "seq_input", lambda d, ra, source, p=1.0, seed=0: d["x"])


def test_trees_stretched_only_for_prediction_use_the_same_net_and_their_own_cache_file(
        tmp_path, monkeypatch):
    inputs, src, br = _toy()
    _with_views(monkeypatch, inputs)
    plain = seqmodel.NetSet(cache_dir=tmp_path, device="cpu", pred_cache=True, tta="shift", **TINY)
    plain.fit(list(inputs), src, br, inputs)
    h0 = plain.predict("t0", "FI")[0]
    _frames(monkeypatch, inputs)
    st = seqmodel.NetSet(cache_dir=tmp_path, device="cpu", pred_cache=True, tta="shift",
                         pred_zscale={"FI": 1.6}, **TINY).fit(list(inputs), src, br, inputs)
    assert st.base[0].key == plain.base[0].key  # the net is the one trained on plain heights
    h, o = st.predict("t0", "FI")
    assert h.shape == o.shape == (300,) and not np.allclose(h, h0)
    f = st.base[0]._pred_file("t0", "FI")
    assert f.name.endswith("_s1.60.npz") and f.exists()
    assert f != plain.base[0]._pred_file("t0", "FI") and plain.base[0]._pred_file("t0", "FI").exists()
    np.testing.assert_allclose(plain.predict("t0", "FI")[0], h0)  # the plain cache is untouched


def test_nets_on_stretched_heights_train_on_stretched_labels_and_get_their_own_key(
        tmp_path, monkeypatch):
    inputs, src, br = _toy()
    _frames(monkeypatch, inputs)
    seen = []
    real = seqmodel.targets

    def spy(n, lab, *a, **k):
        seen.append((n, np.sort(lab)))
        return real(n, lab, *a, **k)
    monkeypatch.setattr(seqmodel, "targets", spy)
    net = seqmodel.SeqNet(cache_dir=tmp_path, device="cpu", img=True, zscale={"FI": 1.6}, **TINY)
    net.fit(list(inputs), src, br)
    assert {n for n, _ in seen} == {480}  # every tree is trained at its stretched length
    lab = np.sort(br.loc[br.TreeID == "t2", "Z"].to_numpy())
    assert any(np.allclose(v, lab * 1.6) for _, v in seen)
    h, _o = net.predict("t1", "FI")
    assert h.shape == (300,)  # read back at the tree's own rows
    plain = seqmodel.SeqNet(device="cpu", img=True, **TINY)
    assert net._key(["a"]) != plain._key(["a"]) and "zscale" not in plain.cfg
