"""A small 1D U-Net over height that outputs a whorl heatmap and a sub centimetre offset.

Input per centimetre: the whorl grid features (no height) and the log occupancy of 8 radial
bands by 12 sectors relative to the local stem point density. Trained only on the trees it is
given. Augmentation: point thinning (precomputed copies), azimuth rotation (rolled sectors) and
vertical jitter (random window placement). Trained nets are cached by a hash of their training
trees and settings, so an interrupted run resumes without retraining.

With img, a small 2D encoder reads the unrolled height by azimuth image of the tree
(whorl.img_histogram), pools it over azimuth and feeds the result to the U-Net with the other
channels. Test time augmentation averages the heat over views: azimuth rotations (all N_SECT
sector rolls) and the axis moved by whorl.AXIS_SHIFTS. Predictions of every view can be cached per
net and tree, so later runs need no net at all.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

import numpy as np
import torch
from torch import nn

from pcw import dataversion, geometry, io, whorl

# retraining with the same seed must give the same weights, so use deterministic kernels
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuBLAS
torch.use_deterministic_algorithms(True, warn_only=os.environ.get("PCW_STRICT_DETERMINISM") != "1")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
NET_VERSION = "2"  # part of the net cache key; bump when training changes (2: seeded init)
PRED_VERSION = "1"  # part of the prediction cache path; bump when view predictions change
THIN = (1.0, 0.5, 0.25)
_INPUTS = {}  # in memory cache of model inputs by (tree, thinning, seed) and (..., "img")
N_RA = (len(whorl.RA_EDGES) - 1) * whorl.N_SECT
N_IMG = len(whorl.IMG_EDGES) + 1  # image channels: band counts, max and mean distance
AZ_PER_SECT = whorl.N_AZ // whorl.N_SECT
TTA = ("none", "rot", "shift", "both")
N_VIEWS = 1 + len(whorl.AXIS_SHIFTS)


def thin_counts(a, p: float, rng):
    """Binomial thinning of integer counts, as if only a share p of the points were kept."""
    if p >= 1.0:
        return a
    return rng.binomial(a.astype(np.int64), p).astype(a.dtype)


def seq_input(wd: dict, ra: np.ndarray, source: str, p: float = 1.0, seed: int = 0):
    """Channels per centimetre: grid features, then the 96 radial by azimuth channels."""
    rng = np.random.default_rng(seed)
    w = {**wd, "hist_s": thin_counts(wd["hist_s"], p, rng),
         "hist_sec": thin_counts(wd["hist_sec"], p, rng)}
    f = whorl.features(w, source, use_height=False)
    f = f.fillna(f.median()).fillna(0.0).to_numpy(np.float32)
    r = thin_counts(ra, p, rng).reshape(len(ra), -1).astype(np.float32)
    dens = np.exp(f[:, 1])[:, None]  # column 1 is log_dens
    return np.concatenate([f, np.log1p(r / dens * 10.0)], axis=1)


def img_input(d: dict, dens, p: float = 1.0, seed: int = 0) -> np.ndarray:
    """Image channels per centimetre and azimuth bin, (n, N_AZ, N_IMG): log counts per radial
    band relative to the local stem point density dens (per centimetre), then 3 times the max
    and the mean distance beyond the surface (0 in empty bins)."""
    rng = np.random.default_rng(seed + 7919)
    full = d["img_cnt"]
    cnt = thin_counts(full, p, rng)
    far, far_full = cnt[..., 1:].sum(-1), np.maximum(full[..., 1:].sum(-1), 1)
    smax = np.where(far > 0, d["img_smax"], 0.0)
    mean = np.where(far > 0, d["img_ssum"] / far_full, 0.0)
    c = np.log1p(cnt / np.asarray(dens, float)[:, None, None] * 10.0)
    parts = [c, 3.0 * smax[..., None], 3.0 * mean[..., None]]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def targets(n: int, labels, sigma: float = 0.02, reach: int = 3):
    """Gaussian heat target and the offset (in bins) to the nearest label for bins close to one."""
    zc = (np.arange(n) + 0.5) * whorl.DZ
    heat = whorl.soft_target(zc, labels, sigma).astype(np.float32)
    off = np.zeros(n, np.float32)
    has = np.zeros(n, np.float32)
    lab = np.asarray(labels, float)
    if len(lab):
        near = lab[np.argmin(np.abs(zc[:, None] - lab[None, :]), axis=1)]
        d = (near - zc) / whorl.DZ
        m = np.abs(d) <= reach
        off[m], has[m] = d[m], 1.0
    return heat, off, has


def rotate_img(img: torch.Tensor, k: int) -> torch.Tensor:
    """Roll the azimuth axis of an image batch (batch, C, L, N_AZ) by k sectors of rotate_ra."""
    return img if k == 0 else torch.roll(img, shifts=k * AZ_PER_SECT, dims=3)


def rotate_ra(x: torch.Tensor, n_feat: int, k: int) -> torch.Tensor:
    """Roll the sector axis of the radial by azimuth channels by k sectors. x: (batch, C, L)."""
    if k == 0:
        return x
    ra = x[:, n_feat:].reshape(x.shape[0], -1, whorl.N_SECT, x.shape[2])
    ra = torch.roll(ra, shifts=k, dims=2).reshape(x.shape[0], -1, x.shape[2])
    return torch.cat([x[:, :n_feat], ra], dim=1)


class _Block(nn.Module):
    def __init__(self, cin, cout, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, 5, padding=2), nn.GroupNorm(8, cout), nn.GELU(),
            nn.Dropout(drop), nn.Conv1d(cout, cout, 5, padding=2), nn.GroupNorm(8, cout), nn.GELU())

    def forward(self, x):
        return self.net(x)


class UNet1D(nn.Module):
    """Four level 1D U-Net. Output channel 0 is the heat logit, channel 1 the offset in bins."""

    def __init__(self, cin: int, width=(48, 64, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList()
        c = cin
        for w in width:
            self.down.append(_Block(c, w))
            c = w
        self.mid = _Block(c, c)
        self.up = nn.ModuleList()
        for w in reversed(width[:-1]):
            self.up.append(nn.ModuleDict({"t": nn.ConvTranspose1d(c, w, 2, stride=2),
                                          "b": _Block(2 * w, w)}))
            c = w
        self.head = nn.Conv1d(c, 2, 1)
        self.levels = len(width) - 1

    def forward(self, x):
        n = x.shape[-1]
        pad = (-n) % (2 ** self.levels)
        x = nn.functional.pad(x, (0, pad))
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x)
            if i < self.levels:
                skips.append(x)
                x = nn.functional.max_pool1d(x, 2)
        x = self.mid(x)
        for up, s in zip(self.up, reversed(skips)):
            x = up["b"](torch.cat([up["t"](x), s], dim=1))
        return self.head(x)[..., :n]


class ImgEncoder(nn.Module):
    """Three 2D convolutions over height and azimuth (circular in azimuth), then the mean and
    the max over azimuth, projected to out channels per centimetre."""

    def __init__(self, cin: int, width: int = 24, out: int = 32):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c, width, (5, 3)) for c in (cin, width, width)])
        self.norms = nn.ModuleList([nn.GroupNorm(4, width) for _ in range(3)])
        self.proj = nn.Conv1d(2 * width, out, 1)

    def forward(self, img):
        x = img
        for conv, norm in zip(self.convs, self.norms):
            x = nn.functional.pad(x, (1, 1, 0, 0), mode="circular")
            x = nn.functional.pad(x, (0, 0, 2, 2))
            x = nn.functional.gelu(norm(conv(x)))
        return self.proj(torch.cat([x.mean(dim=3), x.amax(dim=3)], dim=1))


class SeqHead(nn.Module):
    """A sequence model over height in place of the U-Net: local convolutions at 1 cm, a BiGRU
    (kind gru) or a small transformer encoder (kind tf, a depthwise convolution before each layer
    gives the positions) at 4 cm, upsampled and joined with the local features. Same output as
    UNet1D: channel 0 the heat logit, channel 1 the offset in bins."""

    STRIDE = 4

    def __init__(self, cin: int, kind: str, local: int = 64, d: int = 96, layers: int = 2):
        super().__init__()
        if kind not in ("gru", "tf"):
            raise ValueError(f"unknown head {kind}")
        self.kind = kind
        self.local = _Block(cin, local)
        self.down = nn.Conv1d(local, d, self.STRIDE, stride=self.STRIDE)
        if kind == "gru":
            self.seq = nn.GRU(d, d // 2, num_layers=layers, batch_first=True, bidirectional=True,
                              dropout=0.1)
        else:
            self.pos = nn.ModuleList([nn.Conv1d(d, d, 7, padding=3, groups=d)
                                      for _ in range(layers)])
            self.seq = nn.ModuleList([nn.TransformerEncoderLayer(
                d, nhead=4, dim_feedforward=2 * d, dropout=0.1, activation="gelu",
                batch_first=True, norm_first=True) for _ in range(layers)])
        self.up = nn.ConvTranspose1d(d, local, self.STRIDE, stride=self.STRIDE)
        self.fuse = _Block(2 * local, local)
        self.head = nn.Conv1d(local, 2, 1)

    def forward(self, x):
        n = x.shape[-1]
        x = nn.functional.pad(x, (0, (-n) % self.STRIDE))
        loc = self.local(x)
        z = self.down(loc)  # (batch, d, L / stride)
        if self.kind == "gru":
            z = self.seq(z.transpose(1, 2))[0].transpose(1, 2)
        else:
            for pos, layer in zip(self.pos, self.seq):
                z = z + pos(z)
                z = layer(z.transpose(1, 2)).transpose(1, 2)
        return self.head(self.fuse(torch.cat([loc, self.up(z)], dim=1)))[..., :n]


class ImgUNet(nn.Module):
    """The pooled image encoding joined to the per centimetre channels, then the 1D U-Net (head
    unet) or a sequence head (gru or tf). The head keeps the attribute name unet so that the
    weights of cached U-Net nets still load."""

    def __init__(self, cin: int, cimg: int, enc_out: int = 32, head: str = "unet"):
        super().__init__()
        self.enc = ImgEncoder(cimg, out=enc_out)
        self.unet = UNet1D(cin + enc_out) if head == "unet" else SeqHead(cin + enc_out, head)

    def forward(self, x, img):
        return self.unet(torch.cat([x, self.enc(img)], dim=1))


DEFAULTS = {"steps": 1500, "batch": 32, "window": 1024, "lr": 2e-3, "wd": 1e-4,
            "pos_weight": 4.0, "offset_weight": 0.2, "seed": 0}




class SeqNet:
    """Fit on a set of trees, then predict a heatmap and an offset for any tree.

    img: true adds the image encoder (ImgUNet); head: gru or tf replaces its U-Net by a sequence
    head (SeqHead). zscale:
    {source: factor or "period"} trains and predicts on stretched heights (whorl.tree_scale),
    with the labels stretched for training and the predictions read back on the tree's own
    centimetre rows. Only set keys enter the cache key, so the cache keys of plain nets stay as
    they were. pred_zscale (not part of the key) stretches the trees only when predicting, for
    nets trained on plain heights. Stretched trees read whorl.frame_data. The options of
    rejected experiments (relief, pretrain, side) were removed and are refused.
    """

    def __init__(self, cache_dir=None, device=None, pred_zscale=None, **cfg):
        self.cfg = {**DEFAULTS, **cfg}
        self.img = bool(self.cfg.get("img", False))
        gone = sorted({"relief", "pretrain", "side"} & set(self.cfg))
        if gone:
            raise ValueError(f"removed net options: {gone}")
        if self.cfg.get("head", "unet") != "unet" and not self.img:
            raise ValueError("sequence heads need img: true")
        self.pred_zscale = pred_zscale
        self.cache_dir = cache_dir  # None: the versioned default, resolved when used
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _scale(self, tid, source, predict: bool = False) -> float:
        spec = self.pred_zscale if predict and self.pred_zscale else self.cfg.get("zscale")
        return whorl.tree_scale(tid, source, spec)

    def _raw(self, tid, j, scale):
        """Histograms, ra and image arrays of view j: the plain caches, or a frame file for a
        stretched tree."""
        if scale != 1.0:
            return whorl.frame_data(tid, j, scale)
        return whorl.view_data(tid, j, img=True)

    def _inputs(self, tid, source, p=1.0, seed=0):
        scale = self._scale(tid, source)
        key = (tid, p, seed) if scale == 1.0 else (tid, p, seed, scale)
        if key not in _INPUTS:
            if scale == 1.0:
                wd, ra = whorl.whorl_data(tid), whorl.seq_data(tid)
            else:
                wd = whorl.frame_data(tid, 0, scale)
                ra = wd["ra"]
            _INPUTS[key] = seq_input(wd, ra, source, p, seed)
        return _INPUTS[key]

    def _img(self, tid, source, p=1.0, seed=0):
        scale = self._scale(tid, source)
        key = (tid, p, seed, "img") + ((scale,) if scale != 1.0 else ())
        if key not in _INPUTS:
            dens = np.exp(self._inputs(tid, source, p, seed)[:, 1])  # column 1 is log_dens
            _INPUTS[key] = img_input(self._raw(tid, 0, scale), dens, p, seed)
        return _INPUTS[key]

    def _key(self, tids):
        k = {"t": sorted(tids), "c": self.cfg, "v": whorl.VERSION, "n": NET_VERSION,
             "d": dataversion.data_version()}
        return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:20]

    def fit(self, tids, src: dict, branch, inputs=None, lazy: bool = False, imgs=None):
        """inputs: optional dict tid -> list of channel arrays (one per thinning level); imgs the
        same for the image (img nets). lazy: only compute the cache key; the net is loaded or
        trained when a prediction is not in the prediction cache."""
        self.tids, self.src, self.branch = sorted(tids), src, branch
        self.given, self.given_img = inputs, imgs
        self.key = self._key(self.tids)
        self.net = None
        if not lazy:
            self._ensure()
        return self

    def _ensure(self):
        """Load or train the net (and the input scaling) unless that is done."""
        if self.net is not None:
            return
        tids, src = self.tids, self.src
        inputs = self.given or {t: [self._inputs(t, src[t], p, k) for k, p in enumerate(THIN)]
                                for t in tids}
        imgs = None
        if self.img:
            imgs = self.given_img or {t: [self._img(t, src[t], p, k) for k, p in enumerate(THIN)]
                                      for t in tids}
            n_img = imgs[tids[0]][0].shape[-1]
            alli = np.concatenate([imgs[t][0].reshape(-1, n_img) for t in tids])
            self.img_mu, self.img_sd = alli.mean(axis=0), alli.std(axis=0) + 1e-6
        allx = np.concatenate([inputs[t][0] for t in tids])
        self.mu = allx.mean(axis=0)
        self.sd = allx.std(axis=0) + 1e-6
        self.n_feat = allx.shape[1] - N_RA
        torch.manual_seed(self.cfg["seed"])  # the initial weights must not depend on earlier use
        self.net = self._build(allx.shape[1], n_img if self.img else 0).to(self.device)
        f = dataversion.resolve(self.cache_dir, "cnn") / f"{self.key}.pt"
        if os.environ.get("CACHED_NETS_ONLY") == "1" and not f.exists():
            raise RuntimeError(f"net {self.key} is not cached and CACHED_NETS_ONLY is set")
        self._load_or_train(f, tids, inputs, self.branch, imgs)

    def _build(self, cin: int, n_img: int) -> nn.Module:
        """The network for cin per centimetre channels and n_img image channels."""
        if self.img:
            return ImgUNet(cin, n_img, head=self.cfg.get("head", "unet"))
        return UNet1D(cin)

    def _augment(self, x, img, rng):
        """Training augmentation of one batch: a random sector roll of the radial by azimuth
        channels and of the image."""
        k = int(rng.integers(whorl.N_SECT))
        return rotate_ra(x, self.n_feat, k), (rotate_img(img, k) if img is not None else None)

    def _load_or_train(self, f, tids, inputs, branch, imgs=None):
        if f.exists():
            self.net.load_state_dict(torch.load(f, map_location=self.device, weights_only=True))
        else:
            if os.environ.get("CACHED_NETS_ONLY") == "1":
                raise RuntimeError(f"net {f.stem} is not cached and CACHED_NETS_ONLY is set")
            self._train(tids, inputs, branch, imgs)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp")  # jobs sharing the cache never
            torch.save(self.net.state_dict(), tmp)  # load a half written net
            tmp.replace(f)
        self.net.eval()  # a loaded net must not predict with dropout on

    def finetune(self, tids, src: dict, branch, steps: int = 300, lr: float = 5e-4, inputs=None):
        """A copy of this net trained further on the given trees only, with the same input scaling.
        Cached by the base net's key, the trees and the fine tuning settings. Plain nets only."""
        if self.img:
            raise ValueError("fine tuning is for plain nets")
        self._ensure()
        tids = sorted(tids)
        inputs = inputs or {t: [self._inputs(t, src[t], p, k) for k, p in enumerate(THIN)]
                            for t in tids}
        ft = copy.copy(self)
        ft.cfg = {**self.cfg, "steps": steps, "lr": lr}
        ft.net = copy.deepcopy(self.net)
        s = json.dumps({"base": self.key, "t": tids, "steps": steps, "lr": lr}, sort_keys=True)
        ft.key = "ft_" + hashlib.sha256(s.encode()).hexdigest()[:20]
        ft._load_or_train(dataversion.resolve(self.cache_dir, "cnn") / f"{ft.key}.pt", tids,
                          inputs, branch)
        return ft

    def _norm_img(self, img):
        """(n, N_AZ, N_IMG) image to the scaled (N_IMG, n, N_AZ) layout of the encoder."""
        return np.ascontiguousarray(((img - self.img_mu) / self.img_sd).transpose(2, 0, 1),
                                    dtype=np.float32)

    def _train(self, tids, inputs, branch, imgs=None):
        """Train self.net on the trees: random windows centred inside the labelled span, a random
        sector roll per batch."""
        c = self.cfg
        steps = int(c["steps"])
        rng = np.random.default_rng(c["seed"])
        torch.manual_seed(c["seed"])
        data = []
        for t in tids:
            lab = branch.loc[branch.TreeID == t, "Z"].to_numpy() * self._scale(t, self.src[t])
            n = len(inputs[t][0])
            heat, off, has = targets(n, lab)
            zc = (np.arange(n) + 0.5) * whorl.DZ
            mask = np.zeros(n, np.float32)
            if len(lab):
                mask[(zc >= lab.min() - 0.3) & (zc <= lab.max() + 0.3)] = 1.0
            xs = [((x - self.mu) / self.sd).astype(np.float32) for x in inputs[t]]
            ims = [self._norm_img(m) for m in imgs[t]] if imgs is not None else None
            data.append((xs, ims, heat, off, has, mask))
        win = c["window"]
        opt = torch.optim.AdamW(self.net.parameters(), lr=c["lr"], weight_decay=c["wd"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=steps)
        bce = nn.BCEWithLogitsLoss(reduction="none",
                                   pos_weight=torch.tensor(c["pos_weight"], device=self.device))
        self.net.train()
        for _ in range(steps):
            xb, ib, hb, ob, hasb, mb = [], [], [], [], [], []
            for _ in range(c["batch"]):
                xs, ims, heat, off, has, mask = data[rng.integers(len(data))]
                n = len(heat)
                span = max(1, round(win))
                inside = np.flatnonzero(mask)
                centre = rng.choice(inside) if len(inside) else rng.integers(n)
                start = int(np.clip(centre - rng.integers(span), 0, max(0, n - span)))
                rows = np.arange(start, min(n, start + win))
                v = rng.integers(len(xs))
                x = xs[v][rows]
                pad = win - len(x)
                xb.append(np.pad(x, ((0, pad), (0, 0))).T)
                if ims is not None:
                    ib.append(np.pad(ims[v][:, rows], ((0, 0), (0, pad), (0, 0))))
                for lst, arr in ((hb, heat), (ob, off), (hasb, has), (mb, mask)):
                    lst.append(np.pad(arr[rows], (0, pad)))
            x = torch.from_numpy(np.stack(xb)).to(self.device)
            img = torch.from_numpy(np.stack(ib)).to(self.device) if ims is not None else None
            x, img = self._augment(x, img, rng)
            h, o, hs, m = (torch.from_numpy(np.stack(v)).to(self.device) for v in (hb, ob, hasb, mb))
            out = self.net(x, img) if img is not None else self.net(x)
            loss_h = (bce(out[:, 0], h) * m).sum() / m.sum().clamp(min=1.0)
            om = hs * m
            loss_o = (torch.abs(out[:, 1] - o) * om).sum() / om.sum().clamp(min=1.0)
            loss = loss_h + c["offset_weight"] * loss_o
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        self.net.eval()

    @torch.no_grad()
    def _forward(self, x, img=None, rotations=(0,)):
        """Heat probability and offset for each rotation of one scaled input: (len(rot), n)."""
        xt = torch.from_numpy(x.T[None]).to(self.device)
        xb = torch.cat([rotate_ra(xt, self.n_feat, k) for k in rotations])
        if img is not None:
            it = torch.from_numpy(self._norm_img(img)[None]).to(self.device)
            out = self.net(xb, torch.cat([rotate_img(it, k) for k in rotations]))
        else:
            out = self.net(xb)
        out = out.float().cpu().numpy()
        return 1.0 / (1.0 + np.exp(-out[:, 0])), out[:, 1]

    def _view(self, tid, source, j):
        """Scaled channels (and the image) of view j of a tree, on its prediction heights."""
        scale = self._scale(tid, source, predict=True)
        if j == 0 and scale == self._scale(tid, source):
            x = self._inputs(tid, source)
            img = self._img(tid, source) if self.img else None
        else:
            key = (tid, 1.0, 0, "view", j) + ((scale,) if scale != 1.0 else ())
            if key not in _INPUTS:
                d = self._raw(tid, j, scale)
                x = seq_input(d, d["ra"], source)
                _INPUTS[key] = (x, img_input(d, np.exp(x[:, 1])))
            x, img = _INPUTS[key]
            img = img if self.img else None
        return ((x - self.mu) / self.sd).astype(np.float32), img

    def view_preds(self, tid, source) -> tuple:
        """Heat and offset of every view, (2 * N_VIEWS, n): for each axis view j, first the
        unrotated prediction, then the mean over all N_SECT rotations. Predictions of a stretched
        tree are read back at the tree's own centimetre rows (offsets in its own centimetres)."""
        self._ensure()
        scale = self._scale(tid, source, predict=True)
        hs, os_ = [], []
        for j in range(N_VIEWS):
            x, img = self._view(tid, source, j)
            h, o = self._forward(x, img, tuple(range(whorl.N_SECT)))
            hs += [h[0], h.mean(axis=0)]
            os_ += [o[0], o.mean(axis=0)]
        return self._own_rows(tid, scale, np.stack(hs), np.stack(os_))

    @staticmethod
    def _own_rows(tid, scale, heat, off):
        """Heat and offset rows (views, n stretched) read back at the tree's own centimetres."""
        if scale == 1.0:
            return heat, off
        n = len(whorl.whorl_data(tid)["hist_s"])
        return (np.stack([whorl.to_base_grid(v, n, scale) for v in heat]),
                np.stack([whorl.to_base_grid(v, n, scale) / scale for v in off]))

    def _pred_file(self, tid, source=None):
        scale = 1.0 if source is None else self._scale(tid, source, predict=True)
        tag = "" if scale == 1.0 else f"_s{scale:.2f}"
        return dataversion.resolve(self.cache_dir, "cnnpred") / self.key / \
            f"{tid}_p{PRED_VERSION}_q{whorl.VERSION}_m{whorl.IMG_VERSION}_g{geometry.VERSION}{tag}.npz"

    def cached_views(self, tid, source) -> tuple:
        """view_preds from the prediction cache, computed and saved when missing."""
        f = self._pred_file(tid, source)
        if f.exists():
            with np.load(f, allow_pickle=False) as d:
                return d["heat"], d["off"].astype(np.float32)
        h, o = self.view_preds(tid, source)
        io.savez_atomic(f, heat=h.astype(np.float32), off=o.astype(np.float16))
        return h, o

    def predict(self, tid, source, tta: str = "none", cache: bool = False):
        """Heat probability and offset (in bins) per centimetre for one tree, averaged over the
        views of tta (none, rot, shift or both). cache: read and write the prediction cache."""
        if tta not in TTA:
            raise ValueError(f"unknown tta {tta}")
        if tta == "none" and not cache:
            self._ensure()
            x, img = self._view(tid, source, 0)
            h, o = self._own_rows(tid, self._scale(tid, source, predict=True),
                                  *self._forward(x, img))
            return h[0], o[0]
        h, o = self.cached_views(tid, source) if cache else self.view_preds(tid, source)
        rows = {"none": [0], "rot": [1], "shift": list(range(0, 2 * N_VIEWS, 2)),
                "both": list(range(1, 2 * N_VIEWS, 2))}[tta]
        return h[rows].mean(axis=0), o[rows].mean(axis=0)


class NetSet:
    """Several seeds of SeqNet whose heat and offset are averaged.

    seeds: the net seeds (the cfg seed, default 0, when None).
    train_sources: only training trees of these sources train the nets (all when None).
    finetune: {"sources": [...], "steps": n, "lr": x}: for each listed source, each net is fine
              tuned on that source's training trees and those copies predict its trees.
    tta: test time views averaged (SeqNet.predict): none, rot, shift or both.
    pred_cache: read and write the prediction cache; nets are then loaded or trained only for
              predictions that are not cached.
    pred_zscale: {source: factor or "period"}: trees stretched only when predicting.
    """

    def __init__(self, seeds=None, train_sources=None, finetune=None, cache_dir=None, device=None,
                 tta="none", pred_cache=False, pred_zscale=None, **cfg):
        seed = cfg.pop("seed", 0)
        self.seeds = list(seeds) if seeds else [seed]
        self.train_sources = set(train_sources) if train_sources else None
        self.ft_cfg = dict(finetune or {})
        self.net_cls = SeqNet
        if tta not in TTA:
            raise ValueError(f"unknown tta {tta}")
        self.tta, self.pred_cache = tta, bool(pred_cache)
        self.pred_zscale = pred_zscale
        self.cfg, self.cache_dir, self.device = cfg, cache_dir, device

    def fit(self, tids, src: dict, branch, inputs=None):
        base = [t for t in tids if self.train_sources is None or src[t] in self.train_sources]
        lazy = self.pred_cache and not self.ft_cfg.get("sources")
        self.base = [self.net_cls(self.cache_dir, self.device, self.pred_zscale,
                                  **{**self.cfg, "seed": s})
                     .fit(base, src, branch, inputs, lazy=lazy) for s in self.seeds]
        self.ft = {}
        for source in self.ft_cfg.get("sources", []):
            ts = [t for t in tids if src[t] == source]
            if len(ts) >= 3:
                self.ft[source] = [n.finetune(ts, src, branch, self.ft_cfg.get("steps", 300),
                                              self.ft_cfg.get("lr", 5e-4), inputs)
                                   for n in self.base]
        return self

    def predict(self, tid, source):
        out = [n.predict(tid, source, self.tta, self.pred_cache)
               for n in self.ft.get(source, self.base)]
        return np.mean([o[0] for o in out], axis=0), np.mean([o[1] for o in out], axis=0)
