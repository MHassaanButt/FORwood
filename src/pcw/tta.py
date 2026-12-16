"""Mirror test time views of the image net: the azimuth axis reversed.

The net reads the radial by azimuth channels (bands by N_SECT sectors) and the unrolled image
(height by N_AZ azimuth bins). The mirror view reverses the sector order of every radial band and
the azimuth order of the image, so a tree is seen as in a mirror. Heat and offset are read along
height, which the mirror leaves alone, so the mirror predictions average with the plain ones.
Predictions are cached next to the net prediction cache, by net key and tree.
"""
from __future__ import annotations

import numpy as np
import torch

from pcw import dataversion, io, seqmodel, whorl


def flip_ra(x: torch.Tensor, n_feat: int) -> torch.Tensor:
    """Reverse the sector axis of the radial by azimuth channels. x: (batch, C, L)."""
    ra = x[:, n_feat:].reshape(x.shape[0], -1, whorl.N_SECT, x.shape[2]).flip(2)
    return torch.cat([x[:, :n_feat], ra.reshape(x.shape[0], -1, x.shape[2])], dim=1)


def flip_img(img: torch.Tensor) -> torch.Tensor:
    """Reverse the azimuth axis of an image batch (batch, C, L, N_AZ)."""
    return img.flip(3)


@torch.no_grad()
def mirror_forward(net, x: np.ndarray, img: np.ndarray) -> tuple:
    """Heat probability and offset of one scaled view with the azimuth axis reversed, (n,) each."""
    xt = flip_ra(torch.from_numpy(x.T[None]).to(net.device), net.n_feat)
    it = flip_img(torch.from_numpy(net._norm_img(img)[None]).to(net.device))
    out = net.net(xt, it).float().cpu().numpy()
    return 1.0 / (1.0 + np.exp(-out[0, 0])), out[0, 1]


def mirror_file(net, tid: str):
    return dataversion.resolve(net.cache_dir, "cnnpred").parent / "mirror" / net.key / f"{tid}.npz"


def mirror_views(net, tid: str, source: str) -> tuple:
    """Mirror heat and offset of the N_VIEWS axis views, (N_VIEWS, n) each, from the cache or
    computed (net loaded) and saved. Only for nets on plain heights."""
    f = mirror_file(net, tid)
    if f.exists():
        with np.load(f, allow_pickle=False) as d:
            return d["heat"], d["off"].astype(np.float32)
    if net._scale(tid, source, predict=True) != 1.0:
        raise ValueError("mirror views are for nets on plain heights")
    net._ensure()
    hs, os_ = zip(*[mirror_forward(net, *net._view(tid, source, j))
                    for j in range(seqmodel.N_VIEWS)])
    heat, off = np.stack(hs).astype(np.float32), np.stack(os_)
    io.savez_atomic(f, heat=heat, off=off.astype(np.float16))
    return heat, off.astype(np.float16).astype(np.float32)


def average_views(plain_heat, plain_off, mirror_heat, mirror_off) -> tuple:
    """The cached view arrays (2 * N_VIEWS rows: per axis view the unrotated row, then the
    rotation mean) with every unrotated row replaced by the mean of plain and mirror."""
    rows = list(range(0, 2 * seqmodel.N_VIEWS, 2))
    heat, off = np.array(plain_heat, copy=True), np.array(plain_off, copy=True)
    heat[rows] = (heat[rows] + mirror_heat) / 2
    off[rows] = (off[rows] + mirror_off) / 2
    return heat, off


def install(skip_sources=("NO",)) -> None:
    """Make SeqNet.cached_views return the mirror averaged views (the plain ones from the cache).
    skip_sources: sources left plain (their net heat has no weight in the model). Installing a
    second time changes nothing (the views must not be averaged twice)."""
    plain = seqmodel.SeqNet.cached_views
    if getattr(plain, "mirror_installed", False):
        return

    def cached_views(self, tid, source):
        h, o = plain(self, tid, source)
        if source in skip_sources:
            return h, o
        return average_views(h, o, *mirror_views(self, tid, source))

    cached_views.mirror_installed = True
    seqmodel.SeqNet.cached_views = cached_views
