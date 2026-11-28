"""Evolving the Stain Map (ESM): core script for data preparation and training runs.

Run it in one of three ways:
    python esm_core.py --prepare --out DATA_DIR [--full]
    python esm_core.py --runs B-cmamae-s0,B-ga-s1 --data DATA_DIR --out OUT --gpu 0
    python esm_core.py --smoke          (tiny synthetic test, runs on the CPU)

Sources (official code and docs this file adapts):
- WILDS Camelyon17 loader: https://github.com/p-lambda/wilds (get_dataset, metadata_fields, split_array)
- torchvision models: https://pytorch.org/vision/stable/models.html (resnet18 ImageNet weights, densenet121)
- H&E colour deconvolution matrix: scikit-image skimage.color.rgb2hed (rgb_from_hed; Ruifrok & Johnston 2001)
- kornia: kornia.filters.filter2d / gaussian_blur2d / laplacian, kornia.enhance.jpeg_codec_differentiable
- pyribs: https://docs.pyribs.org (GridArchive, EvolutionStrategyEmitter for CMA-MAE, GaussianEmitter, Scheduler)
- mealpy 3: https://mealpy.readthedocs.io (FloatVar, Optimizer.solve, starting_solutions)
GLUE (custom code, flagged with "# GLUE"): the genome decoder, descriptors and realism bounds, archive
re-scoring, the exact evaluation budget, the run list and the worker split.
"""
import argparse, copy, glob, hashlib, json, math, os, random, subprocess, sys, time, traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------
# Run list (fixed; every worker uses the same list)                                        # GLUE
# ----------------------------------------------------------------------------------------------
ARMS_B = ["cmamae", "ga", "erm", "hedjitter", "random13", "mapelites", "cmaes_hard",
          "de", "pso", "abc", "acor", "gwo"]
SEEDS_B = [0, 1, 2, 3, 4]
ARMS_C = ["erm", "hedjitter", "random13", "cmamae"]
SEEDS_C = [0, 1, 2]
RUNS_B = [f"B-{a}-s{s}" for s in SEEDS_B for a in ARMS_B]    # dev track (ResNet-18 ImageNet, subset)
RUNS_C = [f"C-{a}-s{s}" for s in SEEDS_C for a in ARMS_C]    # official-style track (DenseNet-121 scratch, full)
RUNS_C += [f"C-{a}-s{s}" for s in (3, 4) for a in ("cmamae", "random13", "hedjitter")]   # added 28 Nov 2026: 2 more seeds for the 3 augmentation arms (ERM: 3 seeds, collapsed); all seeds reported


# v3 tracks (paper/REVIEW_AND_PLAN_V3.md, 28 Nov 2026)
ARMS_B2 = ["targeted", "hedlight", "hedstrong",                          # baselines ported from published code
           "randk1", "randk4", "randk16", "randk64", "randk256",         # diversity dose (frozen pool of K genomes)
           "hard64", "rand64", "easy64",                                 # hardness at fixed pool size
           "r13_stain", "r13_nostain", "r13_notone", "r13_nooptics", "r13_noacq",   # which gene groups matter
           "cmamae_x0", "qdcover"]                                       # QD fixed: random start / diversity-only
RUNS_B2 = [f"B2-{a}-s{s}" for s in SEEDS_B for a in ARMS_B2]            # Track B recipe, official split
FOLDS = {0: (1, (2, 3, 4)), 1: (2, (0, 3, 4)), 2: (1, (0, 3, 4)), 3: (4, (0, 1, 2)), 4: (3, (0, 1, 2))}  # test: (val, train)
ARMS_F = ["erm", "targeted", "random13", "cmamae", "mapelites", "pso", "r13_stain", "r13_nostain"]
SEEDS_F = [0, 1, 2]
RUNS_F = ["X-scan-s0"] + [f"F{t}-{a}-s{s}" for s in SEEDS_F for t in FOLDS for a in ARMS_F]   # rotation folds
ARMS_W = ["erm", "targeted", "random13", "cmamae"]
RUNS_W = [f"W-{a}-s{s}" for s in range(5) for a in ARMS_W]              # official WILDS/Gao recipe
# W2 (pre-registered in PREREG_W2.md, 28 Nov 2026): the same W training, read out three ways (val-selected raw
# checkpoint; SWA = weights averaged over epochs 5-9; SWA + test-time augmentation with the arm's own augmentation).
# New seeds 10-19 (independent of W). Seed-major order, so complete seed blocks finish first; ERM last (5 seeds).
ARMS_W2 = ["cmamae", "targeted", "random13"]
RUNS_W2 = [f"W2-{a}-s{s}" for s in range(10, 20) for a in ARMS_W2] + [f"W2-erm-s{s}" for s in range(10, 15)]
# Round 3 (pre-registered in PREREG_W3.md, 28 Nov 2026): the W2 recipe unchanged (SWA readout), no TTA.
#   W3  = official split, one new arm: r13gao (random13 pool + Gao's stain jitter, one family per view), seeds 10-19.
#   L3 / L0 = leave-one-hospital-out on full data. L3 trains on hospitals 0, 1, 2 and tests hospitals 3 and 4 from
#   the same run; L0 trains on 2, 3, 4 and tests hospital 0. (Hospitals 1 and 2 are covered by the W2 runs.)
# Order = priority: first union seeds, then the LOHO seed blocks, then the remaining union seeds, ERM last.
LOHO = {"L0": ((2, 3, 4), ((0, 1),)), "L3": ((0, 1, 2), ((3, 4), (4, 3)))}   # train hospitals; (test, validation) pairs
ARMS_L = ["cmamae", "random13", "targeted", "r13gao"]
RUNS_W3 = ([f"W3-r13gao-s{s}" for s in range(10, 15)]
           + [f"{e}-{a}-s{s}" for s in (20, 21, 22) for a in ARMS_L for e in ("L3", "L0")]
           + [f"W3-r13gao-s{s}" for s in range(15, 20)]
           + [f"{e}-erm-s{s}" for s in (20, 21) for e in ("L3", "L0")])


def run_lists():
    """Run lists by family; a worker's plan is the concatenation in the order given by --exps."""
    return {"B": RUNS_B, "C": RUNS_C, "B2": RUNS_B2, "F": RUNS_F, "W": RUNS_W, "W2": RUNS_W2, "W3": RUNS_W3}


def parse_run(run_id):
    exp, arm, s = run_id.split("-")
    return exp, arm, int(s[1:])


def family(exp):
    """F0..F4 (rotation folds) -> F; L0, L3 (leave-one-hospital-out) -> L; every other name is its own family."""
    return exp[:1] if exp[:1] in ("F", "L") and exp[1:].isdigit() else exp


def cfg_key(exp):
    """Which CFG entry an experiment uses (B2 = Track B recipe with new arms)."""
    return {"B2": "B"}.get(family(exp), family(exp))


def worker_share(runs, worker_id, n_workers):
    return [r for i, r in enumerate(runs) if i % n_workers == worker_id - 1]


# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
CFG = {
    "B": dict(arch="resnet18_imagenet", epochs=5, batch=128, lr=0.01, wd=1e-4, train_key="train"),
    "C": dict(arch="densenet121_scratch", epochs=5, batch=128, lr=0.004, wd=1e-2, train_key="trainfull"),
    "F": dict(arch="resnet18_imagenet", epochs=5, batch=128, lr=0.01, wd=1e-4, train_key="fold"),
    # W = the published Camelyon17 recipe (WILDS config; Gao et al. fork: batch 128, lr 0.0039, 10 epochs, constant lr)
    "W": dict(arch="densenet121_scratch", epochs=10, batch=128, lr=0.0039, wd=1e-2, train_key="trainfull",
              nesterov=False, sched="const", ema_eval=False, views=1, geo=False, test_each_epoch=True),
    # W2 = W training unchanged + extra readouts (SWA over epochs 5-9 with BN recomputed; SWA + own-augmentation TTA)
    "W2": dict(arch="densenet121_scratch", epochs=10, batch=128, lr=0.0039, wd=1e-2, train_key="trainfull",
               nesterov=False, sched="const", ema_eval=False, views=1, geo=False, test_each_epoch=False,
               swa_start=5, swa_bn_batches=200, tta_views=8),
    # W3 / L = the W2 recipe unchanged; no TTA readout (it did not help in W2); two more SWA windows (epochs 3-9
    # and 7-9) are read out as a sensitivity check only. L = leave-one-hospital-out training sets (LOHO above).
    "W3": dict(arch="densenet121_scratch", epochs=10, batch=128, lr=0.0039, wd=1e-2, train_key="trainfull",
               nesterov=False, sched="const", ema_eval=False, views=1, geo=False, test_each_epoch=False,
               swa_start=5, swa_bn_batches=200, tta_views=0, swa_extra=(3, 7)),
    "L": dict(arch="densenet121_scratch", epochs=10, batch=128, lr=0.0039, wd=1e-2, train_key="loho",
              nesterov=False, sched="const", ema_eval=False, views=1, geo=False, test_each_epoch=False,
              swa_start=5, swa_bn_batches=200, tta_views=0, swa_extra=(3, 7)),
    "X": dict(arch="none", epochs=0, batch=0, lr=0, wd=0, train_key="none"),       # analysis-only run
    "views": 2,            # archive views per patch per step (augmenting arms)
    "clean_frac": 0.25,    # share of views left clean
    "budget": 600,         # new candidate evaluations per archive update (every arm; raised from 200 after the first real runs: map coverage 9%)
    "probe": 64,           # probe patches per candidate (same batch for all candidates of an update)
    "pool_k": 32,          # pool size for hardest-only arms
    "grid": (16, 16),
    "ema": 0.995,
    "mc_teacher_acc": 0.6, # minimal criterion: the teacher must still classify the transformed probe
    "tmin": -1.0,          # archive threshold_min (regret below this is rejected)
    "emitters": 5, "emitter_batch": 20, "pop": 20,
}

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------------------------
# Data preparation (worker 1, once)
# ----------------------------------------------------------------------------------------------
def sha_of_arrays(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def prepare(out, root, full=False, n_per_hosp=10000, n_val=10000, seed=0):
    from concurrent.futures import ThreadPoolExecutor
    from wilds import get_dataset
    os.makedirs(out, exist_ok=True); os.makedirs(root, exist_ok=True)
    ds = get_dataset("camelyon17", download=True, root_dir=root)
    meta = ds.metadata_array.numpy()
    fields = list(ds.metadata_fields)
    hosp, slide = meta[:, fields.index("hospital")], meta[:, fields.index("slide")]
    y, split = ds.y_array.numpy(), np.asarray(ds.split_array)
    rng = np.random.default_rng(seed)
    tr = []
    for h in (0, 3, 4):
        for c in (0, 1):
            idx = np.where((split == 0) & (hosp == h) & (y == c))[0]
            tr.append(rng.choice(idx, n_per_hosp // 2, replace=False))
    sets = {"train": np.sort(np.concatenate(tr)),
            "val": np.sort(rng.choice(np.where(split == 3)[0], n_val, replace=False)),
            "test": np.where(split == 2)[0]}
    if full:
        sets["trainfull"] = np.where(split == 0)[0]
        sets["valfull"] = np.where(split == 3)[0]
    info = {"wilds_split_counts": {k: int((split == v).sum()) for k, v in ds.split_dict.items()}}
    for name, idx in sets.items():
        t0 = time.time()
        X = np.lib.format.open_memmap(f"{out}/{name}_x.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(idx), 96, 96, 3))
        def load(j):
            return np.asarray(ds.get_input(int(j)).convert("RGB"), dtype=np.uint8)
        with ThreadPoolExecutor(16) as ex:
            for i, arr in enumerate(ex.map(load, idx, chunksize=256)):
                X[i] = arr
        X.flush(); del X
        for k, v in (("idx", idx), ("y", y[idx]), ("hosp", hosp[idx]), ("slide", slide[idx])):
            np.save(f"{out}/{name}_{k}.npy", v.astype(np.int64))
        info[name] = {"n": int(len(idx)), "sha_idx": sha_of_arrays(idx), "sec": round(time.time() - t0)}
        print(name, info[name], flush=True)
    info["sha_all"] = sha_of_arrays(*[sets[k] for k in sorted(sets)])
    json.dump(info, open(f"{out}/esm_meta.json", "w"), indent=1)
    print("PREPARED", info["sha_all"], flush=True)


def find_data_dir(explicit=None):
    if explicit and os.path.exists(os.path.join(explicit, "esm_meta.json")):
        return explicit
    for pat in ["/kaggle/input/**/esm_meta.json", "/content/esm_data/**/esm_meta.json", "esm_data/esm_meta.json"]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("esm_meta.json not found: attach the prepare notebook output")


def load_split(d, name):
    meta = json.load(open(f"{d}/esm_meta.json"))
    idx = np.load(f"{d}/{name}_idx.npy")
    assert sha_of_arrays(idx) == meta[name]["sha_idx"], f"checksum mismatch for {name}: wrong data"
    X = np.load(f"{d}/{name}_x.npy", mmap_mode="r")
    return dict(x=X, y=np.load(f"{d}/{name}_y.npy"), hosp=np.load(f"{d}/{name}_hosp.npy"),
                slide=np.load(f"{d}/{name}_slide.npy"))


def smoke_data(n_train=192, n_val=64, n_test=96):                                     # GLUE
    rng = np.random.default_rng(0)
    def make(n, hosps):
        y = rng.integers(0, 2, n); h = rng.choice(hosps, n)
        base = np.array([[200, 120, 180], [230, 170, 210]])[y]          # purple-ish vs pink-ish
        x = np.clip(base[:, None, None, :] + rng.normal(0, 25, (n, 96, 96, 3)) + h[:, None, None, None] * 3, 0, 255)
        return dict(x=x.astype(np.uint8), y=y, hosp=h, slide=h * 10 + rng.integers(0, 3, n))
    return make(n_train, [0, 3, 4]), make(n_val, [1]), make(n_test, [2])


# ----------------------------------------------------------------------------------------------
# Stain + scanner genome (13 genes in [0,1])                                                # GLUE
# order: stain (optical density) -> gain, contrast, white balance -> scale -> blur -> sharpen -> noise -> JPEG
# ----------------------------------------------------------------------------------------------
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_RGB_FROM_HED[2] = np.cross(_RGB_FROM_HED[0], _RGB_FROM_HED[1])   # as in skimage.color
RGB_FROM_HED = torch.tensor(_RGB_FROM_HED, dtype=torch.float32)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)
GENES = ["logscale_H", "logscale_E", "shift_H", "shift_E", "rot_deg", "gain", "contrast", "cast",
         "blur_r", "sharpen", "noise", "jpeg_q", "scale"]
LO = np.array([math.log(0.5), math.log(0.5), -0.15, -0.15, -20, 0.65, 0.6, -0.06, 0.0, 0.0, 0.0, 50, 0.9])
HI = np.array([math.log(1.8), math.log(1.8), 0.15, 0.15, 20, 1.35, 1.4, 0.06, 2.0, 1.0, 0.04, 95, 1.1])
IDENTITY = np.clip((np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 95, 1.0]) - LO) / (HI - LO), 0, 1)


def decode(g):
    lo, hi = torch.tensor(LO, dtype=torch.float32, device=g.device), torch.tensor(HI, dtype=torch.float32, device=g.device)
    return lo + g.clamp(0, 1) * (hi - lo)


def to_conc(x):
    od = -torch.log(x.clamp(min=1e-6))
    return torch.einsum("bchw,cs->bshw", od, HED_FROM_RGB.to(x))


def apply_stain(x, sH, sE, bH, bE, rot):
    conc = to_conc(x)
    cH = conc[:, 0] * sH[:, None, None] + bH[:, None, None]
    cE = conc[:, 1] * sE[:, None, None] + bE[:, None, None]
    conc = torch.stack([cH, cE, conc[:, 2]], 1)
    M = RGB_FROM_HED.to(x)
    h, e = M[0], M[1]
    hn = h / h.norm(); ep = e - (e @ hn) * hn; ep = ep / ep.norm()
    hrot = torch.cos(rot)[:, None] * h[None] + torch.sin(rot)[:, None] * ep[None] * h.norm()
    Mb = M[None].repeat(x.shape[0], 1, 1); Mb[:, 0] = hrot
    return torch.exp(-torch.einsum("bshw,bsc->bchw", conc, Mb)).clamp(0, 1)


def disk_kernels(r, k=5):
    c = torch.arange(k, device=r.device, dtype=torch.float32) - k // 2
    d = torch.sqrt(c[None, :] ** 2 + c[:, None] ** 2)[None]
    w = (r[:, None, None] + 0.5 - d).clamp(0, 1)
    return w / w.sum(dim=(1, 2), keepdim=True)


def apply_genome(x, g):
    import kornia
    p = decode(g)
    y = apply_stain(x, torch.exp(p[:, 0]), torch.exp(p[:, 1]), p[:, 2], p[:, 3], p[:, 4] * math.pi / 180)
    y = y * p[:, 5, None, None, None]
    m = y.mean(dim=(1, 2, 3), keepdim=True)
    y = (y - m) * p[:, 6, None, None, None] + m
    wb = torch.stack([1 + p[:, 7], torch.ones_like(p[:, 7]), 1 - p[:, 7]], 1)[:, :, None, None]
    y = (y * wb).clamp(0, 1)
    th = torch.zeros(x.shape[0], 2, 3, device=x.device)
    th[:, 0, 0] = 1 / p[:, 12]; th[:, 1, 1] = 1 / p[:, 12]
    y = F.grid_sample(y, F.affine_grid(th, y.shape, align_corners=False), mode="bilinear",
                      padding_mode="reflection", align_corners=False)
    y = kornia.filters.filter2d(y, disk_kernels(p[:, 8]), border_type="reflect")
    bl = kornia.filters.gaussian_blur2d(y, (5, 5), (1.0, 1.0))
    y = (y + p[:, 9, None, None, None] * (y - bl)).clamp(0, 1)
    y = (y + torch.randn_like(y) * p[:, 10, None, None, None] * torch.sqrt(y.clamp(min=1e-4))).clamp(0, 1)
    y = kornia.enhance.jpeg_codec_differentiable(y, p[:, 11].contiguous())
    return y.clamp(0, 1)


def hed_jitter(x, sigma=0.1):
    """OLD sprint baseline, kept only for the epoch-0 warm-up of pool arms and for reproducing the sprint runs.
    It is NOT the published H&E jitter: OD = -ln(P) (no 255 / ln(1e6) scaling), so it is far weaker
    (REVIEW_AND_PLAN_V3.md §3.1). Use stain_jitter_gao / hed_tellez for baselines."""
    B = x.shape[0]; u = lambda: (torch.rand(B, device=x.device) * 2 - 1) * sigma
    return apply_stain(x, 1 + u(), 1 + u(), u(), u(), torch.zeros(B, device=x.device))


# Published stain-jitter baselines, ported from their reference code.
# Ruifrok & Johnston matrix as used by both references (3rd row as published, no cross product).
_M_RJ = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_M_RJ_INV = torch.linalg.inv(_M_RJ)
_SK_LOG = math.log(1e-6)                     # skimage separate_stains/combine_stains log_adjust


def stain_jitter_gao(x, sigma=0.1):
    """Batched port of StainColorJitter (Gao et al. 2023; i-gao/targeted-augs,
    examples/data_augmentation/stain_color_jitter.py): S = -log(255 P + eps) M^-1, S' = alpha S + beta with
    alpha ~ U(1-s, 1+s), beta ~ U(-s, s) for each of the 3 stain channels, P' = (exp(-S' M) - eps) / 255, clipped.
    x: (B,3,H,W) in [0,1]; one (alpha, beta) per image, as in the per-image reference."""
    eps, B = 1e-6, x.shape[0]
    M, Minv = _M_RJ.to(x), _M_RJ_INV.to(x)
    S = torch.einsum("bchw,cs->bshw", -torch.log(255 * x + eps), Minv)
    alpha = 1 + (torch.rand(B, 3, device=x.device) - 0.5) * 2 * sigma
    beta = (torch.rand(B, 3, device=x.device) - 0.5) * 2 * sigma
    Sp = S * alpha[:, :, None, None] + beta[:, :, None, None]
    return ((torch.exp(-torch.einsum("bshw,sc->bchw", Sp, M)) - eps) / 255).clamp(0, 1)


def hed_tellez(x, sigma):
    """HED colour augmentation of Tellez et al. (2018, 2019): skimage rgb2hed (OD / ln(1e6), negatives clipped),
    per-channel alpha*s + beta with alpha ~ U(1-s, 1+s), beta ~ U(-s, s), then skimage hed2rgb.
    HED-light: sigma 0.05; HED-strong: sigma 0.2 (as in CASA's baselines)."""
    B = x.shape[0]
    M, Minv = _M_RJ.to(x), _M_RJ_INV.to(x)
    st = torch.einsum("bchw,cs->bshw", torch.log(x.clamp(min=1e-6)) / _SK_LOG, Minv).clamp(min=0)
    a = 1 + (torch.rand(B, 3, device=x.device) * 2 - 1) * sigma
    b = (torch.rand(B, 3, device=x.device) * 2 - 1) * sigma
    st = st * a[:, :, None, None] + b[:, :, None, None]
    return torch.exp(-torch.einsum("bshw,sc->bchw", st * (-_SK_LOG), M)).clamp(0, 1)


def test_baselines():
    """Checks the ports against NumPy transcriptions of the reference code (run by --smoke)."""
    rng = np.random.default_rng(0)
    img = rng.uniform(0.05, 1.0, (3, 96, 96)).astype(np.float32)
    x = torch.from_numpy(img)[None]
    # 1) sigma = 0 is the identity for Gao's formula (no clipping inside)
    assert (stain_jitter_gao(x, 0.0) - x).abs().max() < 1e-3
    # 2) fixed alpha/beta: compare with Gao's per-image code (P.T @ Minv, Sp @ M, .T back)
    torch.manual_seed(1); out = stain_jitter_gao(x, 0.1)[0].numpy()
    torch.manual_seed(1); alpha = 1 + (torch.rand(1, 3) - 0.5) * 0.2; beta = (torch.rand(1, 3) - 0.5) * 0.2
    M = _M_RJ.numpy(); Minv = np.linalg.inv(M)
    S = -(np.log(255 * img.T + 1e-6)) @ Minv
    ref = np.clip(((np.exp(-(S * alpha.numpy()[0] + beta.numpy()[0]) @ M) - 1e-6).T / 255), 0, 1)
    assert np.abs(out - ref).max() < 1e-3, np.abs(out - ref).max()
    # 3) skimage round trip (sigma = 0) is close to the identity on tissue-like colours
    t = torch.tensor([0.80, 0.55, 0.75]).view(1, 3, 1, 1).repeat(1, 1, 8, 8)
    assert (hed_tellez(t, 0.0) - t).abs().max() < 0.05
    # 4) strength order: our old jitter << Gao's on a mid-grey image
    g = torch.full((64, 3, 16, 16), 0.5)
    d_old = (hed_jitter(g, 0.1) - g).abs().mean().item(); d_gao = (stain_jitter_gao(g, 0.1) - g).abs().mean().item()
    assert d_gao > 3 * d_old, (d_old, d_gao)
    print(f"baseline ports OK (mean |change| on grey: old {d_old:.3f}, Gao {d_gao:.3f}, "
          f"HED-light {(hed_tellez(g, 0.05) - g).abs().mean().item():.3f}, "
          f"HED-strong {(hed_tellez(g, 0.2) - g).abs().mean().item():.3f})", flush=True)


def geo(x):
    """Flips and 90-degree rotations (label-preserving; used by every arm)."""
    if random.random() < 0.5: x = x.flip(3)
    if random.random() < 0.5: x = x.flip(2)
    return torch.rot90(x, random.randint(0, 3), (2, 3))


# ----------------------------------------------------------------------------------------------
# Descriptors and realism bounds (training hospitals only)                                  # GLUE
# ----------------------------------------------------------------------------------------------
def image_stats(x):
    """Per-image stats: [p95 H concentration, log Laplacian variance, mean E concentration, R-B cast]."""
    import kornia
    c = to_conc(x)
    d1 = torch.quantile(c[:, 0].flatten(1), 0.95, dim=1)
    gray = x.mean(1, keepdim=True)
    d2 = torch.log(kornia.filters.laplacian(gray, 3).flatten(1).var(dim=1) + 1e-8)
    d3 = c[:, 1].flatten(1).mean(1)
    d4 = (x[:, 0] - x[:, 2]).flatten(1).mean(1)
    return torch.stack([d1, d2, d3, d4], 1)


def realism_bounds(train_x, device, n=2000, q=0.003, widen=0.25):
    idx = np.random.default_rng(123).choice(len(train_x), min(n, len(train_x)), replace=False)
    st = []
    for i in range(0, len(idx), 256):
        xb = torch.from_numpy(np.ascontiguousarray(train_x[np.sort(idx[i:i + 256])])).to(device)
        st.append(image_stats(xb.permute(0, 3, 1, 2).float() / 255))
    st = torch.cat(st)
    lo, hi = torch.quantile(st, q, dim=0), torch.quantile(st, 1 - q, dim=0)
    w = hi - lo
    return (lo - widen * w).cpu().numpy(), (hi + widen * w).cpu().numpy()


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def make_model(arch, smoke=False):
    import torchvision
    if arch == "resnet18_imagenet":
        w = None if smoke else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        m = torchvision.models.resnet18(weights=w); m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        m = torchvision.models.densenet121(weights=None); m.classifier = nn.Linear(m.classifier.in_features, 2)
    return m


def norm(x):
    return (x - MEAN.to(x)) / STD.to(x)


@torch.no_grad()
def ema_update(ema, model, d):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


@torch.no_grad()
def predict(model, X, device, bs=512):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(torch.softmax(model(norm(xb)).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------------------------
# Fitness evaluation shared by every search arm (exact budget counter)                       # GLUE
# ----------------------------------------------------------------------------------------------
class Evaluator:
    def __init__(self, student, teacher, probe_x, probe_y, bounds, device):
        self.s, self.t, self.px, self.py, self.dev = student, teacher, probe_x, probe_y, device
        self.lo, self.hi = bounds
        self.n_new = 0

    @torch.no_grad()
    def __call__(self, G, count=True):
        G = np.atleast_2d(np.asarray(G, dtype=np.float32))
        if count: self.n_new += len(G)
        obj, meas, ok = np.zeros(len(G)), np.zeros((len(G), 2)), np.zeros(len(G), bool)
        self.last_meas4 = np.zeros((len(G), 4))                  # all 4 appearance statistics (qdcover)
        P = len(self.px)
        self.s.eval(); self.t.eval()
        per = max(1, 2048 // P)
        for i in range(0, len(G), per):
            g = torch.from_numpy(G[i:i + per]).to(self.dev)
            n = len(g)
            x = self.px.repeat(n, 1, 1, 1)
            gx = g.repeat_interleave(P, 0)
            xt = apply_genome(x, gx)
            st = image_stats(xt).view(n, P, 4).mean(1).cpu().numpy()
            y = self.py.repeat(n)
            with torch.autocast(self.dev.type, enabled=self.dev.type == "cuda"):
                ls = F.cross_entropy(self.s(norm(xt)).float(), y, reduction="none").view(n, P).mean(1)
                lt_all = self.t(norm(xt)).float()
            lt = F.cross_entropy(lt_all, y, reduction="none").view(n, P).mean(1)
            acc_t = (lt_all.argmax(1) == y).float().view(n, P).mean(1)
            reg = (ls - lt).cpu().numpy()
            plaus = np.all((st >= self.lo) & (st <= self.hi), axis=1)
            good = plaus & (acc_t.cpu().numpy() >= CFG["mc_teacher_acc"])
            obj[i:i + n] = np.where(good, reg, -10.0)
            meas[i:i + n] = st[:, :2]
            self.last_meas4[i:i + n] = st
            ok[i:i + n] = good
        return obj, meas, ok


class BudgetDone(Exception):
    pass


# ----------------------------------------------------------------------------------------------
# Search arms                                                                                # GLUE
# ----------------------------------------------------------------------------------------------
class Arm:
    kind = "none"        # none | hed | pool

    def __init__(self, name, seed, bounds):
        self.name, self.seed, self.bounds = name, seed, bounds
        self.pool = np.zeros((0, 13), np.float32)
        self.rng = np.random.default_rng(seed + 1000)

    def update(self, ev):
        pass

    def stats(self):
        return {"pool": int(len(self.pool))}


class ArmNone(Arm):
    kind = "none"


class ArmHED(Arm):
    kind = "hed"


class ArmFn(Arm):
    """Published per-image augmentation (targeted stain jitter, HED-light/strong), applied with probability p."""
    kind = "fn"

    def __init__(self, name, seed, bounds, fn, p):
        super().__init__(name, seed, bounds)
        self.fn, self.p = fn, p

    def apply(self, v):
        keep = torch.rand(len(v), device=v.device) < self.p
        return torch.where(keep[:, None, None, None], self.fn(v), v)


GENE_GROUPS = {"stain": [0, 1, 2, 3, 4], "tone": [5, 6, 7], "optics": [8, 9, 12], "acq": [10, 11]}
R13_GROUPS = {"r13_stain": ("stain",), "r13_nostain": ("tone", "optics", "acq"),
              "r13_notone": ("stain", "optics", "acq"), "r13_nooptics": ("stain", "tone", "acq"),
              "r13_noacq": ("stain", "tone", "optics")}


class ArmRandom(Arm):
    """Uniform sampling of the realism-bounded genome (optionally only some gene groups; the rest at identity)."""
    kind = "pool"

    def __init__(self, name, seed, bounds, active=None):
        super().__init__(name, seed, bounds)
        self.active = np.ones(13, bool) if active is None else np.asarray(active, bool)

    def sample(self, n):
        G = self.rng.random((n, 13)).astype(np.float32)
        G[:, ~self.active] = IDENTITY[~self.active]
        return G

    def update(self, ev):
        G = self.sample(CFG["budget"])
        _, _, ok = ev(G)
        self.pool = G[ok] if ok.any() else self.pool


class ArmUnion(ArmRandom):
    """random13 plus a published per-image jitter: the pool is built exactly as in random13; in training each
    augmented view uses one of the two families, chosen with probability 1/2 (see make_views)."""

    def __init__(self, name, seed, bounds, fn):
        super().__init__(name, seed, bounds)
        self.mix_fn = fn


class ArmRandK(ArmRandom):
    """Diversity dose: K random accepted genomes drawn at the first update, then frozen for the rest of training."""

    def __init__(self, name, seed, bounds, k):
        super().__init__(name, seed, bounds)
        self.k = k

    def update(self, ev):
        if len(self.pool):
            return
        G = self.sample(CFG["budget"])
        _, _, ok = ev(G)
        acc = G[ok]
        if len(acc):
            self.pool = acc[self.rng.permutation(len(acc))[:self.k]]


class ArmSelect(ArmRandom):
    """Hardness at a fixed pool size: every update scores CFG['budget'] random genomes and keeps K accepted ones:
    the K hardest (highest teacher regret), K at random, or the K easiest."""

    def __init__(self, name, seed, bounds, mode, k=64):
        super().__init__(name, seed, bounds)
        self.mode, self.k = mode, k

    def update(self, ev):
        G = self.sample(CFG["budget"])
        obj, _, ok = ev(G)
        idx = np.where(ok)[0]
        if not len(idx):
            return
        if self.mode == "hard":
            idx = idx[np.argsort(-obj[idx])][:self.k]
        elif self.mode == "easy":
            idx = idx[np.argsort(obj[idx])][:self.k]
        else:
            idx = self.rng.permutation(idx)[:self.k]
        self.pool = G[idx]


class ArmTopK(Arm):
    """Hardest-only arms: keep the top-K plausible candidates (re-scored every update)."""
    kind = "pool"

    def _merge(self, ev, G, obj, ok):
        if len(self.pool):
            o2, _, k2 = ev(self.pool, count=False)
            G, obj, ok = np.vstack([G, self.pool]), np.concatenate([obj, o2]), np.concatenate([ok, k2])
        keep = np.where(ok)[0]
        if len(keep):
            keep = keep[np.argsort(-obj[keep])][:CFG["pool_k"]]
            self.pool = G[keep].astype(np.float32)


class ArmMealpy(ArmTopK):
    def __init__(self, name, seed, bounds):
        super().__init__(name, seed, bounds)
        self.start = None

    def update(self, ev):
        from mealpy import FloatVar, GA, DE, PSO, ABC, ACOR, GWO
        cls = {"ga": GA.BaseGA, "de": DE.OriginalDE, "pso": PSO.OriginalPSO, "abc": ABC.OriginalABC,
               "acor": ACOR.OriginalACOR, "gwo": GWO.OriginalGWO}[self.name]
        log_G, log_o, log_ok = [], [], []
        budget = CFG["budget"]

        def f(sol):
            if len(log_G) >= budget:
                raise BudgetDone()
            o, _, k = ev(sol)
            log_G.append(np.asarray(sol, np.float32)); log_o.append(o[0]); log_ok.append(k[0])
            return float(o[0])

        problem = {"obj_func": f, "bounds": FloatVar(lb=[0.0] * 13, ub=[1.0] * 13), "minmax": "max", "log_to": None}
        model = cls(epoch=10_000, pop_size=CFG["pop"])
        start = None
        if len(self.pool) >= CFG["pop"]:
            start = [p for p in self.pool[:CFG["pop"]]]
        try:
            model.solve(problem, termination={"max_fe": budget + CFG["pop"]}, starting_solutions=start,
                        seed=int(self.rng.integers(1e9)))
        except BudgetDone:
            pass
        if log_G:
            self._merge(ev, np.array(log_G), np.array(log_o), np.array(log_ok))


class ArmRibs(Arm):
    """pyribs arms: CMA-MAE (alpha>0, pool = result archive), CMA-ES-hard (alpha=0, pool = top-K),
    MAP-Elites (Gaussian emitters, pool = archive)."""
    kind = "pool"

    def __init__(self, name, seed, bounds):
        super().__init__(name, seed, bounds)
        from ribs.archives import GridArchive
        from ribs.emitters import EvolutionStrategyEmitter, GaussianEmitter
        from ribs.schedulers import Scheduler
        lo, hi = bounds
        # qdcover: diversity-only QD over all 4 appearance statistics (constant quality = accepted)
        self.ndesc = 4 if name == "qdcover" else 2
        ranges = [(float(lo[i]), float(hi[i])) for i in range(self.ndesc)]
        dims = (6, 6, 6, 6) if name == "qdcover" else CFG["grid"]
        self.n_cells = int(np.prod(dims))
        kw = dict(solution_dim=13, dims=dims, ranges=ranges, seed=seed)
        if name in ("mapelites", "qdcover"):
            self.archive = GridArchive(**kw, learning_rate=1.0, threshold_min=CFG["tmin"])
            self.result = None
        else:
            alpha = 0.01 if name in ("cmamae", "cmamae_x0") else 0.0
            self.archive = GridArchive(**kw, learning_rate=alpha, threshold_min=CFG["tmin"])
            self.result = GridArchive(**kw)
        self._Sched, self._ES, self._GE = Scheduler, EvolutionStrategyEmitter, GaussianEmitter
        self.n_restart = 0
        self._build()
        self.topk = ArmTopK(name, seed, bounds)

    def _build(self):
        b, s = [(0.0, 1.0)] * 13, self.seed + 100 * self.n_restart
        if self.name == "mapelites":
            em = [self._GE(self.archive, sigma=0.1, x0=IDENTITY, bounds=b, batch_size=CFG["emitter_batch"],
                           seed=s + i) for i in range(CFG["emitters"])]
        elif self.name == "qdcover":                  # CMA-ME (two-stage improvement ranking) from random starts
            em = [self._ES(self.archive, x0=self.rng.random(13), sigma0=0.3, ranker="2imp", selection_rule="filter",
                           restart_rule="no_improvement", bounds=b, batch_size=CFG["emitter_batch"], seed=s + i)
                  for i in range(CFG["emitters"])]
        else:                                         # cmamae / cmaes_hard (identity start) or cmamae_x0 (random start)
            x0 = (lambda: self.rng.random(13)) if self.name.endswith("_x0") else (lambda: IDENTITY)
            s0 = 0.3 if self.name.endswith("_x0") else 0.15
            em = [self._ES(self.archive, x0=x0(), sigma0=s0, ranker="imp", selection_rule="mu",
                           restart_rule="basic", bounds=b, batch_size=CFG["emitter_batch"], seed=s + i)
                  for i in range(CFG["emitters"])]
        self.sched = self._Sched(self.archive, em, result_archive=self.result)

    def _score(self, ev, sol, count=True):
        o, m, k = ev(sol, count=count)
        if self.name == "qdcover":
            return np.where(k, 1.0, -10.0), ev.last_meas4.copy(), k
        return o, m, k

    def _store(self):
        return self.result if self.result is not None else self.archive

    def update(self, ev):
        if self.name == "cmaes_hard" and len(self.topk.pool):   # re-score the hardest-only pool
            o, _, k = ev(self.topk.pool, count=False)
            self.topk.pool, self._topk_obj = self.topk.pool[k], o[k]
        st = self._store()
        if len(st) > 0:                                   # re-score stored elites under the current model
            sol = st.data("solution")
            o, m, k = self._score(ev, sol, count=False)
            self.archive.clear()
            if self.result is not None: self.result.clear()
            if k.any():
                self.archive.add(sol[k], o[k], m[k])
                if self.result is not None: self.result.add(sol[k], o[k], m[k])
        n_iter = max(1, CFG["budget"] // (CFG["emitters"] * CFG["emitter_batch"]))
        for _ in range(n_iter):
            sol = self.sched.ask()
            o, m, k = self._score(ev, sol)
            try:
                self.sched.tell(o, m)
            except IndexError:            # every candidate rejected and the archive is empty: restart emitters
                self.n_restart += 1
                self._build()
            if self.name == "cmaes_hard":
                self._topk_add(sol, o, k)
        if self.name == "cmaes_hard":
            self.pool = self.topk.pool
        else:
            st = self._store()
            self.pool = st.data("solution").astype(np.float32) if len(st) else self.pool

    def _topk_add(self, sol, o, k):
        P = self.topk.pool
        keep = np.where(k)[0]
        G = np.vstack([P, sol[keep]]) if len(P) else sol[keep]
        if len(G) == 0: return
        self.topk.pool = G.astype(np.float32)
        self._topk_obj = np.concatenate([getattr(self, "_topk_obj", np.zeros(0))[:len(P)], o[keep]])
        order = np.argsort(-self._topk_obj)[:CFG["pool_k"]]
        self.topk.pool, self._topk_obj = self.topk.pool[order], self._topk_obj[order]

    def stats(self):
        st = self._store()
        return {"pool": int(len(self.pool)), "cells": int(len(st)),
                "coverage": round(len(st) / self.n_cells, 3)}


def make_arm(name, seed, bounds):
    if name == "erm": return ArmNone(name, seed, bounds)
    if name == "hedjitter": return ArmHED(name, seed, bounds)
    if name == "targeted": return ArmFn(name, seed, bounds, lambda v: stain_jitter_gao(v, 0.1), p=0.568)
    if name == "hedlight": return ArmFn(name, seed, bounds, lambda v: hed_tellez(v, 0.05), p=1.0)
    if name == "hedstrong": return ArmFn(name, seed, bounds, lambda v: hed_tellez(v, 0.2), p=1.0)
    if name == "random13": return ArmRandom(name, seed, bounds)
    if name == "r13gao": return ArmUnion(name, seed, bounds, lambda v: stain_jitter_gao(v, 0.1))
    if name in R13_GROUPS:
        act = np.zeros(13, bool)
        for g in R13_GROUPS[name]:
            act[GENE_GROUPS[g]] = True
        return ArmRandom(name, seed, bounds, active=act)
    if name.startswith("randk"): return ArmRandK(name, seed, bounds, k=int(name[5:]))
    if name in ("hard64", "rand64", "easy64"): return ArmSelect(name, seed, bounds, mode=name[:4], k=64)
    if name in ("cmamae", "cmaes_hard", "mapelites", "cmamae_x0", "qdcover"): return ArmRibs(name, seed, bounds)
    if name in ("ga", "de", "pso", "abc", "acor", "gwo"): return ArmMealpy(name, seed, bounds)
    raise ValueError(f"unknown arm {name}")


# ----------------------------------------------------------------------------------------------
# One training run
# ----------------------------------------------------------------------------------------------
def probe_batch(tr, n, rng, device):
    groups = [np.where((tr["hosp"] == h) & (tr["y"] == c))[0] for h in np.unique(tr["hosp"]) for c in (0, 1)]
    groups = [g for g in groups if len(g)]
    per = max(1, n // len(groups))
    idx = np.sort(np.concatenate([rng.choice(g, min(per, len(g)), replace=False) for g in groups]))
    x = torch.from_numpy(np.ascontiguousarray(tr["x"][idx])).to(device).permute(0, 3, 1, 2).float() / 255
    return x, torch.from_numpy(tr["y"][idx]).long().to(device)


def make_views(xb, arm, ep, rng, device, V, use_geo):
    """Training input for one batch under the arm's augmentation (moved here unchanged from run_one so the
    SWA BatchNorm pass sees exactly the training input distribution)."""
    if arm.kind == "none":
        return [geo(xb) if use_geo else xb]
    views = []
    for _ in range(V):
        v = geo(xb) if use_geo else xb
        if arm.kind == "fn":
            with torch.no_grad():
                v = arm.apply(v)
        elif arm.kind == "hed" or ep == 0 or len(arm.pool) == 0:
            v = hed_jitter(v, 0.1 if arm.kind == "hed" else 0.05)
        else:
            with torch.no_grad():
                g = arm.pool[rng.integers(0, len(arm.pool), len(v))]
                aug = apply_genome(v, torch.from_numpy(g).to(device))
                keep_clean = torch.rand(len(v), device=device) < CFG["clean_frac"]
                if getattr(arm, "mix_fn", None) is not None:     # union arm: half of the augmented views use the jitter
                    use_fn = torch.rand(len(v), device=device) < 0.5
                    aug = torch.where(use_fn[:, None, None, None], arm.mix_fn(v), aug)
                v = torch.where(keep_clean[:, None, None, None], v, aug)
        views.append(v)
    return views


@torch.no_grad()
def recompute_bn(net, tr, arm, rng, device, cfg, n_batches):                                 # GLUE
    """BatchNorm statistics for averaged weights, following torch.optim.swa_utils.update_bn (reset the running
    stats, momentum=None = cumulative average, forward passes in train mode), fed with batches built exactly
    like the training input (the arm's own augmentation, final-epoch state).
    Source: https://pytorch.org/docs/stable/optim.html#weight-averaging-swa-and-ema"""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    moms = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    net.train()
    idx = rng.permutation(len(tr["y"]))[:n_batches * cfg["batch"]]
    V, use_geo = cfg.get("views", CFG["views"]), cfg.get("geo", True)
    for i in range(0, len(idx), cfg["batch"]):
        bi = np.sort(idx[i:i + cfg["batch"]])
        xb = torch.from_numpy(np.ascontiguousarray(tr["x"][bi])).to(device).permute(0, 3, 1, 2).float() / 255
        xin = torch.cat(make_views(xb, arm, cfg["epochs"] - 1, rng, device, V, use_geo))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            net(norm(xin).contiguous(memory_format=torch.channels_last))
    for m, mo in zip(bns, moms):
        m.momentum = mo
    net.eval()


def tta_view(x, arm, gen, device):                                                             # GLUE
    """One test-time view from the arm's own training augmentation (identity for ERM)."""
    if arm.kind == "fn":
        return arm.fn(x)
    if arm.kind == "pool" and len(arm.pool):
        g = arm.pool[gen.integers(0, len(arm.pool), len(x))]
        return apply_genome(x, torch.from_numpy(g).to(device))
    return x


@torch.no_grad()
def predict_tta(model, X, device, arm, n_views, seed, bs=256):                                # GLUE
    """Mean tumour probability over the clean patch and n_views - 1 views from the arm's own augmentation."""
    model.eval(); out = []
    gen = np.random.default_rng(seed + 777)
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(device).permute(0, 3, 1, 2).float() / 255
        acc = torch.zeros(len(xb), device=device)
        for v in range(n_views):
            xv = xb if v == 0 else tta_view(xb, arm, gen, device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                acc += torch.softmax(model(norm(xv)).float(), 1)[:, 1]
        out.append((acc / n_views).cpu())
    return torch.cat(out).numpy()


def readout(tag, p, te):                                                                         # GLUE
    """Test metrics for one set of tumour probabilities; tag '' = the standard (val-selected) readout."""
    pred = (p > 0.5).astype(int)
    slides = {int(s): float((pred[te["slide"] == s] == te["y"][te["slide"] == s]).mean()) for s in np.unique(te["slide"])}
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(te["y"], p))
    except Exception:
        auc = None
    x = f"_{tag}" if tag else ""
    return {f"test_acc{x}": float((pred == te["y"]).mean()), f"test_auc{x}": auc,
            f"worst_slide_acc{x}": min(slides.values()), f"slide_acc{x}": slides,
            f"pos_rate{x}": float(pred.mean())}


def run_one(run_id, data, out_root, device, smoke=False):
    exp, arm_name, seed = parse_run(run_id)
    out = os.path.join(out_root, run_id)
    if os.path.exists(os.path.join(out, "metrics.json")):
        print("skip (done)", run_id, flush=True); return
    os.makedirs(out, exist_ok=True)
    cfg = dict(CFG[cfg_key(exp)]); set_seed(seed)
    tr, va, te = data["train"], data["val"], data["test"]
    if smoke:
        cfg.update(epochs=2, batch=32)
        if cfg.get("swa_start") is not None:
            cfg.update(swa_start=1, swa_bn_batches=3)
            if cfg.get("swa_extra"):
                cfg["swa_extra"] = (0,)
    rng = np.random.default_rng(seed)
    bounds = data["bounds"]
    extras = [dict(f, best=(-1, None, -1)) for f in data.get("extra", [])]   # LOHO: further held-out hospitals
    model = make_model(cfg["arch"], smoke).to(device).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model)
    # SWA (W2 onwards): the primary window starts at cfg["swa_start"]; round 3 also reads out the windows in
    # cfg["swa_extra"] as a sensitivity check. Averaging never changes the training trajectory.
    swa_starts = [] if cfg.get("swa_start") is None else (
        [cfg["swa_start"]] + [s for s in cfg.get("swa_extra", ()) if s != cfg["swa_start"]])
    swas = {s: torch.optim.swa_utils.AveragedModel(model) for s in swa_starts}
    swa = swas.get(cfg.get("swa_start"))
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"],
                          nesterov=cfg.get("nesterov", True))
    n = len(tr["y"]); steps = cfg["epochs"] * math.ceil(n / cfg["batch"])
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
             if cfg.get("sched", "onecycle") == "onecycle" else None)          # W: constant lr (published recipe)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    arm = make_arm(arm_name, seed, bounds)
    V, use_geo = cfg.get("views", CFG["views"]), cfg.get("geo", True)
    evm = ema if cfg.get("ema_eval", True) else model          # W: evaluate the raw model (published recipe)
    X_all = tr["x"]; Y_all = torch.from_numpy(tr["y"]).long()
    log = open(os.path.join(out, "log.jsonl"), "w")
    best = (-1, None, -1)
    t_start = time.time(); search_sec = 0.0
    for ep in range(cfg["epochs"]):
        if arm.kind == "pool" and ep >= 1:
            t0 = time.time()
            px, py = probe_batch(tr, CFG["probe"], rng, device)
            ev = Evaluator(model, ema, px, py, bounds, device)
            arm.update(ev)
            search_sec += time.time() - t0
        model.train()
        perm = rng.permutation(n); tot = 0.0; nb = 0
        for i in range(0, n, cfg["batch"]):
            bi = np.sort(perm[i:i + cfg["batch"]])
            xb = torch.from_numpy(np.ascontiguousarray(X_all[bi])).to(device, non_blocking=True)
            xb = xb.permute(0, 3, 1, 2).float() / 255
            yb = Y_all[bi].to(device)
            views = make_views(xb, arm, ep, rng, device, V, use_geo)
            xin = torch.cat(views); yin = yb.repeat(len(views))
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(norm(xin).contiguous(memory_format=torch.channels_last)), yin)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched is not None:
                sched.step()
            ema_update(ema, model, CFG["ema"])
            for s0, sw in swas.items():
                if ep >= s0:
                    sw.update_parameters(model)                # uniform average of every step's weights
            tot += loss.item(); nb += 1
        pv = predict(evm, va["x"], device)
        vacc = float(((pv > 0.5) == va["y"]).mean())
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "val_acc_ema": vacc, "sec": round(time.time() - t_start),
               "search_sec": round(search_sec), **arm.stats()}
        for f in extras:                                        # each further test hospital has its own validation set
            va_f = float(((predict(evm, f["val"]["x"], device) > 0.5) == f["val"]["y"]).mean())
            rec[f"val_acc_{f['tag']}"] = va_f
            if va_f > f["best"][0]:
                f["best"] = (va_f, {k: v.detach().cpu().clone() for k, v in evm.state_dict().items()}, ep)
        if cfg.get("test_each_epoch"):                          # logged for analysis only; selection uses val
            pe = (predict(evm, te["x"], device) > 0.5) == te["y"]
            rec["test_acc_epoch"] = float(pe.mean())
            rec["worst_slide_epoch"] = float(min(pe[te["slide"] == s].mean() for s in np.unique(te["slide"])))
        log.write(json.dumps(rec) + "\n"); log.flush(); print(run_id, rec, flush=True)
        if vacc > best[0]:
            best = (vacc, {k: v.detach().cpu().clone() for k, v in evm.state_dict().items()}, ep)
    evm.load_state_dict(best[1])
    pt = predict(evm, te["x"], device)
    std = readout("", pt, te)
    acc = std["test_acc"]
    try:
        cov = target_coverage(arm, data, device, seed=seed)
    except Exception as e:                                       # analysis extra: never fail a run for it
        cov = {"error": str(e)[:200]}
    acc_of = lambda p, d: float(((p > 0.5) == d["y"]).mean())
    ext_out, ext_preds = {}, {}
    for f in extras:                                             # LOHO: second test hospital, its own val-selected checkpoint
        evm.load_state_dict(f["best"][1])
        pf = predict(evm, f["test"]["x"], device)
        ext_out[f["tag"]] = {"test_hosp": f["test_hosp"], "val_hosp": f["val_hosp"], "val_acc": f["best"][0],
                             "best_epoch": f["best"][2], "n_test": int(len(pf)),
                             "y_rate": float(f["test"]["y"].mean()), **readout("", pf, f["test"])}
        ext_preds.update({f"prob_{f['tag']}": pf.astype(np.float16), f"y_{f['tag']}": f["test"]["y"].astype(np.int8),
                          f"slide_{f['tag']}": f["test"]["slide"].astype(np.int16)})
    extra = {}
    if swa is not None:                                          # SWA readout (W2 also: SWA + own-augmentation TTA)
        t_swa = time.time()
        net = swa.module
        recompute_bn(net, tr, arm, rng, device, cfg, cfg["swa_bn_batches"])
        ps = predict(net, te["x"], device)
        pvs = predict(net, va["x"], device)
        extra.update(readout("swa", ps, te))
        extra.update(val_acc_swa=acc_of(pvs, va), val_pos_rate_swa=float((pvs > 0.5).mean()),
                     swa_updates=int(swa.n_averaged.item()))
        save = {"prob_swa": ps.astype(np.float16)}
        if cfg.get("tta_views", 0) > 1:                          # W2 only (dropped in round 3)
            ptt = predict_tta(net, te["x"], device, arm, cfg["tta_views"], seed) if arm.kind != "none" else ps
            extra.update(readout("swa_tta", ptt, te))
            save["prob_swa_tta"] = ptt.astype(np.float16)
        for f in extras:
            pf = predict(net, f["test"]["x"], device)
            ext_out[f["tag"]].update(readout("swa", pf, f["test"]))
            ext_out[f["tag"]]["val_acc_swa"] = acc_of(predict(net, f["val"]["x"], device), f["val"])
            ext_preds[f"prob_swa_{f['tag']}"] = pf.astype(np.float16)
        sens = {}
        for s0, sw in swas.items():                              # other averaging windows: sensitivity check only
            if sw is swa:
                continue
            recompute_bn(sw.module, tr, arm, rng, device, cfg, cfg["swa_bn_batches"])
            p2 = predict(sw.module, te["x"], device)
            sens[str(s0)] = {"test_acc_swa": acc_of(p2, te), "pos_rate_swa": float((p2 > 0.5).mean()),
                             "val_acc_swa": acc_of(predict(sw.module, va["x"], device), va),
                             "swa_updates": int(sw.n_averaged.item())}
            for f in extras:
                pf = predict(sw.module, f["test"]["x"], device)
                sens[str(s0)][f["tag"]] = {"test_acc_swa": acc_of(pf, f["test"]), "pos_rate_swa": float((pf > 0.5).mean())}
        if sens:
            extra["swa_sens"] = sens
        extra["swa_minutes"] = round((time.time() - t_swa) / 60, 2)
        np.savez_compressed(os.path.join(out, "preds_test_swa.npz"), **save)
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()},
                   os.path.join(out, "model_swa_fp16.pt"))
    if ext_out:
        extra["extra_tests"] = ext_out
        np.savez_compressed(os.path.join(out, "preds_extra.npz"), **ext_preds)
    metrics = {"run_id": run_id, "exp": exp, "arm": arm_name, "seed": seed, "arch": cfg["arch"],
               **std, "val_acc": best[0], "best_epoch": best[2], **extra,
               "y_rate": float(te["y"].mean()), "n_train": int(n), "n_test": int(len(te["y"])), "split": data.get("info"),
               "minutes": round((time.time() - t_start) / 60, 2), "search_minutes": round(search_sec / 60, 2),
               "final_pool": int(len(arm.pool)), "arm_stats": arm.stats(), "target_coverage": cov, "cfg": cfg,
               "shared_cfg": {k: v for k, v in CFG.items() if not isinstance(v, dict)}, "code": LOADED_HASH}
    np.savez_compressed(os.path.join(out, "preds_test.npz"), prob=pt.astype(np.float16),
                        y=te["y"].astype(np.int8), slide=te["slide"].astype(np.int16))
    np.save(os.path.join(out, "pool_final.npy"), arm.pool)
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in best[1].items()},
               os.path.join(out, "model_ema_fp16.pt"))      # weights: GitHub Release + local output, not git
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print("DONE", run_id, "test_acc=%.4f val_acc=%.4f" % (acc, best[0]),
          ("swa=%.4f" % extra["test_acc_swa"]) if "test_acc_swa" in extra else "",
          " ".join(f"{t}: {o['test_acc']:.4f} swa {o.get('test_acc_swa', float('nan')):.4f}" for t, o in ext_out.items()),
          flush=True)


def warm(x, step=1 << 28):                                                               # GLUE
    """Read a memory-mapped array once, in file order, so that later random access hits the page cache.
    (np.ascontiguousarray on a contiguous memmap is a no-op, which made every fresh session's first
    epoch about 40 min slower: random reads from the attached dataset.)"""
    if not isinstance(x, np.memmap):
        return
    t0, flat = time.time(), x.reshape(-1)
    for i in range(0, flat.size, step):
        int(flat[i:i + step][::4096].sum())                   # touch every 4 KB page
    print(f"warmed {x.nbytes / 1e9:.1f} GB in {time.time() - t0:.0f} s", flush=True)


@torch.no_grad()
def target_coverage(arm, data, device, n=1000, k=5, seed=0):                                # GLUE
    """k-NN coverage (Naeem et al. 2020) of the unseen hospital's appearance statistics by the training patches
    as this arm augments them (its final pool / function), against the same patches un-augmented.
    Analysis only: test images are never used for training, search or model selection."""
    rng = np.random.default_rng(seed)
    tr, te = data["train"], data["test"]
    a_idx = np.sort(rng.choice(len(tr["y"]), min(n, len(tr["y"])), replace=False))
    t_idx = np.sort(rng.choice(len(te["y"]), min(n, len(te["y"])), replace=False))

    def aug(z):
        if arm.kind == "fn":
            return arm.apply(z)
        if arm.kind == "hed":
            return hed_jitter(z, 0.1)
        if arm.kind == "pool" and len(arm.pool):
            g = torch.from_numpy(arm.pool[rng.integers(0, len(arm.pool), len(z))]).to(device)
            keep = torch.rand(len(z), device=device) < CFG["clean_frac"]
            return torch.where(keep[:, None, None, None], z, apply_genome(z, g))
        return z

    def stats_of(X, idx, f):
        out = []
        for i in range(0, len(idx), 250):
            xb = torch.from_numpy(np.ascontiguousarray(X[idx[i:i + 250]])).to(device).permute(0, 3, 1, 2).float() / 255
            out.append(image_stats(f(xb)).cpu())
        return torch.cat(out).numpy()

    C = stats_of(tr["x"], a_idx, lambda z: z); A = stats_of(tr["x"], a_idx, aug); T = stats_of(te["x"], t_idx, lambda z: z)
    mu, sd = C.mean(0), C.std(0) + 1e-8
    C, A, T = (C - mu) / sd, (A - mu) / sd, (T - mu) / sd
    d = lambda P, Q: np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1))
    r = np.sort(d(T, T), 1)[:, k]                                # k-th neighbour radius (column 0 is the point itself)
    return {"cov_aug": float((d(T, A).min(1) <= r).mean()), "cov_clean": float((d(T, C).min(1) <= r).mean()),
            "k": k, "n": int(len(t_idx))}


class Rows:                                                                                      # GLUE
    """Lazy row view of a memory-mapped array: rows are gathered only when sliced (keeps big test sets on disk)."""

    def __init__(self, base, idx):
        self.base, self.idx = base, np.asarray(idx)
        self.shape = (len(self.idx),) + tuple(base.shape[1:])
        self.nbytes = int(np.prod(self.shape))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, s):
        return self.base[self.idx[s]]


class Cat:                                                                                       # GLUE
    """Lazy concatenation of row subsets of several memory-mapped arrays (LOHO training sets stay on disk)."""

    def __init__(self, parts):                                   # parts: [(base array, row indices), ...]
        self.parts = [(b, np.asarray(i)) for b, i in parts]
        self.off = np.cumsum([0] + [len(i) for _, i in self.parts])
        self.shape = (int(self.off[-1]),) + tuple(self.parts[0][0].shape[1:])
        self.nbytes = int(np.prod(self.shape))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, s):
        idx = np.arange(len(self))[s] if isinstance(s, slice) else np.asarray(s)
        out = np.empty((len(idx),) + self.shape[1:], np.uint8)
        which = np.searchsorted(self.off, idx, side="right") - 1
        for k, (b, rows) in enumerate(self.parts):
            m = which == k
            if m.any():
                out[m] = b[rows[idx[m] - self.off[k]]]
        return out


HOME = {0: "trainfull", 3: "trainfull", 4: "trainfull", 1: "valfull", 2: "test"}   # prepared file holding each hospital


def load_loho(data_dir, exp, n_val=10000):                                                    # GLUE
    """Leave-one-hospital-out on full data (round 3). Training = every prepared patch of LOHO[exp]'s training
    hospitals (lazy, on disk). Each (test, validation) pair: test = every prepared patch of the test hospital;
    validation = 10k patches of the validation hospital (hospital 1: the prepared subset used by W and W2;
    others: a fixed random draw). The first pair is the run's main readout, further pairs are extra readouts."""
    src = {k: load_split(data_dir, k) for k in ("trainfull", "valfull", "test")}
    for s in src.values():
        warm(s["x"])
    trs, pairs = LOHO[exp]

    def rows(h):
        s = src[HOME[h]]
        return s, np.where(s["hosp"] == h)[0]

    parts = [rows(h) for h in trs]
    tr = {k: np.concatenate([s[k][i] for s, i in parts]) for k in ("y", "hosp", "slide")}
    tr["x"] = Cat([(s["x"], i) for s, i in parts])

    def val_of(h):
        if h == 1:
            s = load_split(data_dir, "val")
            return dict(x=np.array(s["x"]), y=s["y"], hosp=s["hosp"], slide=s["slide"])
        s, i = rows(h)
        i = np.sort(np.random.default_rng(1000 + h).choice(i, min(n_val, len(i)), replace=False))
        return dict(x=np.asarray(s["x"][i]), y=s["y"][i], hosp=s["hosp"][i], slide=s["slide"][i])

    def test_of(h):
        s, i = rows(h)
        return dict(x=Rows(s["x"], i), y=s["y"][i], hosp=s["hosp"][i], slide=s["slide"][i])

    (t0, v0), rest = pairs[0], pairs[1:]
    va, te = val_of(v0), test_of(t0)
    extra = [dict(tag=f"h{t}", test_hosp=t, val_hosp=v, val=val_of(v), test=test_of(t)) for t, v in rest]
    print(f"{exp}: train {len(tr['y'])} from hospitals {trs} (tumour {tr['y'].mean():.3f}); test hospital {t0} "
          f"n={len(te['y'])} (tumour {te['y'].mean():.3f}), val hospital {v0} n={len(va['y'])}; "
          + "; ".join(f"extra test hospital {f['test_hosp']} n={len(f['test']['y'])} "
                      f"(tumour {f['test']['y'].mean():.3f}), val hospital {f['val_hosp']}" for f in extra), flush=True)
    return tr, va, te, extra


def load_fold(data_dir, t, n_per_hosp=10000, n_val=10000):                                   # GLUE
    """Rotation fold t: test = every patch of hospital t; validation = 10k patches of FOLDS[t][0]; training = 10k
    class-balanced patches from each of the other 3 hospitals (same sizes as Track B). Built from the prepared
    trainfull (hospitals 0, 3, 4), valfull (1) and test (2) files."""
    src = {k: load_split(data_dir, k) for k in ("trainfull", "valfull", "test")}
    for s in src.values():
        warm(s["x"])
    rng = np.random.default_rng(1000 + t)
    v, trs = FOLDS[t]

    def rows(h):
        s = src[HOME[h]]
        return s, np.where(s["hosp"] == h)[0]

    def take(s, idx):
        idx = np.sort(idx)
        return dict(x=np.asarray(s["x"][idx]), y=s["y"][idx], hosp=s["hosp"][idx], slide=s["slide"][idx])

    parts = []
    for h in trs:
        s, idx = rows(h)
        for c in (0, 1):
            ic = idx[s["y"][idx] == c]
            parts.append(take(s, rng.choice(ic, min(n_per_hosp // 2, len(ic)), replace=False)))
    tr = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "y", "hosp", "slide")}
    s, idx = rows(v)
    va = take(s, rng.choice(idx, min(n_val, len(idx)), replace=False))
    s, idx = rows(t)
    te = dict(x=Rows(s["x"], idx), y=s["y"][idx], hosp=s["hosp"][idx], slide=s["slide"][idx])
    print(f"fold {t}: train {len(tr['y'])} from {trs}, val {len(va['y'])} from {v}, test {len(te['y'])} from {t}",
          flush=True)
    return tr, va, te


@torch.no_grad()
def run_scan(run_id, data_dir, out_root, device, n=2000):                                    # GLUE
    """X-scan: per-hospital acquisition fingerprints from n random patches each, then hospital clustering.
    Settles which hospitals share a scanner (sources disagree: evidence register R16 vs R40)."""
    import kornia
    from scipy.cluster.hierarchy import fcluster, linkage
    out = os.path.join(out_root, run_id); os.makedirs(out, exist_ok=True)
    src = {k: load_split(data_dir, k) for k in ("trainfull", "valfull", "test")}
    rng = np.random.default_rng(0)
    names = ["p95_H", "log_lap_var", "mean_E", "R_minus_B", "mean_R", "mean_G", "mean_B", "gray_std",
             "noise_mad", "blockiness"]
    feats = {}
    for h in range(5):
        s = src[HOME[h]]
        pool_h = np.where(s["hosp"] == h)[0]
        idx = np.sort(rng.choice(pool_h, min(n, len(pool_h)), replace=False))
        rows = []
        for i in range(0, len(idx), 250):
            x = torch.from_numpy(np.ascontiguousarray(s["x"][idx[i:i + 250]])).to(device).permute(0, 3, 1, 2).float() / 255
            g = x.mean(1, keepdim=True)
            res = (g - kornia.filters.gaussian_blur2d(g, (5, 5), (1.0, 1.0))).flatten(1)
            noise = (res - res.median(1, keepdim=True).values).abs().median(1).values
            dc = (g[..., :, 1:] - g[..., :, :-1]).abs()[..., 0, :, :]          # column differences (B, H, W-1)
            on = dc[..., 7::8].mean((1, 2)); off = dc.mean((1, 2))
            rows.append(torch.cat([image_stats(x), x.mean((2, 3)), g.flatten(1).std(1, keepdim=True),
                                   noise[:, None], (on / (off + 1e-8))[:, None]], 1).cpu())
        feats[h] = torch.cat(rows).numpy()
    med = np.stack([np.median(feats[h], 0) for h in range(5)])
    z = (med - med.mean(0)) / (med.std(0) + 1e-8)
    res = {"features": names, "median": {h: med[h].tolist() for h in range(5)},
           "iqr": {h: (np.percentile(feats[h], 75, 0) - np.percentile(feats[h], 25, 0)).tolist() for h in range(5)}}
    for tag, cols in (("all", list(range(len(names)))), ("optics", [1, 7, 8, 9]), ("colour", [0, 2, 3, 4, 5, 6])):
        D = np.sqrt(((z[:, None, cols] - z[None, :, cols]) ** 2).sum(-1))
        L = linkage(z[:, cols], "average")
        res[f"dist_{tag}"] = D.round(3).tolist()
        res[f"clusters3_{tag}"] = fcluster(L, 3, "maxclust").tolist()
    json.dump({"run_id": run_id, "exp": "X", "arm": "scan", "seed": 0, "scan": res, "code": LOADED_HASH},
              open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print("DONE", run_id, "clusters (optics):", res["clusters3_optics"], "(all):", res["clusters3_all"], flush=True)


def load_all(data_dir, exp, device, smoke=False):
    extra = []
    if data_dir is None:                                         # synthetic smoke data (no files)
        tr, va, te = smoke_data()
        if family(exp) == "L":                                   # stand-in for the second test hospital of a LOHO run
            extra = [dict(tag="h9", test_hosp=9, val_hosp=8, val=va, test=te)]
    elif family(exp) == "F":
        tr, va, te = load_fold(data_dir, int(exp[1:]))
    elif family(exp) == "L":
        tr, va, te, extra = load_loho(data_dir, exp)
    else:
        key = CFG[cfg_key(exp)]["train_key"]
        tr = load_split(data_dir, key); va = load_split(data_dir, "val"); te = load_split(data_dir, "test")
        for s in (tr, va, te):
            warm(s["x"])
        if tr["x"].nbytes < 2e9:
            tr["x"] = np.array(tr["x"])                       # small sets: a real copy into RAM
    info = {"train_hosps": np.unique(tr["hosp"]).tolist(), "val_hosps": np.unique(va["hosp"]).tolist(),
            "test_hosps": np.unique(te["hosp"]).tolist()}
    return {"train": tr, "val": va, "test": te, "extra": extra, "info": info,
            "bounds": realism_bounds(tr["x"], device, widen=3.0 if smoke else 0.25)}


# ----------------------------------------------------------------------------------------------
# GitHub run queue: claim -> train -> push results -> upload weights                      # GLUE
# Sources: git CLI docs (clone/commit/push/pull --rebase); GitHub REST API "Releases"
# (https://docs.github.com/en/rest/releases): get release by tag, upload/delete release asset.
# ----------------------------------------------------------------------------------------------
RESULT_FILES = ("metrics.json", "log.jsonl", "preds_test.npz", "preds_test_swa.npz", "preds_extra.npz", "pool_final.npy")
STALE_MIN = {"B": 40, "C": 240, "B2": 40, "F": 40, "W": 180, "W2": 120, "W3": 120, "L": 150, "X": 30}   # claim age (min) before takeover


def stale_min(exp):
    return STALE_MIN.get(family(exp), 60)


CODE_FILE = os.path.abspath(__file__)
CODE_ROOT = os.path.dirname(os.path.dirname(CODE_FILE))        # the code clone made by the notebook


def _file_hash(p=CODE_FILE):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


LOADED_HASH = _file_hash()                                     # the code this process is running
_BAD_HASHES = set()
_SECRETS = []


def _scrub(text):
    for t in _SECRETS:
        text = text.replace(t, "***")
    return text


def _git(cwd, *args, check=True):
    r = __import__("subprocess").run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(_scrub(f"git {args[0]} failed: {r.stderr.strip()[-300:]}"))
    return r


class Queue:
    def __init__(self, repo, token, clone_dir, worker, ns=""):
        self.repo, self.token, self.dir, self.worker, self.ns = repo, token, clone_dir, worker, ns
        _SECRETS.append(token)
        local = os.path.isdir(repo)                    # local bare repo: used only by the local tests
        url = repo if local else f"https://x-access-token:{token}@github.com/{repo}.git"
        if not os.path.exists(os.path.join(clone_dir, ".git")):
            _git(".", "clone", "--quiet", url, clone_dir)
        _git(self.dir, "config", "user.name", f"esm-{worker}")
        _git(self.dir, "config", "user.email", "esm-worker@users.noreply.github.com")

    def sync(self):
        _git(self.dir, "fetch", "--quiet", "origin")
        _git(self.dir, "reset", "--quiet", "--hard", "origin/main")

    def state(self, plan):
        done = {r for r in plan if os.path.exists(os.path.join(self.dir, self.ns + "results", r, "metrics.json"))}
        claims, errors = {}, {}
        for p in glob.glob(os.path.join(self.dir, self.ns + "claims", "*.json")):
            try:
                c = json.load(open(p)); claims[c["run"]] = c
            except Exception:
                pass
        for p in glob.glob(os.path.join(self.dir, self.ns + "errors", "*.json")):
            try:
                e = json.load(open(p)); errors[e["run"]] = e.get("code")
            except Exception:
                pass
        return done, claims, errors

    def _push(self, msg, paths, tries=8):
        _git(self.dir, "add", *paths)
        if _git(self.dir, "diff", "--cached", "--quiet", check=False).returncode == 0:
            return True
        _git(self.dir, "commit", "--quiet", "-m", msg)
        for i in range(tries):
            if _git(self.dir, "push", "--quiet", "origin", "HEAD:main", check=False).returncode == 0:
                return True
            if _git(self.dir, "pull", "--quiet", "--rebase", "origin", "main", check=False).returncode != 0:
                _git(self.dir, "rebase", "--abort", check=False)
                return False
            time.sleep(2 + 3 * random.random() * (i + 1))
        return False

    def claim(self, plan):
        for _ in range(10):
            self.sync()
            done, claims, errors = self.state(plan)
            now = time.time()
            free = [r for r in plan if r not in done and errors.get(r) != LOADED_HASH and   # failed on this code: skip
                    (r not in claims or now - claims[r]["time"] > 60 * stale_min(parse_run(r)[0]))]
            if not free:
                active = [r for r in plan if r not in done and r in claims]
                return None, len(done), active
            r = free[0]
            os.makedirs(os.path.join(self.dir, self.ns + "claims"), exist_ok=True)
            json.dump({"run": r, "worker": self.worker, "time": now},
                      open(os.path.join(self.dir, self.ns + "claims", f"{r}.json"), "w"))
            _git(self.dir, "add", f"{self.ns}claims/{r}.json")
            _git(self.dir, "commit", "--quiet", "-m", f"claim {r} by {self.worker}")
            if _git(self.dir, "push", "--quiet", "origin", "HEAD:main", check=False).returncode == 0:
                return r, len(done), []
            time.sleep(1 + 2 * random.random())          # someone pushed first: re-read and try again
        return None, -1, []

    def publish(self, run_id, out_root, depth=0):
        if depth > 3:
            return False
        src, dst = os.path.join(out_root, run_id), os.path.join(self.dir, self.ns + "results", run_id)
        os.makedirs(dst, exist_ok=True)
        import shutil
        for f in RESULT_FILES:
            if os.path.exists(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        ok = self._push(f"result {run_id} by {self.worker}", [f"{self.ns}results/{run_id}"])
        if not ok:                                         # safest fallback: fresh state, copy again, push
            time.sleep(15)
            try:
                self.sync()
            except Exception:
                return False
            return self.publish(run_id, out_root, depth + 1)
        return ok

    def report_error(self, run_id, err):
        """Record a failed run (with the code version) and release its claim, so that the queue moves on.
        Runs that failed on the current code are skipped by every worker until the code changes."""
        try:
            self.sync()
            d = os.path.join(self.dir, self.ns + "errors"); os.makedirs(d, exist_ok=True)
            json.dump({"run": run_id, "worker": self.worker, "code": LOADED_HASH, "time": time.time(),
                       "error": err[-4000:]}, open(os.path.join(d, f"{run_id}.json"), "w"), indent=1)
            if os.path.exists(os.path.join(self.dir, self.ns + "claims", f"{run_id}.json")):
                _git(self.dir, "rm", "--quiet", f"{self.ns}claims/{run_id}.json", check=False)
            self._push(f"error {run_id} by {self.worker}", [f"{self.ns}errors/{run_id}.json"])
        except Exception as e:
            print(f"[{self.worker}] could not report the error: {_scrub(str(e))}", flush=True)

    def upload_weights(self, run_id, out_root, tag="weights"):
        try:
            return self._upload_weights(run_id, out_root, tag)
        except Exception as e:
            print(f"[{self.worker}] weights upload error: {_scrub(str(e))[:200]}", flush=True)
            return False

    def _upload_weights(self, run_id, out_root, tag):
        """Upload the val-selected checkpoint (<run>.pt) and, for W2, the SWA model (<run>-swa.pt)."""
        files = [(f, s) for f, s in (("model_ema_fp16.pt", ""), ("model_swa_fp16.pt", "-swa"))
                 if os.path.exists(os.path.join(out_root, run_id, f))]
        if not files or os.path.isdir(self.repo):
            return False
        import requests
        h = {"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"}
        rel = requests.get(f"https://api.github.com/repos/{self.repo}/releases/tags/{tag}", headers=h, timeout=60).json()
        up = rel["upload_url"].split("{")[0]
        ok_all = True
        for fname, suffix in files:
            name = f"{self.ns.replace('/', '_')}{run_id}{suffix}.pt"
            for a in rel.get("assets", []):
                if a["name"] == name:
                    requests.delete(a["url"], headers=h, timeout=60)
            ok = False
            for i in range(4):
                try:
                    with open(os.path.join(out_root, run_id, fname), "rb") as fh:
                        r = requests.post(f"{up}?name={name}", headers={**h, "Content-Type": "application/octet-stream"},
                                          data=fh, timeout=600)
                    if r.status_code in (200, 201):
                        ok = True; break
                except Exception:
                    pass
                time.sleep(10 * (i + 1))
            ok_all = ok_all and ok
        return ok_all


def maybe_update(worker):                                                                # GLUE
    """Pull the code clone. If esm_core.py changed and the new file passes --selftest, restart this worker
    on it (same PID on Linux via execv, so the notebook keeps waiting). A failing new version is skipped."""
    if not os.path.isdir(os.path.join(CODE_ROOT, ".git")):
        return
    if _git(CODE_ROOT, "pull", "--quiet", "--ff-only", check=False).returncode != 0:
        _git(CODE_ROOT, "fetch", "--quiet", "origin", check=False)
        _git(CODE_ROOT, "reset", "--quiet", "--hard", "origin/main", check=False)
    try:
        new = _file_hash()
    except OSError:
        return
    if new == LOADED_HASH or new in _BAD_HASHES:
        return
    try:
        r = subprocess.run([sys.executable, CODE_FILE, "--selftest"], capture_output=True, text=True, timeout=900)
        ok, msg = r.returncode == 0, r.stdout[-200:] + r.stderr[-400:]
    except Exception as e:
        ok, msg = False, str(e)
    if not ok:
        _BAD_HASHES.add(new)
        print(f"[{worker}] new code {new} failed its self-test; staying on {LOADED_HASH}:\n{_scrub(msg)}", flush=True)
        return
    print(f"[{worker}] code {LOADED_HASH} -> {new}: restarting on the new code", flush=True)
    args = [sys.executable, CODE_FILE] + sys.argv[1:]
    if os.name == "nt":                       # local tests on Windows: run the new code as a child, pass on its exit code
        sys.exit(subprocess.call(args))
    os.execv(sys.executable, args)


def queue_worker(a, device):
    token = os.environ.get("GH_TOKEN")
    assert token, "GH_TOKEN missing: add it in Kaggle Add-ons > Secrets (or Colab Secrets)"
    t0 = float(os.environ.setdefault("ESM_T0", str(time.time())))    # kept across self-updates
    lists, plan = run_lists(), []
    for e in a.exps.split(","):                                      # priority = order of --exps
        plan += [r for r in lists.get(e.strip(), []) if r not in plan]
    if a.smoke and not os.path.isdir(a.repo):     # queue test on random data, separate namespace
        plan = plan[:3]
    q = Queue(a.repo, token, a.clone, a.worker, ns=a.ns)
    print(f"[{a.worker}] code {LOADED_HASH}; {len(plan)} runs in plan for {a.exps}", flush=True)
    data_cache, pending, last_note = {}, [], 0.0
    while True:
        maybe_update(a.worker)                                       # may restart this process
        r, n_done, active = q.claim(plan)
        if r is None:
            if time.time() - t0 > a.linger * 3600:
                print(f"[{a.worker}] stopping: {a.linger} h linger time is over", flush=True)
                break
            if time.time() - last_note > 1800:
                print(f"[{a.worker}] queue empty: {n_done}/{len(plan)} done, {len(active)} running elsewhere; "
                      f"waiting for new runs", flush=True)
                last_note = time.time()
            time.sleep(a.poll)
            continue
        print(f"[{a.worker}] claimed {r} ({n_done}/{len(plan)} done)", flush=True)
        try:
            exp = parse_run(r)[0]
            if family(exp) == "X":
                run_scan(r, data_dir_of(a), a.out, device)
            else:
                if exp not in data_cache:
                    data_cache.clear()
                    data_cache[exp] = load_all(data_dir_of(a), exp, device, a.smoke)
                run_one(r, data_cache[exp], a.out, device, smoke=a.smoke)
        except Exception:
            err = _scrub(traceback.format_exc())
            print(f"[{a.worker}] ERROR in {r} (recorded in errors/, moving on):\n{err[-1500:]}", flush=True)
            q.report_error(r, err)
            data_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if not q.publish(r, a.out):
            pending.append(r)
        if family(parse_run(r)[0]) != "X" and not q.upload_weights(r, a.out):
            print(f"[{a.worker}] weights upload failed for {r} (kept in local output)", flush=True)
    for r in pending:                                          # final safety: retry unpublished results
        print(f"[{a.worker}] retry publish {r}:", q.publish(r, a.out), flush=True)


def data_dir_of(a):
    """Prepared-data folder; None means synthetic smoke data (--smoke without --data)."""
    return find_data_dir(a.data) if (a.data or not a.smoke) else None


def selftest():
    """Cheap check run before a worker switches to new code: every planned run must parse, map to a
    config and build its arm."""
    n = 0
    for fam, runs in run_lists().items():
        for r in runs:
            exp, arm, s = parse_run(r)
            assert family(exp) in (fam, "X") or (fam == "W3" and exp in LOHO), (r, fam)
            assert "train_key" in CFG[cfg_key(exp)], r
            if arm != "scan":
                make_arm(arm, s, (np.zeros(4), np.ones(4)))
            n += 1
    print("SELFTEST OK", LOADED_HASH, n, "runs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs", default=""); ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="results"); ap.add_argument("--root", default="/kaggle/temp/wilds")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--queue", action="store_true"); ap.add_argument("--repo", default="omarzyd/esm-runs")
    ap.add_argument("--exps", default="B"); ap.add_argument("--worker", default="w")
    ap.add_argument("--clone", default="esm-runs"); ap.add_argument("--ns", default="")
    ap.add_argument("--linger", type=float, default=11.0, help="hours to keep waiting for new runs")
    ap.add_argument("--poll", type=int, default=180, help="seconds between queue checks while waiting")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    if a.prepare:
        prepare(a.out, a.root, full=a.full); return
    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    runs = [r for r in a.runs.split(",") if r]
    if a.smoke:
        global CFG
        # smoke only: tiny budgets and loose filters so every code path runs on random data
        CFG.update(budget=20, probe=8, pool_k=6, grid=(4, 4), emitters=2, emitter_batch=3, pop=10,
                   mc_teacher_acc=0.0, tmin=-20.0)
        runs = runs or [f"B-{x}-s0" for x in ARMS_B]
        test_baselines()
    if a.queue:
        queue_worker(a, device); return
    data_cache = {}
    for r in runs:
        exp = parse_run(r)[0]
        if family(exp) == "X":
            run_scan(r, data_dir_of(a), a.out, device); continue
        if exp not in data_cache:
            data_cache.clear()
            data_cache[exp] = load_all(data_dir_of(a), exp, device, a.smoke)
        run_one(r, data_cache[exp], a.out, device, smoke=a.smoke)


if __name__ == "__main__":
    main()
