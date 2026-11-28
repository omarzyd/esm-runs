"""External check (PREREG_W3.md, part C): evaluate released run weights on the PatchCamelyon (PCam) test split.

No adaptation: the saved weights are loaded as they are, inputs are scaled exactly as in training, threshold 0.5.

Usage (from paper/code, with `gh` logged in as omarzyd):
    python pcam_eval.py                      # every W2 run, SWA weights first, then the val-selected checkpoints
    python pcam_eval.py --prefix W3-r13gao   # other runs (skips weights that are not uploaded yet)
Data: camelyonpatch_level_2_split_test_{x,y}.h5 from https://zenodo.org/records/2546921 (Veeling et al. 2018, MIT)
in paper/results/external/pcam/. Output: preds/<run>.npz and pcam_metrics.csv in the same folder (resume-safe).
Sources: h5py quick start (File, dataset slicing); GitHub CLI `gh release download`; scikit-learn roc_auc_score;
model and input scaling from esm_core.py (make_model, predict).                                          # GLUE
"""
import argparse, json, os, subprocess, time
import numpy as np
import torch
import esm_core as E

HERE = os.path.dirname(os.path.abspath(__file__))
PCAM = os.path.abspath(os.path.join(HERE, "..", "results", "external", "pcam"))
REPO = "omarzyd/esm-runs"


def fetch(name, wdir):
    """Download one release asset unless it is already here; False if the release does not have it."""
    p = os.path.join(wdir, name)
    if not os.path.exists(p):
        r = subprocess.run(["gh", "release", "download", "weights", "-R", REPO, "-p", name, "-D", wdir],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(p):
            return None
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="W2-")
    ap.add_argument("--kinds", default="swa,raw")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="first N patches only (quick test)")
    a = ap.parse_args()
    import h5py
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = h5py.File(os.path.join(PCAM, "camelyonpatch_level_2_split_test_x.h5"), "r")["x"]
    y = np.asarray(h5py.File(os.path.join(PCAM, "camelyonpatch_level_2_split_test_y.h5"), "r")["y"]).reshape(-1).astype(int)
    n = a.limit or len(y)
    X, y = np.asarray(X[:n]), y[:n]
    runs = [r for fam in E.run_lists().values() for r in fam if r.startswith(a.prefix)]
    runs = sorted(set(runs), key=lambda r: (E.parse_run(r)[2], r))            # seed-major: full seed blocks first
    wdir, pdir = os.path.join(PCAM, "weights"), os.path.join(PCAM, "preds" if not a.limit else "preds_test")
    os.makedirs(wdir, exist_ok=True); os.makedirs(pdir, exist_ok=True)
    out_csv = os.path.join(PCAM, "pcam_metrics.csv" if not a.limit else "pcam_metrics_test.csv")
    done = set()
    if os.path.exists(out_csv):
        done = {tuple(l.split(",")[:2]) for l in open(out_csv).read().splitlines()[1:]}
    else:
        open(out_csv, "w").write("run_id,kind,exp,arm,seed,n,acc,auc,pos_rate,sensitivity,specificity,seconds\n")
    print(f"PCam test: {n} patches, tumour rate {y.mean():.4f}; {len(runs)} runs; device {device}", flush=True)
    for kind in a.kinds.split(","):
        for run in runs:
            if (run, kind) in done:
                continue
            path = fetch(f"{run}-swa.pt" if kind == "swa" else f"{run}.pt", wdir)
            if path is None:
                print("not uploaded yet:", run, kind, flush=True); continue
            t0 = time.time()
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(path, map_location="cpu").items()}
            model = E.make_model("densenet121_scratch").to(device).to(memory_format=torch.channels_last)
            model.load_state_dict(sd)                              # strict: every key must match
            p = E.predict(model, X, device, bs=256)
            pred = (p > 0.5).astype(int)
            f = os.path.join(pdir, f"{run}.npz")
            old = dict(np.load(f)) if os.path.exists(f) else {}
            old[f"prob_{kind}"] = p.astype(np.float16)
            np.savez_compressed(f, **old)
            exp, arm, seed = E.parse_run(run)
            row = [run, kind, exp, arm, seed, n, (pred == y).mean(), roc_auc_score(y, p), pred.mean(),
                   pred[y == 1].mean(), 1 - pred[y == 0].mean(), round(time.time() - t0)]
            open(out_csv, "a").write(",".join(str(round(v, 6)) if isinstance(v, float) else str(v) for v in row) + "\n")
            print(run, kind, "acc %.4f auc %.4f pos %.3f (%d s)" % (row[6], row[7], row[8], row[11]), flush=True)
    print("PCAM_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
