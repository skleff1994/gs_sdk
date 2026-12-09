import argparse
import hashlib
import json
import os

import cv2
import numpy as np
import torch
import yaml

from gs_sdk.gs_reconstruct import BGRXYMLPNet, Reconstructor

"""
Offline evaluation of a trained calibration model.

test_model.py needs the sensor connected and only shows a live view, and train_model.py prints its
MAE without saving it, so a finished calibration leaves no number behind. This script produces two,
for a calibration directory that has been prepared (prepare_data.py) and trained:

  1. MAE of the predicted gradient angles [rad] on the train and test halves of
     train_test_split.json. This is the quantity train_model.py prints. It is measured against the
     labels, so it says how well the network fits the labels and nothing about whether the labels
     were right.

  2. --sphere: the radius of the ball recovered from the model's own reconstruction. Each held-out
     image is reconstructed (the same Reconstructor the online node uses), a sphere is fitted to the
     resulting depth map over the contact, and its radius is compared with the ball that was
     actually pressed. This does not use the labels at all, so it is the test that a biased
     labeller cannot pass. Under-sized contact labels flatten the predicted gradients, which shows
     up here as a ball radius larger than the truth.

Usage:
    python -m calibration.eval_model --calib_dir CALIB_DIR [--model MODEL] [--sphere]
                                     [--device {cpu,cuda}] [--seed SEED] [--out OUT]
"""

config_dir = os.path.join(os.path.dirname(__file__), "../examples/configs")

# Minimum reconstructed depth, and fraction of the deepest point, for a pixel to enter the sphere
# fit. The rim of the imprint is where integration error and shadow are worst, and the cap there is
# nearly tangent to the surface, so it carries little information about the radius.
SPHERE_MIN_DEPTH_MM = 0.05
SPHERE_DEPTH_FRACTION = 0.25
SPHERE_MIN_PIXELS = 200


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(calib_dir):
    with open(os.path.join(calib_dir, "train_test_split.json"), "r") as f:
        split = json.load(f)
    return split["train"], split["test"]


def mae_on_split(net, calib_dir, reldirs, seed=0):
    """MAE [rad] over the contact pixels, and with a background subsample added.

    train_model.py mixes in background pixels (zero gradient) at one fifth of the ball pixels, drawn
    at random without saving which: the "+bg" number is therefore reproducible only up to that draw,
    which is why both are reported.
    """
    bgrxys, gxyangles = [], []
    for reldir in reldirs:
        data = np.load(os.path.join(calib_dir, reldir, "data.npz"))
        bgrxys.append(data["bgrxys"][data["mask"]])
        gxyangles.append(data["gxyangles"][data["mask"]])
    bgrxys = np.concatenate(bgrxys)
    gxyangles = np.concatenate(gxyangles)
    errors = np.abs(predict(net, bgrxys) - gxyangles)

    bg = np.load(os.path.join(calib_dir, "background_data.npz"))
    bg_bgrxys = bg["bgrxys"][bg["mask"]]
    bg_gxyangles = bg["gxyangles"][bg["mask"]]
    n = min(len(bgrxys) // 5, len(bg_bgrxys))
    perm = np.random.RandomState(seed).permutation(len(bg_bgrxys))[:n]
    bg_errors = np.abs(predict(net, bg_bgrxys[perm]) - bg_gxyangles[perm])
    return {
        "mae_ball": float(errors.mean()),
        "mae_with_background": float(np.concatenate([errors.ravel(), bg_errors.ravel()]).mean()),
        "n_pixels": int(len(bgrxys)),
        "n_background_pixels": int(n),
    }


def predict(net, bgrxys, batch=1 << 16):
    out = []
    with torch.no_grad():
        for i in range(0, len(bgrxys), batch):
            x = torch.tensor(bgrxys[i : i + batch], dtype=torch.float32)
            out.append(net(x).cpu().numpy())
    return np.concatenate(out)


def fit_sphere(points):
    """Least-squares sphere through (N, 3) points: returns (centre, radius).

    Algebraic fit: |p|^2 + D x + E y + F z + G = 0, linear in (D, E, F, G).
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    A = np.column_stack([x, y, z, np.ones_like(x)])
    b = -(x**2 + y**2 + z**2)
    coeffs, *_ = np.linalg.lstsq(A, b, rcond=None)
    D, E, F, G = coeffs
    centre = np.array([-D / 2.0, -E / 2.0, -F / 2.0])
    radius_sq = centre @ centre - G
    if radius_sq <= 0:
        return centre, float("nan")
    return centre, float(np.sqrt(radius_sq))


def sphere_errors(calib_dir, model_path, reldirs, diameters, config_path, device="cpu"):
    """Ball radius recovered from the model's own reconstruction, per held-out image."""
    with open(config_path, "r") as f:
        mm_per_px = yaml.safe_load(f)["ppmm"]
    recon = Reconstructor(model_path, contact_mode="standard", device=device)
    background = cv2.imread(os.path.join(calib_dir, "background.png"))
    recon.load_bg(background)

    results = []
    for reldir, diameter in zip(reldirs, diameters):
        image = cv2.imread(os.path.join(calib_dir, reldir, "gelsight.png"))
        if image is None:
            continue
        _G, H, C = recon.get_surface_info(np.ascontiguousarray(image), mm_per_px)
        C = C.astype(bool)
        # Same convention as the offline analysis: depth positive into the gel, in mm, referenced to
        # the uncontacted surface.
        reference = np.median(H[~C]) if (~C).any() else np.median(H)
        depth = (reference - H) * mm_per_px
        deepest = float(depth.max())
        keep = depth > max(SPHERE_MIN_DEPTH_MM, SPHERE_DEPTH_FRACTION * deepest)
        if int(keep.sum()) < SPHERE_MIN_PIXELS:
            results.append({"experiment_reldir": reldir, "n_pixels": int(keep.sum()),
                            "radius_mm": None, "depth_max_mm": deepest})
            continue
        ys, xs = np.nonzero(keep)
        points = np.column_stack([xs * mm_per_px, ys * mm_per_px, depth[keep]])
        _centre, radius = fit_sphere(points)
        results.append({
            "experiment_reldir": reldir,
            "n_pixels": int(keep.sum()),
            "radius_mm": radius,
            "true_radius_mm": diameter / 2.0,
            "depth_max_mm": deepest,
        })
    return results


def summarize_spheres(results):
    good = [r for r in results if r.get("radius_mm") and np.isfinite(r["radius_mm"])]
    if not good:
        return {"n": 0}
    recovered = np.array([r["radius_mm"] for r in good])
    true = np.array([r["true_radius_mm"] for r in good])
    ratio = recovered / true
    return {
        "n": len(good),
        "n_skipped": len(results) - len(good),
        "recovered_radius_mm_median": float(np.median(recovered)),
        "true_radius_mm": float(np.median(true)),
        "ratio_median": float(np.median(ratio)),
        "ratio_iqr": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
        "abs_error_mm_median": float(np.median(np.abs(recovered - true))),
        "depth_max_mm_median": float(np.median([r["depth_max_mm"] for r in good])),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained calibration model offline.")
    parser.add_argument("-b", "--calib_dir", type=str, required=True)
    parser.add_argument("-m", "--model", type=str, default=None,
                        help="model to evaluate (default: CALIB_DIR/model/nnmodel.pth)")
    parser.add_argument("-c", "--config_path", type=str,
                        default=os.path.join(config_dir, "gsmini.yaml"))
    parser.add_argument("-d", "--device", type=str, choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--sphere", action="store_true",
                        help="also recover the ball radius from the model's own reconstruction")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the background subsample in the +bg metric")
    parser.add_argument("--label", type=str, default="",
                        help="free text recorded in the output, e.g. the gel id")
    parser.add_argument("--out", type=str, default=None,
                        help="where to write the json; a relative path is taken inside --calib_dir "
                             "(default: <model dir>/eval.json)")
    args = parser.parse_args()

    calib_dir = args.calib_dir
    model_path = args.model or os.path.join(calib_dir, "model", "nnmodel.pth")
    net = BGRXYMLPNet()
    net.load_state_dict(torch.load(model_path, map_location="cpu"))
    net.eval()

    train_reldirs, test_reldirs = load_split(calib_dir)
    out = {
        "calib_dir": os.path.abspath(calib_dir),
        "model": os.path.abspath(model_path),
        "model_sha256": sha256_file(model_path),
        "label": args.label,
        "config": os.path.abspath(args.config_path),
        "seed": args.seed,
        "n_train": len(train_reldirs),
        "n_test": len(test_reldirs),
        "train": mae_on_split(net, calib_dir, train_reldirs, args.seed),
        "test": mae_on_split(net, calib_dir, test_reldirs, args.seed),
    }
    print("%s" % os.path.basename(os.path.abspath(calib_dir)))
    print("  MAE [rad]  train ball %.4f (+bg %.4f) | test ball %.4f (+bg %.4f)"
          % (out["train"]["mae_ball"], out["train"]["mae_with_background"],
             out["test"]["mae_ball"], out["test"]["mae_with_background"]))

    if args.sphere:
        from calibration.utils import load_csv_as_dict
        catalog = load_csv_as_dict(os.path.join(calib_dir, "catalog.csv"))
        diameter_of = dict(zip(catalog["experiment_reldir"],
                               [float(d) for d in catalog["diameter(mm)"]]))
        test_diameters = [diameter_of[r] for r in test_reldirs]
        results = sphere_errors(calib_dir, model_path, test_reldirs, test_diameters,
                                args.config_path, args.device)
        out["sphere"] = {"per_image": results, "summary": summarize_spheres(results)}
        s = out["sphere"]["summary"]
        if s.get("n"):
            print("  sphere fit on %d held-out images: recovered radius %.2f mm vs %.2f mm true, "
                  "ratio %.3f (IQR %.3f-%.3f), median |error| %.2f mm, median depth %.3f mm"
                  % (s["n"], s["recovered_radius_mm_median"], s["true_radius_mm"],
                     s["ratio_median"], s["ratio_iqr"][0], s["ratio_iqr"][1],
                     s["abs_error_mm_median"], s["depth_max_mm_median"]))
        else:
            print("  sphere fit: no image had enough reconstructed contact")

    if args.out:
        # A relative --out belongs to the calibration directory, not to wherever the command was
        # run from; writing it next to the cwd silently loses the evaluation.
        out_path = args.out if os.path.isabs(args.out) else os.path.join(calib_dir, args.out)
    else:
        out_path = os.path.join(os.path.dirname(model_path), "eval.json")
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("  -> %s" % out_path)


if __name__ == "__main__":
    main()
