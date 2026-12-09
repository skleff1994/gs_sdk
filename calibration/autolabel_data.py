import argparse
import csv
import os

import cv2
import numpy as np
import yaml

from calibration.utils import load_csv_as_dict

"""
This script labels the contact circle in the calibration images without the NanoGUI, writing exactly
what label_data.py writes (label.npz with `center` and `radius`, plus the labeled.png overlay), so
prepare_data.py and train_model.py are unchanged.

The contact mask is label_data.py's own --detect_circle recipe (the norm of the background
difference, dilated then eroded, largest contour). label_data.py uses it for the centre only and
leaves the radius to the operator's keyboard; here centre and radius are fitted together, by
maximizing the overlap (IoU) between a disc and that mask, and the radius is then corrected by the
affine rule fitted in --tune mode against human-labeled calibration directories.

Labels decide the gradient targets the network is trained on, so they are not a detail: the radius
sets the gradient angle at the rim (arcsin(radius / ball_radius)). A biased labeller is invisible in
the training MAE, which is measured against the labels themselves, so a model trained on these
labels must also be checked against the ball geometry (eval_model.py --sphere).

Usage:
    python -m calibration.autolabel_data --calib_dir CALIB_DIR [--config_path CONFIG_PATH]
    python -m calibration.autolabel_data --tune CALIB_DIR [CALIB_DIR ...]

Arguments:
    --calib_dir: directory of the collected data to label
    --config_path: (Optional) sensor configuration; GelSight Mini assumed otherwise
    --threshold, --radius_scale, --radius_offset: the fitted detector constants (defaults below)
    --drop_failures: rewrite catalog.csv without the samples that could not be labeled
                     (the original is kept as catalog_unfiltered.csv)
    --tune: fit --radius_scale/--radius_offset against directories that already hold human labels
"""

config_dir = os.path.join(os.path.dirname(__file__), "../examples/configs")

# Detector constants. The radius is the contact mask's own best-fit disc: scale 1, offset 0.
#
# --tune was written to fit this rule against the existing human labels, and the fit was REJECTED on
# the evidence it produced (2026-12-09, calibration/data + calibration/data2_plastic_wrapper, 122
# images). The human labels are not a reproducible function of the image:
#   - the within-gel fits disagree, r = 0.52*r_iou+12.9 / 0.44*r_iou+12.4 / 0.18*r_iou+17.4 for
#     data / data2 / data2_plastic_wrapper, so no single rule transfers to a new gel;
#   - the slope is far below 1 and the correlation falls to 0.46 on data2_plastic_wrapper, where the
#     human radius is 24 px against a measured 37.6 px, i.e. the labels barely track contact size;
#   - the last sample of all three directories is labeled somewhere other than the contact (the auto
#     fit there has IoU 0.87-0.91 on a single clean blob), which looks like a save/advance artifact
#     of the GUI rather than a detector failure.
# Matching those labels is therefore not a measure of quality. The labels are left as the mask's
# best-fit disc, and the acceptance test is physical instead: a model trained on them must recover
# the known ball radius from its own reconstruction (eval_model.py --sphere). --tune is kept because
# the comparison is worth repeating whenever new human labels exist.
DEFAULT_THRESHOLD = 15.0  # label_data.py's own colour-difference threshold
DEFAULT_RADIUS_SCALE = 1.0
DEFAULT_RADIUS_OFFSET = 0.0
DILATE_PX = 7  # as label_data.py
ERODE_PX = 15  # as label_data.py
MIN_RADIUS_PX = 5.0


def contact_mask(image, bg_image, threshold=DEFAULT_THRESHOLD):
    """The thresholded background difference, dilated then eroded: label_data.py's recipe."""
    diff = image.astype(np.float32) - bg_image.astype(np.float32)
    mask = np.linalg.norm(diff, axis=-1) > threshold
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((DILATE_PX, DILATE_PX), np.uint8))
    mask = cv2.erode(mask, np.ones((ERODE_PX, ERODE_PX), np.uint8))
    return mask.astype(bool)


def largest_blob(mask):
    """(filled largest connected region, its contour), or None when the mask is empty.

    Filling the contour drops the holes the erosion leaves inside the imprint and any second blob,
    both of which pull the centroid away from the contact.
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 0.0:
        return None
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [contour], -1, 1, -1)
    return filled.astype(bool), contour


def fit_circle(blob, max_radius):
    """Fit (cx, cy, radius) to a boolean blob by maximizing IoU with a disc.

    Coarse search around the centroid, then a half-pixel refinement. Returns the fit and its IoU,
    which is the labelling confidence: a well-centred circular imprint reaches 0.85-0.95, while a
    smeared or doubled contact stays well below.
    """
    ys, xs = np.nonzero(blob)
    area = float(len(xs))
    cx0, cy0 = float(xs.mean()), float(ys.mean())
    r_eq = float(np.sqrt(area / np.pi))

    # Crop to the blob plus the largest radius considered, so the IoU counts stay cheap.
    H, W = blob.shape
    reach = int(np.ceil(min(max_radius, r_eq + 20.0))) + 12
    x0, x1 = max(0, int(xs.min()) - reach), min(W, int(xs.max()) + reach + 1)
    y0, y1 = max(0, int(ys.min()) - reach), min(H, int(ys.max()) + reach + 1)
    sub = blob[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sub_area = float(sub.sum())

    def best_over(centres, radii):
        best = (-1.0, cx0, cy0, r_eq)
        for cx, cy in centres:
            d = np.hypot(xx - cx, yy - cy)
            for r in radii:
                disc = d < r
                inter = float(np.count_nonzero(disc & sub))
                union = sub_area + float(np.count_nonzero(disc)) - inter
                if union > 0.0:
                    iou = inter / union
                    if iou > best[0]:
                        best = (iou, cx, cy, float(r))
        return best

    lo = max(MIN_RADIUS_PX, r_eq - 12.0)
    hi = min(max_radius, r_eq + 18.0)
    coarse_centres = [
        (cx0 + dx, cy0 + dy)
        for dx in np.arange(-10.0, 10.1, 2.0)
        for dy in np.arange(-10.0, 10.1, 2.0)
    ]
    iou, cx, cy, r = best_over(coarse_centres, np.arange(lo, hi + 0.01, 1.0))
    fine_centres = [
        (cx + dx, cy + dy)
        for dx in np.arange(-1.5, 1.51, 0.5)
        for dy in np.arange(-1.5, 1.51, 0.5)
    ]
    fine_radii = np.arange(max(MIN_RADIUS_PX, r - 1.5), min(max_radius, r + 1.5) + 0.01, 0.5)
    iou, cx, cy, r = best_over(fine_centres, fine_radii)
    return {"center": (cx, cy), "radius": r, "iou": iou, "r_eq": r_eq, "area": area}


def label_image(image, bg_image, max_radius, threshold=DEFAULT_THRESHOLD,
                radius_scale=DEFAULT_RADIUS_SCALE, radius_offset=DEFAULT_RADIUS_OFFSET):
    """Label one image. Returns the label dict, or None when no contact could be found."""
    mask = contact_mask(image, bg_image, threshold)
    blob = largest_blob(mask)
    if blob is None:
        return None
    filled, contour = blob
    fit = fit_circle(filled, max_radius)
    radius = radius_scale * fit["radius"] + radius_offset
    radius = float(np.clip(radius, MIN_RADIUS_PX, max_radius - 1.0))
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    fit.update(
        raw_radius=fit["radius"],
        radius=radius,
        solidity=(float(cv2.contourArea(contour)) / hull_area) if hull_area > 0 else 0.0,
        touches_border=bool(
            filled[0, :].any() or filled[-1, :].any() or filled[:, 0].any() or filled[:, -1].any()
        ),
    )
    return fit


def overlay_circle(image, center, radius, color=(128, 0, 0), opacity=0.5):
    """label_data.py's overlay, so labeled.png looks the same as the GUI's."""
    overlay = image.copy()
    cv2.circle(overlay, (int(round(center[0])), int(round(center[1]))), int(round(radius)), color, -1)
    cv2.addWeighted(overlay, opacity, image, 1 - opacity, 0, overlay)
    return overlay


def ball_radius_px(diameter_mm, ppmm):
    """The ball's radius in pixels, exactly as prepare_data.py computes it."""
    return diameter_mm / ppmm / 2.0


def read_human_labels(calib_dir):
    """[(experiment_reldir, diameter_mm, center, radius)] for samples that carry a human label."""
    data_dict = load_csv_as_dict(os.path.join(calib_dir, "catalog.csv"))
    out = []
    for reldir, diameter in zip(data_dict["experiment_reldir"], data_dict["diameter(mm)"]):
        path = os.path.join(calib_dir, reldir, "label.npz")
        if not os.path.isfile(path):
            continue
        label = np.load(path)
        out.append((reldir, float(diameter), np.array(label["center"], float),
                    float(label["radius"])))
    return out


def tune(calib_dirs, config_path):
    """Fit the threshold and the radius rule against human-labeled directories."""
    with open(config_path, "r") as f:
        ppmm = yaml.safe_load(f)["ppmm"]

    thresholds = [10.0, 15.0, 20.0, 25.0, 30.0]
    fits = {}  # threshold -> list of (per-sample raw fit, human label)
    for threshold in thresholds:
        rows = []
        for calib_dir in calib_dirs:
            bg_image = cv2.imread(os.path.join(calib_dir, "background.png"))
            for reldir, diameter, h_center, h_radius in read_human_labels(calib_dir):
                image = cv2.imread(os.path.join(calib_dir, reldir, "gelsight.png"))
                fit = label_image(image, bg_image, ball_radius_px(diameter, ppmm), threshold,
                                  radius_scale=1.0, radius_offset=0.0)
                if fit is None:
                    rows.append((None, h_center, h_radius, calib_dir, reldir))
                    continue
                rows.append((fit, h_center, h_radius, calib_dir, reldir))
        fits[threshold] = rows
        found = [r for r in rows if r[0] is not None]
        centre_err = np.array([np.linalg.norm(np.array(r[0]["center"]) - r[1]) for r in found])
        print("threshold %5.1f: %d/%d found, centre offset median %.2f p90 %.2f max %.2f px"
              % (threshold, len(found), len(rows), np.median(centre_err),
                 np.percentile(centre_err, 90), centre_err.max()))

    # The centre does not depend on the radius rule, so pick the threshold on the centre, then fit
    # the affine radius correction at that threshold.
    def centre_score(rows):
        found = [r for r in rows if r[0] is not None]
        if not found:
            return np.inf
        err = np.array([np.linalg.norm(np.array(r[0]["center"]) - r[1]) for r in found])
        penalty = 10.0 * (len(rows) - len(found))
        return np.median(err) + 0.5 * np.percentile(err, 90) + penalty

    threshold = min(thresholds, key=lambda t: centre_score(fits[t]))
    found = [r for r in fits[threshold] if r[0] is not None]
    raw = np.array([r[0]["raw_radius"] for r in found])
    human = np.array([r[2] for r in found])

    best = None
    for scale in np.arange(0.80, 1.201, 0.01):
        for offset in np.arange(-10.0, 6.01, 0.5):
            err = scale * raw + offset - human
            score = np.median(np.abs(err)) + 0.5 * np.percentile(np.abs(err), 90)
            if best is None or score < best[0]:
                best = (score, float(scale), float(offset))
    _, scale, offset = best
    err = scale * raw + offset - human
    print("\nchosen: threshold %.1f, radius = %.2f * r_iou %+.2f px" % (threshold, scale, offset))
    print("radius residual vs human: median %+.2f, |median| %.2f, sd %.2f, p90 %.2f, max %.2f px"
          % (np.median(err), np.median(np.abs(err)), err.std(),
             np.percentile(np.abs(err), 90), np.abs(err).max()))
    print("(human radii are integers, so ~1 px of this residual is their own quantization)")
    for calib_dir in calib_dirs:
        rows = [r for r in found if r[3] == calib_dir]
        if not rows:
            continue
        e = np.array([scale * r[0]["raw_radius"] + offset - r[2] for r in rows])
        c = np.array([np.linalg.norm(np.array(r[0]["center"]) - r[1]) for r in rows])
        print("  %-34s n=%3d  radius median %+.2f p90 %.2f | centre median %.2f p90 %.2f px"
              % (os.path.basename(calib_dir.rstrip("/")), len(rows), np.median(e),
                 np.percentile(np.abs(e), 90), np.median(c), np.percentile(c, 90)))
    return threshold, scale, offset


def autolabel():
    parser = argparse.ArgumentParser(description="Label the contact circles without the GUI.")
    parser.add_argument("-b", "--calib_dir", type=str, help="path of the calibration data")
    parser.add_argument("-c", "--config_path", type=str,
                        default=os.path.join(config_dir, "gsmini.yaml"),
                        help="path of configuring gelsight")
    parser.add_argument("-t", "--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--radius_scale", type=float, default=DEFAULT_RADIUS_SCALE)
    parser.add_argument("--radius_offset", type=float, default=DEFAULT_RADIUS_OFFSET)
    parser.add_argument("--keep_existing", action="store_true",
                        help="leave samples that already have a label.npz untouched (hand labels "
                             "made in the GUI), and label only the rest")
    parser.add_argument("--drop_failures", action="store_true",
                        help="rewrite catalog.csv without samples that could not be labeled")
    parser.add_argument("--tune", nargs="+", default=None,
                        help="fit the radius rule against these human-labeled directories")
    args = parser.parse_args()

    if args.tune:
        tune(args.tune, args.config_path)
        return

    if not args.calib_dir:
        parser.error("--calib_dir is required (or use --tune)")
    calib_dir = args.calib_dir
    with open(args.config_path, "r") as f:
        ppmm = yaml.safe_load(f)["ppmm"]
    bg_path = os.path.join(calib_dir, "background.png")
    bg_image = cv2.imread(bg_path)
    if bg_image is None:
        raise FileNotFoundError("no background image at %s" % bg_path)

    data_dict = load_csv_as_dict(os.path.join(calib_dir, "catalog.csv"))
    reldirs = data_dict["experiment_reldir"]
    diameters = [float(d) for d in data_dict["diameter(mm)"]]

    report, failures, kept = [], [], []
    for reldir, diameter in zip(reldirs, diameters):
        experiment_dir = os.path.join(calib_dir, reldir)
        label_path = os.path.join(experiment_dir, "label.npz")
        if args.keep_existing and os.path.exists(label_path):
            # A hand label from label_data.py's GUI. It is the reference the auto radius rule is
            # anchored on, so it is never overwritten and never silently averaged into the stats.
            z = np.load(label_path)
            kept.append({"experiment_reldir": reldir,
                         "center_x": round(float(z["center"][0]), 2),
                         "center_y": round(float(z["center"][1]), 2),
                         "radius": round(float(z["radius"]), 2)})
            continue
        image = cv2.imread(os.path.join(experiment_dir, "gelsight.png"))
        if image is None:
            failures.append((reldir, "no gelsight.png"))
            continue
        max_radius = ball_radius_px(diameter, ppmm)
        fit = label_image(image, bg_image, max_radius, args.threshold,
                          args.radius_scale, args.radius_offset)
        if fit is None:
            failures.append((reldir, "no contact found"))
            continue
        np.savez(os.path.join(experiment_dir, "label.npz"),
                 center=np.array(fit["center"], float), radius=fit["radius"])
        cv2.imwrite(os.path.join(experiment_dir, "labeled.png"),
                    overlay_circle(image, fit["center"], fit["radius"]))
        report.append({
            "experiment_reldir": reldir,
            "center_x": round(fit["center"][0], 2),
            "center_y": round(fit["center"][1], 2),
            "radius": round(fit["radius"], 2),
            "raw_radius": round(fit["raw_radius"], 2),
            "r_eq": round(fit["r_eq"], 2),
            "ball_radius": round(max_radius, 2),
            "rim_angle_deg": round(float(np.degrees(np.arcsin(min(fit["radius"] / max_radius, 1.0)))), 2),
            "iou": round(fit["iou"], 3),
            "solidity": round(fit["solidity"], 3),
            "touches_border": int(fit["touches_border"]),
        })

    if kept:
        kr = np.array([k["radius"] for k in kept])
        print("kept %d existing (hand) label(s): %s" % (len(kept), ", ".join(k["experiment_reldir"] for k in kept)))
        print("hand radius px: median %.1f, range %.1f..%.1f" % (np.median(kr), kr.min(), kr.max()))

    if report:
        report_path = os.path.join(calib_dir, "autolabel_report.csv")
        with open(report_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report[0].keys()))
            writer.writeheader()
            writer.writerows(report)
        radii = np.array([r["radius"] for r in report])
        ious = np.array([r["iou"] for r in report])
        print("labeled %d/%d samples -> %s" % (len(report), len(reldirs), report_path))
        print("radius px: median %.1f, range %.1f..%.1f | IoU: median %.3f, min %.3f"
              % (np.median(radii), radii.min(), radii.max(), np.median(ious), ious.min()))
        # Flag the samples worth a human glance rather than burying them in the median.
        suspect = [r for r in report
                   if r["iou"] < np.median(ious) - 0.10 or r["touches_border"]
                   or abs(r["radius"] - np.median(radii)) > 3.0 * (np.std(radii) + 1e-9)]
        if suspect:
            print("check these overlays (low IoU, border contact, or outlying radius):")
            for r in suspect:
                print("  %-14s radius %5.1f  IoU %.3f  border %d"
                      % (r["experiment_reldir"], r["radius"], r["iou"], r["touches_border"]))

    if failures:
        print("\nFAILED on %d samples:" % len(failures))
        for reldir, why in failures:
            print("  %-14s %s" % (reldir, why))
        if args.drop_failures:
            original = os.path.join(calib_dir, "catalog_unfiltered.csv")
            catalog = os.path.join(calib_dir, "catalog.csv")
            if not os.path.isfile(original):
                os.rename(catalog, original)
            bad = {reldir for reldir, _ in failures}
            kept = [(r, d) for r, d in zip(reldirs, diameters) if r not in bad]
            with open(catalog, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["experiment_reldir", "diameter(mm)"])
                writer.writerows(kept)
            print("catalog.csv rewritten with %d samples (original kept as catalog_unfiltered.csv)"
                  % len(kept))
        else:
            raise SystemExit(
                "prepare_data.py would crash on the samples above. Label them with label_data.py, "
                "or re-run with --drop_failures to exclude them.")


if __name__ == "__main__":
    autolabel()
