#!/usr/bin/env python3
"""Compare step (a)'s replay (tools/replay.sh): the native adapter against today's fork (the gate),
and against stock OpenCV + apriltag (for the record).

All three are PhotonVision's own published values: stock and adapter from the stock AprilTag
pipeline's TrackedTargets and multi-tag result, the fork through the fork's own StyxTargetMath.

Truth: the replay also runs the reference rendering (TagTruthRenderer in photon-core's tests: tags
as the AprilTag library draws them, at their 2024 field poses, through the LifeCam calibration) and
checks stock PhotonVision, the adapter and the fork against the known poses. Stock meeting the
truth is what shows the rendering's orientation is the AprilTag library's.

Gate:
  - truth frames: stock, adapter and fork each find every rendered tag, corners within 0.5 px of
    the truth (apriltag's +0.5 px origin removed for stock and adapter), best pose within 2 cm + 1 %
    of range and 2 degrees, multi-tag field pose within 3 cm and 1 degree;
  - adapter vs fork: the same tag ids on every frame; corners within 0.01 px
    after the fork's -0.5 px origin; best pose within 1 cm + 0.5 % of range and 0.5 degrees;
  - multi-tag: present on the same frames as stock where the tags are the same; the adapter's field
    pose against OpenCV's own SQPNP (cv2, a PC-only oracle) on the adapter's corners and the object
    points PhotonVision builds: within 1 cm and 0.1 degree, or a fit as good as OpenCV's own pose
    to 0.01 px reprojection RMS (OpenCV's projectPoints). Both are SQPNP on the same object-space
    error; with two close tags the minimum is shallow and the two stop centimetres apart with fits
    0.002 px apart, far below the corners' own noise. Against stock the multi-tag pose also
    carries the corner differences between Eidos and apriltag (recorded, not gated: two close tags
    turn a sub-pixel corner difference into decimetres, GeneralField3).
"""
import os
import json
import math
import sys

TOL_CORNER = 0.01
TOL_ANGLE = 0.5
TOL_MULTI_M = 0.05
TOL_MULTI_DEG = 1.0


def load(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["frame"]] = rec
    return out


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def angle_deg(qa, qb):
    """Rotation angle between two orientations [w,x,y,z]."""
    inv = (qa[0], -qa[1], -qa[2], -qa[3])
    d = qmul(inv, qb)
    n = math.sqrt(sum(c * c for c in d)) or 1.0
    return math.degrees(2 * math.acos(min(1.0, abs(d[0]) / n)))


def pose_diff(a, b):
    dt = math.dist(a[:3], b[:3])
    return dt, angle_deg(a[3:], b[3:]), math.sqrt(sum(c * c for c in b[:3]))


def pct(values, p):
    if not values:
        return float("nan")
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def compare(a, b, shift):
    """Per-target and multi-tag differences of b against a (same frames). shift: added to b's
    corners first."""
    ids_differ = []
    corner, dt, dang, rel, amb = [], [], [], [], []
    multi_dt, multi_ang, multi_missing = [], [], []
    for frame in sorted(a):
        if frame not in b:
            ids_differ.append((frame, "missing frame"))
            continue
        ta = {t["id"]: t for t in a[frame]["targets"]}
        tb = {t["id"]: t for t in b[frame]["targets"]}
        if set(ta) != set(tb):
            ids_differ.append((frame, sorted(ta), sorted(tb)))
        for i in set(ta) & set(tb):
            ca, cb = ta[i]["corners"], [c + shift for c in tb[i]["corners"]]
            corner.append(max(math.dist(ca[2 * k:2 * k + 2], cb[2 * k:2 * k + 2]) for k in range(4)))
            d, ang, rng = pose_diff(ta[i]["best"], tb[i]["best"])
            dt.append(d)
            dang.append(ang)
            rel.append(d / rng if rng else 0.0)
            if "ambiguity" in tb[i]:
                amb.append(abs(ta[i]["ambiguity"] - tb[i]["ambiguity"]))
        ma, mb = a[frame].get("multi"), b[frame].get("multi")
        if (ma is None) != (mb is None):
            multi_missing.append(frame)
        elif ma and mb:
            d, ang, _ = pose_diff(ma["pose"], mb["pose"])
            multi_dt.append(d)
            multi_ang.append(ang)
    return dict(ids_differ=ids_differ, corner=corner, dt=dt, dang=dang, rel=rel, amb=amb,
                multi_dt=multi_dt, multi_ang=multi_ang, multi_missing=multi_missing)


TRUTH_CORNER_PX = 0.5
TRUTH_POSE_M = 0.02
TRUTH_POSE_REL = 0.01
TRUTH_POSE_DEG = 2.0
TRUTH_MULTI_M = 0.03
TRUTH_MULTI_DEG = 1.0


def against_truth(out, sources):
    """Rows (source, frame, tag, corner px, pose m, pose deg) and the failures, for every truth frame.
    sources: {name: (records, corner shift to OpenCV's pixel-centre convention)}."""
    path = f"{out}/truth.jsonl"
    if not os.path.exists(path):
        return None, ["no truth.jsonl"]
    truth = load(path)
    rows, failures = [], []
    for name, (recs, shift) in sources.items():
        for frame, t in sorted(truth.items()):
            got = {x["id"]: x for x in recs.get(frame, {}).get("targets", [])}
            for tag in t["tags"]:
                g = got.get(tag["id"])
                if g is None:
                    failures.append(f"{name} misses tag {tag['id']} on {frame}")
                    continue
                c = [v + shift for v in g["corners"]]
                corner = max(math.dist(c[2 * k:2 * k + 2], tag["corners"][2 * k:2 * k + 2]) for k in range(4))
                dt, ang, rng = pose_diff(tag["cameraToTarget"], g["best"])
                rows.append((name, frame, tag["id"], corner, dt, ang))
                if corner > TRUTH_CORNER_PX:
                    failures.append(f"{name} {frame} tag {tag['id']} corners {corner:.2f} px off")
                if dt > TRUTH_POSE_M + TRUTH_POSE_REL * rng or ang > TRUTH_POSE_DEG:
                    failures.append(f"{name} {frame} tag {tag['id']} pose {dt:.3f} m / {ang:.1f} deg off")
            m = recs.get(frame, {}).get("multi")
            if len(t["tags"]) > 1:
                if not m:
                    failures.append(f"{name} {frame}: no multi-tag pose")
                    continue
                dt, ang, _ = pose_diff(t["camera"], m["pose"])
                rows.append((name, frame, "multi", float("nan"), dt, ang))
                if dt > TRUTH_MULTI_M or ang > TRUTH_MULTI_DEG:
                    failures.append(f"{name} {frame} multi-tag {dt:.3f} m / {ang:.2f} deg off")
    return rows, failures


def cv2_multi(out, adapter):
    """Per frame with a multi-tag result: (translation m, rotation deg) between the adapter's field
    pose and OpenCV's SQPNP on the adapter's own corners. None without cv2 or the inputs."""
    try:
        import numpy as np
        import cv2
    except ImportError:
        return None
    index = json.load(open(f"{out}/index.json"))
    paths = index.get("oracle", {})
    if not all(os.path.exists(paths.get(k, "")) for k in ("field", "calibration")):
        return None
    field = {t["ID"]: t["pose"] for t in json.load(open(paths["field"]))["field-tags"]}
    cal = json.load(open(paths["calibration"]))
    K = np.array(cal["cameraIntrinsics"]["data"]).reshape(3, 3)
    D = np.array(cal["distCoeffs"]["data"])
    h = paths.get("tagSize", 0.1651) / 2
    verts = [(0, -h, -h), (0, h, -h), (0, h, h), (0, -h, h)]  # TargetModel's AprilTag order

    def rot(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    result = {}
    for frame, rec in adapter.items():
        m = rec.get("multi")
        if not m:
            continue
        corners = {t["id"]: t["corners"] for t in rec["targets"]}
        obj, img = [], []
        for i in m["ids"]:
            fp = field[i]
            q = fp["rotation"]["quaternion"]
            r, t = rot((q["W"], q["X"], q["Y"], q["Z"])), np.array([fp["translation"][k] for k in "xyz"])
            for k, v in enumerate(verts):
                p = r @ np.array(v) + t
                obj.append((-p[1], -p[2], p[0]))  # NWU -> EDN, as OpenCVHelp.translationToTvec
                img.append(corners[i][2 * k:2 * k + 2])
        obj, img = np.array(obj, float), np.array(img, float)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            result[frame] = (float("inf"), float("inf"), float("inf"), float("inf"))
            continue
        R, _ = cv2.Rodrigues(rvecs[0])
        c = -R.T @ tvecs[0].reshape(3)  # camera centre, EDN field coordinates
        centre = np.array([c[2], -c[0], -c[1]])
        fwd = R.T @ np.array([0, 0, 1.0])  # optical axis, EDN field coordinates
        fwd = np.array([fwd[2], -fwd[0], -fwd[1]])
        down = R.T @ np.array([0, 1.0, 0])
        down = np.array([down[2], -down[0], -down[1]])
        ra = rot(m["pose"][3:])
        ang = max(math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))
                  for a, b in ((fwd, ra @ np.array([1.0, 0, 0])), (down, ra @ np.array([0, 0, -1.0]))))
        # Both poses' reprojection RMS (OpenCV's projectPoints): the adapter's as camera-from-field.
        def reproj(rvec, tvec):
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
            return math.sqrt(float(((proj.reshape(-1, 2) - img) ** 2).sum()) / (2 * len(img)))
        ta = np.array(m["pose"][:3])
        edn = np.array([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]])  # NWU -> EDN
        r_cam = edn @ ra.T @ edn.T  # camera(EDN) from field(EDN)
        t_cam = -r_cam @ (edn @ ta)
        ours = reproj(cv2.Rodrigues(r_cam)[0], t_cam)
        theirs = reproj(rvecs[0], tvecs[0])
        result[frame] = (float(np.linalg.norm(centre - ta)), ang, ours, theirs)
    return result


def row(name, values, unit, fmt="%.4f"):
    if not values:
        return "| %s | - | - | - | %s |" % (name, unit)
    return "| %s | %s | %s | %s | %s |" % (name, fmt % pct(values, 50), fmt % pct(values, 95), fmt % max(values), unit)


def table(title, c):
    lines = [f"### {title}", "", "| Quantity | Median | P95 | Max | Unit |", "|---|---|---|---|---|"]
    lines.append(row("corner offset (worst of 4)", c["corner"], "px"))
    lines.append(row("best pose translation", c["dt"], "m"))
    lines.append(row("best pose translation / range", [r * 100 for r in c["rel"]], "%", "%.3f"))
    lines.append(row("best pose rotation", c["dang"], "deg"))
    lines.append(row("ambiguity", c["amb"], "-"))
    lines.append(row("multi-tag translation", c["multi_dt"], "m"))
    lines.append(row("multi-tag rotation", c["multi_ang"], "deg"))
    lines.append("")
    lines.append(f"Tag ids differ on {len(c['ids_differ'])} frames; multi-tag present on one side only on "
                 f"{len(c['multi_missing'])} frames.")
    for d in c["ids_differ"]:
        lines.append(f"- ids differ: {d}")
    for f in c["multi_missing"]:
        lines.append(f"- multi-tag on one side only: {f}")
    return "\n".join(lines)


def main(out):
    adapter = load(f"{out}/adapter.jsonl")
    fork = load(f"{out}/fork-photon.jsonl")
    stock = load(f"{out}/stock.jsonl")
    for frame in adapter:
        fork.setdefault(frame, {"frame": frame, "targets": [], "multi": None})

    n_targets = sum(len(r["targets"]) for r in adapter.values())
    n_multi = sum(1 for r in adapter.values() if r.get("multi"))
    report = [f"# Step (a) replay: {len(adapter)} frames, {n_targets} tags, {n_multi} multi-tag results (adapter)", ""]
    vs_fork = compare(adapter, fork, 0.5)
    # Ambiguity is on different scales by design (WPILib's error ratio vs Eidos's reprojection ratio).
    vs_fork["amb"] = []
    report.append(table("Adapter against the fork (gate: per tag)", vs_fork))
    report.append("")
    vs_stock = compare(stock, adapter, 0.0)
    report.append(table("Adapter against stock OpenCV + apriltag (gate: multi-tag; the rest for the record)", vs_stock))
    margins = []
    for frame, rec in adapter.items():
        sm = {d["id"]: d["margin"] for d in stock.get(frame, {}).get("detections", [])}
        for d in rec.get("detections", []):
            if d["id"] in sm:
                margins.append((sm[d["id"]], d["margin"]))
    if margins:
        diffs = [abs(s - a) for s, a in margins]
        report.append("")
        report.append(f"Decision margin, stock vs adapter, {len(margins)} detections: median |diff| "
                      f"{pct(diffs, 50):.2f}, P95 {pct(diffs, 95):.2f}; stock median {pct([s for s, _ in margins], 50):.1f}, "
                      f"adapter median {pct([a for _, a in margins], 50):.1f}.")
    rows, truth_failures = against_truth(out, {"stock": (stock, -0.5), "adapter": (adapter, -0.5), "fork": (fork, 0.0)})
    report.append("")
    report.append("### Against the truth (reference rendering)")
    report.append("")
    if rows is not None:
        report.append("| Source | Frame | Tag | Corners (px) | Pose (m) | Pose (deg) |")
        report.append("|---|---|---|---|---|---|")
        for r in rows:
            report.append("| %s | %s | %s | %.3f | %.4f | %.3f |" % r)
    stock_truth = [f for f in truth_failures if f.startswith("stock")]
    if stock_truth:
        report.append("")
        report.append("Stock PhotonVision does not meet the truth: the rendering, not the code under test, is wrong.")
    oracle = cv2_multi(out, adapter)
    if oracle is None:
        report.append("")
        report.append("Multi-tag against OpenCV's SQPNP: not run (no cv2 or no oracle inputs).")
    else:
        report.append("")
        report.append("### Adapter multi-tag against OpenCV's SQPNP on the adapter's corners (gate)")
        report.append("")
        report.append("| Frame | Translation (m) | Rotation (deg) | Reprojection RMS, adapter (px) | Reprojection RMS, OpenCV (px) |")
        report.append("|---|---|---|---|---|")
        for frame in sorted(oracle):
            report.append("| %s | %.6f | %.4f | %.4f | %.4f |" % (frame, *oracle[frame]))
    failures = list(truth_failures)
    if oracle is None:
        failures.append("multi-tag oracle (cv2) did not run")
    else:
        # Within 1 cm and 0.1 degree of OpenCV's pose, or a fit as good (0.01 px) by OpenCV's own
        # measure (two close tags leave a shallow minimum where solvers stop centimetres apart).
        bad = [f for f, (d, a, ours, theirs) in oracle.items() if (d > 0.01 or a > 0.1) and ours > theirs + 0.01]
        if bad:
            failures.append("multi-tag differs from OpenCV's SQPNP on " + ", ".join(sorted(bad)))
    if vs_fork["ids_differ"]:
        failures.append("tag ids differ from the fork")
    if vs_fork["corner"] and max(vs_fork["corner"]) > TOL_CORNER:
        failures.append(f"corner offset {max(vs_fork['corner']):.4f} px > {TOL_CORNER}")
    for d, r in zip(vs_fork["dt"], vs_fork["rel"]):
        if d > 0.01 + 0.005 * (d / r if r else 0):
            failures.append(f"single-tag translation {d:.4f} m")
            break
    if vs_fork["dang"] and max(vs_fork["dang"]) > TOL_ANGLE:
        failures.append(f"single-tag rotation {max(vs_fork['dang']):.3f} deg > {TOL_ANGLE}")
    differ = {d[0] for d in vs_stock["ids_differ"]}
    if [f for f in vs_stock["multi_missing"] if f not in differ]:
        failures.append("multi-tag present on one side only (same tags as stock)")
    report.append("")
    report.append("GATE " + ("PASS" if not failures else "FAIL: " + "; ".join(failures)))
    text = "\n".join(report)
    with open(f"{out}/report.md", "w") as fh:
        fh.write(text + "\n")
    print(text)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
