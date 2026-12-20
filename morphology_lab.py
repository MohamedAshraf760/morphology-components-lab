import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

IMG_W, IMG_H = 512, 384


def regular_polygon(cx: int, cy: int, radius: int, sides: int, angle_deg: float = 0.0) -> np.ndarray:
    angles = np.deg2rad(np.linspace(0, 360, sides, endpoint=False) + angle_deg)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    return np.round(np.column_stack([xs, ys])).astype(np.int32)


def build_clean_mask(w: int = IMG_W, h: int = IMG_H) -> Tuple[np.ndarray, int]:
    """Generate 8 well-separated geometric shapes as exact binary ground truth."""
    gt = np.zeros((h, w), dtype=np.uint8)

    # Row 1
    cv2.circle(gt, (78, 105), 40, 255, -1)
    cv2.rectangle(gt, (158, 68), (248, 142), 255, -1)
    diamond = np.array([[325, 61], [369, 105], [325, 149], [281, 105]], dtype=np.int32)
    cv2.fillPoly(gt, [diamond], 255)
    cv2.ellipse(gt, (436, 105), (46, 30), -20, 0, 360, 255, -1)

    # Row 2
    hexagon = regular_polygon(80, 268, 42, sides=6, angle_deg=0.0)
    cv2.fillPoly(gt, [hexagon], 255)
    triangle = np.array([[202, 224], [252, 310], [152, 310]], dtype=np.int32)
    cv2.fillPoly(gt, [triangle], 255)
    cv2.rectangle(gt, (284, 240), (380, 296), 255, -1)
    cv2.circle(gt, (442, 268), 38, 255, -1)

    return gt, 8


def corrupt_mask(
    gt: np.ndarray,
    n_specks: int,
    n_pinholes_per_shape: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int, int]:
    """Add well-spaced 2x2 white background specks and 2x2 black interior pinholes."""
    h, w = gt.shape
    noisy = gt.copy()

    k_clear = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blocked_bg = cv2.dilate(gt, k_clear) > 0
    specks_placed = 0
    for _ in range(max(n_specks * 40, 1)):
        if specks_placed >= n_specks:
            break
        x = int(rng.integers(6, w - 8))
        y = int(rng.integers(6, h - 8))
        if blocked_bg[y : y + 2, x : x + 2].any():
            continue
        noisy[y : y + 2, x : x + 2] = 255
        blocked_bg[max(0, y - 8) : min(h, y + 10), max(0, x - 8) : min(w, x + 10)] = True
        specks_placed += 1

    num_lbl, labels, _, _ = cv2.connectedComponentsWithStats(gt, connectivity=8, ltype=cv2.CV_32S)
    k_in = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    pinholes_placed = 0
    for lbl in range(1, num_lbl):
        comp = (labels == lbl).astype(np.uint8) * 255
        safe_zone = cv2.erode(comp, k_in) > 0
        ys, xs = np.where(safe_zone)
        if len(xs) == 0:
            continue
        used = np.zeros((h, w), dtype=bool)
        placed = 0
        for idx in rng.permutation(len(xs)):
            if placed >= n_pinholes_per_shape:
                break
            py, px = int(ys[idx]), int(xs[idx])
            if py + 2 >= h or px + 2 >= w:
                continue
            if used[py : py + 2, px : px + 2].any():
                continue
            noisy[py : py + 2, px : px + 2] = 0
            used[max(0, py - 9) : min(h, py + 11), max(0, px - 9) : min(w, px + 11)] = True
            placed += 1
            pinholes_placed += 1

    return noisy, specks_placed, pinholes_placed


def evaluate_mask(gt: np.ndarray, pred: np.ndarray, ms: float = 0.0) -> Dict[str, float]:
    g = gt > 0
    p = pred > 0
    tp = int(np.sum(g & p))
    fp = int(np.sum(~g & p))
    fn = int(np.sum(g & ~p))
    union = tp + fp + fn
    iou = tp / float(union) if union > 0 else 1.0
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    dice = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    n_lbl, _, _, _ = cv2.connectedComponentsWithStats(pred, connectivity=8, ltype=cv2.CV_32S)
    return {
        "count": float(n_lbl - 1),
        "iou": iou,
        "dice": dice,
        "precision": prec,
        "recall": rec,
        "ms": ms,
    }


def render_components(binary: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Label components in reading order and draw color masks, boxes, centroids, and IDs."""
    h, w = binary.shape
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )
    palette = [
        (80, 220, 120), (255, 170, 70), (110, 170, 255), (240, 110, 210),
        (80, 230, 240), (130, 110, 255), (90, 240, 200), (255, 130, 100),
    ]
    raw_items = [
        (lbl, int(stats[lbl, cv2.CC_STAT_AREA]), float(centroids[lbl, 0]), float(centroids[lbl, 1]))
        for lbl in range(1, n_lbl)
    ]
    raw_items.sort(key=lambda item: (int(round(item[3] / 120.0)), item[2]))

    vis = np.full((h, w, 3), 18, dtype=np.uint8)
    records: List[Dict[str, float]] = []
    for idx, (lbl, area, cx, cy) in enumerate(raw_items, start=1):
        col = palette[(idx - 1) % len(palette)]
        vis[labels == lbl] = col
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        fill_ratio = area / float(max(bw * bh, 1))

        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (235, 235, 240), 1, cv2.LINE_AA)
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 3, (20, 20, 25), -1, cv2.LINE_AA)
        cv2.putText(vis, f"#{idx}", (x + 2, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"{area}px", (x + 2, min(h - 4, y + bh + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (210, 215, 225), 1, cv2.LINE_AA)

        records.append({
            "id": float(idx),
            "cx": cx,
            "cy": cy,
            "x": float(x),
            "y": float(y),
            "w": float(bw),
            "h": float(bh),
            "area": float(area),
            "fill_ratio": fill_ratio,
        })
    return vis, records


def make_tile(img: np.ndarray, title: str, tile_w: int = 440, tile_h: int = 300) -> np.ndarray:
    bar_h = 32
    canvas = np.full((tile_h + bar_h, tile_w, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(canvas, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ih, iw = bgr.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0, y0 = (tile_w - nw) // 2, bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic binary morphology (erode, dilate, open, close, gradient, Top-Hat) and connected-components lab."
    )
    parser.add_argument("--seed", type=int, default=42, help="NumPy RNG seed for reproducible noise placement.")
    parser.add_argument("--specks", type=int, default=90, help="Number of 2x2 white background specks (>= 0).")
    parser.add_argument("--pinholes", type=int, default=5, help="2x2 black interior pinholes per shape (>= 0).")
    parser.add_argument("--kernel-size", type=int, default=5, help="Odd elliptical kernel size for Open/Close.")
    parser.add_argument("--grad-kernel-size", type=int, default=3, help="Odd elliptical kernel size for Morph Gradient.")
    parser.add_argument("--tophat-kernel-size", type=int, default=95, help="Odd rectangular kernel size for Top-Hat.")
    parser.add_argument("--min-area", type=int, default=100, help="Area threshold (px) for expected-object readout.")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved output panel.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.specks < 0 or args.pinholes < 0 or args.min_area < 0:
        raise ValueError("--specks, --pinholes, and --min-area must be >= 0.")
    for name, val in (
        ("--kernel-size", args.kernel_size),
        ("--grad-kernel-size", args.grad_kernel_size),
        ("--tophat-kernel-size", args.tophat_kernel_size),
    ):
        if val < 1 or val % 2 == 0:
            raise ValueError(f"{name} must be odd and >= 1.")

    rng = np.random.default_rng(args.seed)
    gt_mask, true_count = build_clean_mask(IMG_W, IMG_H)
    noisy_mask, n_specks_real, n_holes_real = corrupt_mask(gt_mask, args.specks, args.pinholes, rng)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.kernel_size, args.kernel_size))
    k_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.grad_kernel_size, args.grad_kernel_size))
    k_top = cv2.getStructuringElement(cv2.MORPH_RECT, (args.tophat_kernel_size, args.tophat_kernel_size))

    t0 = time.perf_counter()
    eroded = cv2.erode(noisy_mask, kernel)
    t_erode = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dilated = cv2.dilate(noisy_mask, kernel)
    t_dilate = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    opened = cv2.morphologyEx(noisy_mask, cv2.MORPH_OPEN, kernel)
    t_open = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    t_close = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    gradient = cv2.morphologyEx(cleaned, cv2.MORPH_GRADIENT, k_grad)
    t_grad = (time.perf_counter() - t0) * 1000.0

    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float64)
    bg_ramp = 35.0 + 115.0 * (xx / max(IMG_W - 1, 1)) + 30.0 * (yy / max(IMG_H - 1, 1))
    uneven_gray = np.clip(bg_ramp + (cleaned > 0).astype(np.float64) * 75.0, 0, 255).astype(np.uint8)
    t0 = time.perf_counter()
    tophat = cv2.morphologyEx(uneven_gray, cv2.MORPH_TOPHAT, k_top)
    t_top = (time.perf_counter() - t0) * 1000.0
    tophat_vis = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)

    cc_vis, records = render_components(cleaned)
    n_large = sum(1 for r in records if r["area"] >= args.min_area)

    m_noisy = evaluate_mask(gt_mask, noisy_mask, 0.0)
    m_erode = evaluate_mask(gt_mask, eroded, t_erode)
    m_dilate = evaluate_mask(gt_mask, dilated, t_dilate)
    m_open = evaluate_mask(gt_mask, opened, t_open)
    m_clean = evaluate_mask(gt_mask, cleaned, t_open + t_close)

    panel = np.vstack([
        np.hstack([
            make_tile(gt_mask, f"1. Ground Truth ({true_count} Objects)"),
            make_tile(noisy_mask, f"2. Noisy ({int(m_noisy['count'])} Comps | IoU {m_noisy['iou']:.3f})"),
            make_tile(eroded, f"3. Erosion {args.kernel_size}x{args.kernel_size} ({int(m_erode['count'])} Comps)"),
        ]),
        np.hstack([
            make_tile(dilated, f"4. Dilation {args.kernel_size}x{args.kernel_size} ({int(m_dilate['count'])} Comps)"),
            make_tile(opened, f"5. Opening ({int(m_open['count'])} Comps | IoU {m_open['iou']:.3f})"),
            make_tile(cleaned, f"6. Open->Close ({int(m_clean['count'])} Comps | IoU {m_clean['iou']:.3f})"),
        ]),
        np.hstack([
            make_tile(gradient, f"7. Morph Gradient ({args.grad_kernel_size}x{args.grad_kernel_size} Ellipse)"),
            make_tile(tophat_vis, f"8. Top-Hat (Uneven Light, {args.tophat_kernel_size}x{args.tophat_kernel_size})"),
            make_tile(cc_vis, f"9. Connected Components ({len(records)} Detected)"),
        ]),
    ])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "morph_panel.jpg"
    cv2.imwrite(str(panel_path), panel)

    print(f"=== Morphology & Connected-Components Lab ({IMG_W}x{IMG_H}, seed={args.seed}) ===")
    print(f"Injected noise: {n_specks_real} background 2x2 specks | {n_holes_real} interior 2x2 pinholes")
    print(
        f"Kernels: Open/Close={args.kernel_size}x{args.kernel_size} ellipse | "
        f"Grad={args.grad_kernel_size}x{args.grad_kernel_size} ellipse | "
        f"Top-Hat={args.tophat_kernel_size}x{args.tophat_kernel_size} rect\n"
    )
    print(f"{'Stage':<18} {'Comps':>6} {'IoU':>7} {'Dice/F1':>8} {'Prec':>7} {'Recall':>7} {'Time(ms)':>9}")
    for label, m in [
        ("Noisy Input", m_noisy),
        ("Erosion", m_erode),
        ("Dilation", m_dilate),
        ("Opening", m_open),
        ("Open -> Close", m_clean),
    ]:
        print(
            f"{label:<18} {int(m['count']):>6} {m['iou']:>7.4f} {m['dice']:>8.4f} "
            f"{m['precision']:>7.4f} {m['recall']:>7.4f} {m['ms']:>9.2f}"
        )

    print(f"\nExtra ops runtime: Gradient {t_grad:.2f} ms | Top-Hat {t_top:.2f} ms")
    print(f"Detected objects (all / >= {args.min_area}px): {len(records)} / {n_large} (GT={true_count})\n")
    print(f"{'ID':<4} {'Centroid (x,y)':>16} {'BBox (x,y,w,h)':>20} {'Area(px)':>9} {'FillRatio':>10}")
    for r in records:
        print(
            f"#{int(r['id']):<3} ({r['cx']:>5.1f}, {r['cy']:>5.1f})   "
            f"({int(r['x']):>3},{int(r['y']):>3},{int(r['w']):>3},{int(r['h']):>3})   "
            f"{int(r['area']):>9} {r['fill_ratio']:>10.3f}"
        )
    print(f"\nSaved: {panel_path}")


if __name__ == "__main__":
    main()
