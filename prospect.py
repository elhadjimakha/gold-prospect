#!/usr/bin/env python3
"""
gold_prospect — Cibles de prospection aurifère par télédétection multispectrale.

ATTENTION / DISCLAIMER
----------------------
Cet outil ne détecte PAS l'or. Il calcule des indices spectraux qui mettent en
évidence des INDICES INDIRECTS classiquement associés aux systèmes minéralisés :
  - altérations hydrothermales (argiles, séricite, alunite)
  - oxydes/hydroxydes de fer (gossans, chapeaux de fer)
  - silicification / zones ferriques

Les "cibles" produites sont des zones à investiguer sur le terrain, JAMAIS une
preuve de présence d'or. Toute décision doit être validée par un géologue et des
travaux de terrain (échantillonnage, géochimie, géophysique).

Bandes attendues (réflectance, GeoTIFF). Mapping configurable via --bands.

Sentinel-2 (par défaut) :
  B2 (Blue 490), B3 (Green 560), B4 (Red 665),
  B8 (NIR 842), B11 (SWIR1 1610), B12 (SWIR2 2190)

Landsat 8/9 OLI :
  B2, B3, B4, B5 (NIR), B6 (SWIR1), B7 (SWIR2)
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

EPS = 1e-6


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_bands(paths):
    """Charge les bandes. paths = dict {nom: chemin} OU chemin unique multibande."""
    import rasterio

    bands = {}
    profile = None

    if isinstance(paths, dict):
        for name, p in paths.items():
            with rasterio.open(p) as src:
                arr = src.read(1).astype("float32")
                if profile is None:
                    profile = src.profile
            # normalise les réflectances codées en entiers (0-10000)
            if np.nanmax(arr) > 1.5:
                arr = arr / 10000.0
            bands[name] = arr
    else:
        order = ["blue", "green", "red", "nir", "swir1", "swir2"]
        with rasterio.open(paths) as src:
            profile = src.profile
            n = src.count
            for i in range(min(n, len(order))):
                arr = src.read(i + 1).astype("float32")
                if np.nanmax(arr) > 1.5:
                    arr = arr / 10000.0
                bands[order[i]] = arr

    return bands, profile


def ratio(a, b):
    return a / (b + EPS)


def norm(x):
    """Étire en 0-1 sur les percentiles 2-98 pour robustesse."""
    lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
    if hi - lo < EPS:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


# ---------------------------------------------------------------------------
# Indices spectraux de prospection
# ---------------------------------------------------------------------------
def compute_indices(b):
    """Retourne un dict d'indices normalisés 0-1. Selon les bandes disponibles."""
    idx = {}
    have = set(b.keys())

    # --- Oxydes de fer (Red/Blue) : gossans, chapeaux de fer ---
    if {"red", "blue"} <= have:
        idx["iron_oxide"] = norm(ratio(b["red"], b["blue"]))

    # --- Ferrous / fer ferreux (SWIR1/NIR) ---
    if {"swir1", "nir"} <= have:
        idx["ferrous"] = norm(ratio(b["swir1"], b["nir"]))

    # --- Argiles / hydroxyles / altération hydrothermale (SWIR1/SWIR2) ---
    if {"swir1", "swir2"} <= have:
        idx["clay_hydroxyl"] = norm(ratio(b["swir1"], b["swir2"]))

    # --- Gossan composite (Crosta-like) : (Red/Blue)+(SWIR1/SWIR2) ---
    if "iron_oxide" in idx and "clay_hydroxyl" in idx:
        idx["gossan"] = norm(idx["iron_oxide"] + idx["clay_hydroxyl"])

    # --- Indice de végétation pour masquer le couvert végétal ---
    if {"nir", "red"} <= have:
        idx["ndvi"] = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + EPS)

    # --- Eau (NDWI) pour masquer ---
    if {"green", "nir"} <= have:
        idx["ndwi"] = (b["green"] - b["nir"]) / (b["green"] + b["nir"] + EPS)

    return idx


def build_target_score(idx, lineament_proximity=None, lineament_weight=1.0,
                        veg_thr=0.35, water_thr=0.1):
    """
    Combine les indices d'altération en un score de cible 0-1.
    Si fourni, la proximité aux linéaments rehausse le score (contrôle structural).
    Masque la végétation dense et l'eau (faux positifs).
    """
    components = []
    weights = []

    # priorité aux signatures composites si dispo
    if "gossan" in idx:
        components.append(idx["gossan"]); weights.append(2.0)
    if "iron_oxide" in idx:
        components.append(idx["iron_oxide"]); weights.append(1.5)
    if "clay_hydroxyl" in idx:
        components.append(idx["clay_hydroxyl"]); weights.append(1.5)
    if "ferrous" in idx:
        components.append(idx["ferrous"]); weights.append(1.0)

    if not components:
        raise ValueError("Aucun indice exploitable : bandes insuffisantes "
                         "(il faut au minimum red+blue ou les SWIR).")

    stack = np.stack(components, axis=0)
    w = np.array(weights).reshape(-1, 1, 1)
    score = (stack * w).sum(axis=0) / w.sum()

    # rehaussement structural : les cibles proches d'une faille comptent davantage
    if lineament_proximity is not None and lineament_weight > 0:
        score = norm(score) * (1.0 + lineament_weight * lineament_proximity)

    mask = np.ones_like(score, dtype=bool)
    if "ndvi" in idx:
        mask &= idx["ndvi"] < veg_thr
    if "ndwi" in idx:
        mask &= idx["ndwi"] < water_thr

    score = np.where(mask, score, 0.0)
    return norm(score), mask


# ---------------------------------------------------------------------------
# Linéaments structuraux (failles / fractures)
# ---------------------------------------------------------------------------
def detect_lineaments(bands, idx, min_length=25, line_gap=6, sigma=1.5):
    """
    Détecte les linéaments (failles, fractures) par détection de contours +
    transformée de Hough probabiliste. Retourne une liste de segments (px) et
    un masque de distance aux linéaments (0=loin, 1=sur une faille).

    Les linéaments sont extraits sur une bande sensible au relief/structure :
    on privilégie le NIR (ombrage topographique) sinon le panchromatique synthétique.
    """
    from skimage import feature, transform, filters
    from scipy import ndimage

    # bande source pour la structure
    if "nir" in bands:
        src = bands["nir"]
    else:
        src = np.mean(np.stack(list(bands.values())), axis=0)

    src = norm(src)
    # rehaussement directionnel léger pour faire ressortir les linéaments
    src = filters.gaussian(src, sigma=0.8)

    edges = feature.canny(src, sigma=sigma,
                          low_threshold=0.1, high_threshold=0.3)

    lines = transform.probabilistic_hough_line(
        edges, threshold=10, line_length=min_length, line_gap=line_gap)

    segments = []
    for (p0, p1) in lines:
        (x0, y0), (x1, y1) = p0, p1
        length = float(np.hypot(x1 - x0, y1 - y0))
        azimuth = float((np.degrees(np.arctan2(x1 - x0, y0 - y1))) % 180.0)
        segments.append({
            "p0_px": [int(x0), int(y0)],
            "p1_px": [int(x1), int(y1)],
            "length_px": round(length, 1),
            "azimuth_deg": round(azimuth, 1),
        })

    segments.sort(key=lambda s: s["length_px"], reverse=True)

    # masque de proximité aux linéaments (buffer par distance euclidienne)
    line_mask = np.zeros(src.shape, dtype=bool)
    from skimage.draw import line as draw_line
    for s in segments:
        x0, y0 = s["p0_px"]; x1, y1 = s["p1_px"]
        rr, cc = draw_line(y0, x0, y1, x1)
        rr = np.clip(rr, 0, src.shape[0] - 1)
        cc = np.clip(cc, 0, src.shape[1] - 1)
        line_mask[rr, cc] = True

    if line_mask.any():
        dist = ndimage.distance_transform_edt(~line_mask)
        # proximité normalisée : 1 sur la faille, décroît sur ~buffer pixels
        buffer_px = 15.0
        proximity = np.clip(1.0 - dist / buffer_px, 0, 1).astype("float32")
    else:
        proximity = np.zeros(src.shape, dtype="float32")

    return segments, proximity


def lineament_intersections(segments, shape, tol=8, extend=8.0):
    """
    Repère les intersections/jonctions de linéaments — souvent des pièges
    structuraux favorables. Les segments sont légèrement prolongés (`extend` px)
    pour capturer les croisements proches fragmentés par la segmentation.
    """
    def extended(seg):
        (x1, y1), (x2, y2) = seg["p0_px"], seg["p1_px"]
        dx, dy = x2 - x1, y2 - y1
        L = np.hypot(dx, dy)
        if L < 1e-6:
            return (x1, y1, x2, y2)
        ux, uy = dx / L, dy / L
        return (x1 - ux * extend, y1 - uy * extend,
                x2 + ux * extend, y2 + uy * extend)

    def seg_intersect(a, b):
        x1, y1, x2, y2 = extended(a)
        x3, y3, x4, y4 = extended(b)
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-6:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / den
        if 0 <= t <= 1 and 0 <= u <= 1:
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        return None

    pts = []
    n = len(segments)
    for i in range(n):
        for j in range(i + 1, n):
            # ne compte que les croisements à angle franc (failles distinctes)
            da = segments[i]["azimuth_deg"]; db = segments[j]["azimuth_deg"]
            ang = abs(da - db) % 180
            ang = min(ang, 180 - ang)
            if ang < 20:  # quasi-parallèles : ignore
                continue
            p = seg_intersect(segments[i], segments[j])
            if p is None:
                continue
            x, y = p
            if 0 <= x < shape[1] and 0 <= y < shape[0]:
                pts.append((x, y))

    clusters = []
    for x, y in pts:
        placed = False
        for c in clusters:
            if np.hypot(x - c["x"], y - c["y"]) < tol:
                c["x"] = (c["x"] * c["n"] + x) / (c["n"] + 1)
                c["y"] = (c["y"] * c["n"] + y) / (c["n"] + 1)
                c["n"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"x": x, "y": y, "n": 1})

    nodes = [{"centroid_px": [round(c["x"], 1), round(c["y"], 1)],
              "crossings": c["n"] + 1}
             for c in clusters]
    nodes.sort(key=lambda d: d["crossings"], reverse=True)
    return nodes


# ---------------------------------------------------------------------------
# Classification en cibles
# ---------------------------------------------------------------------------
def classify_targets(score, mask, q_high=0.95, q_mid=0.85, min_pixels=12):
    """Segmente les pixels à fort score en cibles regroupées + classement."""
    from scipy import ndimage

    valid = score[mask] if mask.any() else score.ravel()
    if valid.size == 0:
        return [], np.zeros_like(score, dtype="uint8")

    t_high = np.quantile(valid, q_high)
    t_mid = np.quantile(valid, q_mid)

    cls = np.zeros_like(score, dtype="uint8")
    cls[score >= t_mid] = 1   # modéré
    cls[score >= t_high] = 2  # fort

    labels, n = ndimage.label(cls >= 1)
    targets = []
    for lab in range(1, n + 1):
        sel = labels == lab
        size = int(sel.sum())
        if size < min_pixels:
            continue
        ys, xs = np.where(sel)
        cy, cx = float(ys.mean()), float(xs.mean())
        smean = float(score[sel].mean())
        smax = float(score[sel].max())
        priority = "HAUTE" if smax >= t_high else "MOYENNE"
        targets.append({
            "id": lab,
            "centroid_px": [round(cx, 1), round(cy, 1)],
            "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "area_px": size,
            "score_mean": round(smean, 3),
            "score_max": round(smax, 3),
            "priority": priority,
        })

    targets.sort(key=lambda t: t["score_max"], reverse=True)
    for rank, t in enumerate(targets, 1):
        t["rank"] = rank
    return targets, cls


def pixel_to_geo(targets, profile):
    """Ajoute lon/lat (ou x/y projetés) aux cibles si géoréférencement présent."""
    if profile is None or profile.get("transform") is None:
        return
    transform = profile["transform"]
    for t in targets:
        cx, cy = t["centroid_px"]
        x, y = transform * (cx, cy)
        t["centroid_geo"] = [round(x, 6), round(y, 6)]
        t["crs"] = str(profile.get("crs"))


def _px2geo(transform, x, y):
    gx, gy = transform * (x, y)
    return [round(gx, 6), round(gy, 6)]


def to_wgs84(coords, src_crs):
    """Reprojette une liste de [x,y] vers EPSG:4326 (lon,lat) pour KML/GeoJSON web."""
    if src_crs is None:
        return coords, False
    try:
        from rasterio.warp import transform as warp_transform
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        lx, ly = warp_transform(src_crs, "EPSG:4326", xs, ys)
        return [[round(a, 6), round(b, 6)] for a, b in zip(lx, ly)], True
    except Exception:
        return coords, False


def export_geojson(path, targets, segments, nodes, profile):
    """Exporte cibles (points), linéaments (lignes) et nœuds en GeoJSON WGS84."""
    transform = profile.get("transform") if profile else None
    src_crs = profile.get("crs") if profile else None
    if transform is None:
        print("  ! pas de géoréférencement : GeoJSON non écrit")
        return False

    features = []

    # cibles
    tgt_coords = [_px2geo(transform, *t["centroid_px"]) for t in targets]
    tgt_wgs, ok = to_wgs84(tgt_coords, src_crs)
    for t, c in zip(targets, tgt_wgs):
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": c},
            "properties": {"kind": "target", "rank": t["rank"],
                           "priority": t["priority"], "score_max": t["score_max"],
                           "area_px": t["area_px"]},
        })

    # linéaments
    for s in segments:
        g0 = _px2geo(transform, *s["p0_px"])
        g1 = _px2geo(transform, *s["p1_px"])
        (w0, w1), _ = to_wgs84([g0, g1], src_crs)
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [w0, w1]},
            "properties": {"kind": "lineament", "length_px": s["length_px"],
                           "azimuth_deg": s["azimuth_deg"]},
        })

    # nœuds d'intersection
    if nodes:
        node_coords = [_px2geo(transform, *n["centroid_px"]) for n in nodes]
        node_wgs, _ = to_wgs84(node_coords, src_crs)
        for n, c in zip(nodes, node_wgs):
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": c},
                "properties": {"kind": "intersection", "crossings": n["crossings"]},
            })

    fc = {"type": "FeatureCollection",
          "crs": {"type": "name", "properties": {"name": "EPSG:4326" if ok else str(src_crs)}},
          "features": features}
    with open(path, "w") as f:
        json.dump(fc, f, indent=2)
    return True


def export_kml(path, targets, segments, nodes, profile):
    """Exporte en KML (Google Earth). Coordonnées en lon,lat WGS84."""
    transform = profile.get("transform") if profile else None
    src_crs = profile.get("crs") if profile else None
    if transform is None:
        print("  ! pas de géoréférencement : KML non écrit")
        return False

    def coord_str(c):
        return f"{c[0]},{c[1]},0"

    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
             '<name>Cibles prospection</name>',
             '<Style id="high"><IconStyle><color>ffff5e00</color><scale>1.2</scale></IconStyle></Style>',
             '<Style id="mid"><IconStyle><color>ff00ff9d</color></IconStyle></Style>',
             '<Style id="fault"><LineStyle><color>ff0000ff</color><width>2</width></LineStyle></Style>',
             '<Style id="node"><IconStyle><color>ff00e5ff</color><scale>1.1</scale></IconStyle></Style>']

    tgt_coords = [_px2geo(transform, *t["centroid_px"]) for t in targets]
    tgt_wgs, _ = to_wgs84(tgt_coords, src_crs)
    for t, c in zip(targets, tgt_wgs):
        style = "high" if t["priority"] == "HAUTE" else "mid"
        parts.append(
            f'<Placemark><name>Cible #{t["rank"]} ({t["priority"]})</name>'
            f'<description>score_max={t["score_max"]} aire={t["area_px"]}px</description>'
            f'<styleUrl>#{style}</styleUrl>'
            f'<Point><coordinates>{coord_str(c)}</coordinates></Point></Placemark>')

    for i, s in enumerate(segments, 1):
        g0 = _px2geo(transform, *s["p0_px"]); g1 = _px2geo(transform, *s["p1_px"])
        (w0, w1), _ = to_wgs84([g0, g1], src_crs)
        parts.append(
            f'<Placemark><name>Linéament {i}</name>'
            f'<description>azimut {s["azimuth_deg"]}°, longueur {s["length_px"]}px</description>'
            f'<styleUrl>#fault</styleUrl>'
            f'<LineString><coordinates>{coord_str(w0)} {coord_str(w1)}</coordinates></LineString></Placemark>')

    if nodes:
        node_coords = [_px2geo(transform, *n["centroid_px"]) for n in nodes]
        node_wgs, _ = to_wgs84(node_coords, src_crs)
        for i, (n, c) in enumerate(zip(nodes, node_wgs), 1):
            parts.append(
                f'<Placemark><name>Intersection {i}</name>'
                f'<description>{n["crossings"]} croisements</description>'
                f'<styleUrl>#node</styleUrl>'
                f'<Point><coordinates>{coord_str(c)}</coordinates></Point></Placemark>')

    parts.append('</Document></kml>')
    with open(path, "w") as f:
        f.write("\n".join(parts))
    return True


# ---------------------------------------------------------------------------
# Rendu
# ---------------------------------------------------------------------------
def render(score, cls, targets, bands, out_png, segments=None, nodes=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # contexte RGB si possible
    if {"red", "green", "blue"} <= set(bands.keys()):
        rgb = np.dstack([norm(bands["red"]), norm(bands["green"]), norm(bands["blue"])])
        axes[0].imshow(rgb)
    else:
        axes[0].imshow(score, cmap="gray")
    axes[0].set_title("Image + linéaments structuraux", fontsize=13)
    axes[0].axis("off")

    # linéaments sur l'image de contexte
    if segments:
        for s in segments:
            x0, y0 = s["p0_px"]; x1, y1 = s["p1_px"]
            axes[0].plot([x0, x1], [y0, y1], color="#ff3b3b", linewidth=1.1, alpha=0.8)
    if nodes:
        for n in nodes:
            axes[0].plot(n["centroid_px"][0], n["centroid_px"][1],
                         marker="o", color="#00e5ff", markersize=5,
                         markeredgecolor="white", markeredgewidth=0.5)

    axes[1].imshow(score, cmap="inferno")
    axes[1].set_title("Score (altération × structure) + cibles", fontsize=13)
    axes[1].axis("off")

    for t in targets[:25]:
        x0, y0, x1, y1 = t["bbox_px"]
        color = "#00e5ff" if t["priority"] == "HAUTE" else "#9dff00"
        axes[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                    fill=False, edgecolor=color, linewidth=1.6))
        axes[1].text(t["centroid_px"][0], t["centroid_px"][1], str(t["rank"]),
                     color=color, fontsize=9, ha="center", va="center", weight="bold")

    plt.tight_layout()
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Cibles de prospection aurifère par indices spectraux (télédétection).")
    ap.add_argument("--input", help="GeoTIFF multibande unique (ordre B/G/R/NIR/SWIR1/SWIR2)")
    ap.add_argument("--bands", help="JSON {nom:chemin} ; noms: blue green red nir swir1 swir2")
    ap.add_argument("--out", default="targets", help="préfixe des fichiers de sortie")
    ap.add_argument("--q-high", type=float, default=0.95)
    ap.add_argument("--q-mid", type=float, default=0.85)
    ap.add_argument("--min-pixels", type=int, default=12)
    ap.add_argument("--no-lineaments", action="store_true",
                    help="désactive la détection de linéaments structuraux")
    ap.add_argument("--lineament-weight", type=float, default=1.0,
                    help="poids du contrôle structural dans le score (0=ignore)")
    ap.add_argument("--min-length", type=int, default=25,
                    help="longueur min d'un linéament en pixels")
    ap.add_argument("--geojson", action="store_true", help="exporte un .geojson")
    ap.add_argument("--kml", action="store_true", help="exporte un .kml (Google Earth)")
    args = ap.parse_args()

    if args.bands:
        paths = json.loads(args.bands)
    elif args.input:
        paths = args.input
    else:
        ap.error("fournir --input ou --bands")

    print("→ Chargement des bandes…")
    bands, profile = load_bands(paths)
    print(f"  bandes: {', '.join(bands.keys())}")

    print("→ Calcul des indices spectraux…")
    idx = compute_indices(bands)
    print(f"  indices: {', '.join(idx.keys())}")

    segments, nodes, proximity = [], [], None
    if not args.no_lineaments:
        print("→ Détection des linéaments structuraux…")
        segments, proximity = detect_lineaments(bands, idx, min_length=args.min_length)
        shape = next(iter(bands.values())).shape
        nodes = lineament_intersections(segments, shape)
        print(f"  {len(segments)} linéaments, {len(nodes)} intersections")

    print("→ Construction du score de cible…")
    score, mask = build_target_score(idx, lineament_proximity=proximity,
                                     lineament_weight=args.lineament_weight)

    print("→ Classification des cibles…")
    targets, cls = classify_targets(score, mask, args.q_high, args.q_mid, args.min_pixels)
    pixel_to_geo(targets, profile)
    # marque les cibles sur une intersection structurale (bonus de confiance)
    for t in targets:
        cx, cy = t["centroid_px"]
        on_node = any(np.hypot(cx - n["centroid_px"][0], cy - n["centroid_px"][1]) < 20
                      for n in nodes)
        t["near_intersection"] = bool(on_node)
    print(f"  {len(targets)} cibles retenues")

    out_png = f"{args.out}.png"
    out_json = f"{args.out}.json"
    render(score, cls, targets, bands, out_png, segments=segments, nodes=nodes)
    with open(out_json, "w") as f:
        json.dump({
            "disclaimer": "Indices indirects d'altération + contrôle structural. "
                          "NE detecte PAS l'or. Validation terrain par un geologue obligatoire.",
            "n_targets": len(targets),
            "n_lineaments": len(segments),
            "n_intersections": len(nodes),
            "targets": targets,
            "lineaments": segments,
            "intersections": nodes,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Carte : {out_png}")
    print(f"✓ Cibles: {out_json}")

    if args.geojson:
        if export_geojson(f"{args.out}.geojson", targets, segments, nodes, profile):
            print(f"✓ GeoJSON: {args.out}.geojson  (QGIS)")
    if args.kml:
        if export_kml(f"{args.out}.kml", targets, segments, nodes, profile):
            print(f"✓ KML : {args.out}.kml  (Google Earth)")

    if targets:
        print("\nTop cibles :")
        for t in targets[:5]:
            geo = t.get("centroid_geo", t["centroid_px"])
            flag = " ⊕faille" if t.get("near_intersection") else ""
            print(f"  #{t['rank']} [{t['priority']}] score_max={t['score_max']} "
                  f"aire={t['area_px']}px pos={geo}{flag}")


if __name__ == "__main__":
    main()
