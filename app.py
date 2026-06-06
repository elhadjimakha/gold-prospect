"""
gold_prospect — Interface web Streamlit
========================================
Interface graphique pour le script de prospection aurifère par télédétection.
Lance avec :  streamlit run app.py
"""

import io
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Gold Prospect — Détection aurifère",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS minimal
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main-title { font-size: 2rem; font-weight: 700; color: #f5c518; }
    .subtitle   { color: #aaa; font-size: 0.95rem; margin-bottom: 1rem; }
    .disclaimer {
        background: #2d1a00; border-left: 4px solid #f5c518;
        padding: 0.75rem 1rem; border-radius: 4px;
        font-size: 0.85rem; color: #e8c97a;
    }
    .target-high { color: #00e5ff; font-weight: 700; }
    .target-mid  { color: #9dff00; }
    .metric-box  {
        background: #1a1a2e; border: 1px solid #333;
        border-radius: 8px; padding: 1rem; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Titre & disclaimer
# ---------------------------------------------------------------------------
st.markdown('<div class="main-title">🪙 Gold Prospect</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Détection de zones d\'altération aurifère par télédétection multispectrale</div>',
            unsafe_allow_html=True)
st.markdown("""
<div class="disclaimer">
⚠️ <b>Avertissement</b> — Cet outil <b>ne détecte pas l'or</b>. Il calcule des indices spectraux
d'altération (oxydes de fer, argiles hydrothermales) comme <em>indices indirects</em> de systèmes
minéralisés. Les cibles produites sont des <em>zones à investiguer sur le terrain</em>, jamais
une preuve de présence d'or. Validation par géologue + échantillonnage géochimique obligatoires.
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ---------------------------------------------------------------------------
# Import du moteur prospect.py
# ---------------------------------------------------------------------------
@st.cache_resource
def import_prospect():
    """Importe le module prospect.py depuis le même dossier."""
    import importlib.util
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, "prospect.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("prospect", path)
    mod = importlib.util.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# ---------------------------------------------------------------------------
# Génération de données synthétiques (mode démo)
# ---------------------------------------------------------------------------
def make_synthetic_bands(seed=42, shape=(256, 256)):
    """
    Génère des bandes spectrales synthétiques réalistes pour la démonstration.
    Crée plusieurs 'anomalies' d'altération avec failles simulées.
    """
    rng = np.random.default_rng(seed)
    H, W = shape

    def gaussian_blob(cx, cy, sx, sy, amp):
        yy, xx = np.mgrid[0:H, 0:W]
        return amp * np.exp(-((xx - cx)**2 / (2*sx**2) + (yy - cy)**2 / (2*sy**2)))

    base = rng.uniform(0.05, 0.15, (H, W)).astype("float32")

    # anomalies d'altération (gossans, oxydes)
    anomalies = (
        gaussian_blob(60,  40,  18, 18, 0.35) +
        gaussian_blob(40,  55,  14, 12, 0.28) +
        gaussian_blob(160, 170, 22, 20, 0.32) +
        gaussian_blob(190, 168, 10, 18, 0.18) +
        gaussian_blob(105, 68,   6,  5, 0.12)
    )

    blue  = np.clip(base + rng.uniform(0, 0.03, (H, W)), 0.02, 0.25).astype("float32")
    green = np.clip(base * 1.1 + rng.uniform(0, 0.03, (H, W)), 0.03, 0.28).astype("float32")
    red   = np.clip(base * 1.2 + anomalies * 2.2 + rng.uniform(0, 0.03, (H, W)), 0.03, 0.55).astype("float32")
    nir   = np.clip(base * 1.4 + rng.uniform(0, 0.04, (H, W)), 0.04, 0.35).astype("float32")
    swir1 = np.clip(base * 1.3 + anomalies * 1.8 + rng.uniform(0, 0.03, (H, W)), 0.03, 0.5).astype("float32")
    swir2 = np.clip(base + anomalies * 0.9 + rng.uniform(0, 0.02, (H, W)), 0.02, 0.4).astype("float32")

    return {
        "blue": blue, "green": green, "red": red,
        "nir": nir, "swir1": swir1, "swir2": swir2,
    }


def run_analysis_on_bands(bands, params):
    """Exécute l'analyse complète sur un dict de bandes numpy."""
    EPS = 1e-6

    def ratio(a, b):
        return a / (b + EPS)

    def norm(x):
        lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
        if hi - lo < EPS:
            return np.zeros_like(x)
        return np.clip((x - lo) / (hi - lo), 0, 1)

    # Indices spectraux
    idx = {}
    have = set(bands.keys())
    if {"red", "blue"} <= have:
        idx["iron_oxide"]    = norm(ratio(bands["red"], bands["blue"]))
    if {"swir1", "nir"} <= have:
        idx["ferrous"]       = norm(ratio(bands["swir1"], bands["nir"]))
    if {"swir1", "swir2"} <= have:
        idx["clay_hydroxyl"] = norm(ratio(bands["swir1"], bands["swir2"]))
    if "iron_oxide" in idx and "clay_hydroxyl" in idx:
        idx["gossan"]        = norm(idx["iron_oxide"] + idx["clay_hydroxyl"])
    if {"nir", "red"} <= have:
        idx["ndvi"] = (bands["nir"] - bands["red"]) / (bands["nir"] + bands["red"] + EPS)
    if {"green", "nir"} <= have:
        idx["ndwi"] = (bands["green"] - bands["nir"]) / (bands["green"] + bands["nir"] + EPS)

    # Linéaments
    segments, proximity, nodes = [], None, []
    if params.get("use_lineaments", True):
        try:
            from skimage import feature, transform, filters
            from scipy import ndimage
            from skimage.draw import line as draw_line

            src_band = bands.get("nir", np.mean(np.stack(list(bands.values())), axis=0))
            src = norm(src_band)
            src = filters.gaussian(src, sigma=0.8)
            edges = feature.canny(src, sigma=params.get("canny_sigma", 1.5),
                                  low_threshold=0.1, high_threshold=0.3)
            lines = transform.probabilistic_hough_line(
                edges, threshold=10,
                line_length=params.get("min_length", 25),
                line_gap=6)

            for (p0, p1) in lines:
                (x0, y0), (x1, y1) = p0, p1
                length = float(np.hypot(x1 - x0, y1 - y0))
                azimuth = float((np.degrees(np.arctan2(x1 - x0, y0 - y1))) % 180.0)
                segments.append({
                    "p0_px": [int(x0), int(y0)], "p1_px": [int(x1), int(y1)],
                    "length_px": round(length, 1), "azimuth_deg": round(azimuth, 1),
                })
            segments.sort(key=lambda s: s["length_px"], reverse=True)

            H, W = src.shape
            line_mask = np.zeros((H, W), dtype=bool)
            for s in segments:
                x0, y0 = s["p0_px"]; x1, y1 = s["p1_px"]
                rr, cc = draw_line(y0, x0, y1, x1)
                rr = np.clip(rr, 0, H - 1); cc = np.clip(cc, 0, W - 1)
                line_mask[rr, cc] = True

            if line_mask.any():
                dist = ndimage.distance_transform_edt(~line_mask)
                proximity = np.clip(1.0 - dist / 15.0, 0, 1).astype("float32")
            else:
                proximity = np.zeros(src.shape, dtype="float32")

            # intersections
            def extended(seg, ext=8.0):
                (x1, y1), (x2, y2) = seg["p0_px"], seg["p1_px"]
                dx, dy = x2 - x1, y2 - y1
                L = np.hypot(dx, dy)
                if L < 1e-6: return (x1, y1, x2, y2)
                ux, uy = dx/L, dy/L
                return (x1-ux*ext, y1-uy*ext, x2+ux*ext, y2+uy*ext)

            def seg_intersect(a, b):
                x1,y1,x2,y2 = extended(a); x3,y3,x4,y4 = extended(b)
                den = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
                if abs(den) < 1e-6: return None
                t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / den
                u = ((x1-x3)*(y1-y2) - (y1-y3)*(x1-x2)) / den
                if 0 <= t <= 1 and 0 <= u <= 1:
                    return (x1 + t*(x2-x1), y1 + t*(y2-y1))
                return None

            pts = []
            n = len(segments)
            for i in range(n):
                for j in range(i+1, n):
                    da = segments[i]["azimuth_deg"]; db = segments[j]["azimuth_deg"]
                    ang = abs(da - db) % 180; ang = min(ang, 180 - ang)
                    if ang < 20: continue
                    p = seg_intersect(segments[i], segments[j])
                    if p is None: continue
                    x, y = p
                    if 0 <= x < W and 0 <= y < H:
                        pts.append((x, y))

            clusters = []
            for x, y in pts:
                placed = False
                for c in clusters:
                    if np.hypot(x - c["x"], y - c["y"]) < 8:
                        c["x"] = (c["x"]*c["n"]+x)/(c["n"]+1)
                        c["y"] = (c["y"]*c["n"]+y)/(c["n"]+1)
                        c["n"] += 1; placed = True; break
                if not placed:
                    clusters.append({"x": x, "y": y, "n": 1})

            nodes = [{"centroid_px": [round(c["x"],1), round(c["y"],1)], "crossings": c["n"]+1}
                     for c in clusters]
            nodes.sort(key=lambda d: d["crossings"], reverse=True)

        except ImportError:
            st.warning("scikit-image non installé — linéaments désactivés")

    # Score
    components, weights = [], []
    if "gossan"        in idx: components.append(idx["gossan"]);        weights.append(2.0)
    if "iron_oxide"    in idx: components.append(idx["iron_oxide"]);    weights.append(1.5)
    if "clay_hydroxyl" in idx: components.append(idx["clay_hydroxyl"]); weights.append(1.5)
    if "ferrous"       in idx: components.append(idx["ferrous"]);       weights.append(1.0)

    if not components:
        st.error("Bandes insuffisantes pour calculer un score.")
        return None

    stack = np.stack(components, axis=0)
    w = np.array(weights).reshape(-1, 1, 1)
    score = (stack * w).sum(axis=0) / w.sum()

    lw = params.get("lineament_weight", 1.0)
    if proximity is not None and lw > 0:
        score = norm(score) * (1.0 + lw * proximity)

    mask = np.ones_like(score, dtype=bool)
    if "ndvi" in idx: mask &= idx["ndvi"] < params.get("veg_thr", 0.35)
    if "ndwi" in idx: mask &= idx["ndwi"] < params.get("water_thr", 0.1)
    score = np.where(mask, score, 0.0)
    score = norm(score)

    # Cibles
    from scipy import ndimage
    valid = score[mask] if mask.any() else score.ravel()
    t_high = np.quantile(valid, params.get("q_high", 0.95))
    t_mid  = np.quantile(valid, params.get("q_mid",  0.85))

    cls = np.zeros_like(score, dtype="uint8")
    cls[score >= t_mid]  = 1
    cls[score >= t_high] = 2

    labels, n_lab = ndimage.label(cls >= 1)
    min_px = params.get("min_pixels", 12)
    targets = []
    for lab in range(1, n_lab + 1):
        sel = labels == lab
        if sel.sum() < min_px: continue
        ys, xs = np.where(sel)
        cy, cx = float(ys.mean()), float(xs.mean())
        smean = float(score[sel].mean())
        smax  = float(score[sel].max())
        priority = "HAUTE" if smax >= t_high else "MOYENNE"
        targets.append({
            "id": lab,
            "centroid_px": [round(cx, 1), round(cy, 1)],
            "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "area_px": int(sel.sum()),
            "score_mean": round(smean, 3),
            "score_max":  round(smax,  3),
            "priority": priority,
        })

    targets.sort(key=lambda t: t["score_max"], reverse=True)
    for rank, t in enumerate(targets, 1):
        t["rank"] = rank

    for t in targets:
        cx, cy = t["centroid_px"]
        on_node = any(np.hypot(cx - n["centroid_px"][0], cy - n["centroid_px"][1]) < 20
                      for n in nodes)
        t["near_intersection"] = bool(on_node)

    return {
        "score": score, "mask": mask, "cls": cls,
        "targets": targets, "segments": segments, "nodes": nodes,
        "indices": idx, "bands": bands,
    }


def render_figure(result, params):
    """Produit la figure matplotlib double-panneau et retourne les bytes PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    score    = result["score"]
    targets  = result["targets"]
    bands    = result["bands"]
    segments = result["segments"]
    nodes    = result["nodes"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor="#0e0e0e")
    for ax in axes:
        ax.set_facecolor("#0e0e0e")

    # Panneau gauche : RGB + linéaments
    if {"red", "green", "blue"} <= set(bands.keys()):
        def norm_arr(x):
            lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
            return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = np.dstack([norm_arr(bands["red"]), norm_arr(bands["green"]), norm_arr(bands["blue"])])
        axes[0].imshow(rgb)
    else:
        axes[0].imshow(score, cmap="gray")

    axes[0].set_title("Image + linéaments structuraux", fontsize=13, color="white", pad=8)
    axes[0].axis("off")

    if params.get("use_lineaments", True):
        for s in segments:
            x0, y0 = s["p0_px"]; x1, y1 = s["p1_px"]
            axes[0].plot([x0, x1], [y0, y1], color="#ff3b3b", linewidth=1.1, alpha=0.8)
        for n in nodes:
            axes[0].plot(n["centroid_px"][0], n["centroid_px"][1],
                         marker="o", color="#00e5ff", markersize=5,
                         markeredgecolor="white", markeredgewidth=0.5)

    # Panneau droit : score + cibles
    axes[1].imshow(score, cmap="inferno")
    axes[1].set_title("Score (altération × structure) + cibles", fontsize=13, color="white", pad=8)
    axes[1].axis("off")

    n_show = min(len(targets), params.get("max_targets_shown", 25))
    for t in targets[:n_show]:
        x0, y0, x1, y1 = t["bbox_px"]
        color = "#00e5ff" if t["priority"] == "HAUTE" else "#9dff00"
        axes[1].add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                                    fill=False, edgecolor=color, linewidth=1.8))
        axes[1].text(t["centroid_px"][0], t["centroid_px"][1], str(t["rank"]),
                     color=color, fontsize=9, ha="center", va="center", weight="bold")

    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    buf.seek(0)
    return buf.read()


def build_json_output(result):
    return json.dumps({
        "disclaimer": "Indices indirects d'altération. NE détecte PAS l'or. "
                      "Validation terrain obligatoire.",
        "n_targets":       len(result["targets"]),
        "n_lineaments":    len(result["segments"]),
        "n_intersections": len(result["nodes"]),
        "targets":    result["targets"],
        "lineaments": result["segments"],
        "intersections": result["nodes"],
    }, indent=2, ensure_ascii=False)


def build_geojson_output(result):
    """GeoJSON simplifié en coordonnées pixel (pas de géoréférencement en mode démo)."""
    features = []
    for t in result["targets"]:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": t["centroid_px"]},
            "properties": {
                "kind": "target", "rank": t["rank"],
                "priority": t["priority"], "score_max": t["score_max"],
                "area_px": t["area_px"],
                "near_intersection": t.get("near_intersection", False),
            },
        })
    for s in result["segments"]:
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": [s["p0_px"], s["p1_px"]]},
            "properties": {"kind": "lineament",
                           "length_px": s["length_px"],
                           "azimuth_deg": s["azimuth_deg"]},
        })
    for n in result["nodes"]:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": n["centroid_px"]},
            "properties": {"kind": "intersection", "crossings": n["crossings"]},
        })
    return json.dumps({"type": "FeatureCollection", "features": features},
                      indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Sidebar — Paramètres
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Paramètres d'analyse")

    st.subheader("Source des données")
    mode = st.radio("Mode", ["🧪 Démonstration (synthétique)", "📂 Charger une image GeoTIFF"],
                    index=0)

    st.subheader("Seuils de détection")
    q_high = st.slider("Seuil priorité HAUTE (quantile)", 0.80, 0.99, 0.95, 0.01,
                       help="Fraction du score max déclenchant 'priorité haute'")
    q_mid  = st.slider("Seuil priorité MOYENNE (quantile)", 0.60, 0.94, 0.85, 0.01)
    min_px = st.slider("Taille minimale d'une cible (pixels)", 5, 100, 12, 1)

    st.subheader("Linéaments structuraux")
    use_lin = st.checkbox("Activer la détection de failles", value=True)
    lin_weight = st.slider("Poids du contrôle structural", 0.0, 2.0, 1.0, 0.1,
                           disabled=not use_lin)
    min_length = st.slider("Longueur min. linéament (px)", 10, 80, 25, 5,
                           disabled=not use_lin)

    st.subheader("Masques")
    veg_thr   = st.slider("Seuil NDVI (végétation)", 0.1, 0.6, 0.35, 0.05)
    water_thr = st.slider("Seuil NDWI (eau)",        0.0, 0.3, 0.10, 0.01)

    params = dict(
        q_high=q_high, q_mid=q_mid, min_pixels=min_px,
        use_lineaments=use_lin, lineament_weight=lin_weight,
        min_length=min_length, veg_thr=veg_thr, water_thr=water_thr,
        max_targets_shown=25,
    )

    run_btn = st.button("🚀 Lancer l'analyse", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Zone principale
# ---------------------------------------------------------------------------
uploaded_files = {}
bands_data = None

if "démo" in mode:
    st.info("**Mode démo** — Données spectrales synthétiques simulant des zones d'altération hydrothermale.")
else:
    st.subheader("📂 Chargement de l'image")
    tab_multi, tab_sep = st.tabs(["GeoTIFF multibande", "Bandes séparées"])

    with tab_multi:
        st.markdown("GeoTIFF avec bandes dans l'ordre **Blue, Green, Red, NIR, SWIR1, SWIR2**")
        multi_file = st.file_uploader("Choisir le fichier", type=["tif", "tiff"],
                                      key="multi")

    with tab_sep:
        st.markdown("Chargez chaque bande individuellement (Sentinel-2 ou Landsat).")
        cols = st.columns(3)
        band_names = ["blue", "green", "red", "nir", "swir1", "swir2"]
        band_labels = {
            "blue":  "Blue (B2 / B2)",
            "green": "Green (B3 / B3)",
            "red":   "Red (B4 / B4)",
            "nir":   "NIR (B8 / B5)",
            "swir1": "SWIR1 (B11 / B6) ★",
            "swir2": "SWIR2 (B12 / B7) ★",
        }
        for i, bname in enumerate(band_names):
            with cols[i % 3]:
                uploaded_files[bname] = st.file_uploader(
                    band_labels[bname], type=["tif", "tiff"], key=f"band_{bname}")

# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------
if run_btn:
    with st.spinner("Analyse en cours…"):
        # Chargement des bandes
        if "démo" in mode:
            bands_data = make_synthetic_bands(seed=42)
            profile = None
        else:
            # Tentative de chargement via rasterio
            try:
                import rasterio
            except ImportError:
                st.error("**rasterio** n'est pas installé. Installez-le avec : `pip install rasterio`")
                st.stop()

            any_sep = any(v is not None for v in uploaded_files.values())
            if any_sep:
                bands_data = {}
                profile = None
                for bname, f in uploaded_files.items():
                    if f is not None:
                        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
                            tmp.write(f.read()); tmp_path = tmp.name
                        with rasterio.open(tmp_path) as src:
                            arr = src.read(1).astype("float32")
                            if profile is None: profile = src.profile
                        os.unlink(tmp_path)
                        if np.nanmax(arr) > 1.5:
                            arr = arr / 10000.0
                        bands_data[bname] = arr
            elif multi_file is not None:
                with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
                    tmp.write(multi_file.read()); tmp_path = tmp.name
                order = ["blue", "green", "red", "nir", "swir1", "swir2"]
                bands_data = {}
                with rasterio.open(tmp_path) as src:
                    profile = src.profile
                    for i in range(min(src.count, len(order))):
                        arr = src.read(i + 1).astype("float32")
                        if np.nanmax(arr) > 1.5: arr = arr / 10000.0
                        bands_data[order[i]] = arr
                os.unlink(tmp_path)
            else:
                st.error("Aucune image chargée. Chargez un GeoTIFF ou utilisez le mode démo.")
                st.stop()

        result = run_analysis_on_bands(bands_data, params)

    if result is None:
        st.stop()

    # Métriques
    st.markdown("---")
    st.subheader("📊 Résultats")
    m1, m2, m3, m4 = st.columns(4)
    n_haute  = sum(1 for t in result["targets"] if t["priority"] == "HAUTE")
    n_moy    = sum(1 for t in result["targets"] if t["priority"] == "MOYENNE")
    with m1:
        st.metric("Cibles HAUTE priorité",   f"{n_haute}")
    with m2:
        st.metric("Cibles MOYENNE priorité", f"{n_moy}")
    with m3:
        st.metric("Linéaments détectés",     f"{len(result['segments'])}")
    with m4:
        st.metric("Intersections de failles", f"{len(result['nodes'])}")

    # Carte
    st.subheader("🗺️ Carte d'analyse")
    png_bytes = render_figure(result, params)
    st.image(png_bytes, use_container_width=True)

    # Tableau des cibles
    if result["targets"]:
        st.subheader("🎯 Tableau des cibles")
        import pandas as pd

        rows = []
        for t in result["targets"]:
            rows.append({
                "Rang": t["rank"],
                "Priorité": t["priority"],
                "Score max": t["score_max"],
                "Score moy.": t["score_mean"],
                "Surface (px)": t["area_px"],
                "Position X (px)": t["centroid_px"][0],
                "Position Y (px)": t["centroid_px"][1],
                "Près intersection": "⊕ Oui" if t.get("near_intersection") else "Non",
            })
        df = pd.DataFrame(rows)

        def highlight_priority(row):
            if row["Priorité"] == "HAUTE":
                return ["background-color: #0d2233; color: #00e5ff"] * len(row)
            else:
                return ["background-color: #0d1a00; color: #9dff00"] * len(row)

        st.dataframe(
            df.style.apply(highlight_priority, axis=1),
            use_container_width=True, hide_index=True,
        )

    # Indices spectraux
    with st.expander("📈 Visualiser les indices spectraux"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        idx = result["indices"]
        display_keys = [k for k in ["gossan", "iron_oxide", "clay_hydroxyl", "ferrous"] if k in idx]
        if display_keys:
            fig2, axes2 = plt.subplots(1, len(display_keys),
                                       figsize=(4 * len(display_keys), 4),
                                       facecolor="#0e0e0e")
            if len(display_keys) == 1:
                axes2 = [axes2]
            titles = {
                "gossan":        "Gossan composite",
                "iron_oxide":    "Oxydes de fer",
                "clay_hydroxyl": "Argiles / Hydroxyles",
                "ferrous":       "Fer ferreux",
            }
            for ax, key in zip(axes2, display_keys):
                ax.imshow(idx[key], cmap="hot")
                ax.set_title(titles.get(key, key), color="white", fontsize=10)
                ax.axis("off")
            plt.tight_layout()
            buf2 = io.BytesIO()
            plt.savefig(buf2, format="png", dpi=110, bbox_inches="tight",
                        facecolor=fig2.get_facecolor())
            plt.close()
            buf2.seek(0)
            st.image(buf2.read(), use_container_width=True)

    # Téléchargements
    st.subheader("⬇️ Téléchargements")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "📥 Carte PNG", data=png_bytes,
            file_name="gold_prospect_carte.png", mime="image/png",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "📥 Cibles JSON", data=build_json_output(result),
            file_name="gold_prospect_cibles.json", mime="application/json",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "📥 GeoJSON (QGIS)", data=build_geojson_output(result),
            file_name="gold_prospect_cibles.geojson", mime="application/json",
            use_container_width=True,
        )

    # Détail JSON brut
    with st.expander("🔍 JSON brut des cibles"):
        st.json(result["targets"][:10])

else:
    # Page d'accueil (avant premier lancement)
    st.markdown("""
    ### Comment utiliser cette application

    1. **Choisissez la source** dans la barre latérale :
       - *Mode démo* : données synthétiques générées automatiquement
       - *GeoTIFF* : vos propres images Sentinel-2 ou Landsat

    2. **Ajustez les paramètres** (seuils, linéaments, masques végétation/eau)

    3. **Cliquez sur "Lancer l'analyse"**

    ---
    ### Où télécharger des images gratuites

    | Source | Capteur | Lien |
    |--------|---------|------|
    | Copernicus Browser | Sentinel-2 (10 m) | https://browser.dataspace.copernicus.eu |
    | USGS EarthExplorer | Landsat 8/9 (30 m) | https://earthexplorer.usgs.gov |

    Téléchargez les bandes en **réflectance de surface (Level-2A)**.
    Les bandes SWIR (B11, B12 pour S2 — B6, B7 pour Landsat) sont essentielles.

    ---
    ### Indices calculés
    | Indice | Formule | Signature géologique |
    |--------|---------|----------------------|
    | Gossan composite | (Red/Blue) + (SWIR1/SWIR2) | Zones d'oxydation minéralisées |
    | Oxydes de fer | Red / Blue | Gossans, chapeaux de fer |
    | Argiles / Hydroxyles | SWIR1 / SWIR2 | Altération hydrothermale |
    | Fer ferreux | SWIR1 / NIR | Minéralisation ferreuse |
    """)
