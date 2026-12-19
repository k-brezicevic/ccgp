"""Head profiles from the close-up photos, scaled into body world space (cm).

Side close-up: face points image-left.  'f' = front edge col, 'b' = back edge col.
"""
import os
import numpy as np
import json
import common as C
import imgutil as iu

_LMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarks.json")
FACE_LM = json.load(open(_LMP)) if os.path.exists(_LMP) else {}
NECK_BACK_FULL = 0.45   # back of neck follows the body side photo fully up to this x head length above the menton
NECK_BACK_FADE = 0.65   # ... fading out by this height (outward only)
# Skull outline from the bald close-ups (head_*_bald.png: the same photos with the hair edited out, pixel-aligned
# with head_*.png). The scale and alignment stay calibrated on the photos with hair (the body photos' height H
# includes the hair), so the face keeps its place; the skull above the brow / ears and the top of the head come
# from the bald outlines. Top: the side photo's bald top (the front edit removed more hair at the top than the
# side edit; the front photo gives the widths and the shape of the crown).
BALD_BLEND = 1.5        # cm: switch from the outline with hair to the bald one over this height


def front_edge(mask):
    h = mask.shape[0]
    f = np.full(h, np.nan); b = np.full(h, np.nan)
    for r in range(h):
        nz = np.nonzero(mask[r])[0]
        if len(nz):
            f[r], b[r] = nz[0], nz[-1]
    return f, b


def load_side_closeup(sex):
    """Side close-up mask, flipped if needed so the face points image-left. Returns (mask, flipped)."""
    m = C.load_mask(sex, "head_side")
    top = int(np.nonzero(m.any(1))[0][0])
    f, b = front_edge(m)
    rows = slice(top + 10, int(top + 0.6 * (m.shape[0] - top)))
    last = int(np.nonzero(m.any(1))[0][-1])
    # throat (face side) is far behind the face extreme; shoulders (back side) go past the skull
    recess_right = np.nanmax(b[rows]) - b[last]
    recess_left = f[last] - np.nanmin(f[rows])
    if recess_right > recess_left:   # face is on the right
        return np.ascontiguousarray(m[:, ::-1]), True
    return m, False


def side_landmarks(mask, top, hi=None):
    """Return dict of rows: nose tip, nasion, subnasale, pogonion, menton (all px rows)."""
    f, b = front_edge(mask)
    h = mask.shape[0]
    lo = top + max(3, int(0.02 * (h - top)))
    hi = hi or int(top + 0.75 * (h - top))
    nose = lo + int(np.nanargmin(f[lo:hi]))
    L = nose - top
    # nasion: deepest (max col) between brow region and nose tip
    a0, a1 = int(nose - 0.36 * L), int(nose - 0.08 * L)
    nasion = a0 + int(np.nanargmax(f[a0:a1]))
    # subnasale: deepest just below the tip
    sub = nose + int(np.nanargmax(f[nose:nose + int(0.13 * L)]))
    # pogonion: most forward point of chin
    p0, p1 = sub + int(0.25 * L), sub + int(0.75 * L)
    pog = p0 + int(np.nanargmin(f[p0:p1]))
    # menton: first row after pogonion where the outline retreats steeply
    men = pog
    for r in range(pog, min(h - 6, pog + int(0.6 * L))):
        if f[r + 5] - f[r] > 10 * (L / 300):
            men = r
            break
    return dict(top=top, nose=nose, nasion=nasion, sub=sub, pog=pog, men=men), f, b


def head_model(sex, lm):
    """Returns dict of functions of z (cm) giving head cross-section params in body world space."""
    H = lm["H"]
    # ---- body side: top -> nose tip distance (cm), and head centre in y at that height
    S = C.RefView(sex, "side")
    lb, fb, bb = side_landmarks(S.mask, S.top, hi=int(S.top + 0.11 * (S.bottom - S.top)))
    head_len_nose = (lb["nose"] - S.top) * S.s
    # ---- close-up side
    ms, _flip = load_side_closeup(sex)
    tcs = int(np.nonzero(ms.any(1))[0][0])
    lc, fc, bc = side_landmarks(ms, tcs)
    s_side = head_len_nose / (lc["nose"] - tcs)       # cm per px
    zc = lambda r: H - (r - tcs) * s_side
    # y alignment: match the head-centre (front/back midpoint) at the nasion row between body and close-up
    r_b = int(round(S.row_of_z(H - (lb["nasion"] - S.top) * S.s)))
    yc_body = S.u_of_col((fb[r_b] + bb[r_b]) / 2)
    rc = lc["nasion"]
    off_px = (fc[rc] + bc[rc]) / 2
    yc = lambda col: (col - off_px) * s_side + yc_body

    # ---- close-up front: scale from cranium half-width matched to body front
    F = C.RefView(sex, "front")
    hpF = (F.bottom - F.top)
    rows = range(int(F.top + 0.01 * hpF), int(F.top + 0.05 * hpF))
    def cranium_w(mask, rows, cx=None):
        ws = []
        for r in rows:
            nz = np.nonzero(mask[r])[0]
            if len(nz):
                ws.append(nz[-1] - nz[0] + 1)
        return max(ws)
    wb = cranium_w(F.mask, rows) * F.s
    mf = C.load_mask(sex, "head_front")
    tcf = int(np.nonzero(mf.any(1))[0][0])
    Lf = (lc["men"] - tcs) * s_side                      # head length cm (top->menton)
    # cranium rows in the close-up: same fraction of head length; iterate scale once
    s_front = Lf / (0.8 * mf.shape[0])
    for _ in range(4):
        n0 = int(0.01 * H / s_front)
        n1 = min(int(0.05 * H / s_front), mf.shape[0] - tcf - 1)
        wc = cranium_w(mf, range(tcf + n0, tcf + n1))
        s_front = wb / wc
    zf = lambda r: H - (r - tcf) * s_front
    cxf = np.median([np.nonzero(mf[r])[0][[0, -1]].mean()
                     for r in range(tcf + 20, min(mf.shape[0], tcf + int(0.3 * Lf / s_front)))
                     if mf[r].any()])
    # landmark calibration: eye line and lip line must sit at the same heights as in the side view
    s_front_width = s_front
    FL = FACE_LM.get(sex)
    if FL:
        f, s = FL["front"], FL["side"]
        z_eye = zc(s["eye_row"]); z_lip = zc(s["lip_line_row"])
        r_eye = np.mean([p[1] for p in f["eye_outer"] + f["eye_inner"]])
        r_lip = f["lip_line_row"]
        s_front = (z_eye - z_lip) / (r_lip - r_eye)
        tcf = r_eye - (H - z_eye) / s_front
        zf = lambda r: H - (r - tcf) * s_front
        cxf = np.mean([(a[0] + b[0]) / 2 for a, b in (f["eye_outer"], f["eye_inner"], f["mouth_corner"], f["ala"])])

    # ---- sample everything on a z grid
    z_men = zc(lc["men"])
    zs = np.arange(z_men - 6, H + 0.5, 0.25)
    rs = np.clip(np.round(tcs + (H - zs) / s_side).astype(int), 0, len(fc) - 1)
    yf = yc(fc[rs]); yb = yc(bc[rs])
    # bald skull: front edge above the brow, back edge above the ear bottom (blended in), top of the head
    msb = C.load_mask(sex, "head_side_bald")
    if _flip:
        msb = np.ascontiguousarray(msb[:, ::-1])
    tsb = int(np.nonzero(msb.any(1))[0][0])
    z_top = float(zc(tsb))
    fcb, bcb = front_edge(msb)
    rsb = np.maximum(rs, tsb + 2)                       # above the bald top: the last rows (hx is 0 there)
    yfb, ybb = yc(fcb[rsb]), yc(bcb[rsb])
    FL_ = FACE_LM.get(sex)
    z_brow_ = float(zc(FL_["side"]["eye_row"])) + 2.0 if FL_ else zc(lc["nasion"]) + 2.0
    z_earb_ = zc(lc["sub"])
    bl = lambda z0: np.clip((zs - z0) / BALD_BLEND, 0, 1)
    yf = np.where(np.isnan(yfb), yf, yf + (yfb - yf) * bl(z_brow_))
    yb = np.where(np.isnan(ybb), yb, yb + (ybb - yb) * bl(z_earb_))
    # back of the neck / lower skull: the close-up shows a deeper neck curve than the full-body side photo
    # (head tipped slightly back in the close-up; male up to 1.6 cm deeper). Push the back out to the body side
    # photo's outline where that is further back, fully up to NECK_BACK_FULL x head length above the menton,
    # fading out by NECK_BACK_FADE (outward only: never cuts into the close-up's skull)
    Lh_ = H - zc(lc["men"])
    z_men_ = zc(lc["men"])
    yb_body = np.array([S.u_of_col(bb[int(round(S.row_of_z(z)))]) if 0 <= int(round(S.row_of_z(z))) < len(bb)
                        and not np.isnan(bb[int(round(S.row_of_z(z)))]) else -1e9 for z in zs])
    yb_body = np.convolve(np.pad(yb_body, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    t_ = np.clip((zs - (z_men_ + NECK_BACK_FULL * Lh_)) / ((NECK_BACK_FADE - NECK_BACK_FULL) * Lh_), 0, 1)
    w_ = 1 - t_ * t_ * (3 - 2 * t_)
    yb = yb + np.maximum(yb_body - yb, 0.0) * w_
    rf = np.clip(np.round(tcf + (H - zs) / s_front).astype(int), 0, mf.shape[0] - 1)
    def half_w(m):
        hr = np.array([(np.nonzero(m[r])[0][-1] - cxf + 0.5) * s_front if m[r].any() else 0 for r in rf])
        hl = np.array([(cxf - np.nonzero(m[r])[0][0] + 0.5) * s_front if m[r].any() else 0 for r in rf])
        return (hr + hl) / 2
    mfb = C.load_mask(sex, "head_front_bald")
    hx_hair, hx_bald = half_w(mf), half_w(mfb)
    z_topf = float(zf(int(np.nonzero(mfb.any(1))[0][0])))     # bald top in the front photo (crown shape only)
    hx = hx_hair + (hx_bald - hx_hair) * bl(zc(lc["nasion"]))  # bald above the ears (blended in below them)

    z_nose, z_nas, z_sub, z_pog = zc(lc["nose"]), zc(lc["nasion"]), zc(lc["sub"]), zc(lc["pog"])
    Lh = H - z_men
    # ears: remove bump from width, remember ear extents
    ear_top, ear_bot = z_nas + 0.04 * Lh, z_sub - 0.03 * Lh
    e_hi, e_lo = ear_top + 0.05 * Lh, ear_bot - 0.06 * Lh
    sel = (zs > e_lo) & (zs < e_hi)
    hx_ear = hx.copy()
    hx_noear = hx.copy()
    i_hi, i_lo = np.argmin(np.abs(zs - e_hi)), np.argmin(np.abs(zs - e_lo))
    hx_noear[sel] = np.interp(zs[sel], [zs[i_lo], zs[i_hi]], [hx[i_lo], hx[i_hi]])
    # cheek fullness: interpolation is a bit too narrow mid-face, push out slightly
    t = (zs[sel] - e_lo) / (e_hi - e_lo)
    hx_noear[sel] *= 1 + 0.04 * np.sin(np.pi * t)
    ear_out = float(np.max(hx_ear[sel]))
    # crown: dark hair on a dark backdrop makes the front mask unreliable near the top;
    # replace with a superelliptic cap fitted from the skull width ~25% of head length below the top
    # Above the ears the raw silhouette still holds the top of the ear helix (a bump right at ear-top height).
    # Skull above the ears: rise smoothly from below the ear to the widest point (measured clear of the ear),
    # then a superelliptic cap over the crown.
    z_a = e_lo                                          # last trusted width (below the ear)
    i_a = int(np.argmin(np.abs(zs - z_a)))
    clear = (zs > ear_top + 0.12 * Lh) & (zs < z_top - 0.2 * Lh)
    W = float(np.max(hx[clear])) if clear.any() else float(hx_noear[i_a])
    W = max(W, float(hx_noear[i_a]))
    z_w = ear_top + 0.12 * Lh                           # widest point (parietal)
    up = zs > z_a
    t1 = np.clip((zs - z_a) / max(z_w - z_a, 1e-3), 0, 1)
    rise = hx_noear[i_a] + (W - hx_noear[i_a]) * (1 - (1 - t1) ** 2)       # ease-out: no shoulder
    # crown: superellipse from the widest point to the bald top; its exponent fitted to the bald front crown
    # (the front photo's own top is used for the shape only)
    cr = (zs > z_w) & (zs < z_topf)
    tf_ = (zs[cr] - z_w) / max(z_topf - z_w, 1e-3); wf_ = hx_bald[cr] / max(W, 1e-3)
    pe = min(np.arange(1.6, 4.01, 0.05), key=lambda p: float(np.sum(((1 - tf_ ** p) ** (1 / p) - wf_) ** 2)))
    t2 = np.clip((zs - z_w) / max(z_top - z_w, 1e-3), 0, 1)
    capw = W * (1 - t2 ** pe) ** (1 / pe)
    hx_noear[up] = np.where(zs[up] <= z_w, rise[up], capw[up])

    # face base front: profile with nose/lip/chin protrusions removed
    yf_base = yf.copy()
    nose_sel = (zs < z_nas) & (zs > z_sub)
    i_n, i_s = np.argmin(np.abs(zs - z_nas)), np.argmin(np.abs(zs - z_sub))
    yf_base[nose_sel] = np.interp(zs[nose_sel], [zs[i_s], zs[i_n]], [yf[i_s], yf[i_n]])
    # lower face: base = line from subnasale to menton (convex features stick out of it)
    low = (zs <= z_sub) & (zs >= z_men)
    i_m = np.argmin(np.abs(zs - z_men))
    lin = np.interp(zs[low], [zs[i_m], zs[i_s]], [yf[i_m] + 0.25 * (yb[i_m] - yf[i_m]) * 0.15, yf[i_s]])
    yf_base[low] = np.maximum(yf[low], lin)   # max = further back (y grows backwards)
    feat = yf_base - yf                        # >0 where a midline feature protrudes

    # midline feature half-widths
    feat_w = np.zeros_like(zs)
    nose_w = 1.75 if sex == "male" else 1.6
    tn = np.clip((z_nas - zs) / (z_nas - z_sub), 0, 1)
    feat_w[nose_sel] = (0.7 + (nose_w - 0.7) * tn[nose_sel] ** 1.5)
    feat_w[low] = 2.6 if sex == "male" else 2.4

    # ear placement (y): roughly 45% back from the front at nasion height
    i_e = np.argmin(np.abs(zs - (ear_top + ear_bot) / 2))
    ear_y = yf_base[i_e] + 0.55 * (yb[i_e] - yf_base[i_e])

    dbg = dict(s_side=s_side, s_front=s_front, head_len=Lh, z_top=z_top, crown_exp=float(pe), crown_w=W, z_men=z_men, z_nose=z_nose, z_nas=z_nas,
               z_sub=z_sub, z_pog=z_pog, ear_top=ear_top, ear_bot=ear_bot, ear_out=ear_out,
               ear_y=float(ear_y), side_lm=lc, body_side_lm=lb,
               side_map=dict(top=tcs, off=float(off_px), yc=float(yc_body), flipped=bool(_flip),
                             W=int(ms.shape[1]), Hpx=int(ms.shape[0])),
               front_map=dict(top=float(tcf), cx=float(cxf), W=int(mf.shape[1]), Hpx=int(mf.shape[0]), H=float(H)))
    # ---- world-space face landmarks (cm) from face_landmarks.json
    face = None
    if FL:
        f, s = FL["front"], FL["side"]
        Wsc = ms.shape[1]
        def ys_(col):   # side close-up column (original image) -> world y
            cf = (Wsc - 1 - col) if _flip else col
            return float(yc(cf))
        xf_ = lambda col: float(abs(col - cxf) * s_front)
        avg = lambda pts: (np.mean([xf_(p[0]) for p in pts]), np.mean([zf(p[1]) for p in pts]))
        eo, ei = avg(f["eye_outer"]), avg(f["eye_inner"])
        mc = avg(f["mouth_corner"])
        face = dict(
            eye_outer=eo, eye_inner=ei, lid_top=float(zf(f["lid_top_row"])), lid_bottom=float(zf(f["lid_bottom_row"])),
            brow=float(zf(f["brow_row"])), ala=avg(f["ala"]), mouth_corner=mc,
            lip_top=float(zf(f["lip_top_row"])), lip_bottom=float(zf(f["lip_bottom_row"])), lip_line=float(zf(f["lip_line_row"])),
            ear_out=float(np.mean([xf_(c) for c in f["ear_outer_col"]])),
            eye_outer_y=ys_(s["eye_outer"][0]), mouth_corner_y=ys_(s["mouth_corner"][0]),
            iris=avg(f["iris"]) if "iris" in f else None,
            lower_lid=[avg(pts) for pts in zip(*f["lower_lid"])] if "lower_lid" in f else None,
            cornea_front_y=ys_(s["cornea_front"][0]) if "cornea_front" in s else None,
            eye_trace={k: [avg(pts) for pts in zip(*v)] for k, v in f["eye_trace"].items()} if "eye_trace" in f else None,
            eye_trace_y={k: ys_(v[0]) for k, v in s["eye_trace"].items()} if "eye_trace" in s else None,
            ear_top=(ys_(s["ear_top"][0]), float(zc(s["ear_top"][1]))),
            ear_bottom=(ys_(s["ear_bottom"][0]), float(zc(s["ear_bottom"][1]))),
            ear_back=(ys_(s["ear_back"][0]), float(zc(s["ear_back"][1]))),
            ear_front=(ys_(s["ear_front"][0]), float(zc(s["ear_front"][1]))),
        )
        if s.get("ear_contour"):
            ec = [(ys_(c), float(zc(r))) for c, r in s["ear_contour"]]
            # the ear's top in the front close-up can sit higher than the side trace (male: 0.4 cm): stretch the
            # upper half of the outline up to it (raise only)
            z_top_f = float(zf(f["ear_top_row"]))
            zs_e = [z for _, z in ec]
            z_mid, z_top_s = (max(zs_e) + min(zs_e)) / 2, max(zs_e)
            if z_top_f > z_top_s:
                k_ = (z_top_f - z_mid) / max(z_top_s - z_mid, 1e-6)
                ec = [(y, z if z <= z_mid else z_mid + (z - z_mid) * k_) for y, z in ec]
                dbg["ear_top_raise"] = z_top_f - z_top_s
            face["ear_contour"] = ec
        # the ear's anatomy traced on the bald side close-up (build_ears.py): world (y, z) cm, where the photo shows it
        # (not stretched like the outline above: the texture is projected from the same photo)
        anat = {}
        for k in ("ear_antihelix", "ear_crus_sup", "ear_crus_inf", "ear_scapha", "ear_concha", "ear_fossa",
                  "ear_tragus", "ear_canal"):
            if k in s:
                pts = s[k] if isinstance(s[k][0], list) else [s[k]]
                anat[k[4:]] = [(ys_(c), float(zc(r))) for c, r in pts]
        if anat:
            face["ear_anat"] = anat
        # ear protrusion per height from the front close-up silhouette (outer edge, both sides averaged)
        ez, ex = [], []
        for r in range(int(f["ear_top_row"]) - 5, int(f["ear_bottom_row"]) + 6):
            nz = np.nonzero(mf[r])[0]
            if len(nz):
                ez.append(float(zf(r)))
                ex.append(float(((nz[-1] - cxf) + (cxf - nz[0])) / 2 * s_front))
        face["ear_out_z"] = (ez[::-1], ex[::-1])      # ascending z
        dbg["s_front_width_based"] = float(s_front_width)
    return dict(zs=zs, hx=hx_noear, yf=yf_base, yb=yb, feat=feat, feat_w=feat_w, z_top=z_top,
                yf_raw=yf, ear=(ear_top, ear_bot, ear_out, ear_y), z_men=z_men, dbg=dbg, face=face)


def debug_image(sex):
    """Draw detected landmarks on the side close-up for verification."""
    ms, flipped = load_side_closeup(sex)
    tcs = int(np.nonzero(ms.any(1))[0][0])
    lc, fc, bc = side_landmarks(ms, tcs)
    rgb = iu.load_rgb(os.path.join(C.REF, sex, "head_side.png")) * 0.8
    if flipped:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    col = dict(nose=(1, 0, 0), nasion=(0, 1, 0), sub=(0, 0, 1), pog=(1, 1, 0), men=(1, 0, 1), top=(0, 1, 1))
    for k, c in col.items():
        r = lc[k]
        rgb[max(0, r - 2):r + 3, :] = c
    iu.save_rgb(os.path.join(C.MASKS, f"debug_{sex}_head_landmarks.png"), rgb)
    return lc
