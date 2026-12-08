"""The hair grooms (build_hair_groom.py) as Alembic files for UE5's groom importer (run after build_hair_groom.py).

  blender -b --factory-startup -P scripts/export_grooms.py

Writes output/grooms/<Mesh>_<style>.abc, one per style (STYLES) at its full length, for the two meshes UE imports
(CCGPSetup): Base (base_shared.blend at Body Sex 0, the male hair: SKM_CCGP_Base) and Female (female_base.blend:
SKM_CCGP_Female). Every strand (the render amount, not the viewport's), in the rest pose, metres, Alembic's Y up
(UE's import converts: rotation and x100). Female resampled to a point per cm (POINT_SPACING, at least MIN_POINTS);
Base's strands all have the same point count (export_base).
Base follows Body Sex as in Blender (export_base): its file has the male hair (Body Sex 0) and
output/grooms/Base_<style>_sex.bin, per point the offset to the female hair (Body Sex 1), for UE's deformer (CCGPSetup,
DG_CCGP_HairSex: point + BodySex x offset in rest space, then turned with the root's triangle), and
output/grooms/Base_<style>_female.abc, the female hair (Base at Body Sex 1), for UE without the deformer (CCGPSetup
turns it into his rest shape with UE's root frames so that UE's binding gives it back; CCGP Set Hair takes it from
Body Sex 0.5).
Blender's Alembic writes the positions and one width per strand (the root's: UE's TipScale tapers it, tip_scale
below) and no other attributes, so the colour is UE's material's (CCGPSetup, M_CCGP_HairStrands), not the file's:
output/grooms/hair_colors.json has its presets and constants (the Blender material's).
The files are large (tens of MB) and regenerable: output/grooms is not in git.
"""
import json
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector, bvhtree, kdtree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import build_hair_groom as G  # noqa: E402

MESHES = (("Base", "base_shared", "base"), ("Female", "female_base", "female_base"))
OUT = os.path.join(C.OUTPUT, "grooms")
POINT_SPACING = 0.01      # m: strands resampled to a point per cm (at least MIN_POINTS; the groom has CHAIN per strand)
MIN_POINTS = 6
PAIR_DIST = 0.0025        # m: a male strand takes the shape of the female strand rooted within this (in his space)
SEX_MAGIC = b"CCGPSEX1"


def resample(hair):
    """a Resample Curve modifier after the groom: count = length / POINT_SPACING, at least MIN_POINTS"""
    nt = bpy.data.node_groups.new("CCGP_GroomExport", "GeometryNodeTree")
    nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = nt.nodes.new("NodeGroupInput"), nt.nodes.new("NodeGroupOutput")
    rs = nt.nodes.new("GeometryNodeResampleCurve")
    rs.inputs["Mode"].default_value = "Count"
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    nt.links.new(nt.nodes.new("GeometryNodeSplineLength").outputs["Length"], div.inputs[0])
    div.inputs[1].default_value = POINT_SPACING
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    nt.links.new(div.outputs[0], mx.inputs[0])
    mx.inputs[1].default_value = MIN_POINTS
    nt.links.new(mx.outputs[0], rs.inputs["Count"])
    nt.links.new(gi.outputs[0], rs.inputs["Curve"])
    nt.links.new(rs.outputs[0], go.inputs[0])
    hair.modifiers.new("Export", "NODES").node_group = nt


def export(mesh, blend, body_name):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    hair = bpy.data.objects[G.HAIR]
    body = bpy.data.objects[body_name]
    # the inputs set here, not by the body's properties (drivers do not always run in the background)
    if hair.animation_data:
        for fc in list(hair.animation_data.drivers):
            hair.animation_data.drivers.remove(fc)
    for kb in body.data.shape_keys.key_blocks[1:]:
        kb.value = 0.0
    mod = hair.modifiers["Groom"]
    items = mod.node_group.interface.items_tree
    mod[items["Hair Length"].identifier] = 60.0
    mod[items["Body Sex"].identifier] = 0.0
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)
    resample(hair)
    for o in bpy.context.scene.objects:
        o.select_set(o == hair)
    bpy.context.view_layer.objects.active = hair
    for i, st in enumerate(G.STYLES):
        mod[items["Style"].identifier] = i
        hair.update_tag()
        bpy.context.view_layer.update()
        ev = hair.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        path = os.path.join(OUT, "%s_%s.abc" % (mesh, st["key"]))
        bpy.ops.wm.alembic_export(filepath=path, selected=True, flatten=True, start=1, end=1, uvs=False,
                                  normals=False, evaluation_mode="RENDER", export_hair=False, export_particles=False)
        print("%s: %s, %d viewport strands, %.1f points each, %.0f MB" % (
            path, st["name"], len(ev.curves), len(ev.points) / max(len(ev.curves), 1),
            os.path.getsize(path) / 2 ** 20), flush=True)


def abc_space(v):
    """Blender (Z up) -> Alembic (Y up), as the Alembic export writes it"""
    v = np.asarray(v, np.float32)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def curves_arrays(ev):
    """an evaluated Curves datablock -> positions (P, 3), radii (P,), offsets (C + 1)"""
    n = len(ev.points)
    pos = np.empty(n * 3, np.float32)
    ev.attributes["position"].data.foreach_get("vector", pos)
    rad = np.full(n, G.RADIUS, np.float32)
    if "radius" in ev.attributes:
        ev.attributes["radius"].data.foreach_get("value", rad)
    off = np.empty(len(ev.curves) + 1, np.int32)
    ev.curve_offset_data.foreach_get("value", off)
    return pos.reshape(-1, 3), rad, off


def curve_lengths(pos, off):
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    seg[off[1:-1] - 1] = 0.0                                   # no segment across curves
    return seg


def resample_fixed(pos, rad, off, n):
    """every curve resampled to n points evenly along its length -> (C, n, 3), (C, n)"""
    seg = curve_lengths(pos, off)
    s = np.concatenate([[0.0], np.cumsum(seg)])                # arc length, running over all curves (monotonic)
    s0, s1 = s[off[:-1]], s[off[1:] - 1]
    t = s0[:, None] + (s1 - s0)[:, None] * np.linspace(0, 1, n)[None]
    i = np.searchsorted(s, t, side="right") - 1
    i = np.minimum(np.maximum(i, off[:-1, None]), off[1:, None] - 2)   # a segment of the curve itself
    a = np.clip(np.where(seg[i] > 0, (t - s[i]) / np.maximum(seg[i], 1e-12), 0.0), 0, 1)
    p = pos[i] * (1 - a[..., None]) + pos[i + 1] * a[..., None]
    r = rad[i] * (1 - a) + rad[i + 1] * a
    return p.astype(np.float32), r.astype(np.float32)


def tri_frames(V, tris, ti):
    """per root: the frame (3 x 3, columns: edge, in-plane, normal) of triangle tris[ti] of the vertices V"""
    a, b, c = V[tris[ti, 0]], V[tris[ti, 1]], V[tris[ti, 2]]
    e1 = b - a
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    nrm = np.cross(b - a, c - a)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    e2 = np.cross(nrm, e1)
    return np.stack([e1, e2, nrm], -1)


def surface_map(roots, Vf, Vm, tris):
    """the roots (on the scalp of vertices Vf) -> the same place on the scalp of vertices Vm (barycentric in their
    triangle, the same height above it), and that triangle's frames on both"""
    bvh = bvhtree.BVHTree.FromPolygons([Vector(v) for v in Vf], [tuple(t) for t in tris], all_triangles=True)
    ti = np.empty(len(roots), np.int64)
    for k, r in enumerate(roots):
        ti[k] = bvh.find_nearest(Vector(r))[2]
    Ff, Fm = tri_frames(Vf, tris, ti), tri_frames(Vm, tris, ti)
    A, B, Cc = (Vf[tris[ti, j]] for j in range(3))
    # barycentric coordinates of the root's projection, its height along the normal
    h = np.einsum("ki,ki->k", roots - A, Ff[:, :, 2])
    q = roots - h[:, None] * Ff[:, :, 2]
    v0, v1, v2 = B - A, Cc - A, q - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    Am, Bm, Cm = (Vm[tris[ti, j]] for j in range(3))
    mapped = Am + bv[:, None] * (Bm - Am) + bw[:, None] * (Cm - Am) + h[:, None] * Fm[:, :, 2]
    return mapped, Ff, Fm


def set_sex(body, others, hair, items, value):
    """Body Sex everywhere it is read: the body's, the scalp's and the collider's Body_Sex keys, the scalp's Rest
    blend, the groom's input (their drivers removed: set here)"""
    for ob in [body] + others:
        ob.data.shape_keys.key_blocks["Body_Sex"].value = value
    rest = bpy.data.objects[G.SCALP].modifiers["Rest"]
    rest[rest.node_group.interface.items_tree["Body Sex"].identifier] = value
    hair.modifiers["Groom"][items["Body Sex"].identifier] = value
    for ob in [body, hair] + others:
        ob.update_tag()


def evaluated(ob):
    bpy.context.view_layer.update()
    return ob.evaluated_get(bpy.context.evaluated_depsgraph_get())


def kd(points):
    t = kdtree.KDTree(len(points))
    for k, p in enumerate(points):
        t.insert(Vector(p), k)
    t.balance()
    return t


def write_abc(path, P, R):
    """curves of P (C, n, 3) and radii R (C, n), in this order, as an Alembic file"""
    cv = bpy.data.hair_curves.new("CCGP_Export")
    cv.add_curves([P.shape[1]] * len(P))
    cv.set_types(type="POLY")                                 # resampled points: straight segments, as UE draws them
    cv.attributes["position"].data.foreach_set("vector", np.ascontiguousarray(P, np.float32).reshape(-1))
    ra = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.ascontiguousarray(R, np.float32).reshape(-1))
    ob = bpy.data.objects.new(cv.name, cv)
    bpy.context.scene.collection.objects.link(ob)
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.alembic_export(filepath=path, selected=True, flatten=True, start=1, end=1, uvs=False,
                              normals=False, evaluation_mode="RENDER", export_hair=False, export_particles=False)
    bpy.data.objects.remove(ob)
    bpy.data.hair_curves.remove(cv)


def export_base(mesh, blend, body_name):
    """Base (base_shared): per style the male hair (Body Sex 0) with, per point, its offset to the female hair (Body
    Sex 1) in his rest space: <mesh>_<style>.abc + <mesh>_<style>_sex.bin. The strands of the two differ (the
    coverage, the trim and the face zone blend with Body Sex): each male strand takes the shape of the female strand
    rooted nearest to it (within PAIR_DIST; the female strand turned from its root triangle on her scalp to the same
    triangle on his); male strands with none fade out with Body Sex (each below its own random value), female
    strands with no male one fade in (added to the file, hidden at Body Sex 0). Every strand resampled to the same
    point count (the style's longest strands at a point per cm). Also <mesh>_<style>_female.abc: every female strand
    as in Blender (Body Sex 1), for UE without the deformer."""
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.OUTPUT, blend + ".blend"))
    hair = bpy.data.objects[G.HAIR]
    body = bpy.data.objects[body_name]
    scalp, collider = bpy.data.objects[G.SCALP], bpy.data.objects[G.COLLIDER]
    for idb in (hair, scalp, body.data.shape_keys, scalp.data.shape_keys, collider.data.shape_keys):
        if idb.animation_data:
            for fc in list(idb.animation_data.drivers):
                idb.animation_data.drivers.remove(fc)
    for ob in (body, scalp, collider):
        for kb in ob.data.shape_keys.key_blocks[1:]:
            kb.value = 0.0
    mod = hair.modifiers["Groom"]
    items = mod.node_group.interface.items_tree
    mod[items["Hair Length"].identifier] = 60.0
    mod[items["Viewport Amount"].identifier] = 1.0          # every strand, as rendered
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)
    tris = None
    rng = np.random.default_rng(7)
    for i, st in enumerate(G.STYLES):
        mod[items["Style"].identifier] = i
        data = {}
        for sex in (0.0, 1.0):
            set_sex(body, [scalp, collider], hair, items, sex)
            sc = evaluated(scalp).data
            if tris is None:
                sc.calc_loop_triangles()
                tris = np.array([t.vertices[:] for t in sc.loop_triangles], np.int64)
            V = np.empty(len(sc.vertices) * 3, np.float32)
            sc.vertices.foreach_get("co", V)
            data[sex] = curves_arrays(evaluated(hair).data) + (V.reshape(-1, 3).astype(np.float64),)
        (pm, rm, om, Vm), (pf, rf, of, Vf) = data[0.0], data[1.0]
        longest = max(np.percentile(np.add.reduceat(curve_lengths(p, o), o[:-1]), 99) for p, o in ((pm, om), (pf, of)))
        n = int(np.clip(np.ceil(longest / POINT_SPACING) + 1, MIN_POINTS, 64))
        M, RM = resample_fixed(pm, rm, om, n)
        F, RF = resample_fixed(pf, rf, of, n)
        # the female strands in his rest space: each turned with its root triangle from her scalp to his
        mapped, Ff, Fm = surface_map(F[:, 0].astype(np.float64), Vf, Vm, tris)
        local = np.einsum("kji,knj->kni", Ff, F - F[:, :1])
        Fin = (mapped[:, None] + np.einsum("kij,knj->kni", Fm, local)).astype(np.float32)
        # pairs: male root -> nearest female root (his space); the female strands without a male one
        tf, tm = kd(mapped), kd(M[:, 0])
        near = [tf.find(Vector(r)) for r in M[:, 0]]
        idx = np.array([x[1] for x in near], np.int64)
        paired = np.array([x[2] for x in near]) < PAIR_DIST
        extra = np.array([tm.find(Vector(r))[2] for r in mapped]) >= PAIR_DIST
        off = np.zeros(M.shape, np.float32)
        off[paired] = Fin[idx[paired]] - Fin[idx[paired], :1] + M[paired, :1] - M[paired]
        w = np.zeros(len(M), np.float32)
        w[~paired] = -rng.uniform(0.02, 1.0, (~paired).sum())     # shown while Body Sex < -w
        we = rng.uniform(0.02, 1.0, extra.sum()).astype(np.float32)  # shown while Body Sex > w
        P = np.concatenate([M, Fin[extra]])
        R = np.concatenate([RM, RF[extra]])
        O = np.concatenate([off, np.zeros((extra.sum(), n, 3), np.float32)])
        W = np.concatenate([w, we])
        path = os.path.join(OUT, "%s_%s.abc" % (mesh, st["key"]))
        write_abc(path, P, R)
        # <mesh>_<style>_female.abc: every female strand as in Blender (Body Sex 1), for UE without the deformer (CCGP
        # Set Hair takes it from Body Sex 0.5). CCGPSetup turns it into his rest shape with UE's own root frames (its
        # triangles' vertex order and normals, which Blender does not have), so UE's binding gives it back. The male
        # hair turned that way would not be hers: on the nape and by the ears the morph tilts the skin by up to tens of
        # degrees, and the long strands swing out
        write_abc(os.path.join(OUT, "%s_%s_female.abc" % (mesh, st["key"])), F, RF)
        # <mesh>_<style>_sex.bin: SEX_MAGIC, curves, points per curve (uint32), 3 check points (the roots of the
        # first, the middle and the last curve; Alembic space, m), then per point the offset (Alembic space, m) and
        # w (per curve: 0 always shown, < 0 shown while Body Sex < -w, > 0 shown while Body Sex > w); float32
        OW = np.concatenate([abc_space(O), np.repeat(W, n).reshape(len(P), n, 1)], -1)
        chk = abc_space(P[[0, len(P) // 2, len(P) - 1], 0])
        with open(os.path.join(OUT, "%s_%s_sex.bin" % (mesh, st["key"])), "wb") as f:
            f.write(SEX_MAGIC + struct.pack("<II", len(P), n))
            f.write(chk.astype("<f4").tobytes())
            f.write(OW.astype("<f4").tobytes())
        d = np.linalg.norm(off[paired], axis=2).max(1) * 100
        print("%s: %s, %d strands x %d points (%d male: %d paired, the farthest point of each moves median %.1f, "
              "95%% %.1f, max %.1f cm; %d male only, %d female only), %.0f MB" % (
                  path, st["name"], len(P), n, len(M), paired.sum(), np.median(d), np.percentile(d, 95), d.max(),
                  (~paired).sum(), extra.sum(), os.path.getsize(path) / 2 ** 20), flush=True)


def colors():
    """output/grooms/hair_colors.json: the styles (the files' order, the menu's), the material's colour presets (linear RGB) and constants, for UE's
    M_CCGP_HairStrands (the same colours as the Blender material, build_hair_groom.py's hair_material)"""
    presets = [{"name": n, "rgb": [round(float(x), 6) for x in (G.srgb_to_linear(c[1]) if c[0] == "srgb"
                                                                 else G.melanin_rgb(*c))]} for n, c in G.COLORS]
    data = {"styles": [{"key": st["key"], "name": st["name"]} for st in G.STYLES], "meshes": [m[0] for m in MESHES],
            "presets": presets, "eumelanin": G.EUMELANIN, "pheomelanin": G.PHEOMELANIN,
            "absorption_base": float(np.exp(-G.roughness_fac())), "strand_var": G.STRAND_VAR, "tip_scale": G.TIP, "len_cut_rand": G.LEN_CUT_RAND, "tip_light": G.TIP_LIGHT,
            "lock_size_cm": G.LOCK_SIZE * 100, "roughness": G.ROUGHNESS,
            "defaults": {p[1]: p[2] for p in G.PROPS if p[0] in ("HairColor", "HairMelanin", "HairRedness",
                                                                  "HairLockColor", "HairLocks", "HairTips")}}
    with open(os.path.join(OUT, "hair_colors.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def main():
    os.makedirs(OUT, exist_ok=True)
    colors()
    for mesh, blend, body in MESHES:
        (export_base if mesh == "Base" else export)(mesh, blend, body)


if __name__ == "__main__":
    main()
