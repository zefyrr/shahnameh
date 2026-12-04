"""Build the Zagros mountainside scene from assets/image.png.

Run with Blender's Python module or Blender itself:
    python scripts/build_landscape.py [--preview] [--painterly]
    blender -b -P scripts/build_landscape.py -- [--preview] [--painterly]

Writes shahnameh_landscape.blend in the project root. --preview also renders
plain stills into renders/; --painterly renders stills through the Kuwahara
compositor setup into renders/painterly_*.png.

Layout (metres, Z up): the photo camera sits near the origin looking along +Y.
A cleared trail runs left-to-right in front of it; HorseRider_Anchor follows
RiderPath along that trail.
"""
import math
import os
import sys

import bpy  # must come first: the bpy module provides bmesh and mathutils
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector, noise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLEND_PATH = os.path.join(ROOT, "shahnameh_landscape.blend")
IMAGE_PATH = os.path.join(ROOT, "assets", "image.png")
HORSE_PATH = os.path.join(ROOT, "assets", "Horse.glb")
HDRI_PATH = os.path.join(ROOT, "assets", "kloofendal_48d_partly_cloudy_4k.exr")
RENDER_DIR = os.path.join(ROOT, "renders")
PREVIEW = "--preview" in sys.argv
PAINTERLY = "--painterly" in sys.argv
KUWAHARA_SIZE = 7.0      # brush size in pixels at full resolution

RNG = np.random.default_rng(7)
FPS = 24
HORSE_SCALE = 0.01       # Horse.glb is in centimetres; this makes it about 1.8 m to the ears
HORSE_CYCLE = 1.5        # seconds per gallop stride in Horse.glb
SADDLE_POS = (0.0, 0.15, 1.38)   # lowest point of the standing horse's back, relative to HorseRider_Anchor
SCABBARD_SIDE = -1       # -1 hangs the scabbard on the horse's right, the side the cameras pass; 1 on its left
FRAME_END = 480          # ride duration; path is ~90 m, so ~4.5 m/s (trot)
ORBIT_END = 200          # frame at which Camera_Orbit arrives in front of the rider
TRAIL_X = (-45.0, 45.0)  # extent of the rideable path
TRAIL_HALF_WIDTH = 2.3   # kept free of rocks and trees
HAZE_COLOR = (0.70, 0.78, 0.88)
HAZE_TINT = (0.56, 0.66, 0.82)
SUN_HEADING = math.atan2(0.25, -0.75)  # compass direction of the sun, as an angle from +X about Z
HDRI_SUN_U = 0.5995      # where the sun sits across the HDRI's width (0-1); it is 48 degrees up
HDRI_STRENGTH = 1.0


# ----------------------------------------------------------------- noise ---
def _grad(ix, iy, seed):
    h = (ix * 374761393 + iy * 668265263 + seed * 982451653) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    a = h.astype(np.float64) * (2 * np.pi / 4294967296.0)
    return np.cos(a), np.sin(a)


def perlin(x, y, seed=0):
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)

    def corner(ox, oy):
        gx, gy = _grad(ix + ox, iy + oy, seed)
        return gx * (fx - ox) + gy * (fy - oy)

    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * u
    b = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * u
    return (a + (b - a) * v) * 1.41


def fbm(x, y, octaves=4, seed=0):
    total, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * perlin(x * freq, y * freq, seed + o * 17)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


def ss(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------- terrain ---
def trail_y(x):
    return 0.1 * x + 1.5 * np.sin(x / 13.0)


def trail_z(x):
    xc = np.clip(x, -80, 80)
    return 0.03 * xc + 0.3 * np.sin(xc / 20.0)


def gorge_y(x):
    return 150 + 0.5 * np.clip(x, -120, 150)


def crag_mask(x, y):
    e = np.sqrt(((x - 100) / 70) ** 2 + ((y - 140) / 110) ** 2)
    e = e + 0.22 * fbm(x / 60, y / 60, 3, seed=11)
    return e, ss((1 - e) * 2.2)


def border_blend(x, y):
    return np.maximum(ss((np.abs(x) - 330) / 60), ss((y - 430) / 60))


def height(x, y):
    """Ground height. Exact on the trail, rougher away from it."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = y - trail_y(x)           # signed distance beyond the trail
    u = y - gorge_y(x)           # signed distance beyond the gorge floor
    zt = trail_z(x)

    t = np.clip((d - 3) / (gorge_y(x) - trail_y(x) - 3), 0, 1)
    near = zt - (zt + 58) * (1 - (1 - t) ** 1.3)          # slope into gorge
    far = -58 + 50 * ss(u / 40) - 52 * ss((u - 70) / 230)  # far wall, plateau
    b = np.maximum(-d - 3, 0)
    back = zt + 0.12 * b + 0.004 * b * b                   # uphill behind
    z = np.where(d <= 3, np.where(d < -3, back, zt), np.where(u < 0, near, far))

    e, m = crag_mask(x, y)
    top = 16 + 24 * np.clip(1 - e, 0, 1) + 9 * fbm(x / 35, y / 35, 3, seed=23)
    z = z + (np.maximum(top, z) - z) * m

    ad = np.abs(d)
    keep = ss((np.abs(x) - 55) / 15)  # trail flattening fades past its ends

    def rough(inner, width):
        return 1 - (1 - ss((ad - inner) / width)) * (1 - keep)

    z = z + 5.0 * fbm(x / 90, y / 90, 4, seed=1) * rough(3.0, 30.0)
    z = z + 0.7 * fbm(x / 11, y / 11, 3, seed=2) * rough(2.6, 5.0)
    z = z + 0.10 * fbm(x / 2.2, y / 2.2, 2, seed=3) * rough(2.4, 1.2)

    w = border_blend(x, y)
    return z + (-61 - z) * w


def slope_nz(x, y, h=0.75):
    gx = (height(x + h, y) - height(x - h, y)) / (2 * h)
    gy = (height(x, y + h) - height(x, y - h)) / (2 * h)
    return 1 / np.sqrt(1 + gx * gx + gy * gy)


# ---------------------------------------------------------- mesh helpers ---
def mesh_from_arrays(name, co, faces):
    """co: (n,3) float, faces: (m,k) int with constant k."""
    co = np.ascontiguousarray(co, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    k = faces.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", co.ravel())
    me.loops.add(faces.size)
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32) * k)
    try:
        me.polygons.foreach_set("loop_total", np.full(len(faces), k, dtype=np.int32))
    except Exception:
        pass
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.update(calc_edges=True)
    me.validate()
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    return me


def set_colors(me, rgb, name="Col"):
    rgba = np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1).astype(np.float32)
    attr = me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", rgba.ravel())


def grid_faces(nx, ny):
    i = np.arange(nx - 1)[None, :] + np.arange(ny - 1)[:, None] * nx
    return np.stack([i, i + 1, i + 1 + nx, i + nx], axis=-1).reshape(-1, 4)


def new_collection(name):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def add_object(name, data, collection, location=(0, 0, 0)):
    ob = bpy.data.objects.new(name, data)
    ob.location = location
    collection.objects.link(ob)
    return ob


def lerp(a, b, t):
    return a + (b - a) * t


def mix_rgb(a, b, t):
    return np.asarray(a)[None, :] * (1 - t[:, None]) + np.asarray(b)[None, :] * t[:, None]


def mix_cols(a, b, t):
    return a * (1 - t[:, None]) + b * t[:, None]


# ------------------------------------------------------------- materials ---
def haze_group():
    ng = bpy.data.node_groups.new("AerialHaze", "ShaderNodeTree")
    ng.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
    ng.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    n = ng.nodes
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    cam = n.new("ShaderNodeCameraData")
    mul = n.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = -1.0 / 3200.0
    ex = n.new("ShaderNodeMath"); ex.operation = "EXPONENT"
    inv = n.new("ShaderNodeMath"); inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    cap = n.new("ShaderNodeMath"); cap.operation = "MULTIPLY"
    cap.inputs[1].default_value = 0.93
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*HAZE_TINT, 1)
    em.inputs["Strength"].default_value = 0.7
    mix = n.new("ShaderNodeMixShader")
    l = ng.links.new
    l(cam.outputs["View Z Depth"], mul.inputs[0])
    l(mul.outputs[0], ex.inputs[0])
    l(ex.outputs[0], inv.inputs[1])
    l(inv.outputs[0], cap.inputs[0])
    l(cap.outputs[0], mix.inputs[0])
    l(gin.outputs[0], mix.inputs[1])
    l(em.outputs[0], mix.inputs[2])
    l(mix.outputs[0], gout.inputs[0])
    return ng


def new_material(name):
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    mat.node_tree.nodes.clear()
    return mat, mat.node_tree.nodes, mat.node_tree.links.new


def finish(mat, shader_socket, haze):
    n, l = mat.node_tree.nodes, mat.node_tree.links.new
    out = n.new("ShaderNodeOutputMaterial")
    g = n.new("ShaderNodeGroup")
    g.node_tree = haze
    l(shader_socket, g.inputs[0])
    l(g.outputs[0], out.inputs["Surface"])
    return mat


def bump_from_noise(n, l, coord_socket, scale, strength, distance):
    tex = n.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 8
    tex.inputs["Roughness"].default_value = 0.65
    l(coord_socket, tex.inputs["Vector"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    l(tex.outputs["Fac"], bump.inputs["Height"])
    return tex, bump


def terrain_material(haze):
    mat, n, l = new_material("Terrain")
    geo = n.new("ShaderNodeNewGeometry")
    attr = n.new("ShaderNodeAttribute"); attr.attribute_name = "Col"
    tex, bump = bump_from_noise(n, l, geo.outputs["Position"], 1.6, 0.8, 0.25)
    _, coarse = bump_from_noise(n, l, geo.outputs["Position"], 0.12, 0.9, 2.5)
    l(coarse.outputs["Normal"], bump.inputs["Normal"])
    vary = n.new("ShaderNodeMixRGB"); vary.blend_type = "MULTIPLY"
    vary.inputs["Fac"].default_value = 0.55
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.3
    ramp.color_ramp.elements[0].color = (0.55, 0.55, 0.55, 1)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = (1.25, 1.25, 1.25, 1)
    l(tex.outputs["Fac"], ramp.inputs["Fac"])
    l(attr.outputs["Color"], vary.inputs["Color1"])
    l(ramp.outputs["Color"], vary.inputs["Color2"])
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.95
    l(vary.outputs["Color"], bsdf.inputs["Base Color"])
    l(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return finish(mat, bsdf.outputs[0], haze)


def rock_material(haze):
    mat, n, l = new_material("Limestone")
    geo = n.new("ShaderNodeNewGeometry")
    tex, bump = bump_from_noise(n, l, geo.outputs["Position"], 6.0, 0.9, 0.08)
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.3
    ramp.color_ramp.elements[0].color = (0.24, 0.18, 0.12, 1)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.50, 0.42, 0.31, 1)
    l(tex.outputs["Fac"], ramp.inputs["Fac"])
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.9
    l(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    l(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return finish(mat, bsdf.outputs[0], haze)


def foliage_material(haze):
    mat, n, l = new_material("OakFoliage")
    geo = n.new("ShaderNodeNewGeometry")
    patch = n.new("ShaderNodeTexNoise")
    patch.inputs["Scale"].default_value = 0.09
    l(geo.outputs["Position"], patch.inputs["Vector"])
    clump = n.new("ShaderNodeTexNoise")
    clump.inputs["Scale"].default_value = 2.2
    clump.inputs["Detail"].default_value = 6
    l(geo.outputs["Position"], clump.inputs["Vector"])
    tone = n.new("ShaderNodeValToRGB")
    tone.color_ramp.elements[0].position = 0.35
    tone.color_ramp.elements[0].color = (0.11, 0.19, 0.03, 1)
    tone.color_ramp.elements[1].position = 0.65
    tone.color_ramp.elements[1].color = (0.30, 0.40, 0.07, 1)
    l(patch.outputs["Fac"], tone.inputs["Fac"])
    shade = n.new("ShaderNodeValToRGB")
    shade.color_ramp.elements[0].position = 0.35
    shade.color_ramp.elements[0].color = (0.35, 0.35, 0.35, 1)
    shade.color_ramp.elements[1].position = 0.7
    shade.color_ramp.elements[1].color = (1.15, 1.15, 1.15, 1)
    l(clump.outputs["Fac"], shade.inputs["Fac"])
    mul = n.new("ShaderNodeMixRGB"); mul.blend_type = "MULTIPLY"
    mul.inputs["Fac"].default_value = 1.0
    l(tone.outputs["Color"], mul.inputs["Color1"])
    l(shade.outputs["Color"], mul.inputs["Color2"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = 0.35
    l(clump.outputs["Fac"], bump.inputs["Height"])
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.7
    l(mul.outputs["Color"], bsdf.inputs["Base Color"])
    l(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return finish(mat, bsdf.outputs[0], haze)


def leaf_material():
    mat, n, l = new_material("OakLeaf")
    diff = n.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (0.05, 0.10, 0.02, 1)
    trans = n.new("ShaderNodeBsdfTranslucent")
    trans.inputs["Color"].default_value = (0.26, 0.40, 0.06, 1)
    mix = n.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.35
    l(diff.outputs[0], mix.inputs[1])
    l(trans.outputs[0], mix.inputs[2])
    out = n.new("ShaderNodeOutputMaterial")
    l(mix.outputs[0], out.inputs["Surface"])
    return mat


def flat_material(name, color, haze=None, roughness=0.9):
    mat, n, l = new_material(name)
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    if haze:
        return finish(mat, bsdf.outputs[0], haze)
    out = n.new("ShaderNodeOutputMaterial")
    l(bsdf.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = (*color, 1)
    return mat


# ----------------------------------------------------------------- build ---
def build_near_terrain(col, mat):
    xs = np.concatenate([np.arange(-400, -50, 3.0), np.arange(-50, 50, 0.4),
                         np.arange(50, 180, 1.5), np.arange(180, 400.1, 3.0)])
    ys = np.concatenate([np.arange(-150, -26, 3.0), np.arange(-26, 30, 0.4),
                         np.arange(30, 260, 1.5), np.arange(260, 490.1, 2.0)])
    X, Y = np.meshgrid(xs, ys)
    Z = height(X, Y)

    # break steep faces into ledges so cliffs read as rock
    gy, gx = np.gradient(Z, ys, xs)
    steep = ss((1 - 1 / np.sqrt(1 + gx * gx + gy * gy) - 0.22) / 0.3)
    glen = np.sqrt(gx * gx + gy * gy) + 1e-6
    buttress = np.abs(fbm(X / 16, Y / 16, 4, seed=31)) * 2 - 0.6
    strata_push = fbm(Z / 3.5, (X + Y) / 40, 3, seed=33)
    cracks = np.abs(fbm(X / 5, Y / 5 + Z / 5, 3, seed=35)) * 2 - 0.6
    push = steep * (buttress * 5.0 + cracks * 1.6 + strata_push * 2.2)
    Xd = X - gx / glen * push   # downhill direction = out of the rock face
    Yd = Y - gy / glen * push

    nz = (1 / np.sqrt(1 + gx * gx + gy * gy)).ravel()
    x, y, z = X.ravel(), Y.ravel(), Z.ravel()
    d = y - trail_y(x)
    u = y - gorge_y(x)

    dirt, pale = (0.25, 0.17, 0.10), (0.38, 0.28, 0.17)
    green, olive = (0.13, 0.19, 0.05), (0.22, 0.22, 0.11)
    rock_dark, rock_light = (0.23, 0.15, 0.09), (0.50, 0.37, 0.24)

    veg = fbm(x / 28, y / 28, 3, seed=41) * 0.5 + 0.5
    speck = fbm(x / 3, y / 3, 2, seed=43) * 0.5 + 0.5
    c = mix_rgb(dirt, pale, speck)
    g = ss((veg - 0.3) / 0.3) * ss((d - 4) / 8)
    c = mix_cols(c, mix_rgb(green, olive, ss(u / 60)), g * np.where(u > 0, 0.7, 0.9))
    c = mix_cols(c, mix_rgb(green, olive, speck), ss((-d - 25) / 30) * 0.6 * veg)
    rockiness = ss((0.82 - nz) / 0.12)
    strata = ss(fbm(z / 4, (x + y) / 30, 4, seed=47) * 1.2 + 0.5)
    relief = ss((buttress.ravel() + 0.3 * cracks.ravel()) * 1.3 + 0.55)   # recesses go dark
    c = mix_cols(c, mix_rgb(rock_dark, rock_light, strata * 0.55 + relief * 0.45), rockiness)
    on_trail = (1 - ss((np.abs(d) - 2.0) / 1.6)) * (1 - ss((np.abs(x) - 55) / 15))
    c = mix_cols(c, mix_rgb(pale, (0.46, 0.36, 0.24), speck), on_trail * 0.85)
    c = mix_cols(c, np.tile(np.array([[0.30, 0.28, 0.18]]), (len(x), 1)), border_blend(x, y))

    me = mesh_from_arrays("Terrain", np.stack([Xd.ravel(), Yd.ravel(), z], axis=1),
                          grid_faces(len(xs), len(ys)))
    set_colors(me, c)
    me.materials.append(mat)
    return add_object("Terrain", me, col)


def build_far_terrain(col, mat):
    xs = np.arange(-4500, 4500.1, 40.0)
    ys = np.arange(-800, 9000.1, 40.0)
    X, Y = np.meshgrid(xs, ys)
    x, y = X.ravel(), Y.ravel()
    dx = np.maximum(np.abs(x) - 400, 0)
    dy = np.maximum(np.maximum(y - 490, -150 - y), 0)
    mask = ss(np.hypot(dx, dy) / 250)

    hills = 35 * np.abs(fbm(x / 900, y / 900, 4, seed=51)) + 12 * fbm(x / 250, y / 250, 3, seed=52)
    r = np.sqrt(((x - 330) / 750) ** 2 + ((y - 3700) / 620) ** 2)
    peak = 400 / (1 + r * r) ** 1.3
    r2 = np.sqrt(((x + 2100) / 1700) ** 2 + ((y - 3300) / 500) ** 2)
    ridge = 170 / (1 + r2 * r2) ** 1.2
    r3 = np.sqrt(((x - 2600) / 1500) ** 2 + ((y - 5200) / 700) ** 2)
    ridge = ridge + 230 / (1 + r3 * r3) ** 1.2
    mtn = peak + ridge
    mtn = mtn * (1 + 0.18 * fbm(x / 400, y / 400, 4, seed=53))
    z = -62 + mask * (hills + mtn)

    plain, field = (0.31, 0.29, 0.18), (0.20, 0.23, 0.11)
    stone = (0.30, 0.26, 0.21)
    patch = ss((fbm(x / 500, y / 500, 3, seed=55) + 0.1) / 0.3)
    c = mix_rgb(plain, field, patch)
    c = mix_cols(c, np.tile(np.array([stone]), (len(x), 1)), ss(mtn / 120))

    me = mesh_from_arrays("FarTerrain", np.stack([x, y, z], axis=1), grid_faces(len(xs), len(ys)))
    set_colors(me, c)
    me.materials.append(mat)
    return add_object("FarTerrain", me, col)


def rock_mesh(name, seed, mat):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    off = Vector((seed * 13.1, seed * 7.7, seed * 3.3))
    sx, sy, sz = 1.0, RNG.uniform(0.65, 0.95), RNG.uniform(0.45, 0.75)
    for v in bm.verts:
        p = v.co.copy()
        k = 1 + 0.38 * noise.noise(p * 1.1 + off) + 0.12 * noise.noise(p * 3.5 + off)
        v.co = Vector((p.x * sx * k, p.y * sy * k, max(p.z * sz * k, -0.3)))
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def build_rocks(col, mat, cam_xy):
    meshes = [rock_mesh(f"Rock_{i}", i + 1, mat) for i in range(6)]
    placed = []

    def scatter(count, xr, dr, size, off_trail=True):
        x = RNG.uniform(*xr, count)
        d = RNG.uniform(*dr, count)
        s = RNG.uniform(0, 1, count) ** 2.2 * (size[1] - size[0]) + size[0]
        for xi, di, si in zip(x, d, s):
            if off_trail and abs(di) < TRAIL_HALF_WIDTH + si * 0.9:
                continue
            placed.append((xi, trail_y(xi) + di, si))

    scatter(520, (-55, 55), (-14, 9), (0.07, 0.55))       # trailside rubble
    scatter(60, (cam_xy[0] + 3, cam_xy[0] + 16), (-10, -2.6), (0.35, 1.2))  # boulder pile, right
    scatter(40, (-60, 60), (-40, -14), (0.4, 1.6))        # uphill
    scatter(110, (-120, 140), (8, 110), (0.5, 2.4))       # slope outcrops

    for i, (x, y, s) in enumerate(placed):
        if math.hypot(x - cam_xy[0], y - cam_xy[1]) < 1.5 + s:
            continue
        ob = add_object(f"Rock.{i:03d}", meshes[i % len(meshes)], col)
        ob.location = (x, y, float(height(x, y)) - 0.15 * s)
        ob.scale = (s, s, s)
        ob.rotation_euler = (RNG.uniform(-0.25, 0.25), RNG.uniform(-0.25, 0.25),
                             RNG.uniform(0, math.tau))


def leaf_arrays(pos, normal_bias, length, rng):
    """Six-sided leaf blades at pos (n,3). Returns verts (n*6,3), faces (n,6)."""
    n = len(pos)
    axis = rng.normal(0, 1, (n, 3)) + normal_bias
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    side = np.cross(axis, rng.normal(0, 1, (n, 3)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    ln = length[:, None]
    w = ln * rng.uniform(0.22, 0.32, n)[:, None]
    pts = [pos,
           pos + axis * ln * 0.3 + side * w, pos + axis * ln * 0.7 + side * w * 0.8,
           pos + axis * ln,
           pos + axis * ln * 0.7 - side * w * 0.8, pos + axis * ln * 0.3 - side * w]
    return np.stack(pts, axis=1).reshape(-1, 3), np.arange(n * 6).reshape(n, 6)


def tree_mesh(name, seed, tall, crown, mats, shrub=False):
    """mats: (bark, foliage core, leaves)."""
    rng = np.random.default_rng(100 + seed)
    bm = bmesh.new()
    trunk_h = 0.0 if shrub else tall * 0.4
    if not shrub:
        bmesh.ops.create_cone(bm, cap_ends=False, segments=8, radius1=0.16 + 0.03 * tall,
                              radius2=0.09, depth=trunk_h + 1.0,
                              matrix=Matrix.Translation((0, 0, (trunk_h + 1.0) / 2 - 0.4)))
    off = Vector((seed * 5.3, seed * 9.1, seed * 2.7))
    leaf_pos, leaf_nrm = [], []
    for i in range(5 if shrub else 10):
        a = rng.uniform(0, math.tau)
        rad = 0 if i == 0 else rng.uniform(0.35, 0.8) * crown
        r = crown * rng.uniform(0.45, 0.7)
        top = max(tall - trunk_h - r, 0.1)
        centre = Vector((math.cos(a) * rad, math.sin(a) * rad,
                         trunk_h + r * 0.5 + rng.uniform(0, top) * 0.8))
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in ret["verts"]:
            p = v.co.copy()
            k = r * 0.8 * (1 + 0.25 * noise.noise(p * 1.6 + off))
            v.co = centre + Vector((p.x * k, p.y * k, p.z * k * 0.72))
            for f in v.link_faces:
                f.material_index = 1
                f.smooth = True
        m = 260 if shrub else 420
        dirs = rng.normal(0, 1, (m, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs[dirs[:, 2] > -0.55]
        shell = r * rng.uniform(0.7, 1.12, (len(dirs), 1))
        leaf_pos.append(np.array(centre) + dirs * shell * [1, 1, 0.72])
        leaf_nrm.append(dirs)
    pos, nrm = np.concatenate(leaf_pos), np.concatenate(leaf_nrm)
    co, faces = leaf_arrays(pos, nrm * 0.8, rng.uniform(0.28, 0.5, len(pos)), rng)
    verts = [bm.verts.new(c) for c in co]
    for f in faces:
        face = bm.faces.new([verts[i] for i in f])
        face.material_index = 2
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    return me


def tuft_mesh(name, seed, mat):
    """Clump of dry grass blades."""
    rng = np.random.default_rng(300 + seed)
    n = 70
    base = rng.normal(0, 0.12, (n, 3)) * [1, 1, 0]
    lean = rng.normal(0, 0.45, (n, 3)); lean[:, 2] = 1.0
    lean /= np.linalg.norm(lean, axis=1, keepdims=True)
    side = np.cross(lean, rng.normal(0, 1, (n, 3)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    h = rng.uniform(0.25, 0.6, n)[:, None]
    tri = np.stack([base - side * 0.02, base + side * 0.02, base + lean * h], axis=1)
    me = mesh_from_arrays(name, tri.reshape(-1, 3), np.arange(n * 3).reshape(n, 3))
    me.materials.append(mat)
    return me


def build_tufts(col, mat):
    meshes = [tuft_mesh(f"GrassTuft_{i}", i, mat) for i in range(4)]
    n = 650
    x = RNG.uniform(-60, 60, n)
    d = RNG.uniform(-38, 10, n)
    keep = np.abs(d) > TRAIL_HALF_WIDTH + 0.3
    keep &= fbm(x / 9, d / 9, 2, seed=81) > -0.15       # grow in patches
    for i, (xi, di) in enumerate(zip(x[keep], d[keep])):
        yi = float(trail_y(xi)) + di
        ob = add_object(f"Tuft.{i:03d}", meshes[i % 4], col)
        ob.location = (xi, yi, float(height(xi, yi)) - 0.03)
        s = RNG.uniform(0.45, 1.1)
        ob.scale = (s, s, s)
        ob.rotation_euler = (0, 0, RNG.uniform(0, math.tau))


def tree_sites(cam_xy):
    """Returns (x, y, scale) for accepted sites, one per hashed cell."""
    n = 90000
    x = RNG.uniform(-390, 390, n)
    y = RNG.uniform(-140, 480, n)
    d = y - trail_y(x)
    u = y - gorge_y(x)
    veg = fbm(x / 40, y / 40, 3, seed=61) * 0.5 + 0.5
    _, crag = crag_mask(x, y)
    p = np.where(u < 0, 0.35 + 0.6 * veg, 0.12 + 0.3 * veg)
    p = np.where(d < -5, 0.05 + 0.3 * veg, p)
    p = p * (1 - 0.5 * crag) * (1 - 0.7 * border_blend(x, y))
    ok = RNG.uniform(0, 1, n) < p
    ok &= slope_nz(x, y) > 0.72
    ok &= ~((d > -5.5) & (d < 8) & (np.abs(x) < 70))    # trail clearance; keeps the valley view open
    ok &= ~((d > -24) & (d < -3) & (np.abs(x) < 55))     # open ground camera-side
    x, y = x[ok], y[ok]
    dist = np.hypot(x - cam_xy[0], y - cam_xy[1])
    cell = np.where(dist < 110, 5.0, 6.5)
    key = np.floor(x / cell).astype(np.int64) * 100003 + np.floor(y / cell).astype(np.int64)
    _, first = np.unique(key, return_index=True)
    x, y, dist = x[first], y[first], dist[first]
    return x, y, RNG.uniform(0.75, 1.35, len(x)), dist


def build_trees(col, bark, core, foliage, cam_xy):
    mats = (bark, core, foliage)
    variants = [tree_mesh(f"Oak_{i}", i, tall, crown, mats)
                for i, (tall, crown) in enumerate([(4.0, 1.7), (4.8, 2.0), (5.6, 2.2), (4.4, 2.2), (6.0, 2.1)])]
    variants += [tree_mesh(f"Shrub_{i}", 20 + i, tall, crown, mats, shrub=True)
                 for i, (tall, crown) in enumerate([(1.5, 1.0), (2.0, 1.3)])]
    x, y, s, dist = tree_sites(cam_xy)
    near = dist < 110
    for i, (xi, yi, si) in enumerate(zip(x[near], y[near], s[near])):
        ob = add_object(f"Tree.{i:04d}", variants[int(RNG.integers(len(variants)))], col)
        ob.location = (xi, yi, float(height(xi, yi)) - 0.3)
        ob.scale = (si, si, si * RNG.uniform(0.9, 1.1))  # 0.75-1.35
        ob.rotation_euler = (0, 0, RNG.uniform(0, math.tau))

    # everything farther away is merged into one low-poly canopy mesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    base = np.array([v.co[:] for v in bm.verts])
    tris = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    fx, fy, fs = x[~near], y[~near], s[~near]
    blobs = 4
    n = len(fx) * blobs
    cx = np.repeat(fx, blobs) + RNG.normal(0, 1.2, n) * np.repeat(fs, blobs)
    cy = np.repeat(fy, blobs) + RNG.normal(0, 1.2, n) * np.repeat(fs, blobs)
    r = RNG.uniform(1.2, 2.0, n) * np.repeat(fs, blobs)
    cz = height(cx, cy) + RNG.uniform(1.5, 3.6, n) * np.repeat(fs, blobs)
    jitter = 1 + RNG.normal(0, 0.12, (n, len(base), 1))
    co = base[None] * jitter * r[:, None, None] * np.array([1, 1, 0.75])
    co = co + np.stack([cx, cy, cz], axis=1)[:, None, :]
    faces = tris[None] + (np.arange(n) * len(base))[:, None, None]
    me = mesh_from_arrays("DistantTrees", co.reshape(-1, 3), faces.reshape(-1, 3))
    me.materials.append(foliage)
    add_object("DistantTrees", me, col)
    return int(near.sum()), len(fx)


def build_foreground_oak(col, bark, leaf, cam_loc, cam_rot, tan_h, tan_v):
    """Overhanging oak that frames the top-left of the photo."""
    def unproject(fx, fy, depth):
        v = Vector(((fx - 0.5) * 2 * tan_h * depth, (0.5 - fy) * 2 * tan_v * depth, -depth))
        return cam_loc + cam_rot @ v

    edge_x = [-0.15, 0.0, 0.08, 0.25, 0.40, 0.50, 0.57, 0.62]
    edge_y = [0.72, 0.66, 0.60, 0.48, 0.42, 0.36, 0.30, 0.0]
    clusters = []
    while len(clusters) < 85:
        fx, fy = RNG.uniform(-0.15, 0.6), RNG.uniform(-0.25, 0.72)
        if fy > np.interp(fx, edge_x, edge_y) - 0.04:
            continue
        if perlin(np.float64(fx * 7), np.float64(fy * 7), seed=71) > 0.25:
            continue  # leave sky gaps
        clusters.append((fx, fy, RNG.uniform(3.2, 6.5)))

    centres = np.array([unproject(*c)[:] for c in clusters])
    fork = unproject(-0.28, 0.2, 4.2)
    # crown above the frame so the tree also reads as a tree from other cameras
    crown = np.array(fork) + RNG.normal(0, 1, (45, 3)) * [1.7, 1.7, 0.9] + [0.3, 0.5, 2.6]
    per = 230
    allc = np.concatenate([centres, crown])
    pos = np.repeat(allc, per, axis=0) + RNG.normal(0, 1, (len(allc) * per, 3)) * [0.26, 0.26, 0.2]
    co, faces = leaf_arrays(pos, np.array([0, 0, -0.6]), RNG.uniform(0.07, 0.12, len(pos)), RNG)
    me = mesh_from_arrays("ForegroundOak_Leaves", co, faces)
    me.polygons.foreach_set("use_smooth", np.zeros(len(faces), dtype=bool))
    me.materials.append(leaf)
    add_object("ForegroundOak_Leaves", me, col)

    # trunk stands just outside the left edge of frame; limbs reach the clusters
    base = Vector((fork.x - 0.35, fork.y - 0.25, 0))
    base.z = float(height(base.x, base.y)) - 0.3
    cu = bpy.data.curves.new("ForegroundOak_Wood", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = 3
    cu.use_fill_caps = True

    def spline(points, r0, r1):
        sp = cu.splines.new("BEZIER")
        sp.bezier_points.add(len(points) - 1)
        for i, (bp, p) in enumerate(zip(sp.bezier_points, points)):
            bp.co = p
            bp.handle_left_type = bp.handle_right_type = "AUTO"
            bp.radius = lerp(r0, r1, i / max(len(points) - 1, 1))

    mid = base.lerp(fork, 0.5) + Vector((0.12, -0.1, 0))
    spline([base, mid, fork], 0.24, 0.15)
    order = np.argsort([c[1] for c in clusters])
    for limb in np.array_split(order, 6):
        limb = sorted(limb, key=lambda i: clusters[i][0])
        pts = [fork] + [Vector(centres[i]) for i in limb[::2]]
        spline(pts, 0.11, 0.012)
        for i in limb[1::2]:
            j = min(limb[::2], key=lambda k: np.linalg.norm(centres[k] - centres[i]))
            spline([Vector(centres[j]), Vector(centres[i])], 0.02, 0.008)
    for i in range(0, len(crown), 3):
        spline([fork, fork.lerp(Vector(crown[i]), 0.5) + Vector((0, 0, 0.3)), Vector(crown[i])], 0.1, 0.012)
    cu.materials.append(bark)
    add_object("ForegroundOak_Wood", cu, col)


# ---------------------------------------------------------- rider & tack ---
# Everything here is modelled in the space of Rider_Mount: origin on the horse's
# back where the saddle sits, -Y forward, Z up, metres.
def spotted_material(name, stops, scale):
    """Flat colour broken into cells; stops are (distance from cell centre, colour)."""
    mat, n, l = new_material(name)
    coord = n.new("ShaderNodeTexCoord")
    vor = n.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = scale
    l(coord.outputs["Object"], vor.inputs["Vector"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    e = ramp.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for el, (pos, color) in zip(e, stops):
        el.position, el.color = pos, (*color, 1)
    l(vor.outputs["Distance"], ramp.inputs["Fac"])
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.9
    l(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    out = n.new("ShaderNodeOutputMaterial")
    l(bsdf.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = (*stops[-1][1], 1)
    return mat


def paint(made, slot):
    """Give the faces of a bmesh.ops primitive a material slot."""
    for f in {f for v in made["verts"] for f in v.link_faces}:
        f.material_index = slot


def loft(bm, rings, slot, closed=True):
    """Skin a row of rings (closed loops, capped) or of open rows (a sheet)."""
    vr = [[bm.verts.new(p) for p in ring] for ring in rings]
    k = len(vr[0])
    faces = []
    for a, b in zip(vr, vr[1:]):
        for i in range(k if closed else k - 1):
            j = (i + 1) % k
            faces.append(bm.faces.new((a[i], a[j], b[j], b[i])))
    if closed:
        faces += [bm.faces.new(vr[0][::-1]), bm.faces.new(vr[-1])]
    for f in faces:
        f.material_index = slot


def limb(bm, pts, radii, slot, sides=6):
    """Tapered tube through pts."""
    pts = [Vector(p) for p in pts]
    rings = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        q = d.to_track_quat("Z", "Y")
        rings.append([p + q @ Vector((r * math.cos(a), r * math.sin(a), 0))
                      for a in np.linspace(0, 2 * math.pi, sides, endpoint=False)])
    loft(bm, rings, slot)


def ball(bm, center, radius, slot, squash=(1, 1, 1), subdivisions=2):
    m = Matrix.Translation(center) @ Matrix.Diagonal((*squash, 1))
    paint(bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius, matrix=m), slot)


def cone(bm, base, tip, r_base, r_tip, slot, sides=8):
    base, tip = Vector(base), Vector(tip)
    m = Matrix.Translation((base + tip) / 2) @ (tip - base).to_track_quat("Z", "Y").to_matrix().to_4x4()
    paint(bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=r_base, radius2=r_tip,
                                depth=(tip - base).length, matrix=m), slot)


def finish_mesh(bm, name, mats, col, parent):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = add_object(name, me, col)
    ob.parent = parent
    return ob


def loop_action(action):
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    fc.modifiers.new("CYCLES")


def build_mount(col, anchor, horse):
    """Empty that rides the horse's back: it follows the rise, fall and pitch of the gallop."""
    kb = horse.data.shape_keys.key_blocks
    n = len(horse.data.vertices)

    def coords(k):
        a = np.empty(n * 3, dtype=np.float32)
        k.data.foreach_get("co", a)
        return a.reshape(n, 3).astype(float) * HORSE_SCALE

    rest = coords(kb[0])
    pos = np.array(SADDLE_POS)
    back = (np.abs(rest[:, 1] - pos[1]) < 0.45) & (rest[:, 2] > pos[2] - 0.3)
    ref = rest[back]
    mount = add_object("Rider_Mount", None, col)
    mount.empty_display_size = 0.3
    mount.parent = anchor
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    # the gallop shows pose i at frame i * step and blends linearly in between;
    # fit the rigid motion of the back in each pose and key the mount to match
    poses = list(kb[1:])
    step = FPS * HORSE_CYCLE / len(poses)
    for i, k in enumerate(poses + poses[:1]):
        cur = coords(k)[back]
        cr, cc = ref.mean(0), cur.mean(0)
        u, _, vt = np.linalg.svd((ref - cr).T @ (cur - cc))
        flip = np.sign(np.linalg.det(vt.T @ u.T))
        rot = vt.T @ np.diag([1, 1, flip]) @ u.T
        mount.location = rot @ (pos - cr) + cc
        mount.rotation_euler = Matrix(rot.tolist()).to_euler()
        mount.keyframe_insert("location", frame=i * step)
        mount.keyframe_insert("rotation_euler", frame=i * step)
    loop_action(mount.animation_data.action)
    return mount


def barrel_arc(y, grow, bottom):
    """Cross-section of the horse's back and flanks at y, pushed out by `grow`."""
    lift = 0.3 * (y - 0.05) ** 2          # the back rises towards the withers and the croup
    half = [(0.0, grow), (0.11, grow - 0.005), (0.24 + 0.7 * grow, 0.7 * grow - 0.14),
            (0.29 + grow, -0.25), (0.295 + grow, bottom)]
    pts = [(-x, y, z + lift) for x, z in reversed(half[1:])] + [(x, y, z + lift) for x, z in half]
    return pts


def build_saddle(col, mount):
    bm = bmesh.new()
    TRIM, PANEL, SEAT, GOLD, TASSEL, GIRTH = range(6)
    # saddle cloth: an orange border with a patterned blue panel laid over it
    loft(bm, [barrel_arc(y, 0.02, -0.50) for y in np.linspace(-0.34, 0.52, 7)], TRIM, closed=False)
    loft(bm, [barrel_arc(y, 0.03, -0.44) for y in np.linspace(-0.28, 0.46, 7)], PANEL, closed=False)
    for sx in (-1, 1):
        for y in (-0.32, -0.11, 0.10, 0.31, 0.50):
            cone(bm, (sx * 0.315, y, -0.49), (sx * 0.32, y, -0.61), 0.008, 0.028, TASSEL, sides=5)
    # girth
    for y0, y1 in ((-0.13, -0.05),):
        ring0, ring1 = [], []
        for y, ring in ((y0, ring0), (y1, ring1)):
            top = barrel_arc(y, 0.036, -0.52)
            ring += top + [(0.22, y, -0.64), (0.0, y, -0.68), (-0.22, y, -0.64)]
        loft(bm, [ring0, ring1], GIRTH)
    # seat, rising to a pommel in front and a cantle behind
    rings = []
    for y, w, t in ((-0.27, 0.13, 0.19), (-0.19, 0.19, 0.09), (0.0, 0.22, 0.055),
                    (0.17, 0.22, 0.09), (0.29, 0.17, 0.20)):
        b = 0.04 + 0.3 * (y - 0.05) ** 2
        rings.append([(-w, y, b - 0.16), (-0.75 * w, y, b + 0.55 * t), (0, y, b + t),
                      (0.75 * w, y, b + 0.55 * t), (w, y, b - 0.16), (0.7 * w, y, b - 0.15),
                      (0, y, b - 0.02), (-0.7 * w, y, b - 0.15)])
    loft(bm, rings, SEAT)
    ball(bm, (0, -0.275, 0.265), 0.035, GOLD, subdivisions=1)
    mats = [flat_material("SaddleTrim", (0.80, 0.33, 0.05)),
            spotted_material("SaddlePanel", [(0.0, (0.85, 0.55, 0.10)), (0.22, (0.02, 0.05, 0.32))], 24),
            flat_material("SaddleSeat", (0.62, 0.07, 0.03), roughness=0.6),
            flat_material("Gold", (0.80, 0.52, 0.10), roughness=0.45),
            flat_material("Tassel", (0.65, 0.04, 0.03)),
            flat_material("Girth", (0.02, 0.04, 0.22))]
    return finish_mesh(bm, "Saddle", mats, col, mount)


def build_scabbard(col, mount):
    """A curved scabbard slung from the saddle behind the rider's leg, sword sheathed."""
    bm = bmesh.new()
    SHEATH, GOLD, GRIP = range(3)
    s = SCABBARD_SIDE
    line = [Vector((s * 0.385, 0.10, 0.04)), Vector((s * 0.39, 0.32, -0.12)),
            Vector((s * 0.39, 0.55, -0.25)), Vector((s * 0.385, 0.78, -0.33))]
    limb(bm, line, (0.036, 0.033, 0.028, 0.02), SHEATH)
    d = (line[0] - line[1]).normalized()                 # points out of the mouth
    limb(bm, (line[0] - d * 0.07, line[0] + d * 0.005), (0.042, 0.042), GOLD)          # locket
    mid = line[1].lerp(line[2], 0.5)
    back = (line[2] - line[1]).normalized()
    limb(bm, (mid - back * 0.025, mid + back * 0.025), (0.036, 0.035), GOLD)          # band
    limb(bm, (line[3] - (line[3] - line[2]).normalized() * 0.09, line[3] + (line[3] - line[2]).normalized() * 0.01),
         (0.027, 0.02), GOLD)                                                         # chape
    across = d.cross(Vector((1, 0, 0))).normalized()
    guard = line[0] + d * 0.02
    limb(bm, (guard - across * 0.09, guard + across * 0.09), (0.014, 0.014), GOLD)    # crossguard
    limb(bm, (guard, guard + d * 0.14), (0.02, 0.018), GRIP)
    ball(bm, guard + d * 0.16, 0.03, GOLD, subdivisions=1)
    # two straps up to the saddle
    for p in (line[0] - d * 0.04, mid):
        limb(bm, (p, Vector((s * 0.27, p.y - 0.06, p.z + 0.17))), (0.009, 0.009), GOLD, sides=4)
    mats = [flat_material("Scabbard", (0.02, 0.04, 0.22), roughness=0.6),
            flat_material("ScabbardGold", (0.80, 0.52, 0.10), roughness=0.45),
            flat_material("SwordGrip", (0.65, 0.04, 0.03), roughness=0.6)]
    return finish_mesh(bm, "Scabbard", mats, col, mount)


def build_rider(col, mount):
    """Seated rider after the reference painting: black hair and beard, dark tunic,
    red boots and a leopard skin over the shoulders, wearing the crown from crown.png."""
    bm = bmesh.new()
    TUNIC, SKIN, BEARD, GOLD, RED, PELT = range(6)

    def oval(y, z, w, d, k=8):
        return [(0.5 * w * math.cos(a), y + 0.5 * d * math.sin(a), z)
                for a in np.linspace(0, 2 * math.pi, k, endpoint=False)]

    # torso, leaning a little into the ride
    loft(bm, [oval(0.07, 0.07, 0.34, 0.27), oval(0.05, 0.30, 0.30, 0.21), oval(0.02, 0.52, 0.40, 0.24),
              oval(0.00, 0.65, 0.42, 0.20), oval(0.00, 0.70, 0.16, 0.14)], TUNIC)
    loft(bm, [oval(0.05, 0.27, 0.325, 0.235), oval(0.05, 0.34, 0.325, 0.235)], GOLD)   # sash
    loft(bm, [oval(-0.005, 0.69, 0.11, 0.11, 6), oval(-0.015, 0.78, 0.10, 0.10, 6)], SKIN)
    # head, beard, helmet
    head = Vector((0, -0.025, 0.865))
    ball(bm, head, 0.105, SKIN, squash=(0.9, 1.0, 1.1))
    cone(bm, head + Vector((0, -0.055, -0.03)), head + Vector((0, -0.10, -0.24)), 0.085, 0.015, BEARD, sides=6)
    ball(bm, head + Vector((0, 0.03, 0.005)), 0.107, BEARD, squash=(0.95, 1.0, 1.1))     # hair
    # crown after assets/crown.png: a plain gold band with round-tipped points
    cone(bm, head + Vector((0, 0, 0.035)), head + Vector((0, 0, 0.105)), 0.113, 0.126, GOLD, sides=16)
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        out = Vector((math.sin(a), -math.cos(a), 0))
        foot, tip = head + out * 0.106 + Vector((0, 0, 0.09)), head + out * 0.118 + Vector((0, 0, 0.175))
        limb(bm, (foot, tip), (0.024, 0.021), GOLD)
        ball(bm, tip, 0.023, GOLD, subdivisions=1)
    for sx in (-1, 1):
        # arms: hands held low in front, over the pommel
        shoulder, elbow, wrist = (Vector((sx * 0.22, 0.0, 0.61)), Vector((sx * 0.28, -0.08, 0.35)),
                                  Vector((sx * 0.10, -0.29, 0.29)))
        limb(bm, (shoulder, elbow, wrist), (0.065, 0.052, 0.04), TUNIC)
        limb(bm, (shoulder.lerp(elbow, 0.35), shoulder.lerp(elbow, 0.6)), (0.068, 0.064), GOLD)   # armband
        ball(bm, wrist + Vector((-sx * 0.02, -0.03, 0)), 0.045, SKIN, subdivisions=1)
        # legs: thigh along the saddle, shin down the horse's flank
        hip, knee, ankle = (Vector((sx * 0.12, 0.05, 0.11)), Vector((sx * 0.34, -0.26, -0.10)),
                            Vector((sx * 0.37, -0.16, -0.56)))
        limb(bm, (hip, knee, ankle), (0.10, 0.078, 0.055), TUNIC)
        limb(bm, (knee.lerp(ankle, 0.5), ankle), (0.068, 0.062), RED)                              # boot
        limb(bm, (ankle + Vector((0, 0.04, -0.01)), ankle + Vector((sx * 0.01, -0.22, -0.06))), (0.06, 0.035), RED)
    # leopard skin: over the shoulders, down the back, spread across the horse's croup
    rows = []
    for z, half_w, y, depth, wrap in ((0.71, 0.25, -0.01, 0.14, 125), (0.52, 0.28, 0.03, 0.20, 105),
                                      (0.28, 0.31, 0.10, 0.27, 95), (0.14, 0.35, 0.22, 0.36, 90),
                                      (0.11, 0.38, 0.32, 0.44, 85)):
        rows.append([(half_w * math.sin(a), y + depth * math.cos(a), z)
                     for a in np.radians(np.linspace(-wrap, wrap, 11))])
    loft(bm, rows, PELT, closed=False)
    mats = [flat_material("RiderTunic", (0.015, 0.02, 0.06)),
            flat_material("RiderSkin", (0.50, 0.29, 0.17)),
            flat_material("RiderBeard", (0.008, 0.008, 0.008)),
            flat_material("RiderGold", (0.80, 0.52, 0.10), roughness=0.45),
            flat_material("RiderRed", (0.65, 0.04, 0.03)),
            spotted_material("LeopardSkin", [(0.0, (0.45, 0.22, 0.05)), (0.13, (0.01, 0.008, 0.005)),
                                             (0.30, (0.78, 0.50, 0.17))], 15)]
    return finish_mesh(bm, "Rider", mats, col, mount)


def build_rider_rig(col):
    xs = np.linspace(TRAIL_X[0], TRAIL_X[1], 19)
    cu = bpy.data.curves.new("RiderPath", "CURVE")
    cu.dimensions = "3D"
    cu.twist_mode = "Z_UP"
    cu.use_path = True
    cu.path_duration = FRAME_END
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(xs) - 1)
    for bp, x in zip(sp.bezier_points, xs):
        y = float(trail_y(x))
        bp.co = (x, y, float(height(x, y)))
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    path = add_object("RiderPath", cu, col)

    anchor = add_object("HorseRider_Anchor", None, col)
    anchor.empty_display_type = "ARROWS"
    anchor.empty_display_size = 1.5
    con = anchor.constraints.new("FOLLOW_PATH")
    con.target = path
    con.use_fixed_location = True
    con.use_curve_follow = True
    con.forward_axis = "TRACK_NEGATIVE_Y"   # Blender convention: characters face -Y
    con.up_axis = "UP_Z"
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    con.offset_factor = 0.0
    con.keyframe_insert("offset_factor", frame=1)
    con.offset_factor = 1.0
    con.keyframe_insert("offset_factor", frame=FRAME_END)

    # the horse: a vertex-coloured mesh with a 1.5 s gallop stored as shape keys.
    # It is modelled in centimetres and, once imported, faces -Y with its feet at z=0.
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=HORSE_PATH)
    imported = [ob for ob in bpy.data.objects if ob not in before]
    horse = next(ob for ob in imported if ob.type == "MESH")
    for ob in imported:
        for c in ob.users_collection:
            c.objects.unlink(ob)
        col.objects.link(ob)
    horse.name = horse.data.name = "Horse"
    horse.parent = anchor
    horse.scale = (HORSE_SCALE,) * 3
    # repeat the gallop for the whole ride
    loop_action(horse.data.shape_keys.animation_data.action)

    mount = build_mount(col, anchor, horse)
    figures = [horse, build_saddle(col, mount), build_scabbard(col, mount), build_rider(col, mount)]

    target = add_object("HorseRider_CameraTarget", None, col, (0, 0, 1.5))
    target.empty_display_size = 0.3
    target.parent = anchor
    return anchor, figures, target


def build_orbit_camera(col, anchor, target):
    """Camera that swings from behind the rider, round the uphill side, to the front.

    The pivot rides on the anchor, so the move stays locked to the horse. The
    half-turn finishes at ORBIT_END, before the rider reaches the foreground oak;
    after that the camera leads from the front and slowly pushes in.
    """
    pivot = add_object("Orbit_Pivot", None, col)
    pivot.empty_display_type = "CIRCLE"
    pivot.empty_display_size = 0.6
    pivot.parent = anchor

    cam = bpy.data.cameras.new("Camera_Orbit")
    cam.lens = 35.0
    cam.clip_start, cam.clip_end = 0.1, 20000
    ob = add_object("Camera_Orbit", cam, col)
    ob.parent = pivot
    track = ob.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"

    bpy.context.preferences.edit.keyframe_new_interpolation_type = "BEZIER"
    # the horse faces -Y, so +Y is behind it; +180 degrees about Z passes its right
    # (uphill) side, which keeps the valley behind the rider in the side view
    for frame, angle in ((1, 0.0), (ORBIT_END, math.pi)):
        pivot.rotation_euler = (0, 0, angle)
        pivot.keyframe_insert("rotation_euler", index=2, frame=frame)
    # (distance from rider, height above the trail)
    for frame, (dist, up) in ((1, (7.5, 2.6)), (ORBIT_END, (6.5, 1.9)), (FRAME_END, (5.8, 1.7))):
        ob.location = (0, dist, up)
        ob.keyframe_insert("location", frame=frame)
    return ob


def check_camera_path(scene, cam_ob, target, hidden):
    """Ray-cast along the move: is the rider ever blocked, or the camera inside something?"""
    for ob in hidden:
        ob.hide_viewport = True
    blocked, tight, low = [], [], []
    for f in range(scene.frame_start, scene.frame_end + 1, 2):
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        c = cam_ob.matrix_world.translation.copy()
        t = target.matrix_world.translation.copy()
        to_t = t - c
        hit = scene.ray_cast(dg, c, to_t.normalized(), distance=to_t.length - 0.3)
        if hit[0]:
            blocked.append((f, hit[4].name))
        for a in range(8):
            d = Vector((math.cos(a * math.pi / 4), math.sin(a * math.pi / 4), 0))
            h = scene.ray_cast(dg, c, d, distance=0.8)
            if h[0]:
                tight.append((f, h[4].name))
                break
        down = scene.ray_cast(dg, c, Vector((0, 0, -1)), distance=50)
        if not down[0] or (c - down[1]).length < 0.9:
            low.append((f, round((c - down[1]).length, 2) if down[0] else None))
    for ob in hidden:
        ob.hide_viewport = False
    print(f"{cam_ob.name}: rider blocked at {blocked or 'no frames'}; "
          f"obstacle within 0.8 m at {tight or 'no frames'}; under 0.9 m above ground at {low or 'no frames'}")


def build_painterly_compositor(scene):
    """Render Layers -> anisotropic Kuwahara -> output. Mute the node for a plain render."""
    ng = bpy.data.node_groups.new("Painterly", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    layers = ng.nodes.new("CompositorNodeRLayers")
    layers.location = (-300, 0)
    kuw = ng.nodes.new("CompositorNodeKuwahara")
    kuw.name = kuw.label = "Painterly_Kuwahara"
    kuw.inputs["Type"].default_value = "Anisotropic"   # strokes follow the image's edges
    kuw.inputs["Size"].default_value = KUWAHARA_SIZE
    kuw.inputs["Uniformity"].default_value = 4
    kuw.inputs["Sharpness"].default_value = 0.7
    kuw.inputs["Eccentricity"].default_value = 1.2
    out = ng.nodes.new("NodeGroupOutput")
    out.location = (300, 0)
    ng.links.new(layers.outputs["Image"], kuw.inputs["Image"])
    ng.links.new(kuw.outputs["Image"], out.inputs[0])
    scene.compositing_node_group = ng
    scene.render.use_compositing = True
    return kuw


def build_world():
    """Light the scene with the HDRI alone: it supplies the sky, the clouds and the sun."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("KloofendalSky")
    scene.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    nt = world.node_tree
    nt.nodes.clear()
    n, l = nt.nodes, nt.links.new
    coord = n.new("ShaderNodeTexCoord")
    mapping = n.new("ShaderNodeMapping")
    # Turn the sky about Z so its sun lies on SUN_HEADING. The mapping rotates the
    # lookup direction, so the picture turns the opposite way.
    hdri_heading = (0.5 - HDRI_SUN_U) * 2 * math.pi
    mapping.inputs["Rotation"].default_value = (0, 0, hdri_heading - SUN_HEADING)
    l(coord.outputs["Generated"], mapping.inputs["Vector"])
    env = n.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(HDRI_PATH)
    l(mapping.outputs["Vector"], env.inputs["Vector"])
    bg = n.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = HDRI_STRENGTH
    # The HDRI's own ground and treeline would show past the edge of the terrain,
    # so fade to the haze colour from 5 degrees above the horizon downwards.
    sep = n.new("ShaderNodeSeparateXYZ")
    l(coord.outputs["Generated"], sep.inputs[0])
    fade = n.new("ShaderNodeMapRange")
    fade.interpolation_type = "SMOOTHSTEP"
    fade.inputs["From Min"].default_value = 0.0
    fade.inputs["From Max"].default_value = 0.09
    l(sep.outputs["Z"], fade.inputs["Value"])
    mix = n.new("ShaderNodeMixRGB")
    mix.inputs["Color1"].default_value = (*(0.7 * c for c in HAZE_COLOR), 1)
    l(fade.outputs["Result"], mix.inputs["Fac"])
    l(env.outputs["Color"], mix.inputs["Color2"])
    l(mix.outputs["Color"], bg.inputs["Color"])
    out = n.new("ShaderNodeOutputWorld")
    l(bg.outputs[0], out.inputs["Surface"])


def use_gpu(scene):
    """Render on the GPU if Cycles finds one (Metal on a Mac); otherwise stay on the CPU.

    The build starts from factory settings, so the backend has to be chosen here.
    Nothing is written to the user's Blender preferences.
    """
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:        # backend not built into this Blender
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return f"{gpus[0].name} via {backend}"
    scene.cycles.device = "CPU"
    return "CPU"


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Zagros"
    scene.unit_settings.system = "METRIC"
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 1, FRAME_END
    scene.render.resolution_x, scene.render.resolution_y = 1543, 1024

    haze = haze_group()
    terrain_mat = terrain_material(haze)
    rock_mat = rock_material(haze)
    foliage_mat = foliage_material(haze)
    bark_mat = flat_material("OakBark", (0.16, 0.12, 0.09), haze)
    leaf_mat = leaf_material()
    core_mat = flat_material("OakFoliageCore", (0.03, 0.055, 0.012), haze)
    grass_mat = flat_material("DryGrass", (0.30, 0.27, 0.11), haze)

    # photo-match camera: 35 mm, 1.7 m eye height, pitched 5 degrees down
    cam_x = 2.0
    cam_y = float(trail_y(cam_x)) - 11.0
    cam_loc = Vector((cam_x, cam_y, float(height(cam_x, cam_y)) + 1.7))
    cam_euler = Euler((math.radians(85), 0, 0))
    tan_h = 18.0 / 35.0
    tan_v = tan_h * scene.render.resolution_y / scene.render.resolution_x

    c_terrain = new_collection("Terrain")
    c_rocks = new_collection("Rocks")
    c_trees = new_collection("Trees")
    c_oak = new_collection("ForegroundOak")
    c_rider = new_collection("HorseRider")
    c_cam = new_collection("Cameras")

    build_near_terrain(c_terrain, terrain_mat)
    build_far_terrain(c_terrain, terrain_mat)
    build_rocks(c_rocks, rock_mat, (cam_x, cam_y))
    n_near, n_far = build_trees(c_trees, bark_mat, core_mat, foliage_mat, (cam_x, cam_y))
    build_tufts(new_collection("Grass"), grass_mat)
    build_foreground_oak(c_oak, bark_mat, leaf_mat, cam_loc, cam_euler.to_matrix(), tan_h, tan_v)
    anchor, figures, target = build_rider_rig(c_rider)
    build_world()

    cam = bpy.data.cameras.new("Camera_PhotoMatch")
    cam.lens, cam.sensor_width = 35.0, 36.0
    cam.clip_start, cam.clip_end = 0.1, 20000
    cam_ob = add_object("Camera_PhotoMatch", cam, c_cam, cam_loc)
    cam_ob.rotation_euler = cam_euler
    scene.camera = cam_ob
    if os.path.exists(IMAGE_PATH):
        img = bpy.data.images.load(IMAGE_PATH)
        bg = cam.background_images.new()
        bg.image = img
        bg.alpha = 0.4
        bg.display_depth = "FRONT"
        cam.show_background_images = False  # toggle on in camera properties to compare

    fx, fy = 12.0, float(trail_y(12.0)) - 17.0
    follow = bpy.data.cameras.new("Camera_Follow")
    follow.lens = 50.0
    follow.clip_start, follow.clip_end = 0.1, 20000
    follow_ob = add_object("Camera_Follow", follow, c_cam, (fx, fy, float(height(fx, fy)) + 1.9))
    track = follow_ob.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"

    orbit_ob = build_orbit_camera(c_cam, anchor, target)
    scene.camera = orbit_ob   # Camera_PhotoMatch and Camera_Follow remain in the Cameras collection

    kuwahara = build_painterly_compositor(scene)

    scene.render.engine = "CYCLES"
    print("rendering on", use_gpu(scene))
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass

    # report rig orientation so a facing error is caught here, not in the viewport
    for f in (1, FRAME_END // 2, FRAME_END):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        m = anchor.matrix_world
        fwd = -(m.to_3x3() @ Vector((0, 1, 0)))
        ground = float(height(m.translation.x, m.translation.y))
        print(f"frame {f}: anchor {tuple(round(v, 2) for v in m.translation)} "
              f"forward {tuple(round(v, 2) for v in fwd)} ground_z {ground:.2f}")
    print(f"trees: {n_near} instanced, {n_far} merged; objects: {len(bpy.data.objects)}")

    check_camera_path(scene, orbit_ob, target, figures)

    def render_stills(shots):
        os.makedirs(RENDER_DIR, exist_ok=True)
        scene.cycles.samples = 40
        for name, cam_obj, frame, percent in shots:
            scene.camera = cam_obj
            scene.frame_set(frame)
            scene.render.resolution_percentage = percent
            # the filter size is in pixels, so scale it with the render size
            kuwahara.inputs["Size"].default_value = KUWAHARA_SIZE * percent / 100
            scene.render.filepath = os.path.join(RENDER_DIR, name + ".png")
            bpy.ops.render.render(write_still=True)
        scene.render.resolution_percentage = 100
        scene.cycles.samples = 96
        scene.camera = orbit_ob
        kuwahara.inputs["Size"].default_value = KUWAHARA_SIZE

    if PAINTERLY:
        kuwahara.mute = False
        render_stills([("painterly_photo_match", cam_ob, int(FRAME_END * 0.5), 100),
                       ("painterly_orbit_100", orbit_ob, 100, 100)])
    if PREVIEW:
        kuwahara.mute = True
        shots = [("preview_photo_match", cam_ob, int(FRAME_END * 0.5), 60),
                 ("preview_follow", follow_ob, int(FRAME_END * 0.3), 60)]
        shots += [(f"orbit_{f:03d}", orbit_ob, f, 45) for f in (1, 60, 100, 140, 200, 480)]
        render_stills(shots)
        kuwahara.mute = False

    scene.frame_set(1)
    scene.render.filepath = "//renders/frame_"
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH, compress=True)
    for img in bpy.data.images:
        if img.filepath:
            img.filepath = bpy.path.relpath(img.filepath)
    bpy.ops.wm.save_mainfile()
    print("saved", BLEND_PATH)


if __name__ == "__main__":
    main()
