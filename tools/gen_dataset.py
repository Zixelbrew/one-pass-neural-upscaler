"""
Blender dataset generator for the neural-upscaler PoC.

Renders, per frame:
  gt      : full-res clean image (H,W,3) float16
  lr      : half-res undersampled render (h,w,3) float16  <- the "cheap" input
  depth   : (H,W) float16, meters, 0 where no geometry
  normal  : (H,W,3) uint8, view-space, encoded [-1,1] -> [0,255]
  albedo  : (H,W,3) uint8, diffuse color pass
  mv      : (H,W,2) float16, pixels, full-res, sample(src, x - mv) ~= prev frame
  meta    : intrinsics + camera matrices

Usage (headless):
  blender.exe -b --factory-startup --python tools/gen_dataset.py -- \
      --out data/train --clips 60 --frames 48 --res 640x360 --seed 1

Resumable: clips already present are skipped.
"""
import bpy
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector, Matrix

# ---------------------------------------------------------------- args
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []


def arg(name, default):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = arg("--out", "data/train")
if not os.path.isabs(OUT_ROOT):
    OUT_ROOT = os.path.join(REPO_ROOT, OUT_ROOT)
OUT_ROOT = os.path.normpath(OUT_ROOT)
N_CLIPS = int(arg("--clips", "60"))
N_FRAMES = int(arg("--frames", "48"))
RES = arg("--res", "640x360")
RX, RY = [int(v) for v in RES.split("x")]
LR_SCALE = int(arg("--lr-scale", "2"))
BASE_SEED = int(arg("--seed", "1"))
GT_SAMPLES = int(arg("--gt-samples", "32"))
LR_SAMPLES = int(arg("--lr-samples", "2"))
COMPLEX = arg("--complexity", "simple") == "complex"
CLIP_OFFSET = int(arg("--clip-offset", "0"))

LRX, LRY = RX // LR_SCALE, RY // LR_SCALE
os.makedirs(OUT_ROOT, exist_ok=True)


# ---------------------------------------------------------------- scene
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def rng_for(clip):
    return np.random.default_rng(BASE_SEED * 100003 + clip)


def make_material(rng, name, emissive=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    import colorsys
    h, s, v = rng.uniform(0, 1), rng.uniform(0.05, 0.75), rng.uniform(0.15, 0.9)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1)
    bsdf.inputs["Roughness"].default_value = float(rng.uniform(0.15, 1.0))
    bsdf.inputs["Metallic"].default_value = 0.0  # keep albedo well-defined
    if emissive:
        bsdf.inputs["Emission Color"].default_value = (r, g, b, 1)
        bsdf.inputs["Emission Strength"].default_value = float(rng.uniform(1.0, 6.0))

    # --- procedural high-frequency detail (critical: gives the net something to restore)
    if not emissive and rng.random() < 0.85:
        texcoord = nodes.new("ShaderNodeTexCoord")
        variant = str(rng.choice(["noise", "voronoi", "checker", "wave"], p=[0.5, 0.2, 0.2, 0.1]))
        if variant == "noise":
            tex = nodes.new("ShaderNodeTexNoise")
            tex.inputs["Scale"].default_value = float(rng.uniform(18, 90))
            tex.inputs["Detail"].default_value = float(rng.uniform(4, 10))
            tex.inputs["Roughness"].default_value = float(rng.uniform(0.4, 0.8))
            out_sock = tex.outputs["Fac"]
        elif variant == "voronoi":
            tex = nodes.new("ShaderNodeTexVoronoi")
            tex.feature = "F1"
            tex.inputs["Scale"].default_value = float(rng.uniform(12, 60))
            out_sock = tex.outputs["Distance"]
        elif variant == "checker":
            tex = nodes.new("ShaderNodeTexChecker")
            tex.inputs["Scale"].default_value = float(rng.uniform(8, 45))
            out_sock = tex.outputs["Fac"]
        else:
            tex = nodes.new("ShaderNodeTexWave")
            tex.inputs["Scale"].default_value = float(rng.uniform(10, 60))
            tex.inputs["Distortion"].default_value = float(rng.uniform(0, 8))
            out_sock = tex.outputs["Fac"]

        ramp = nodes.new("ShaderNodeValToRGB")
        h2 = (h + rng.uniform(-0.15, 0.15)) % 1.0
        r2, g2, b2 = colorsys.hsv_to_rgb(h2, s * rng.uniform(0.6, 1.2),
                                        min(1.0, v * rng.uniform(0.35, 1.4)))
        ramp.color_ramp.elements[0].color = (r, g, b, 1)
        ramp.color_ramp.elements[1].color = (r2, g2, b2, 1)
        mid = rng.uniform(0.3, 0.7)
        ramp.color_ramp.elements[0].position = mid - 0.25
        ramp.color_ramp.elements[1].position = mid + 0.25

        links.new(texcoord.outputs["Object"], tex.inputs["Vector"])
        links.new(out_sock, ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        # roughness variation adds micro-contrast under light
        if rng.random() < 0.5:
            rmap = nodes.new("ShaderNodeMapRange")
            rmap.inputs["To Min"].default_value = 0.2
            rmap.inputs["To Max"].default_value = 0.9
            links.new(out_sock, rmap.inputs["Value"])
            links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])
    return m


def add_primitive(rng, kind, loc, scale):
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        ob = bpy.context.object
        ob.scale = scale
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=loc, segments=24, ring_count=12)
        ob = bpy.context.object
        ob.scale = scale
    elif kind == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1.0, location=loc, vertices=24)
        ob = bpy.context.object
        ob.scale = scale
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(radius1=0.5, depth=1.0, location=loc, vertices=20)
        ob = bpy.context.object
        ob.scale = scale
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(location=loc, major_radius=0.5, minor_radius=0.18,
                                         major_segments=28, minor_segments=10)
        ob = bpy.context.object
        ob.scale = scale
    else:
        return None
    return ob


def densify(ob, rng):
    """Raise polygon count and add surface relief, keeping the silhouette."""
    sub = ob.modifiers.new("subsurf", "SUBSURF")
    sub.subdivision_type = "SIMPLE"          # keep shape, just add verts
    sub.levels = int(rng.integers(2, 4))
    sub.render_levels = sub.levels

    if rng.random() < 0.7:
        tex = bpy.data.textures.new(f"disp{ob.name}", type="CLOUDS")
        tex.noise_scale = float(rng.uniform(0.04, 0.25))
        tex.noise_depth = 2
        d = ob.modifiers.new("disp", "DISPLACE")
        d.texture = tex
        d.strength = float(rng.uniform(0.02, 0.12))
        d.mid_level = 0.5
    return ob


def build_scene(rng):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_percentage = 100
    if COMPLEX:
        try:
            sc.eevee.use_shadows = True
            sc.eevee.use_raytracing = True
        except Exception as e:
            print("eevee flags:", e)
    sc.render.fps = 24
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception as e:
        print("view transform:", e)

    # world
    w = bpy.data.worlds.new("W")
    sc.world = w
    bg = w.node_tree.nodes["Background"]
    h = rng.uniform(0, 1)
    import colorsys
    wr, wg, wb = colorsys.hsv_to_rgb(h, rng.uniform(0.0, 0.35), rng.uniform(0.35, 0.85))
    bg.inputs[0].default_value = (wr, wg, wb, 1)
    bg.inputs[1].default_value = (float(rng.uniform(0.6, 1.6)) if not COMPLEX
                                  else float(rng.uniform(1.2, 2.6)))

    # ground
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
    ground = bpy.context.object
    ground.data.materials.append(make_material(rng, "ground"))

    # scattered objects
    n_obj = int(rng.integers(16, 34)) if not COMPLEX else int(rng.integers(30, 60))
    movers = []
    kinds = ["cube", "sphere", "cyl", "cone", "torus"]
    weights = np.array([0.40, 0.22, 0.16, 0.12, 0.10])
    weights = weights / weights.sum()
    for i in range(n_obj):
        kind = str(rng.choice(kinds, p=weights))
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.5, 7.5) if not COMPLEX else rng.uniform(1.5, 16.0)
        loc = (rad * math.cos(ang), rad * math.sin(ang), rng.uniform(0.3, 1.6))
        s = rng.uniform(0.30, 1.8)
        scale = (s * rng.uniform(0.6, 1.4), s * rng.uniform(0.6, 1.4), s * rng.uniform(0.6, 1.8))
        ob = add_primitive(rng, kind, loc, scale)
        if ob is None:
            continue
        emissive = bool(rng.random() < 0.06)
        ob.data.materials.append(make_material(rng, f"m{i}", emissive=emissive))
        if COMPLEX:
            densify(ob, rng)
        # random rotation
        ob.rotation_euler = (rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28))
        if rng.random() < 0.35:
            movers.append({
                "ob": ob,
                "base_loc": Vector(loc),
                "mode": str(rng.choice(["orbit", "linear"])),
                "amp": float(rng.uniform(0.3, 2.5)),
                "phase": float(rng.uniform(0, 6.28)),
                "axis": np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0]),
            })

    # lights
    n_lights = int(rng.integers(1, 4)) if not COMPLEX else int(rng.integers(3, 7))
    for i in range(n_lights):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(3, 12)
        bpy.ops.object.light_add(type="AREA",
                                 location=(rad * math.cos(ang), rad * math.sin(ang),
                                           rng.uniform(4, 10)))
        li = bpy.context.object
        li.data.energy = (float(rng.uniform(500, 2600)) if not COMPLEX
                          else float(rng.uniform(1500, 5000)))
        li.data.size = (float(rng.uniform(2.0, 7.0)) if not COMPLEX
                        else float(rng.uniform(1.5, 5.0)))
        li.rotation_euler = (rng.uniform(0.3, 1.4), 0, rng.uniform(0, 6.28))

    # camera
    bpy.ops.object.camera_add(location=(0, -10, 3))
    cam = bpy.context.object
    cam.data.lens = float(rng.choice([24, 35, 50, 70]))
    cam.data.sensor_width = 36.0
    sc.camera = cam

    # camera path: arc around origin with slight height variation
    cam_r = rng.uniform(4.8, 8.5) if not COMPLEX else rng.uniform(12.0, 22.0)
    cam_a0 = rng.uniform(0, 2 * math.pi)
    cam_span = rng.uniform(-0.9, 0.9)
    cam_h0 = rng.uniform(0.9, 2.8) if not COMPLEX else rng.uniform(3.0, 7.0)
    cam_h1 = cam_h0 + rng.uniform(-1.5, 1.5)
    look_z = rng.uniform(0.5, 1.1) if not COMPLEX else rng.uniform(1.0, 2.5)

    return sc, cam, ground, movers, dict(cam_r=cam_r, cam_a0=cam_a0, cam_span=cam_span,
                                         cam_h0=cam_h0, cam_h1=cam_h1, look_z=look_z)


def animate(sc, cam, movers, path, n_frames):
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    target = Vector((0, 0, path["look_z"]))
    for f in range(1, n_frames + 1):
        t = (f - 1) / max(1, n_frames - 1)
        a = path["cam_a0"] + path["cam_span"] * t
        r = path["cam_r"] * (1.0 + 0.08 * math.sin(2 * math.pi * t))
        h = path["cam_h0"] + (path["cam_h1"] - path["cam_h0"]) * t
        pos = Vector((r * math.cos(a), r * math.sin(a), h))
        cam.location = pos
        d = (target - pos).normalized()
        rot = d.to_track_quat("-Z", "Y").to_euler()
        cam.rotation_euler = rot
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)

        for mv in movers:
            base = mv["base_loc"]
            if mv["mode"] == "orbit":
                ang = mv["phase"] + 2 * math.pi * t
                off = Vector((math.cos(ang) * mv["amp"], math.sin(ang) * mv["amp"], 0))
            else:
                off = Vector(mv["axis"]) * (mv["amp"] * (t - 0.5) * 2)
            mv["ob"].location = base + off
            mv["ob"].keyframe_insert("location", frame=f)


# ---------------------------------------------------------------- passes
PASSES = ["Image", "Depth", "Normal", "Vector", "Diffuse Color"]
TYPES = {"Image": "RGBA", "Depth": "FLOAT", "Normal": "VECTOR",
         "Vector": "VECTOR", "Diffuse Color": "RGBA"}


def make_compositor(sc, passes, outdir, fname):
    old = bpy.data.node_groups.get("DSComp")
    if old:
        bpy.data.node_groups.remove(old)
    ng = bpy.data.node_groups.new("DSComp", "CompositorNodeTree")
    sc.use_nodes = True
    sc.compositing_node_group = ng
    rl = ng.nodes.new("CompositorNodeRLayers")
    of = ng.nodes.new("CompositorNodeOutputFile")
    of.directory = outdir
    of.file_name = fname
    of.format.file_format = "OPEN_EXR_MULTILAYER"
    of.format.color_depth = "32"
    for p in passes:
        of.file_output_items.new(TYPES[p], p.replace(" ", ""))
    for i, p in enumerate(passes):
        ng.links.new(rl.outputs[p], of.inputs[i])
    return ng, of


def enable_passes(vl, passes):
    vl.use_pass_z = "Depth" in passes
    vl.use_pass_normal = "Normal" in passes
    vl.use_pass_vector = "Vector" in passes
    vl.use_pass_diffuse_color = "Diffuse Color" in passes


def read_exr(path):
    import OpenEXR
    f = OpenEXR.File(path)
    out = {}
    for part in f.parts:
        names = list(part.channels.keys())
        if names == ["Image"]:
            out["image"] = np.array(part.channels["Image"].pixels).astype(np.float32)
        elif names and names[0].startswith("Depth"):
            out["depth"] = np.array(part.channels[names[0]].pixels).astype(np.float32)
        elif names and names[0].startswith("Normal"):
            out["normal"] = np.stack([np.array(part.channels[f"Normal.{c}"].pixels).astype(np.float32)
                                      for c in "XYZ"], axis=-1)
        elif names and names[0].startswith("Vector"):
            out["mv"] = np.stack([np.array(part.channels[f"Vector.{c}"].pixels).astype(np.float32)
                                  for c in ("X", "Y")], axis=-1)
        elif names and names[0].startswith("Diffuse"):
            out["albedo"] = np.array(part.channels[names[0]].pixels).astype(np.float32)
    return out


def normals_to_view(nrm_world, cam_matrix):
    """world-space normals -> view space. cam_matrix is 4x4 world matrix."""
    R = np.array(cam_matrix.to_3x3())
    h, w, _ = nrm_world.shape
    flat = nrm_world.reshape(-1, 3)
    v = flat @ R  # R^T applied to each row
    return v.reshape(h, w, 3)


def render_clip(clip_idx):
    rng = rng_for(clip_idx)
    clip_dir = os.path.join(OUT_ROOT, f"clip{clip_idx + CLIP_OFFSET:04d}")
    os.makedirs(clip_dir, exist_ok=True)
    if os.path.exists(os.path.join(clip_dir, "done.txt")):
        return f"clip{clip_idx + CLIP_OFFSET:04d} SKIP (done)"

    clear()
    sc, cam, ground, movers, path = build_scene(rng)
    animate(sc, cam, movers, path, N_FRAMES)
    sc.frame_start = 1
    sc.frame_end = N_FRAMES
    vl = bpy.context.view_layer
    t0 = time.time()

    tmp = os.path.join(clip_dir, "_tmp")
    os.makedirs(tmp, exist_ok=True)

    # --- pass 1: full-res GT + gbuffer
    sc.render.resolution_x, sc.render.resolution_y = RX, RY
    sc.eevee.taa_render_samples = GT_SAMPLES
    sc.render.use_motion_blur = False
    enable_passes(vl, PASSES)
    ng, of = make_compositor(sc, PASSES, tmp + "/", "full")

    for f in range(1, N_FRAMES + 1):
        sc.frame_set(f)
        cam.data.shift_x = 0.0
        cam.data.shift_y = 0.0
        bpy.ops.render.render(write_still=True)
        exr = os.path.join(tmp, "full.exr")
        if not os.path.exists(exr):
            raise RuntimeError("no exr produced")
        d = read_exr(exr)
        # write per-frame part 1
        np.savez(
            os.path.join(clip_dir, f"f{f:04d}_gbuf.npz"),
            gt=d["image"][..., :3].astype(np.float16),
            depth=d["depth"].astype(np.float16),
            normal=d["normal"].astype(np.float32),
            albedo=d["albedo"][..., :3].astype(np.float32),
            mv=d["mv"].astype(np.float16),
            cam_mat=np.array(cam.matrix_world),
            cam_lens=np.float32(cam.data.lens),
        )
        os.remove(exr)

    # --- pass 2: low-res noisy render
    sc.render.resolution_x, sc.render.resolution_y = LRX, LRY
    sc.eevee.taa_render_samples = LR_SAMPLES
    enable_passes(vl, ["Image"])
    ng2, of2 = make_compositor(sc, ["Image"], tmp + "/", "lr")

    for f in range(1, N_FRAMES + 1):
        sc.frame_set(f)
        # sub-pixel jitter, different per frame (TAA-like instability)
        jx = float(rng.uniform(-0.5, 0.5) / LRX)
        jy = float(rng.uniform(-0.5, 0.5) / LRY)
        cam.data.shift_x = jx
        cam.data.shift_y = jy
        bpy.ops.render.render(write_still=True)
        exr = os.path.join(tmp, "lr.exr")
        d = read_exr(exr)
        np.savez(
            os.path.join(clip_dir, f"f{f:04d}_lr.npz"),
            lr=d["image"][..., :3].astype(np.float16),
            jitter=np.array([jx * RX, jy * RY], np.float32),
        )
        os.remove(exr)

    with open(os.path.join(clip_dir, "done.txt"), "w") as fh:
        fh.write(f"frames={N_FRAMES} res={RX}x{RY} lr={LRX}x{LRY} "
                 f"secs={time.time() - t0:.1f}\n")
    return f"clip{clip_idx + CLIP_OFFSET:04d} OK {time.time() - t0:.1f}s"


def main():
    print(f"OUT={OUT_ROOT} clips={N_CLIPS} frames={N_FRAMES} "
          f"res={RX}x{RY} lr={LRX}x{LRY} seed={BASE_SEED}")
    t0 = time.time()
    for c in range(N_CLIPS):
        msg = render_clip(c)
        print(f"[{c + 1}/{N_CLIPS}] {msg} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
