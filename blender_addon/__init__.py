"""Neural Upscale for Blender: fast preview renders with a neural upscaler.

The add-on renders the current frame at half resolution with few samples, feeds
the G-buffer passes to the network, and replaces the result with the upscaled
image. It is a preview tool: final frames should still be rendered fully.

Install: Edit > Preferences > Add-ons > Install from Disk, pick the zip.
"""
bl_info = {
    "name": "Neural Upscale",
    "author": "Alexander Istomin",
    "version": (0, 2, 0),
    "blender": (4, 2, 0),
    "location": "Properties > Render > Neural Upscale",
    "description": "Fast preview renders via a G-buffer-conditioned upscaler",
    "category": "Render",
}

import os
import sys
import subprocess
import tempfile
import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Panel, Operator, PropertyGroup


PASSES = ["Image", "Depth", "Normal", "Diffuse Color"]
TYPES = {"Image": "RGBA", "Depth": "FLOAT", "Normal": "VECTOR", "Diffuse Color": "RGBA"}


def addon_dir():
    return os.path.dirname(os.path.abspath(__file__))


def find_python():
    """The python that has torch: our venv, configurable in the panel."""
    prefs = bpy.context.preferences.addons[__name__].preferences
    if prefs.python_path and os.path.exists(prefs.python_path):
        return prefs.python_path
    for rel in ("../../.venv/Scripts/python.exe", "../../../.venv/Scripts/python.exe"):
        p = os.path.normpath(os.path.join(addon_dir(), rel))
        if os.path.exists(p):
            return p
    return ""


def make_compositor(sc, passes, outdir, fname):
    old = bpy.data.node_groups.get("NUComp")
    if old:
        bpy.data.node_groups.remove(old)
    ng = bpy.data.node_groups.new("NUComp", "CompositorNodeTree")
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
    avail = [o.name for o in rl.outputs]
    print('NU avail outputs:', avail)
    for i, p in enumerate(passes):
        if p not in avail:
            print('NU missing pass:', p)
            continue
        ng.links.new(rl.outputs[p], of.inputs[i])
    return ng, of


class NU_OT_render(Operator):
    """Render a fast preview and upscale it"""
    bl_idname = "neural_upscale.render"
    bl_label = "Fast Render (Neural Upscale)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        import traceback
        try:
            return self._execute(context)
        except Exception:
            traceback.print_exc()
            raise

    def _execute(self, context):
        prefs = context.preferences.addons[__name__].preferences
        py = find_python()
        if not py:
            self.report({'ERROR'}, "Python with torch not found - set it in the panel")
            return {'CANCELLED'}

        sc = context.scene
        vl = sc.view_layers[0]
        tmp = tempfile.mkdtemp(prefix="neural_upscale_")
        orig = dict(w=sc.render.resolution_x, h=sc.render.resolution_y,
                    pct=sc.render.resolution_percentage,
                    spp=getattr(sc.eevee, "taa_render_samples", 32))
        try:
            sc.render.resolution_percentage = 100
            lw = max(64, orig["w"] // prefs.scale)
            lh = max(64, orig["h"] // prefs.scale)
            sc.render.resolution_x, sc.render.resolution_y = lw, lh
            if hasattr(sc, "eevee"):
                sc.eevee.taa_render_samples = prefs.samples

            vl.use_pass_z = True
            vl.use_pass_normal = True
            vl.use_pass_diffuse_color = True
            vl.use_pass_vector = True
            make_compositor(sc, PASSES, tmp + os.sep, "frame")

            sc.frame_set(sc.frame_current)
            bpy.ops.render.render(write_still=False)

            src = os.path.join(tmp, "frame.exr")
            if not os.path.exists(src):
                self.report({'ERROR'}, "no EXR produced")
                return {'CANCELLED'}

            out = os.path.join(tmp, "upscaled.png")
            script = os.path.join(addon_dir(), "upscale_frame.py")
            cmd = [py, script, "--exr", src, "--out", out,
                   "--ckpt", prefs.ckpt_path, "--scale", str(prefs.scale)]
            env = dict(os.environ)
            env["NEURAL_UPSCALE_REPO"] = prefs.repo_path or ""
            env["NEURAL_UPSCALE_CONTENT"] = os.path.join(prefs.repo_path, "src") if prefs.repo_path else ""
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if r.returncode != 0:
                self.report({'ERROR'}, (r.stderr or "upscale failed")[-300:])
                return {'CANCELLED'}

            img = bpy.data.images.load(out, check_existing=False)
            img.name = "NeuralUpscale"
            self.report({'INFO'}, f"upscaled to {img.size[0]}x{img.size[1]}")
        finally:
            sc.render.resolution_x = orig["w"]
            sc.render.resolution_y = orig["h"]
            sc.render.resolution_percentage = orig["pct"]
            if hasattr(sc, "eevee"):
                sc.eevee.taa_render_samples = orig["spp"]
        return {'FINISHED'}




def _render_and_upscale(context, frame):
    """Render one frame at reduced res with passes, upscale, return PNG path."""
    prefs = context.preferences.addons[__name__].preferences
    py = find_python()
    if not py:
        raise RuntimeError("Python with torch not found - set it in the panel")
    sc = context.scene
    tmp = tempfile.mkdtemp(prefix="neural_upscale_")
    # full target size, then render at 1/scale of it
    full_w, full_h = sc.render.resolution_x, sc.render.resolution_y
    sc.render.resolution_x = max(64, full_w // prefs.scale)
    sc.render.resolution_y = max(64, full_h // prefs.scale)

    sc.frame_set(frame)
    vl = sc.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_diffuse_color = True
    make_compositor(sc, PASSES, tmp + os.sep, "frame")
    bpy.ops.render.render(write_still=False)

    src = os.path.join(tmp, "frame.exr")
    if not os.path.exists(src):
        raise RuntimeError("no EXR produced")
    out = os.path.join(tmp, f"upscaled_{frame:04d}.png")
    env = dict(os.environ)
    env["NEURAL_UPSCALE_REPO"] = prefs.repo_path or ""
    env["NEURAL_UPSCALE_CONTENT"] = (os.path.join(prefs.repo_path, "src")
                                     if prefs.repo_path else "")
    try:
        cmd = [py, os.path.join(addon_dir(), "upscale_frame.py"),
               "--exr", src, "--out", out, "--ckpt", prefs.ckpt_path,
               "--scale", str(prefs.scale)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or "upscale failed")[-400:])
    finally:
        # restore the full size so the next frame is not halved again
        sc.render.resolution_x = full_w
        sc.render.resolution_y = full_h
    return out


class NU_OT_render_animation(Operator):
    """Upscale every frame of the animation into a folder"""
    bl_idname = "neural_upscale.render_animation"
    bl_label = "Upscale Animation"
    bl_options = {'REGISTER'}

    def execute(self, context):
        prefs = context.preferences.addons[__name__].preferences
        sc = context.scene
        outdir = bpy.path.abspath(prefs.out_dir)
        os.makedirs(outdir, exist_ok=True)
        orig = dict(w=sc.render.resolution_x, h=sc.render.resolution_y,
                    pct=sc.render.resolution_percentage)
        f0, f1 = sc.frame_start, sc.frame_end
        total = f1 - f0 + 1
        try:
            sc.render.resolution_percentage = 100
            for i, f in enumerate(range(f0, f1 + 1), 1):
                png = _render_and_upscale(context, f)
                dst = os.path.join(outdir, f"frame_{f:04d}.png")
                bpy.data.images.load(png, check_existing=False)
                os.replace(png, dst) if False else None
                import shutil
                shutil.copy2(png, dst)
                self.report({'INFO'}, f"{i}/{total} frame {f}")
                print(f"NU anim {i}/{total} -> {dst}", flush=True)
        finally:
            sc.render.resolution_x = orig["w"]
            sc.render.resolution_y = orig["h"]
            sc.render.resolution_percentage = orig["pct"]
        if prefs.make_video and total > 0:
            self._encode(outdir, prefs.fps)
        self.report({'INFO'}, f"done: {total} frames in {outdir}")
        return {'FINISHED'}

    def _encode(self, outdir, fps):
        """Encode the PNG frames into an MP4 with the venv's imageio-ffmpeg."""
        import glob
        import subprocess
        frames = sorted(glob.glob(os.path.join(outdir, "frame_*.png")))
        if not frames:
            return
        py = find_python()
        if not py:
            print("NU: no python with imageio-ffmpeg, skipping video")
            return
        script = os.path.join(addon_dir(), "make_video.py")
        dst = os.path.join(outdir, "preview.mp4").replace("\\", "/")
        r = subprocess.run([py, script, outdir.replace("\\", "/"), str(fps), dst],
                           capture_output=True, text=True)
        print("NU video:", (r.stdout or r.stderr or "")[-300:].strip())


def _autodetect():
    """Look for this repo next to the user's home or in common spots."""
    import glob
    cands = [os.path.expanduser("~/neuro-render"), os.path.expanduser("~")]
    cands += glob.glob("C:/Users/*/neuro-render") + glob.glob("D:/*/neuro-render")
    for c in cands:
        c = os.path.normpath(c)
        py = os.path.join(c, ".venv", "Scripts", "python.exe")
        if not os.path.exists(py):
            continue
        for ck in ("v03_final.pt", "pbr_final.pt", "lr_final.pt"):
            path = os.path.join(c, "checkpoints", ck)
            if os.path.exists(path):
                return c.replace("\\", "/"), py.replace("\\", "/"), path.replace("\\", "/")
    return None


class NU_OT_autodetect(Operator):
    """Fill the paths by looking for the repository automatically"""
    bl_idname = "neural_upscale.autodetect"
    bl_label = "Find paths automatically"

    def execute(self, context):
        prefs = context.preferences.addons[__name__].preferences
        found = _autodetect()
        if not found:
            self.report({'ERROR'}, "Repository not found - set the paths by hand")
            return {'CANCELLED'}
        repo, py, ck = found
        prefs.repo_path = repo
        prefs.python_path = py
        prefs.ckpt_path = ck
        self.report({'INFO'}, f"found {repo}")
        return {'FINISHED'}


class NU_PT_panel(Panel):
    bl_label = "Neural Upscale"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "render"

    def draw(self, context):
        layout = self.layout
        prefs = context.preferences.addons[__name__].preferences
        col = layout.column(align=True)
        col.operator("neural_upscale.render", icon='RENDER_STILL')
        col.prop(prefs, "scale")
        col.prop(prefs, "samples")
        col.separator()
        col.operator("neural_upscale.render_animation", icon='RENDER_ANIMATION')
        col.prop(prefs, "out_dir")
        row = col.row(align=True)
        row.prop(prefs, "make_video")
        row.prop(prefs, "fps")
        box = layout.box()
        box.label(text="Paths", icon='FILEBROWSER')
        box.operator("neural_upscale.autodetect", icon='VIEWZOOM')
        box.prop(prefs, "ckpt_path")
        box.prop(prefs, "python_path")
        box.prop(prefs, "repo_path")
        if not os.path.exists(bpy.path.abspath(prefs.ckpt_path)):
            box.label(text="checkpoint not found", icon='ERROR')


class NU_Preferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    scale: IntProperty(name="Upscale", default=2, min=2, max=2,
                       description="Network is trained for 2x")
    samples: IntProperty(name="Samples", default=2, min=1, max=64)
    ckpt_path: StringProperty(name="Checkpoint", default="//lr_final.pt",
                              subtype='FILE_PATH')
    python_path: StringProperty(name="Python (with torch)", default="",
                                subtype='FILE_PATH')
    repo_path: StringProperty(name="Repository folder", default="",
                               subtype='DIR_PATH',
                               description="Folder with src/model_lr.py")
    out_dir: StringProperty(name="Output folder", default="//neural_upscale/",
                            subtype='DIR_PATH')
    make_video: BoolProperty(name="Also write an MP4", default=False,
                             description="Encode the frames into a video when done")
    fps: IntProperty(name="Video FPS", default=24, min=1, max=120)

    def draw(self, context):
        self.layout.prop(self, "ckpt_path")
        self.layout.prop(self, "python_path")


CLASSES = (NU_OT_render, NU_OT_render_animation, NU_OT_autodetect,
           NU_PT_panel, NU_Preferences)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
