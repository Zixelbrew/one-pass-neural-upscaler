"""Inspect a .blend: version, engine, objects, materials, textures, camera."""
import bpy
import sys


def main():
    sc = bpy.context.scene
    print("BLENDER", bpy.app.version_string)
    print("ENGINE", sc.render.engine)
    print("RES", sc.render.resolution_x, "x", sc.render.resolution_y, "at", sc.render.resolution_percentage, "%")
    print("SAMPLES", getattr(sc, "eevee", None) and sc.eevee.taa_render_samples)
    print("FRAMES", sc.frame_start, "-", sc.frame_end, "fps", sc.render.fps)

    meshes = [o for o in sc.objects if o.type == 'MESH']
    tris = 0
    for o in meshes:
        me = o.data
        me.calc_loop_triangles()
        tris += len(me.loop_triangles)
    print("OBJECTS", len(sc.objects), "meshes", len(meshes), "tris", tris)
    print("LIGHTS", len([o for o in sc.objects if o.type == 'LIGHT']))
    print("CAMERAS", len([o for o in sc.objects if o.type == 'CAMERA']))

    mats = set()
    for o in meshes:
        for s in o.material_slots:
            if s.material:
                mats.add(s.material)
    print("MATERIALS", len(mats))
    tex = 0
    packed = 0
    for m in mats:
        if not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                tex += 1
                if n.image.packed_file:
                    packed += 1
                print("  TEX", n.image.name, n.image.size[0], "x", n.image.size[1],
                      "packed" if n.image.packed_file else "external")
    print("TEXTURES", tex, "packed", packed)

    cam = sc.camera
    if cam:
        print("CAMERA", cam.name, "loc", tuple(round(v, 2) for v in cam.location))
    print("WORLD", sc.world.name if sc.world else None)

    # a few object names, to see what kind of scene it is
    names = [o.name for o in sc.objects][:12]
    print("NAMES", names)


main()
