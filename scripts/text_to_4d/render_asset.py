#!/usr/bin/env python3
"""Frame 0 of a 3D asset: weld + decimate the mesh, render it with Cycles from a front camera on white, and write the
inputs of scripts/infer.py (run in an environment with the `bpy` package, e.g. `pip install bpy==4.2.0` on Python 3.11).

    python scripts/text_to_4d/render_asset.py --asset model.glb --out work/fan/asset [--az 0] [--elev 8] [--faces 20000]

Writes <out>/mesh.obj (the welded, decimated mesh that is animated; world coordinates of the asset, z up),
<out>/camera.json (NeRF-synthetic convention, same world), <out>/render.png (RGBA) and <out>/first_frame.png (RGB on
white, the first frame for the video model).

Camera: looks at the centre of the bounding box from distance --dist x its longest side, focal length 50 mm on a 36 mm
sensor; --az 0 puts the camera on the -y side (the front of most assets exported with -z forward / y up), +az turns it
toward +x; --elev raises it. Assets are imported like Blender does by default (OBJ: -z forward, y up; glTF: y up).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy  # noqa: I001  (bpy first: it makes bmesh / mathutils importable)
import bmesh
import numpy as np
from mathutils import Vector


def import_asset(path):
    ext = Path(path).suffix.lower()
    if ext == '.obj':
        bpy.ops.wm.obj_import(filepath=path, forward_axis='NEGATIVE_Z', up_axis='Y')
    elif ext in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == '.ply':
        bpy.ops.wm.ply_import(filepath=path)
    elif ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == '.stl':
        bpy.ops.wm.stl_import(filepath=path)
    else:
        raise SystemExit(f'unsupported asset format {ext}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--asset', required=True, help='obj (+ mtl / textures) / glb / gltf / ply / fbx / stl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--az', type=float, default=0.0, help='camera azimuth in degrees (0 = on the -y side)')
    ap.add_argument('--elev', type=float, default=8.0, help='camera elevation in degrees')
    ap.add_argument('--dist', type=float, default=1.75, help='camera distance in units of the longest bounding-box side')
    ap.add_argument('--faces', type=int, default=20000, help='decimate to about this many triangles (0: keep all)')
    ap.add_argument('--flat', action='store_true', help='flat shading (low-poly / CAD models)')
    ap.add_argument('--size', type=int, default=1024, help='render resolution')
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--cpu', action='store_true', help='render on the CPU')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    import_asset(str(Path(a.asset).resolve()))
    objs = [o for o in sc.objects if o.type == 'MESH']
    if not objs:
        raise SystemExit('no mesh in the asset')
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in [o for o in sc.objects if o is not obj]:   # armatures, empties, cameras, lights of the file
        bpy.data.objects.remove(o, do_unlink=True)
    obj.modifiers.clear()   # e.g. leftover armature modifiers: the posed / rest mesh as stored is used

    me = obj.data
    pts = np.array([v.co[:] for v in me.vertices])
    lo, hi = pts.min(0), pts.max(0)
    ctr, ext = Vector(((lo + hi) / 2).tolist()), float((hi - lo).max())

    # weld vertices at the same position (exported meshes split them at UV / normal seams), then decimate
    bm = bmesh.new()
    bm.from_mesh(me)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6 * ext)
    bm.to_mesh(me)
    bm.free()
    nf = len(me.polygons)
    if a.faces and nf > a.faces:
        mod = obj.modifiers.new('decimate', 'DECIMATE')
        mod.decimate_type, mod.ratio, mod.use_collapse_triangulate = 'COLLAPSE', a.faces / nf, True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    V = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3)
    F = np.zeros(len(me.loops), np.int64)
    me.loops.foreach_get('vertex_index', F)
    F = F.reshape(-1, 3)
    print(f'[asset] {n0} vertices -> welded / decimated {len(V)} vertices, {len(F)} triangles (from {nf} faces)', flush=True)

    # camera
    az, el = math.radians(a.az), math.radians(a.elev)
    d = ext * a.dist
    eye = ctr + Vector((d * math.sin(az) * math.cos(el), -d * math.cos(az) * math.cos(el), d * math.sin(el)))
    cam = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 50
    cam.location = eye
    cam.rotation_euler = (ctr - eye).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    c2w = np.array(cam.matrix_world)   # Blender camera axes = OpenGL (x right, y up, looks down -z)

    # look: soft white world light + one area key light, matte materials
    for p in me.polygons:
        p.use_smooth = not a.flat
    for m in me.materials:
        if m is None or not m.use_nodes:
            continue
        for bsdf in [n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']:
            for k, v in (('Metallic', 0.0), ('Roughness', 0.7), ('Specular IOR Level', 0.3)):
                for link in list(bsdf.inputs[k].links):
                    m.node_tree.links.remove(link)
                bsdf.inputs[k].default_value = v
    world = bpy.data.worlds.new('world')
    world.use_nodes = True
    sc.world = world
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (1, 1, 1, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
    key = bpy.data.objects.new('key', bpy.data.lights.new('key', 'AREA'))
    key.data.energy, key.data.size = 25 * ext ** 2, 2 * ext
    key.location = ctr + Vector((-1.2, -2, 1.8)) * ext
    key.rotation_euler = (ctr - key.location).to_track_quat('-Z', 'Y').to_euler()
    sc.collection.objects.link(key)
    sc.render.engine = 'CYCLES'
    sc.cycles.samples, sc.cycles.use_denoising = a.samples, True
    if not a.cpu:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
        sc.cycles.device = 'GPU'
    sc.render.resolution_x = sc.render.resolution_y = a.size
    sc.render.film_transparent = True
    sc.view_settings.view_transform = 'Standard'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.render.filepath = str((out / 'render.png').resolve())
    bpy.ops.render.render(write_still=True)

    from PIL import Image
    rgba = Image.open(out / 'render.png').convert('RGBA')
    white = Image.new('RGB', rgba.size, 'white')
    white.paste(rgba, mask=rgba.split()[3])
    white.save(out / 'first_frame.png')
    with open(out / 'mesh.obj', 'w') as f:
        f.write(''.join('v %.9g %.9g %.9g\n' % tuple(p) for p in V))
        f.write(''.join('f %d %d %d\n' % tuple(t + 1) for t in F))
    (out / 'camera.json').write_text(json.dumps(dict(camera_angle_x=float(cam.data.angle_x), transform_matrix=c2w.tolist()), indent=1) + '\n')
    (out / 'asset.json').write_text(json.dumps(dict(asset=str(a.asset), az=a.az, elev=a.elev, dist=a.dist, faces=a.faces,
                                                    vertices=len(V), triangles=len(F)), indent=1) + '\n')
    print(f'[asset] -> {out}', flush=True)


if __name__ == '__main__':
    main()
