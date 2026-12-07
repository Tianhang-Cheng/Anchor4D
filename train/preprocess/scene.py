"""Blender (bpy) side of the preprocessing, shared by export.py and render.py: import an asset, list its animation
takes, play one, read the evaluated world-space mesh, normalize the scene. Runs inside Blender 4.x or the `bpy`
module (pip install bpy==4.2.0, Python 3.11)."""
import math
import os
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Matrix, Vector

from common import CORRUPT_FRAMES, AssetSkip, safe_name

TRANSPARENT_METHODS = {'BLEND', 'BLENDED', 'CLIP', 'HASHED', 'DITHERED'}
NON_MESH_TYPES = {'CURVE', 'SURFACE', 'META', 'FONT', 'CURVES', 'POINTCLOUD', 'VOLUME', 'GPENCIL', 'GREASEPENCIL'}
CHANNELS = ('location', 'rotation_quaternion', 'rotation_euler', 'rotation_axis_angle', 'scale')


# ----------------------------------------------------------------------------------------------- import
def import_asset(path, texture_dirs=()):
    """Empty scene + the asset. Images that cannot be found are looked up by file name in texture_dirs, else replaced
    by neutral grey (not Blender's magenta). Returns {'textured': any image texture loaded, ...}."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    suffix = path.suffix.lower()
    if suffix in ('.glb', '.gltf'):
        kwargs = dict(filepath=str(path), import_pack_images=True)
        if 'disable_bone_shape' in bpy.ops.import_scene.gltf.get_rna_type().properties.keys():
            kwargs['disable_bone_shape'] = True
        bpy.ops.import_scene.gltf(**kwargs)
    elif suffix == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(path), use_anim=True, use_image_search=True)
    elif suffix == '.dae':
        (bpy.ops.wm.collada_import if hasattr(bpy.ops.wm, 'collada_import') else bpy.ops.import_scene.dae)(filepath=str(path))
    else:
        raise AssetSkip(f'unsupported format {suffix!r}')
    index = {}
    for folder in texture_dirs:
        for root, _, files in os.walk(folder):
            for name in files:
                index.setdefault(name.lower(), os.path.join(root, name))
                index.setdefault(os.path.splitext(name)[0].lower(), os.path.join(root, name))

    def loads(image):
        try:
            image.reload()
            return image.size[0] > 0 and image.size[1] > 0
        except Exception:  # noqa: BLE001
            return False

    loaded = missing = 0
    for image in bpy.data.images:
        if image.name in ('Render Result', 'Viewer Node'):
            continue
        if image.packed_file is not None or image.source != 'FILE':
            loaded += image.packed_file is not None
            continue
        if os.path.exists(bpy.path.abspath(image.filepath)) and loads(image):
            loaded += 1
            continue
        base = os.path.basename(image.filepath.replace('\\', '/')).lower()
        hit = index.get(base) or index.get(os.path.splitext(base)[0])
        if hit:
            image.filepath = hit
            if loads(image):
                loaded += 1
                continue
        missing += 1
        image.source, image.generated_type = 'GENERATED', 'BLANK'
        image.generated_width = image.generated_height = 8
        image.generated_color = (0.6, 0.6, 0.6, 1.0)
    sanitize_materials()
    return {'textured': loaded > 0, 'images_loaded': loaded, 'images_missing': missing}


def sanitize_materials():
    """Two FBX-import artefacts: a constant white emission (renders a flat glowing blob) -> strength 0; metallic 1
    without a metallic map on a textured material (kills the diffuse colour) -> 0."""
    for material in bpy.data.materials:
        if not material.use_nodes or material.node_tree is None:
            continue
        for node in material.node_tree.nodes:
            if node.type != 'BSDF_PRINCIPLED':
                continue
            strength, colour = node.inputs['Emission Strength'], node.inputs['Emission Color']
            if strength.default_value > 0 and not strength.links:
                if colour.links:
                    strength.default_value = min(strength.default_value, 1.0)
                else:
                    r, g, b = colour.default_value[:3]
                    if min(r, g, b) >= 0.75 and max(r, g, b) - min(r, g, b) < 0.15:
                        strength.default_value = 0.0
            metallic = node.inputs['Metallic']
            if not metallic.links and metallic.default_value >= 0.999 and node.inputs['Base Color'].links:
                metallic.default_value = 0.0


# ----------------------------------------------------------------------------------------------- visibility
def _fully_transparent(obj):
    """All materials used by the faces are alpha-blended with alpha 0 (rig helpers, collision shells)."""
    mesh = obj.data
    mats = list(mesh.materials)
    used = sorted({p.material_index for p in mesh.polygons}) or list(range(len(mats)))
    if not used:
        return False
    for i in used:
        m = mats[i] if 0 <= i < len(mats) else None
        if m is None:
            return False
        method = str(getattr(m, 'surface_render_method', None) or getattr(m, 'blend_method', 'OPAQUE')).upper()
        values, linked = [], False
        if m.use_nodes and m.node_tree:
            for node in m.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED':
                    alpha = node.inputs['Alpha']
                    linked |= alpha.is_linked
                    values.append(float(alpha.default_value))
        values = values or [float(m.diffuse_color[3])]
        if not (method in TRANSPARENT_METHODS and not linked and max(values) <= 1e-6):
            return False
    return True


def renderable_meshes():
    """Mesh objects the renderer draws: not hidden, reachable through a visible collection path, visible to camera
    rays, not fully transparent. The exported geometry and the render use this same set."""
    scene, layer = bpy.context.scene, bpy.context.view_layer
    visible = set()

    def visit(lc, ok):
        ok = ok and not lc.exclude and not lc.collection.hide_render
        if ok:
            visible.add(lc.collection.as_pointer())
        for child in lc.children:
            visit(child, ok)

    visit(layer.layer_collection, True)
    out = []
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.hide_render or (hasattr(obj, 'visible_camera') and not obj.visible_camera):
            continue
        if _fully_transparent(obj):
            continue
        if any(c.as_pointer() in visible for c in obj.users_collection):
            out.append(obj)
    return out


def restrict_render_to_exported():
    """Hide everything the renderer would draw but the exported mesh does not contain: skipped meshes, curves / text /
    volumes, collection instances, particle systems, vertex / face instancing."""
    keep = {o.as_pointer() for o in renderable_meshes()}
    for obj in bpy.context.scene.objects:
        if obj.hide_render:
            continue
        if obj.type == 'MESH':
            if obj.as_pointer() not in keep:
                if not hasattr(obj, 'visible_camera') or obj.visible_camera:
                    obj.hide_render = True
                continue
            for mod in obj.modifiers:
                if mod.type == 'PARTICLE_SYSTEM' and mod.show_render and mod.particle_system.settings.render_type != 'NONE':
                    mod.show_render = False
            if getattr(obj, 'instance_type', 'NONE') in ('VERTS', 'FACES'):
                obj.instance_type = 'NONE'
        elif obj.type in NON_MESH_TYPES or (obj.type == 'EMPTY' and obj.instance_type == 'COLLECTION' and obj.instance_collection):
            obj.hide_render = True
    bpy.context.view_layer.update()


@contextmanager
def render_modifiers():
    """Evaluate modifiers with their render setting (the Python depsgraph is a viewport one)."""
    changed = []
    try:
        for obj in bpy.context.scene.objects:
            for mod in obj.modifiers:
                if mod.show_viewport != mod.show_render:
                    changed.append((mod, mod.show_viewport))
                    mod.show_viewport = mod.show_render
        bpy.context.view_layer.update()
        yield
    finally:
        for mod, value in reversed(changed):
            mod.show_viewport = value
        if changed:
            bpy.context.view_layer.update()


def evaluated_mesh(max_faces=1_000_000):
    """World-space vertices [V, 3] float32 and triangles [F, 3] of all renderable meshes at the current frame."""
    vs, fs, offset = [], [], 0
    with render_modifiers():
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in renderable_meshes():
            ev = obj.evaluated_get(depsgraph)
            mesh = ev.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
            try:
                n = len(mesh.vertices)
                if n == 0:
                    continue
                v = np.empty(n * 3, np.float32)
                mesh.vertices.foreach_get('co', v)
                world = np.array(ev.matrix_world, np.float64)
                vs.append((v.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]).astype(np.float32))
                mesh.calc_loop_triangles()
                t = np.empty(len(mesh.loop_triangles) * 3, np.int64)
                mesh.loop_triangles.foreach_get('vertices', t)
                fs.append(t.reshape(-1, 3) + offset)
                offset += n
            finally:
                ev.to_mesh_clear()
    if not vs or not sum(len(f) for f in fs):
        raise AssetSkip('no renderable triangles')
    faces = np.concatenate(fs)
    if len(faces) > max_faces:
        raise AssetSkip(f'{len(faces)} faces (> {max_faces})')
    return np.concatenate(vs), faces


# ----------------------------------------------------------------------------------------------- takes
def _owners():
    return list(bpy.data.objects) + [m.shape_keys for m in bpy.data.meshes if m.shape_keys is not None]


def _take_key(name, owner):
    """Take name of an action without its owner's name: FBX names actions <obj>|<take>[|<layer>], glTF <anim>_<obj>;
    stripping the owner groups the per-object pieces of one take and keeps different takes apart."""
    parts = [p for p in name.split('|') if p != owner]
    key = '|'.join(parts) if parts else name
    if owner and key.endswith('_' + owner) and len(key) > len(owner) + 1:
        key = key[:-len(owner) - 1]
    return key


def _snapshot():
    saved = []
    for obj in bpy.data.objects:
        for name in CHANNELS + ('delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale'):
            saved.append((obj, name, tuple(getattr(obj, name))))
        if obj.type == 'ARMATURE' and obj.pose is not None:
            for bone in obj.pose.bones:
                saved += [(bone, name, tuple(getattr(bone, name))) for name in CHANNELS]
    for mesh in bpy.data.meshes:
        if mesh.shape_keys is not None:
            saved += [(b, 'value', b.value) for b in mesh.shape_keys.key_blocks]
    return saved


def _restore(saved):
    for owner, name, value in saved:
        setattr(owner, name, value)
    bpy.context.view_layer.update()


def set_frame(value):
    base = math.floor(value)
    bpy.context.scene.frame_set(base, subframe=value - base)
    bpy.context.view_layer.update()


def activate(take):
    """Play one take: its actions on their owners, on top of the imported active actions of the other objects."""
    chosen = {id(o): a for o, a in take['members']}
    for owner in _owners():
        data = getattr(owner, 'animation_data', None)
        if data is None:
            if id(owner) not in chosen:
                continue
            data = owner.animation_data_create()
        data.action = chosen.get(id(owner))
        for track in data.nla_tracks:
            track.mute = True


def discover_takes(window, max_faces=1_000_000):
    """Every animation take of the scene, one entry each (name, start, end, members). Sources: the active actions, NLA
    strips and unassigned actions (FBX import assigns one take and leaves the others; their owner is the object named in
    the action name, or the armature whose bones cover the action's channels), grouped by take name. Takes whose motion
    equals an earlier one (vertices at 4 frames of the first window, mean distance < 1e-3 of the extent; assets often
    carry Action.001 copies) are dropped. Deterministic, so export and render find the same list."""
    owners = [o for o in _owners() if getattr(o, 'animation_data', None) is not None]
    active = {id(o): (o, o.animation_data.action) for o in owners if o.animation_data.action is not None}
    pairs, seen = [], set()

    def add(owner, action, label):
        if (id(owner), id(action)) not in seen:
            seen.add((id(owner), id(action)))
            pairs.append((owner, action, label))

    for owner in owners:
        data = owner.animation_data
        if data.action is not None:
            add(owner, data.action, data.action.name)
        for track in data.nla_tracks:
            for strip in track.strips:
                if strip.action is not None:
                    add(owner, strip.action, track.name)
    used = {id(a) for _, a, _ in pairs}
    objects = {o.name: o for o in bpy.data.objects}
    for action in bpy.data.actions:
        if id(action) in used or not action.fcurves:
            continue
        owner = next((objects[p] for p in action.name.split('|') if p in objects), None)
        if owner is None:
            bones = {c.data_path.split('"')[1] for c in action.fcurves if c.data_path.startswith('pose.bones["')}
            owner = next((o for o in bpy.data.objects if o.type == 'ARMATURE' and bones
                          and bones <= {b.name for b in o.pose.bones}), None)
        if owner is not None:
            add(owner, action, action.name)
    groups = {}
    for owner, action, label in pairs:
        groups.setdefault(_take_key(label, getattr(owner, 'name', '')), []).append((owner, action))
    takes = []
    for key, members in groups.items():
        chosen = {}
        for owner, action in members:
            chosen.setdefault(id(owner), (owner, action))
        stack = dict(active)
        stack.update(chosen)
        takes.append({'name': key, 'start': min(float(min(a.frame_range)) for _, a in chosen.values()),
                      'end': max(float(max(a.frame_range)) for _, a in chosen.values()),
                      'members': list(stack.values()),
                      'is_active': len(chosen) == len(active) and all(active.get(k, (None, None))[1] is a for k, (_, a) in chosen.items())})
    if not takes:
        scene = bpy.context.scene
        takes.append({'name': 'scene_timeline', 'start': float(scene.frame_start), 'end': float(scene.frame_end),
                      'members': [], 'is_active': True})
    takes.sort(key=lambda t: (not t['is_active'], t['name']))
    longest = max(t['end'] - t['start'] + 1 for t in takes)
    if longest > CORRUPT_FRAMES:
        raise AssetSkip(f'corrupt key times: a take spans {longest:.0f} frames')
    skipped = []
    if len(takes) > 1:
        base = _snapshot()
        kept, sigs = [], []
        for take in takes:
            sig = None
            try:
                _restore(base)
                activate(take)
                first = math.ceil(take['start'])
                span = max(0.0, min(float(window - 1), math.floor(take['end']) - first))
                frames = []
                for k in range(4):
                    set_frame(first + span * k / 3.0)
                    frames.append(evaluated_mesh(max_faces)[0])
                if len({len(f) for f in frames}) == 1:
                    sig = np.stack(frames)
            except Exception:  # noqa: BLE001 - a take that cannot be evaluated here is never called a duplicate
                sig = None
            dup = None
            if sig is not None:
                extent = float(np.ptp(sig.reshape(-1, 3), axis=0).max()) or 1.0
                dup = next((k['name'] for k, s in zip(kept, sigs) if s is not None and s.shape == sig.shape
                            and float(np.linalg.norm(sig - s, axis=-1).mean()) < 1e-3 * extent), None)
            if dup is not None:
                skipped.append({'take': safe_name(take['name']), 'reason': f'duplicate take of {dup!r}'})
                continue
            kept.append(take)
            sigs.append(sig)
        takes = kept
        _restore(base)
        bpy.context.scene.frame_set(int(bpy.context.scene.frame_start))
    return takes, skipped


def scene_fps():
    r = bpy.context.scene.render
    return float(r.fps) / float(r.fps_base or 1.0)


# ----------------------------------------------------------------------------------------------- normalization
def normalize(center, scale):
    """Parent every top-level object to an empty that maps the window into [-0.5, 0.5]^3."""
    scene = bpy.context.scene
    root = bpy.data.objects.new('A4D_Normalization', None)
    scene.collection.objects.link(root)
    root.matrix_world = Matrix.Translation(Vector([-c * scale for c in center])) @ Matrix.Scale(scale, 4)
    for obj in list(scene.objects):
        if obj is not root and obj.parent is None and not obj.name.startswith('A4D_'):
            obj.parent = root
            obj.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.view_layer.update()
    return root


def denormalize(root):
    for obj in list(root.children):
        obj.parent = None
    bpy.data.objects.remove(root, do_unlink=True)
    bpy.context.view_layer.update()
