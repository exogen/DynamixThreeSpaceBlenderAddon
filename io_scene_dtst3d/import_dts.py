import bpy, mathutils, bmesh
import json
import os
import time

from io_scene_dtst3d.tsshape import *
from io_scene_dtst3d.tsmateriallist import TSMaterialFlags

######################################################
# HELPERS
######################################################
def triangle_strip_to_list(strip, clockwise):
    """convert a strip of triangles into a list of triangles"""
    triangle_list = []
    for v in range(len(strip) - 2):
        if clockwise:
            triangle_list.extend([strip[v+1], strip[v], strip[v+2]])
        else:
            triangle_list.extend([strip[v], strip[v+1], strip[v+2]])
        clockwise = not clockwise

    return triangle_list


def set_material_blended(mtl, shadow='HASHED'):
    """Set a material to use alpha blending, compatible with Blender 4.2+."""
    # blend_method renamed to surface_render_method in Blender 4.2+
    if hasattr(mtl, 'surface_render_method'):
        mtl.surface_render_method = 'BLENDED'
    elif hasattr(mtl, 'blend_method'):
        mtl.blend_method = 'BLEND'
        mtl.shadow_method = shadow  # Removed in 4.2+


# Module-level cache: (name, flags) -> Blender material
_material_cache: dict = {}

def create_material(material_name, original_path=None, flags=0):
    cache_key = (material_name, flags)
    cached = _material_cache.get(cache_key)
    if cached is not None:
        try:
            _ = cached.name  # Validate reference is still live
            return cached
        except ReferenceError:
            pass

    mtl = bpy.data.materials.new(name=material_name)
    mtl.diffuse_color = (1.0, 1.0, 1.0, 1.0)
    mtl.specular_intensity = 0
    mtl.use_nodes = True
    mtl.use_backface_culling = True

    # Store original path as custom property for glTF export
    if original_path is not None:
        mtl["resource_path"] = original_path

    # Store flags as custom properties for glTF export (both bitmask and names)
    if flags:
        mtl["flags"] = flags
        flag_names = TSMaterialFlags.get_flag_names(flags)
        if flag_names:
            mtl["flag_names"] = flag_names

    # Apply visual properties based on flags
    if flags & TSMaterialFlags.Translucent:
        set_material_blended(mtl)
        mtl.use_backface_culling = False

    if flags & TSMaterialFlags.Additive:
        set_material_blended(mtl, shadow='NONE')

    if flags & TSMaterialFlags.SelfIlluminating:
        # Make material emissive (unlit appearance)
        nodes = mtl.node_tree.nodes
        principled = nodes.get("Principled BSDF")
        if principled:
            # Set emission strength to 1 for unlit look
            principled.inputs["Emission Strength"].default_value = 1.0

    _material_cache[cache_key] = mtl
    return mtl


def translate_uv(uv):
    # Clamp extreme values that might be sentinel/placeholder values in the source file
    u = uv[0] if abs(uv[0]) < 1e10 else 0.0
    v = uv[1] if abs(uv[1]) < 1e10 else 0.0
    return (u, 1.0 - v)


def translate_vert(vert):
    # DTS uses a different coordinate system - negate X and Y to match Blender
    return (-vert[0], -vert[1], vert[2])


def quat_multiply(q1, q2):
    """Multiply two quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    )


def quat_rotate_vec(q, v):
    """Rotate vector v by quaternion q (w, x, y, z). Uses SDK's apply formula."""
    w, x, y, z = q
    vx, vy, vz = v

    # SDK's Quaternion::apply formula
    # middle = q * v (treating v as quaternion with w=0)
    middle_x = y * vz - z * vy + w * vx
    middle_y = z * vx - x * vz + w * vy
    middle_z = x * vy - y * vx + w * vz
    middle_w = -x * vx - y * vy - z * vz

    # conjugate of q
    conj_x, conj_y, conj_z, conj_w = -x, -y, -z, w

    # result = middle * conj
    result_x = middle_w * conj_x + middle_x * conj_w + middle_y * conj_z - middle_z * conj_y
    result_y = middle_w * conj_y + middle_y * conj_w + middle_z * conj_x - middle_x * conj_z
    result_z = middle_w * conj_z + middle_z * conj_w + middle_x * conj_y - middle_y * conj_x

    return (result_x, result_y, result_z)


def dts_trans_to_blender(trans):
    """Convert DTS translation to Blender coordinates."""
    return (-trans[0], -trans[1], trans[2])


def dts_quat_to_blender(quat):
    """Convert DTS quaternion (w,x,y,z) to Blender quaternion.

    When negating X and Y axes, the rotation direction reverses, which is
    achieved by negating the Z component of the quaternion axis.
    """
    w, x, y, z = quat
    return (w, x, y, -z)


def get_node_world_transform(shape, node_index):
    """Compute world position and rotation for a node by walking up the parent chain.
    All math is done in Blender coordinate space for correct results."""
    # Build path from node to root
    path = []
    n = node_index
    while n >= 0:
        path.append(n)
        n = shape.nodes[n].parent_index

    # Traverse from root to node, accumulating transforms in Blender space
    world_trans = (0.0, 0.0, 0.0)
    world_rot = (1.0, 0.0, 0.0, 0.0)  # identity (w, x, y, z)

    for idx in reversed(path):
        node = shape.nodes[idx]
        # Convert DTS node transform to Blender space
        node_trans = dts_trans_to_blender(node.translation)
        qf = node.rotation.to_quat_f()
        node_rot = dts_quat_to_blender((qf.w, qf.x, qf.y, qf.z))

        # Apply accumulated rotation to child translation, then add
        rotated_trans = quat_rotate_vec(world_rot, node_trans)
        world_trans = (
            world_trans[0] + rotated_trans[0],
            world_trans[1] + rotated_trans[1],
            world_trans[2] + rotated_trans[2]
        )

        # Multiply rotations: accumulated * child
        world_rot = quat_multiply(world_rot, node_rot)

    return world_trans, world_rot


def transform_vert_to_world(vert, world_trans, world_rot):
    """Transform a vertex from node-local space to world space in Blender coords."""
    # Convert vertex to Blender space first
    blender_vert = dts_trans_to_blender(vert)
    # Rotate by world rotation (already in Blender space)
    rotated_v = quat_rotate_vec(world_rot, blender_vert)
    # Add world translation (already in Blender space)
    return (
        rotated_v[0] + world_trans[0],
        rotated_v[1] + world_trans[1],
        rotated_v[2] + world_trans[2]
    )


######################################################
# IMPORT
######################################################
def apply_node_transform_to_object(shape_node, ob):
    ob.location = translate_vert(shape_node.translation)

    # Convert DTS quaternion to Blender coordinate system.
    # Since we negate X and Y for positions (translate_vert), we must also
    # transform rotations. Negating X and Y reverses all rotation directions,
    # which is achieved by taking the quaternion conjugate (negating x, y, z).
    rotation_quaternion = shape_node.rotation.to_quat_f()

    ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = mathutils.Quaternion((rotation_quaternion.w,
                                                   -rotation_quaternion.x,
                                                   -rotation_quaternion.y,
                                                   -rotation_quaternion.z))


def create_dummy_object_from_shape_object(shape, shape_object, world_transform=None):
    scn = bpy.context.scene

    shape_object_name = shape.names[shape_object.name_index]

    # create empty object for non-mesh nodes (mount points, cameras, etc.)
    ob = bpy.data.objects.new(shape_object_name, None)
    ob.empty_display_type = 'ARROWS'
    ob.empty_display_size = 0.1

    if world_transform is not None:
        world_trans, world_rot = world_transform
        ob.location = mathutils.Vector(world_trans)
        ob.rotation_mode = 'QUATERNION'
        ob.rotation_quaternion = mathutils.Quaternion(world_rot)
    else:
        shape_node = shape.nodes[shape_object.node_index]
        apply_node_transform_to_object(shape_node, ob)

    scn.collection.objects.link(ob)

    return ob


def create_mesh_object_from_shape_object(shape, shape_object, shape_mesh_index, merge_verts=True, world_transform=None):
    """Create a mesh object from a DTS shape object.

    Args:
        shape: The TSShape containing the mesh data
        shape_object: The shape object to create mesh from
        shape_mesh_index: Index of the mesh within the shape object
        merge_verts: If True, merge vertices with same position and normal
        world_transform: If provided, (world_trans, world_rot) tuple to transform
          vertices to world space. If None, vertices stay in local space.
    """
    scn = bpy.context.scene

    shape_node = shape.nodes[shape_object.node_index]
    shape_object_name = shape.names[shape_object.name_index]
    shape_mesh = shape.meshes[shape_object.start_mesh_index + shape_mesh_index]

    # create material remap
    material_remap = {}

    # create blender mesh
    me = bpy.data.meshes.new('DTSMesh' + str(shape_object.start_mesh_index + shape_mesh_index))

    bm = bmesh.new()
    bm.from_mesh(me)

    uv_layer = None
    uv2_layer = None
    vc_layer = None

    # Create UV layers if any UV data exists (may have fewer UVs than verts for animated meshes)
    if len(shape_mesh.tvertices) > 0:
        uv_layer = bm.loops.layers.uv.new()
    if len(shape_mesh.t2vertices) > 0:
        uv2_layer = bm.loops.layers.uv.new()
    if len(shape_mesh.colors) == len(shape_mesh.vertices):
        vc_layer = bm.loops.layers.color.new()

    # create object at world origin (vertices will be in world space)
    ob = bpy.data.objects.new(shape_object_name, me)
    scn.collection.objects.link(ob)

    # remap to merge verts with same normals for Blender because DTS is a game-ready format
    # which requires unique vertices for each combination of TVerts/Normals
    vertex_count = len(shape_mesh.vertices)
    vert_remap = {}
    vertices = []

    if merge_verts:
        for x in range(vertex_count):
            position = shape_mesh.vertices[x]
            normal = shape_mesh.normals[x]
            key = (position, normal)
            if not key in vert_remap:
                vert_remap[key] = len(vert_remap)
                if world_transform is not None:
                    world_trans, world_rot = world_transform
                    vert_pos = transform_vert_to_world(position, world_trans, world_rot)
                else:
                    vert_pos = translate_vert(position)
                vertices.append(bm.verts.new(vert_pos))
    else:
        for x in range(vertex_count):
            position = shape_mesh.vertices[x]
            if world_transform is not None:
                world_trans, world_rot = world_transform
                vert_pos = transform_vert_to_world(position, world_trans, world_rot)
            else:
                vert_pos = translate_vert(position)
            vertices.append(bm.verts.new(vert_pos))

    # assemble blender mesh
    mesh_indices = shape_mesh.indices

    for prim in shape_mesh.primitives:
        # Skip material setup if primitive has NoMaterial flag set
        if prim.has_no_material:
            # NoMaterial flag is set - this primitive intentionally has no material
            # (common for mount points, collision meshes, etc.)
            # Use None in the remap to indicate no material should be assigned
            if prim.material_index not in material_remap:
                material_remap[prim.material_index] = None
        elif prim.material_index not in material_remap:
            # Check if material index is valid
            if prim.material_index < len(shape.materials):
                ts_material = shape.materials[prim.material_index]
                original_path = ts_material.name
                material_flags = ts_material.flags
                # Split on both forward and back slashes to get basename
                material_name = original_path.replace('\\', '/').split('/')[-1]
            else:
                # Material index is out of range and NoMaterial flag is NOT set
                # This indicates actual data corruption or an exporter bug
                print(f"Warning: Material index {prim.material_index} out of range (have {len(shape.materials)} materials), using default")
                material_name = "default_material"
                original_path = None
                material_flags = 0

            material_remap[prim.material_index] = len(ob.data.materials)
            ob.data.materials.append(create_material(material_name, original_path, material_flags))

        if prim.type == TSDrawPrimitiveType.Triangles or prim.type == TSDrawPrimitiveType.Strip:
            # get raw primitive indices (original mesh indices for UV/color lookup)
            orig_indices = []
            if prim.type == TSDrawPrimitiveType.Triangles:
                orig_indices = list(mesh_indices[prim.start:prim.start+prim.num_elements])
            else:
                strip_indices = mesh_indices[prim.start:prim.start+prim.num_elements]
                orig_indices = triangle_strip_to_list(strip_indices, False)

            # remap indices for vertex lookup (only affects which bmesh vert to use)
            vert_indices = orig_indices.copy()
            if merge_verts:
                for x in range(len(vert_indices)):
                    vert_index = vert_indices[x]
                    position = shape_mesh.vertices[vert_index]
                    normal = shape_mesh.normals[vert_index]
                    key = (position, normal)
                    vert_indices[x] = vert_remap[key]

            # create faces
            for x in range(0, len(vert_indices), 3):
                # Use vert_indices for bmesh vertices
                vi = (vert_indices[x + 2], vert_indices[x + 1], vert_indices[x])
                # Use orig_indices for UV/color lookup
                oi = (orig_indices[x + 2], orig_indices[x + 1], orig_indices[x])
                try:
                    bmverts = (vertices[vi[0]], vertices[vi[1]], vertices[vi[2]])
                    face = bm.faces.new(bmverts)

                    if uv_layer is not None:
                        num_uvs = len(shape_mesh.tvertices)
                        for y in range(3):
                            # Use modulo for animated meshes where UVs are per-base-vertex
                            uv_idx = oi[y] % num_uvs
                            face.loops[y][uv_layer].uv = translate_uv(shape_mesh.tvertices[uv_idx])
                    if uv2_layer is not None:
                        num_uvs2 = len(shape_mesh.t2vertices)
                        for y in range(3):
                            uv_idx = oi[y] % num_uvs2
                            face.loops[y][uv2_layer].uv = translate_uv(shape_mesh.t2vertices[uv_idx])
                    if vc_layer is not None:
                        for y in range(3):
                            face.loops[y][vc_layer] = shape_mesh.colors[oi[y]]

                    # Only set material_index if primitive has a material assigned
                    mat_idx = material_remap.get(prim.material_index)
                    if mat_idx is not None:
                        face.material_index = mat_idx
                    face.smooth = True
                except Exception as e:
                    print(str(e))
        else:
            print(f"Unsupported prim type {prim.type}, ignoring.")

    # calculate normals
    bm.normal_update()

    # free resources
    bm.to_mesh(me)
    bm.free()

    return ob


######################################################
# IMPORT
######################################################
def load_dts(filepath,
             context,
             merge_verts=True,
             import_animations=True,
             import_sequences=True,
             dsq_name_from_filename=False):

    print("importing DTS: %r..." % (filepath))

    time1 = time.perf_counter()

    # Import with animation support
    read_dts_file_with_animations(filepath, merge_verts, import_animations, import_sequences, dsq_name_from_filename)

    print(" done in %.4f sec." % (time.perf_counter() - time1))


######################################################
# ANIMATION IMPORT
######################################################
def dts_quat_to_blender_quat(dts_quat):
    """Convert a DTS TQuaternionF to a Blender Quaternion.

    DTS uses (x, y, z, w) internally but we receive TQuaternionF which has x,y,z,w attributes.
    Blender uses (w, x, y, z) and we need to account for coordinate system change.
    """
    # DTS Y/Z axes map to Blender with Z negated for the quaternion axis.
    return mathutils.Quaternion((dts_quat.w, dts_quat.x, dts_quat.y, -dts_quat.z))


def dts_trans_to_blender_vec(trans):
    """Convert a DTS translation tuple to a Blender Vector."""
    return mathutils.Vector((-trans[0], -trans[1], trans[2]))


def create_armature_from_nodes(shape, armature_name="DTSArmature"):
    """Create a Blender armature from DTS node hierarchy.

    DTS nodes store local transforms (relative to parent). We compose the
    parent chain to get world-space positions and orientations, then set
    edit bones accordingly. The edit bone rest pose IS the DTS default pose,
    so animation keyframes can be expressed as deltas from rest.

    Returns:
        Tuple of (armature_object, bone_name_to_node_index_map)
    """
    scn = bpy.context.scene

    # Create armature and object
    armature = bpy.data.armatures.new(armature_name)
    armature_obj = bpy.data.objects.new(armature_name, armature)
    scn.collection.objects.link(armature_obj)

    # Compute world transforms by composing parent chain.
    # DTS guarantees parent-before-child ordering.
    world_transforms = {}  # node_index -> 4x4 Matrix
    for node_index, node in enumerate(shape.nodes):
        local_trans = dts_trans_to_blender_vec(node.translation)
        local_rot = dts_quat_to_blender_quat(node.rotation.to_quat_f())

        local_mat = local_rot.to_matrix().to_4x4()
        local_mat.translation = local_trans

        if node.parent_index >= 0 and node.parent_index in world_transforms:
            world_mat = world_transforms[node.parent_index] @ local_mat
        else:
            world_mat = local_mat

        world_transforms[node_index] = world_mat

    # Enter edit mode to create bones
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode='EDIT')

    edit_bones = armature.edit_bones
    bone_map = {}  # node_index -> edit_bone
    bone_length = 0.1

    for node_index, node in enumerate(shape.nodes):
        node_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_index}"

        bone = edit_bones.new(node_name)
        bone_map[node_index] = bone

        world_mat = world_transforms[node_index]
        world_pos = world_mat.translation
        world_rot = world_mat.to_quaternion()

        # Set bone position and direction from world transform.
        # Bone Y axis = head→tail direction, Z axis set via align_roll.
        bone.head = world_pos
        bone.tail = world_pos + world_rot @ mathutils.Vector((0, bone_length, 0))
        bone.align_roll(world_rot @ mathutils.Vector((0, 0, 1)))

    # Set up parent relationships
    for node_index, node in enumerate(shape.nodes):
        if node.parent_index >= 0 and node.parent_index in bone_map:
            bone_map[node_index].parent = bone_map[node.parent_index]

    # Exit edit mode
    bpy.ops.object.mode_set(mode='OBJECT')

    # Set rotation mode to quaternion for all pose bones (no pose rotation
    # needed — the rest pose already encodes the DTS default transforms)
    bpy.ops.object.mode_set(mode='POSE')
    for pose_bone in armature_obj.pose.bones:
        pose_bone.rotation_mode = 'QUATERNION'
    bpy.ops.object.mode_set(mode='OBJECT')

    # Create mapping from bone name to node index
    bone_name_to_node = {}
    for node_index, node in enumerate(shape.nodes):
        node_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_index}"
        bone_name_to_node[node_name] = node_index

    return armature_obj, bone_name_to_node


def create_animations_for_armature(shape, armature_obj, bone_name_to_node):
    """Create Blender actions from DTS sequences.

    Args:
        shape: The TSShape containing animation data
        armature_obj: The Blender armature object
        bone_name_to_node: Mapping from bone names to node indices
    """
    if not shape.sequences:
        return

    # Create reverse mapping: node_index -> bone_name
    node_to_bone_name = {v: k for k, v in bone_name_to_node.items()}

    for seq in shape.sequences:
        seq_name = shape.names[seq.name_index] if seq.name_index >= 0 else "Unnamed"

        # Check if this sequence has any node animation
        has_rotation = seq.rotation_matters.count() > 0
        has_translation = seq.translation_matters.count() > 0

        if not has_rotation and not has_translation:
            has_vis = seq.vis_matters.count() > 0
            has_ifl = seq.ifl_matters.count() > 0
            has_frame = seq.frame_matters.count() > 0
            if not has_vis and not has_ifl and not has_frame:
                print(f"Skipping sequence '{seq_name}': no animation data")
                continue
            if seq.duration <= 0:
                print(f"Skipping sequence '{seq_name}': zero duration")
                continue
            first_bone = next(iter(bone_name_to_node), None)
            if first_bone is None:
                continue

            print(f"Creating placeholder animation '{seq_name}': "
                  f"duration={seq.duration:.4f}s (IFL/visibility only)")
            action = bpy.data.actions.new(name=seq_name)
            action.use_fake_user = True
            fps = 30.0
            end_frame = seq.duration * fps
            fc = action.fcurves.new(
                data_path=f'pose.bones["{first_bone}"].location', index=0)
            fc.keyframe_points.add(2)
            fc.keyframe_points[0].co = (0, 0.0)
            fc.keyframe_points[0].interpolation = 'LINEAR'
            fc.keyframe_points[1].co = (end_frame, 0.0)
            fc.keyframe_points[1].interpolation = 'LINEAR'
            fc.update()
            continue

        # Create a new action for this sequence
        action = bpy.data.actions.new(name=seq_name)
        action.use_fake_user = True  # Prevent deletion

        # Calculate frame rate (assume 30 fps for now)
        fps = 30.0
        is_cyclic = seq.is_cyclic()
        is_blend = seq.is_blend()

        flags_str = []
        if is_cyclic: flags_str.append("cyclic")
        if is_blend: flags_str.append("blend")
        flags_info = f" [{', '.join(flags_str)}]" if flags_str else ""
        print(f"Creating animation '{seq_name}'{flags_info}: {seq.num_keyframes} keyframes, "
              f"{seq.rotation_matters.count()} rot nodes, {seq.translation_matters.count()} trans nodes")

        # Cyclic sequences have N intervals for N keyframes (the Nth interval
        # wraps from kf[N-1] back to kf[0]). Non-cyclic have N-1 intervals.
        if is_cyclic and seq.num_keyframes > 1:
            frame_duration = seq.duration / seq.num_keyframes
        else:
            frame_duration = seq.duration / max(seq.num_keyframes - 1, 1) if seq.num_keyframes > 1 else seq.duration

        # For normal (non-blend) sequences, DTS keyframes are absolute local
        # transforms that replace the node's default. Blender pose channels are
        # relative to the bone's rest pose (which IS the DTS default), so:
        #   pose_rotation    = default_local_rot⁻¹ * anim_local_rot
        #   pose_translation = default_local_rot⁻¹ @ (anim_local_pos - default_local_pos)
        #
        # For blend sequences (SequenceFlags.Blend / 0x8), keyframes are DELTA
        # transforms that get right-multiplied onto the existing node transform:
        #   mNodeTransforms[i] = mNodeTransforms[i] * blendMatrix
        # The deltas are already relative to identity, so in Blender's pose
        # space (also relative to rest) we use them directly after coordinate
        # conversion — no default transform subtraction needed.

        # Process rotation keyframes
        # Use bulk keyframe insertion for performance (10-100x faster than insert())
        if has_rotation:
            rot_num = 0  # Index within the rotation_matters set
            for node_index in seq.rotation_matters:
                bone_name = node_to_bone_name.get(node_index)
                if bone_name is None:
                    rot_num += 1
                    continue

                # Default local rotation for this node (not needed for blend)
                node = shape.nodes[node_index]
                if not is_blend:
                    default_rot = dts_quat_to_blender_quat(node.rotation.to_quat_f())
                    default_rot_inv = default_rot.inverted()

                # Create F-curves for quaternion rotation (w, x, y, z)
                data_path = f'pose.bones["{bone_name}"].rotation_quaternion'
                fcurves = [action.fcurves.new(data_path=data_path, index=i) for i in range(4)]

                # Pre-allocate keyframes. Cyclic sequences get one extra keyframe
                # that duplicates kf[0] at the end so the glTF player can
                # interpolate the wrap-around interval (kf[N-1] → kf[0]).
                num_blender_kf = seq.num_keyframes + (1 if is_cyclic else 0)
                for fc in fcurves:
                    fc.keyframe_points.add(num_blender_kf)

                # Set keyframe coordinates directly.
                # Track previous quaternion to fix sign discontinuities:
                # q and -q are the same rotation, but interpolating between
                # opposite-sign quaternions takes the "long way around",
                # causing wild jitter. Ensure consecutive keyframes have
                # positive dot product (same hemisphere).
                prev_rot = None
                for keyframe_num in range(seq.num_keyframes):
                    frame = keyframe_num * frame_duration * fps

                    anim_rot = dts_quat_to_blender_quat(
                        shape.get_rotation(seq, keyframe_num, rot_num))
                    # Blend: delta used directly; normal: convert absolute to pose-relative
                    pose_rot = anim_rot if is_blend else default_rot_inv @ anim_rot

                    # Flip quaternion sign if needed for consistent interpolation
                    if prev_rot is not None and pose_rot.dot(prev_rot) < 0:
                        pose_rot.negate()
                    prev_rot = pose_rot.copy()

                    # Set keyframe coordinates (co is (frame, value) tuple)
                    fcurves[0].keyframe_points[keyframe_num].co = (frame, pose_rot.w)
                    fcurves[1].keyframe_points[keyframe_num].co = (frame, pose_rot.x)
                    fcurves[2].keyframe_points[keyframe_num].co = (frame, pose_rot.y)
                    fcurves[3].keyframe_points[keyframe_num].co = (frame, pose_rot.z)

                # Cyclic wrap-around: duplicate kf[0] at the end of the clip
                if is_cyclic:
                    wrap_frame = seq.num_keyframes * frame_duration * fps
                    anim_rot = dts_quat_to_blender_quat(
                        shape.get_rotation(seq, 0, rot_num))
                    pose_rot = anim_rot if is_blend else default_rot_inv @ anim_rot
                    if prev_rot is not None and pose_rot.dot(prev_rot) < 0:
                        pose_rot.negate()
                    kf_idx = seq.num_keyframes
                    fcurves[0].keyframe_points[kf_idx].co = (wrap_frame, pose_rot.w)
                    fcurves[1].keyframe_points[kf_idx].co = (wrap_frame, pose_rot.x)
                    fcurves[2].keyframe_points[kf_idx].co = (wrap_frame, pose_rot.y)
                    fcurves[3].keyframe_points[kf_idx].co = (wrap_frame, pose_rot.z)

                # Update fcurves after bulk edit
                for fc in fcurves:
                    fc.update()

                rot_num += 1

        # Process translation keyframes
        if has_translation:
            trans_num = 0  # Index within the translation_matters set
            for node_index in seq.translation_matters:
                bone_name = node_to_bone_name.get(node_index)
                if bone_name is None:
                    trans_num += 1
                    continue

                # Default local transform for this node (not needed for blend)
                node = shape.nodes[node_index]
                if not is_blend:
                    default_trans = dts_trans_to_blender_vec(node.translation)
                    default_rot_inv = dts_quat_to_blender_quat(
                        node.rotation.to_quat_f()).inverted()

                # Create F-curves for location (x, y, z)
                data_path = f'pose.bones["{bone_name}"].location'
                fcurves = [action.fcurves.new(data_path=data_path, index=i) for i in range(3)]

                # Pre-allocate keyframes (extra wrap-around for cyclic)
                num_blender_kf = seq.num_keyframes + (1 if is_cyclic else 0)
                for fc in fcurves:
                    fc.keyframe_points.add(num_blender_kf)

                # Set keyframe coordinates directly
                for keyframe_num in range(seq.num_keyframes):
                    frame = keyframe_num * frame_duration * fps

                    anim_trans = dts_trans_to_blender_vec(
                        shape.get_translation(seq, keyframe_num, trans_num))
                    # Blend: delta used directly; normal: convert absolute to pose-relative
                    pose_loc = anim_trans if is_blend else default_rot_inv @ (anim_trans - default_trans)

                    # Set keyframe coordinates
                    fcurves[0].keyframe_points[keyframe_num].co = (frame, pose_loc.x)
                    fcurves[1].keyframe_points[keyframe_num].co = (frame, pose_loc.y)
                    fcurves[2].keyframe_points[keyframe_num].co = (frame, pose_loc.z)

                # Cyclic wrap-around: duplicate kf[0] at the end of the clip
                if is_cyclic:
                    wrap_frame = seq.num_keyframes * frame_duration * fps
                    anim_trans = dts_trans_to_blender_vec(
                        shape.get_translation(seq, 0, trans_num))
                    pose_loc = anim_trans if is_blend else default_rot_inv @ (anim_trans - default_trans)
                    kf_idx = seq.num_keyframes
                    fcurves[0].keyframe_points[kf_idx].co = (wrap_frame, pose_loc.x)
                    fcurves[1].keyframe_points[kf_idx].co = (wrap_frame, pose_loc.y)
                    fcurves[2].keyframe_points[kf_idx].co = (wrap_frame, pose_loc.z)

                # Update fcurves after bulk edit
                for fc in fcurves:
                    fc.update()

                trans_num += 1

        # Set interpolation mode for all keyframes
        for fcurve in action.fcurves:
            for kf in fcurve.keyframe_points:
                kf.interpolation = 'LINEAR'

        print(f"  Created action '{seq_name}' with {len(action.fcurves)} F-curves")

    # Bind all actions to the armature so glTF export discovers them.
    # In Blender 4.5+, each action needs a slot binding to the target object;
    # assigning via animation_data.action creates that binding.
    if bpy.data.actions:
        if armature_obj.animation_data is None:
            armature_obj.animation_data_create()
        seq_names = {shape.names[s.name_index] for s in shape.sequences if s.name_index >= 0}
        for action in bpy.data.actions:
            if action.name in seq_names:
                armature_obj.animation_data.action = action


def read_dts_file_with_animations(filepath, merge_verts=True, import_animations=True, import_sequences=True, dsq_name_from_filename=False):
    """Import DTS file with optional animation support."""
    time1 = time.perf_counter()

    # Read shape
    shape = TSShape()
    shape.read_from_path(filepath)

    # Auto-discover and load DSQ sequence files
    if import_sequences:
        dsq_dir = os.path.dirname(filepath)
        dts_stem = os.path.splitext(os.path.basename(filepath))[0]
        prefix = dts_stem.lower() + "_"
        try:
            dsq_entries = sorted(os.listdir(dsq_dir))
        except OSError as e:
            print(f"  Warning: Could not scan for DSQ files: {e}")
            dsq_entries = []
        for entry in dsq_entries:
            if entry.lower().startswith(prefix) and entry.lower().endswith(".dsq"):
                dsq_path = os.path.join(dsq_dir, entry)
                # Derive sequence name from filename: strip DTS prefix and .dsq extension
                name_override = None
                if dsq_name_from_filename:
                    name_override = entry[len(prefix):-4]
                print(f"  Loading DSQ: {entry}" + (f" (as '{name_override}')" if name_override else ""))
                try:
                    shape.read_dsq(dsq_path, name_override=name_override)
                except Exception as e:
                    print(f"  Warning: Failed to load DSQ {entry}: {e}")

    print("   parsed shape file in %.4f sec." % (time.perf_counter() - time1))
    time1 = time.perf_counter()

    # Report sequences found
    for sequence in shape.sequences:
        if sequence.name_index >= 0:
            sequence_name = shape.names[sequence.name_index]
            print(f"Found sequence: {sequence_name}, {sequence.num_keyframes} keyframes")
        else:
            print(f"Found unnamed sequence with {sequence.num_keyframes} keyframes")

    armature_obj = None
    bone_name_to_node = None

    # Always create armature from node hierarchy to preserve skeleton structure
    # (bones like Mount0, Eye, Cam, etc.) even when no animations exist
    if shape.nodes:
        print("Creating armature from node hierarchy...")
        armature_obj, bone_name_to_node = create_armature_from_nodes(shape)

    # Build vis animation lookup: object_index -> (vis_values, duration, cyclic, seq_name)
    # First sequence wins per object (multiple sequences animating the same
    # object's vis is rare; keeping the first avoids silent data loss).
    vis_animation_map = {}
    for seq in shape.sequences:
        if seq.vis_matters.count() == 0:
            continue
        seq_name = shape.names[seq.name_index] if seq.name_index >= 0 else "Unnamed"
        num_objects = len(shape.objects)
        for obj_index in seq.vis_matters:
            # Skip decal indices (deprecated, but their bits remain in matters sets)
            if obj_index >= num_objects:
                continue
            if obj_index in vis_animation_map:
                continue
            vis_values = shape.get_vis_keyframes(seq, obj_index)
            vis_animation_map[obj_index] = (vis_values, seq.duration, seq.is_cyclic(), seq_name)

    # Build IFL animation lookup: object_index -> (seq_name, seq_duration, cyclic)
    # Maps material_slot -> ifl_index from the IflMaterial entries.
    slot_to_ifl_idx = {}
    for ifl_idx, ifl_mat in enumerate(shape.ifl_materials):
        slot_to_ifl_idx[ifl_mat.material_slot] = ifl_idx

    # Maps ifl_index -> controlling sequence info (first sequence wins).
    ifl_to_seq = {}
    for seq in shape.sequences:
        if seq.ifl_matters.count() == 0:
            continue
        seq_name = shape.names[seq.name_index] if seq.name_index >= 0 else "Unnamed"
        for ifl_idx in seq.ifl_matters:
            if ifl_idx not in ifl_to_seq:
                ifl_to_seq[ifl_idx] = (seq_name, seq.duration, seq.is_cyclic(), seq.tool_begin)

    # Maps object_index -> controlling sequence for that object's IFL material.
    ifl_animation_map = {}
    for obj_idx, obj in enumerate(shape.objects):
        if obj.num_meshes == 0:
            continue
        mesh = shape.meshes[obj.start_mesh_index]
        if not hasattr(mesh, 'primitives'):
            continue
        for prim in mesh.primitives:
            mat_slot = prim.material_index
            if mat_slot in slot_to_ifl_idx:
                ifl_idx = slot_to_ifl_idx[mat_slot]
                if ifl_idx in ifl_to_seq:
                    ifl_animation_map[obj_idx] = ifl_to_seq[ifl_idx]
                    break

    # Create objects for each DTS object
    for shape_index, shape_object in enumerate(shape.objects):
        shape_object_name = shape.names[shape_object.name_index]
        print(f"Importing shape object {shape_object_name} with {shape_object.num_meshes} meshes")

        created_object = None

        if shape_object.num_meshes > 0:
            shape_mesh = shape.meshes[shape_object.start_mesh_index]

            if isinstance(shape_mesh, TSSkinnedMesh):
                # Skinned mesh vertices are in bind-pose object space.
                # Don't apply the node's world transform — skinning handles positioning.
                # Only the DTS→Blender coordinate conversion (translate_vert) is applied.
                created_object = create_mesh_object_from_shape_object(shape, shape_object, 0, merge_verts, world_transform=None)
            elif isinstance(shape_mesh, (TSMesh, TSSortedMesh)):
                # Non-skinned mesh vertices are in node-local space.
                # Transform to world space for correct positioning.
                world_transform = get_node_world_transform(shape, shape_object.node_index)
                created_object = create_mesh_object_from_shape_object(shape, shape_object, 0, merge_verts, world_transform=world_transform)

            elif isinstance(shape_mesh, TSNullMesh):
                # Create an empty for null mesh objects (mount points, collision, etc.)
                world_transform = get_node_world_transform(shape, shape_object.node_index)
                created_object = create_dummy_object_from_shape_object(shape, shape_object, world_transform=world_transform)
            else:
                print(f"Not creating object for {shape_object_name}: unsupported TSMesh type")
        else:
            # Create an empty for objects with no meshes (mount points, etc.)
            world_transform = get_node_world_transform(shape, shape_object.node_index)
            created_object = create_dummy_object_from_shape_object(shape, shape_object, world_transform=world_transform)

        # Set object state custom properties (vis, frame, matFrame) for glTF export
        if created_object and shape_index < len(shape.object_states):
            state = shape.object_states[shape_index]
            created_object["vis"] = state.vis
            created_object["frame"] = state.frame
            created_object["matFrame"] = state.mat_frame

            # Apply visual alpha when partially visible
            if 0.0 < state.vis < 1.0 and created_object.data and hasattr(created_object.data, 'materials'):
                for mtl in created_object.data.materials:
                    if mtl is not None:
                        mtl.diffuse_color = (*mtl.diffuse_color[:3], state.vis)
                        set_material_blended(mtl)
                        mtl.use_backface_culling = False
                        # Set Principled BSDF alpha input
                        if mtl.use_nodes and mtl.node_tree:
                            principled = mtl.node_tree.nodes.get("Principled BSDF")
                            if principled:
                                principled.inputs["Alpha"].default_value = state.vis

        # Set vis animation keyframe data as custom properties for glTF export
        if created_object and shape_index in vis_animation_map:
            vis_values, duration, cyclic, seq_name = vis_animation_map[shape_index]
            created_object["vis_keyframes"] = vis_values
            created_object["vis_duration"] = duration
            created_object["vis_cyclic"] = int(cyclic)
            created_object["vis_sequence"] = seq_name

        # Set IFL sequence info for glTF export
        if created_object and shape_index in ifl_animation_map:
            seq_name, duration, cyclic, tool_begin = ifl_animation_map[shape_index]
            created_object["ifl_sequence"] = seq_name
            created_object["ifl_duration"] = duration
            created_object["ifl_cyclic"] = int(cyclic)
            created_object["ifl_tool_begin"] = tool_begin

        # Set up skinning (vertex groups + armature modifier) for skinned meshes
        if created_object and armature_obj and shape_object.num_meshes > 0:
            shape_mesh = shape.meshes[shape_object.start_mesh_index]
            if isinstance(shape_mesh, TSSkinnedMesh) and shape_mesh.node_indices:
                # Build DTS vertex → Blender vertex index mapping
                # (accounts for vertex merging during mesh creation)
                if merge_verts:
                    vert_remap = {}
                    dts_to_blender = []
                    for dts_idx in range(len(shape_mesh.vertices)):
                        key = (shape_mesh.vertices[dts_idx], shape_mesh.normals[dts_idx])
                        if key not in vert_remap:
                            vert_remap[key] = len(vert_remap)
                        dts_to_blender.append(vert_remap[key])
                else:
                    dts_to_blender = list(range(len(shape_mesh.vertices)))

                # Create vertex groups (one per bone in the skin's node list)
                for local_bone_idx, node_idx in enumerate(shape_mesh.node_indices):
                    if node_idx < len(shape.nodes):
                        node = shape.nodes[node_idx]
                        bone_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_idx}"
                        if bone_name not in created_object.vertex_groups:
                            created_object.vertex_groups.new(name=bone_name)

                # Assign weights from skinning data
                for i in range(len(shape_mesh.vertex_indices)):
                    dts_vert_idx = shape_mesh.vertex_indices[i]
                    local_bone_idx = shape_mesh.bone_indices[i]
                    weight = shape_mesh.weights[i]

                    if weight <= 0.0 or dts_vert_idx >= len(dts_to_blender):
                        continue
                    if local_bone_idx >= len(shape_mesh.node_indices):
                        continue

                    blender_vert_idx = dts_to_blender[dts_vert_idx]
                    node_idx = shape_mesh.node_indices[local_bone_idx]
                    if node_idx >= len(shape.nodes):
                        continue

                    node = shape.nodes[node_idx]
                    bone_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_idx}"
                    vg = created_object.vertex_groups.get(bone_name)
                    if vg:
                        vg.add([blender_vert_idx], weight, 'REPLACE')

                # Add Armature modifier
                mod = created_object.modifiers.new(name="Armature", type='ARMATURE')
                mod.object = armature_obj
                mod.use_vertex_groups = True
                mod.use_bone_envelopes = False

                print(f"  Skinned mesh '{shape_object_name}': {len(shape_mesh.node_indices)} bones, "
                      f"{len(shape_mesh.vertex_indices)} influences")

        # Parent object to armature
        if created_object and armature_obj and bone_name_to_node:
            node_index = shape_object.node_index
            node_name = shape.names[shape.nodes[node_index].name_index] if shape.nodes[node_index].name_index >= 0 else f"Node{node_index}"

            shape_mesh = shape.meshes[shape_object.start_mesh_index] if shape_object.num_meshes > 0 else None
            is_skinned = isinstance(shape_mesh, TSSkinnedMesh) if shape_mesh else False

            if is_skinned:
                # Skinned meshes: parent to armature object (not individual bone).
                # Vertex groups + armature modifier handle bone deformation.
                created_object.parent = armature_obj
                created_object.parent_type = 'OBJECT'
            elif node_name in armature_obj.pose.bones:
                # Non-skinned meshes/empties: parent to specific bone.
                # Vertices are already in world space, so set matrix_parent_inverse
                # to cancel the bone's rest transform + tail offset, preventing
                # the double-transform that would otherwise occur.
                created_object.parent = armature_obj
                created_object.parent_type = 'BONE'
                created_object.parent_bone = node_name
                bone = armature_obj.data.bones[node_name]
                tail_offset = mathutils.Matrix.Translation((0, bone.length, 0))
                created_object.matrix_parent_inverse = (bone.matrix_local @ tail_offset).inverted()

    print("   created objects in %.4f sec." % (time.perf_counter() - time1))
    time1 = time.perf_counter()

    # Create animations
    if import_animations and armature_obj:
        create_animations_for_armature(shape, armature_obj, bone_name_to_node)
        print("   created animations in %.4f sec." % (time.perf_counter() - time1))

    # Store the full DTS sequence-index-to-name mapping as a scene custom
    # property. This is exported as glTF scene-level extras so the renderer can
    # map ghost ThreadMask sequence indices (which reference the original DTS
    # order) back to animation names, even when some sequences were skipped
    # during conversion.
    if shape.sequences:
        seq_names = []
        seq_cyclic = []
        seq_blend = []
        for seq in shape.sequences:
            name = shape.names[seq.name_index] if seq.name_index >= 0 else ""
            seq_names.append(name)
            seq_cyclic.append(seq.is_cyclic())
            seq_blend.append(seq.is_blend())
        bpy.context.scene["dts_sequence_names"] = json.dumps(seq_names)
        bpy.context.scene["dts_sequence_cyclic"] = json.dumps(seq_cyclic)
        bpy.context.scene["dts_sequence_blend"] = json.dumps(seq_blend)

    return shape


def load(operator,
         context,
         filepath="",
         merge_verts=True,
         import_animations=True,
         import_sequences=True,
         dsq_name_from_filename=False,
         ):

    load_dts(filepath,
             context,
             merge_verts,
             import_animations,
             import_sequences,
             dsq_name_from_filename,
             )

    return {'FINISHED'}
