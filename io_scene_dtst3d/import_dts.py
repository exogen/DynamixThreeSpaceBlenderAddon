import bpy, mathutils, bmesh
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


def create_material(material_name, original_path=None, flags=0):
    # Try to get existing material
    mtl = bpy.data.materials.get(material_name)
    if mtl is None:
        # Material doesn't exist, create a new one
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
            # blend_method renamed to surface_render_method in Blender 4.2+
            if hasattr(mtl, 'surface_render_method'):
                mtl.surface_render_method = 'BLENDED'
            elif hasattr(mtl, 'blend_method'):
                mtl.blend_method = 'BLEND'
                mtl.shadow_method = 'HASHED'  # Removed in 4.2+
            mtl.use_backface_culling = False

        if flags & TSMaterialFlags.Additive:
            # blend_method renamed to surface_render_method in Blender 4.2+
            if hasattr(mtl, 'surface_render_method'):
                mtl.surface_render_method = 'BLENDED'
            elif hasattr(mtl, 'blend_method'):
                mtl.blend_method = 'BLEND'
                mtl.shadow_method = 'NONE'  # Removed in 4.2+

        if flags & TSMaterialFlags.SelfIlluminating:
            # Make material emissive (unlit appearance)
            nodes = mtl.node_tree.nodes
            principled = nodes.get("Principled BSDF")
            if principled:
                # Set emission strength to 1 for unlit look
                principled.inputs["Emission Strength"].default_value = 1.0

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


def create_dummy_object_from_shape_object(shape, shape_object):
    scn = bpy.context.scene
    
    shape_node = shape.nodes[shape_object.node_index]
    shape_object_name = shape.names[shape_object.name_index]

    # create object
    ob = bpy.data.objects.new(shape_object_name, None)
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
                if world_transform:
                    world_trans, world_rot = world_transform
                    vert_pos = transform_vert_to_world(position, world_trans, world_rot)
                else:
                    vert_pos = translate_vert(position)
                vertices.append(bm.verts.new(vert_pos))
    else:
        for x in range(vertex_count):
            position = shape_mesh.vertices[x]
            if world_transform:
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


def create_node_hierarchy(shape):
    """Create empty Blender objects for all nodes to establish the full hierarchy."""
    scn = bpy.context.scene
    node_objects = {}

    # First pass: create all node objects
    for node_index, node in enumerate(shape.nodes):
        node_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_index}"

        # Create an empty object for this node
        ob = bpy.data.objects.new(node_name, None)
        apply_node_transform_to_object(node, ob)
        scn.collection.objects.link(ob)
        node_objects[node_index] = ob

    # Second pass: set up parent relationships
    for node_index, node in enumerate(shape.nodes):
        if node.parent_index >= 0:
            parent_ob = node_objects.get(node.parent_index)
            child_ob = node_objects[node_index]
            if parent_ob is not None:
                child_ob.parent = parent_ob
                child_ob.matrix_parent_inverse = parent_ob.matrix_world.inverted()

    return node_objects


######################################################
# IMPORT
######################################################
def load_dts(filepath,
             context,
             merge_verts=True,
             import_animations=True):

    print("importing DTS: %r..." % (filepath))

    time1 = time.perf_counter()
    file = open(filepath, 'rb')

    # Import with animation support
    read_dts_file_with_animations(file, filepath, merge_verts, import_animations)

    print(" done in %.4f sec." % (time.perf_counter() - time1))
    file.close()


######################################################
# ANIMATION IMPORT
######################################################
def dts_quat_to_blender_quat(dts_quat):
    """Convert a DTS TQuaternionF to a Blender Quaternion.

    DTS uses (x, y, z, w) internally but we receive TQuaternionF which has x,y,z,w attributes.
    Blender uses (w, x, y, z) and we need to account for coordinate system change.
    """
    # DTS to Blender coordinate conversion: negate X and Y positions
    # For quaternions representing rotation, negating X and Y axes means
    # we need to negate the Z component of the quaternion's axis
    return mathutils.Quaternion((dts_quat.w, dts_quat.x, dts_quat.y, -dts_quat.z))


def dts_trans_to_blender_vec(trans):
    """Convert a DTS translation tuple to a Blender Vector."""
    return mathutils.Vector((-trans[0], -trans[1], trans[2]))


def create_armature_from_nodes(shape, armature_name="DTSArmature"):
    """Create a Blender armature from DTS node hierarchy.

    Returns:
        Tuple of (armature_object, bone_name_to_node_index_map)
    """
    scn = bpy.context.scene

    # Create armature and object
    armature = bpy.data.armatures.new(armature_name)
    armature_obj = bpy.data.objects.new(armature_name, armature)
    scn.collection.objects.link(armature_obj)

    # Enter edit mode to create bones
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode='EDIT')

    edit_bones = armature.edit_bones
    bone_map = {}  # node_index -> edit_bone

    # First pass: create all bones
    for node_index, node in enumerate(shape.nodes):
        node_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_index}"

        bone = edit_bones.new(node_name)
        bone_map[node_index] = bone

        # Get node transform in Blender space
        trans = dts_trans_to_blender_vec(node.translation)
        qf = node.rotation.to_quat_f()
        rot = dts_quat_to_blender_quat(qf)

        # Set bone head at node position
        bone.head = trans

        # Set bone tail slightly offset (bones need length)
        # Use a small offset in the bone's local Y direction
        tail_offset = rot @ mathutils.Vector((0, 0.1, 0))
        bone.tail = trans + tail_offset

        # Store the rotation for later use in pose mode
        bone["dts_rotation"] = (rot.w, rot.x, rot.y, rot.z)

    # Second pass: set up parent relationships
    for node_index, node in enumerate(shape.nodes):
        if node.parent_index >= 0 and node.parent_index in bone_map:
            bone_map[node_index].parent = bone_map[node.parent_index]

    # Exit edit mode
    bpy.ops.object.mode_set(mode='OBJECT')

    # Set bone rotations in pose mode
    bpy.ops.object.mode_set(mode='POSE')
    for node_index, node in enumerate(shape.nodes):
        node_name = shape.names[node.name_index] if node.name_index >= 0 else f"Node{node_index}"
        pose_bone = armature_obj.pose.bones.get(node_name)
        if pose_bone:
            pose_bone.rotation_mode = 'QUATERNION'
            qf = node.rotation.to_quat_f()
            pose_bone.rotation_quaternion = dts_quat_to_blender_quat(qf)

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
            print(f"Skipping sequence '{seq_name}': no node animation data")
            continue

        print(f"Creating animation '{seq_name}': {seq.num_keyframes} keyframes, "
              f"{seq.rotation_matters.count()} rot nodes, {seq.translation_matters.count()} trans nodes")

        # Create a new action for this sequence
        action = bpy.data.actions.new(name=seq_name)
        action.use_fake_user = True  # Prevent deletion

        # Calculate frame rate (assume 30 fps for now)
        fps = 30.0
        frame_duration = seq.duration / max(seq.num_keyframes - 1, 1) if seq.num_keyframes > 1 else seq.duration

        # Process rotation keyframes
        # Use bulk keyframe insertion for performance (10-100x faster than insert())
        if has_rotation:
            rot_num = 0  # Index within the rotation_matters set
            for node_index in seq.rotation_matters:
                bone_name = node_to_bone_name.get(node_index)
                if bone_name is None:
                    rot_num += 1
                    continue

                # Create F-curves for quaternion rotation (w, x, y, z)
                data_path = f'pose.bones["{bone_name}"].rotation_quaternion'
                fcurves = [action.fcurves.new(data_path=data_path, index=i) for i in range(4)]

                # Pre-allocate all keyframes at once (much faster than insert())
                for fc in fcurves:
                    fc.keyframe_points.add(seq.num_keyframes)

                # Set keyframe coordinates directly
                for keyframe_num in range(seq.num_keyframes):
                    frame = keyframe_num * frame_duration * fps + 1  # Blender frames start at 1

                    # Get rotation from shape
                    rot = shape.get_rotation(seq, keyframe_num, rot_num)
                    blender_rot = dts_quat_to_blender_quat(rot)

                    # Set keyframe coordinates (co is (frame, value) tuple)
                    fcurves[0].keyframe_points[keyframe_num].co = (frame, blender_rot.w)
                    fcurves[1].keyframe_points[keyframe_num].co = (frame, blender_rot.x)
                    fcurves[2].keyframe_points[keyframe_num].co = (frame, blender_rot.y)
                    fcurves[3].keyframe_points[keyframe_num].co = (frame, blender_rot.z)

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

                # Create F-curves for location (x, y, z)
                data_path = f'pose.bones["{bone_name}"].location'
                fcurves = [action.fcurves.new(data_path=data_path, index=i) for i in range(3)]

                # Pre-allocate all keyframes at once
                for fc in fcurves:
                    fc.keyframe_points.add(seq.num_keyframes)

                # Set keyframe coordinates directly
                for keyframe_num in range(seq.num_keyframes):
                    frame = keyframe_num * frame_duration * fps + 1

                    # Get translation from shape
                    trans = shape.get_translation(seq, keyframe_num, trans_num)
                    blender_trans = dts_trans_to_blender_vec(trans)

                    # Set keyframe coordinates
                    fcurves[0].keyframe_points[keyframe_num].co = (frame, blender_trans.x)
                    fcurves[1].keyframe_points[keyframe_num].co = (frame, blender_trans.y)
                    fcurves[2].keyframe_points[keyframe_num].co = (frame, blender_trans.z)

                # Update fcurves after bulk edit
                for fc in fcurves:
                    fc.update()

                trans_num += 1

        # Set interpolation mode for all keyframes
        for fcurve in action.fcurves:
            for kf in fcurve.keyframe_points:
                kf.interpolation = 'LINEAR'

        print(f"  Created action '{seq_name}' with {len(action.fcurves)} F-curves")

    # Assign the first action to the armature if any were created
    if bpy.data.actions:
        if armature_obj.animation_data is None:
            armature_obj.animation_data_create()
        # Find an action that belongs to this shape
        for action in bpy.data.actions:
            if action.name in [shape.names[s.name_index] for s in shape.sequences if s.name_index >= 0]:
                armature_obj.animation_data.action = action
                break


def read_dts_file_with_animations(file, filepath, merge_verts=True, import_animations=True):
    """Import DTS file with optional animation support."""
    time1 = time.perf_counter()

    # Read shape
    shape = TSShape()
    shape.read_from_path(filepath)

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

    # Create armature if we have animations to import
    if import_animations and shape.sequences:
        has_node_anims = any(
            seq.rotation_matters.count() > 0 or seq.translation_matters.count() > 0
            for seq in shape.sequences
        )
        if has_node_anims:
            print("Creating armature for animations...")
            armature_obj, bone_name_to_node = create_armature_from_nodes(shape)

    # Create mesh objects for each DTS object
    for shape_index, shape_object in enumerate(shape.objects):
        shape_object_name = shape.names[shape_object.name_index]
        print(f"Importing shape object {shape_object_name} with {shape_object.num_meshes} meshes")

        if shape_object.num_meshes > 0:
            shape_mesh = shape.meshes[shape_object.start_mesh_index]

            if isinstance(shape_mesh, TSMesh) or isinstance(shape_mesh, TSSkinnedMesh) or isinstance(shape_mesh, TSSortedMesh):
                # Compute world transform for this node
                world_transform = get_node_world_transform(shape, shape_object.node_index)
                # Create mesh object with vertices transformed to world space
                mesh_ob = create_mesh_object_from_shape_object(shape, shape_object, 0, merge_verts, world_transform=world_transform)

                # Parent mesh to armature bone if we have an armature
                if armature_obj and bone_name_to_node:
                    node_index = shape_object.node_index
                    node_name = shape.names[shape.nodes[node_index].name_index] if shape.nodes[node_index].name_index >= 0 else f"Node{node_index}"
                    if node_name in armature_obj.pose.bones:
                        mesh_ob.parent = armature_obj
                        mesh_ob.parent_type = 'BONE'
                        mesh_ob.parent_bone = node_name

            elif isinstance(shape_mesh, TSNullMesh):
                pass
            else:
                print(f"Not creating object for {shape_object_name}: unsupported TSMesh type")
        else:
            print(f"Not creating object for {shape_object_name}: no assigned mesh")

    print("   created objects in %.4f sec." % (time.perf_counter() - time1))
    time1 = time.perf_counter()

    # Create animations
    if import_animations and armature_obj:
        create_animations_for_armature(shape, armature_obj, bone_name_to_node)
        print("   created animations in %.4f sec." % (time.perf_counter() - time1))

    return shape


def load(operator,
         context,
         filepath="",
         merge_verts=True,
         import_animations=True,
         ):

    load_dts(filepath,
             context,
             merge_verts,
             import_animations,
             )

    return {'FINISHED'}
