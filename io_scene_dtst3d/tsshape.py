import struct
from typing import List, BinaryIO

from io_scene_dtst3d.tsmesh import *
from io_scene_dtst3d.tsalloc import *
from io_scene_dtst3d.tsmateriallist import *
from io_scene_dtst3d.integerset import *


class ObjectState:
    def __init__(self, vis=1.0, frame=0, mat_frame=0):
        self.vis = vis
        self.frame = frame
        self.mat_frame = mat_frame


class MeshType:
    StandardMeshType = 0
    SkinMeshType = 1
    DecalMeshType = 2
    SortedMeshType = 3
    NullMeshType = 4

    TypeMask = 7  # result of 0 | 1 | 2 | 3 | 4

class SequenceFlags:
    UniformScale = 1 << 0
    AlignedScale = 1 << 1
    ArbitraryScale = 1 << 2
    Blend = 1 << 3
    Cyclic = 1 << 4
    MakePath = 1 << 5
    HasTranslucency = 1 << 6
    AnyScale = (1 << 0) | (1 << 1) | (1 << 2)

class TQuaternionF:
    x: float
    y: float
    z: float
    w: float

    def __init__(self, x, y, z, w):
        self.x = x
        self.y = y
        self.z = z
        self.w = w

class TQuaternion16:
    x: int
    y: int
    z: int
    w: int

    MAX_VALUE = 0x7fff 

    def __init__(self, x, y, z, w):
        self.x : int = x
        self.y = y
        self.z = z
        self.w = w   

    def to_quat_f(self):
        return TQuaternionF(self.x / TQuaternion16.MAX_VALUE,
                            self.y / TQuaternion16.MAX_VALUE,
                            self.z / TQuaternion16.MAX_VALUE,
                            self.w / TQuaternion16.MAX_VALUE)

class ShapeNode:
    def __init__(self):
        self.name_index : int = -1
        self.parent_index : int = -1

        self.translation : tuple[int, int, int] = (0, 0, 0)
        self.rotation : TQuaternion16 = TQuaternion16(0, 0, 0, TQuaternion16.MAX_VALUE)

    def assemble(self, ts_alloc):
        self.name_index = ts_alloc.read32()
        self.parent_index = ts_alloc.read32()

        # runtime computed apparently
        ts_alloc.read32()
        ts_alloc.read32()
        ts_alloc.read32()

class ShapeObject:
    def __init__(self):
        self.name_index : int = -1
        self.num_meshes : int = -1
        self.start_mesh_index : int = -1
        self.node_index : int = -1

    def assemble(self, ts_alloc):
        self.name_index = ts_alloc.read32()
        self.num_meshes = ts_alloc.read32()
        self.start_mesh_index = ts_alloc.read32()
        self.node_index = ts_alloc.read32()

        # runtime computed apparently
        ts_alloc.read32()
        ts_alloc.read32()

class ShapeDetail:
    def __init__(self):
        self.name_index : int = -1
        self.sub_shape_num : int = -1
        self.object_detail_num : int = -1
        self.size : float = 0.0
        self.average_error : float = 0.0
        self.max_error : float = 0.0
        self.poly_count : int = 0

        # billboard settings
        self.billboard_dimension : int = 0
        self.billboard_detail_level : int = 0
        self.billboard_equator_steps : int = 0
        self.billboard_polar_steps : int = 0
        self.billboard_polar_angle : int = 0.0
        self.billboard_include_poles : int = 0

    def assemble(self, ts_alloc, version):
        self.name_index = ts_alloc.read32()
        self.sub_shape_num = ts_alloc.read32()
        self.object_detail_num = ts_alloc.read32()
        self.size = ts_alloc.read_float()
        self.average_error = ts_alloc.read_float()
        self.max_error = ts_alloc.read_float()
        self.poly_count = ts_alloc.read32()

        if version >= 26:
            self.billboard_dimension = ts_alloc.read32()
            self.billboard_detail_level = ts_alloc.read32()
            self.billboard_equator_steps = ts_alloc.read32()
            self.billboard_polar_steps = ts_alloc.read32()
            self.billboard_polar_angle = ts_alloc.read_float()
            self.billboard_include_poles = ts_alloc.read32()

class ShapeSequence:
    def __init__(self):
        self.name_index : int = -1
        self.flags : int = 0
        self.duration : float = 0.0
        self.first_ground_frame : int = -1
        self.num_ground_frames : int = 0
        self.priority : int = 0
        self.base_rotation : int = -1
        self.base_translation : int = -1
        self.base_scale : int = -1
        self.base_object_state : int = -1
        self.first_trigger : int = -1
        self.num_triggers : int = 0
        self.num_keyframes : int = 0
        self.tool_begin : float = 0.0
        
        self.rotation_matters : TSIntegerSet = TSIntegerSet() # set of nodes
        self.translation_matters : TSIntegerSet = TSIntegerSet() # set of nodes
        self.scale_matters : TSIntegerSet = TSIntegerSet() # set of nodes
        self.vis_matters : TSIntegerSet = TSIntegerSet() # set of objects
        self.frame_matters : TSIntegerSet = TSIntegerSet() # set of objects
        self.mat_frame_matters : TSIntegerSet = TSIntegerSet() # set of objects
        self.ifl_matters : TSIntegerSet = TSIntegerSet() # set of IFL material indices

    def animates_scale(self) -> bool:
        return (self.flags & SequenceFlags.AnyScale) != 0

    def animates_uniform_scale(self) -> bool:
        return (self.flags & SequenceFlags.UniformScale) != 0

    def animates_aligned_scale(self) -> bool:
        return (self.flags & SequenceFlags.AlignedScale) != 0

    def animates_arbitrary_scale(self) -> bool:
        return (self.flags & SequenceFlags.ArbitraryScale) != 0

    def is_cyclic(self) -> bool:
        return (self.flags & SequenceFlags.Cyclic) != 0

    def is_blend(self) -> bool:
        return (self.flags & SequenceFlags.Blend) != 0

    def read(self, stream : BinaryIO, version, read_name_index=True):
        reader = stream

        if read_name_index:
            self.name_index = struct.unpack('<i', reader.read(4))[0]
        if version > 21:
            self.flags = struct.unpack('<L', reader.read(4))[0]
        else:
            self.flags = 0

        if version < 17:
            # v < 17: keyframe range instead of count
            start_kf = struct.unpack('<i', reader.read(4))[0]
            end_kf = struct.unpack('<i', reader.read(4))[0]
            self.num_keyframes = end_kf - start_kf
            self._old_start_keyframe = start_kf  # saved for keyframe rearrangement
        else:
            self.num_keyframes = struct.unpack('<L', reader.read(4))[0]

        self.duration = struct.unpack('<f', reader.read(4))[0]

        if version < 22:
            # old flags
            if reader.read(1)[0] != 0:
                self.flags |= SequenceFlags.Blend
            if reader.read(1)[0] != 0:
                self.flags |= SequenceFlags.Cyclic
            if reader.read(1)[0] != 0:
                self.flags |= SequenceFlags.MakePath

        self.priority = struct.unpack('<i', reader.read(4))[0]
        self.first_ground_frame = struct.unpack('<i', reader.read(4))[0]
        self.num_ground_frames = struct.unpack('<L', reader.read(4))[0]

        if version > 21:
            self.base_rotation = struct.unpack('<i', reader.read(4))[0]
            self.base_translation = struct.unpack('<i', reader.read(4))[0]
            self.base_scale = struct.unpack('<i', reader.read(4))[0]
            self.base_object_state = struct.unpack('<i', reader.read(4))[0]
            base_decal_state = struct.unpack('<i', reader.read(4))[0] # DEPRECATED
        elif version >= 17:
            self.base_rotation = struct.unpack('<i', reader.read(4))[0]
            self.base_translation = self.base_rotation
            self.base_object_state = struct.unpack('<i', reader.read(4))[0]
            base_decal_state = struct.unpack('<i', reader.read(4))[0] # DEPRECATED
        # else: v < 17 — base states computed later from keyframes

        self.first_trigger = struct.unpack('<i', reader.read(4))[0]
        self.num_triggers = struct.unpack('<L', reader.read(4))[0]
        self.tool_begin = struct.unpack('<f', reader.read(4))[0]

        # membership sets
        self.rotation_matters.read(stream)
        if version < 22:
            self.translation_matters.copy_from(self.rotation_matters)
        else:
            self.translation_matters.read(stream)
            self.scale_matters.read(stream)

        dummy_set = TSIntegerSet()
        if version < 17:
            dummy_set.read(stream)  # DEPRECATED: objectMembership (v<17 only)
        dummy_set.read(stream) # DEPRECATED: decals
        self.ifl_matters.read(stream) # IFL material indices controlled by this sequence

        self.vis_matters.read(stream)
        self.frame_matters.read(stream)
        self.mat_frame_matters.read(stream)

        if version < 17:
            dummy_set.read(stream)  # DEPRECATED: nodeTransformStatic (v<17 only)
        
        

class IflMaterial:
    def __init__(self):
        self.name_index: int = -1
        self.material_slot: int = -1


class TSShape:
    def __init__(self):
        self._ifl_materials: List[IflMaterial] = []
        self._sequences: List[ShapeSequence] = []
        self._details: List[ShapeDetail] = []
        self._meshes: List[TSMesh] = []
        self._nodes: List[ShapeNode] = []
        self._objects: List[ShapeObject] = []
        self._names: List[str] = []
        self._material_list: TSMaterialList = TSMaterialList()
        self._sub_shape_first_node : List[int] = []
        self._sub_shape_num_nodes : List[int] = []
        self._sub_shape_first_object : List[int] = []
        self._sub_shape_num_objects : List[int] = []

        # Animation keyframe data
        self._node_rotations: List[TQuaternion16] = []  # All rotation keyframes (all sequences)
        self._node_translations: List[tuple] = []  # All translation keyframes (all sequences)
        self._node_uniform_scales: List[float] = []  # Uniform scale keyframes
        self._node_aligned_scales: List[tuple] = []  # Aligned (xyz) scale keyframes
        self._node_arbitrary_scale_factors: List[tuple] = []  # Arbitrary scale factors
        self._node_arbitrary_scale_rots: List[TQuaternion16] = []  # Arbitrary scale rotations
        self._ground_translations: List[tuple] = []  # Ground transform translations
        self._ground_rotations: List[TQuaternion16] = []  # Ground transform rotations
        self._object_states: List[ObjectState] = []  # Default object states (vis, frame, matFrame)

    @property
    def sequences(self) -> List[ShapeSequence]:
        return self._sequences
    
    @property
    def details(self) -> List[ShapeDetail]:
        return self._details
    
    @property
    def materials(self) -> List[TSMaterial]:
        return self._material_list.materials
    
    @property
    def meshes(self) -> List[TSMesh]:
        return self._meshes
    
    @property
    def nodes(self) -> List[ShapeNode]:
        return self._nodes
    
    @property
    def objects(self) -> List[ShapeObject]:
        return self._objects
    
    @property
    def names(self) -> List[str]:
        return self._names

    @property
    def object_states(self) -> List[ObjectState]:
        return self._object_states

    @property
    def ifl_materials(self) -> List[IflMaterial]:
        return self._ifl_materials

    @property
    def node_rotations(self) -> List[TQuaternion16]:
        return self._node_rotations

    @property
    def node_translations(self) -> List[tuple]:
        return self._node_translations

    def get_rotation(self, seq: ShapeSequence, keyframe_num: int, rot_num: int) -> TQuaternionF:
        """Get rotation keyframe for a sequence.

        Args:
            seq: The sequence
            keyframe_num: The keyframe index within the sequence (0 to num_keyframes-1)
            rot_num: The index of the node in the sequence's rotation_matters set
                     (i.e., which animated node, not the global node index)

        Returns:
            The rotation as a TQuaternionF
        """
        index = seq.base_rotation + rot_num * seq.num_keyframes + keyframe_num
        return self._node_rotations[index].to_quat_f()

    def get_translation(self, seq: ShapeSequence, keyframe_num: int, tran_num: int) -> tuple:
        """Get translation keyframe for a sequence.

        Args:
            seq: The sequence
            keyframe_num: The keyframe index within the sequence
            tran_num: The index of the node in the sequence's translation_matters set

        Returns:
            The translation as a (x, y, z) tuple
        """
        index = seq.base_translation + tran_num * seq.num_keyframes + keyframe_num
        return self._node_translations[index]

    def get_uniform_scale(self, seq: ShapeSequence, keyframe_num: int, scale_num: int) -> float:
        """Get uniform scale keyframe for a sequence."""
        index = seq.base_scale + scale_num * seq.num_keyframes + keyframe_num
        return self._node_uniform_scales[index]

    def get_aligned_scale(self, seq: ShapeSequence, keyframe_num: int, scale_num: int) -> tuple:
        """Get aligned scale keyframe for a sequence."""
        index = seq.base_scale + scale_num * seq.num_keyframes + keyframe_num
        return self._node_aligned_scales[index]

    def get_object_state(self, seq: ShapeSequence, keyframe_num: int, object_index: int) -> 'ObjectState':
        """Get object state keyframe for a sequence.

        Object states are allocated per-object for any object that has vis,
        frame, or matFrame animation. The slot index is the object's position
        in the combined set of all three matters bitsets (matching the Torque
        engine's setObjectState logic).

        Args:
            seq: The sequence
            keyframe_num: The keyframe index within the sequence (0 to num_keyframes-1)
            object_index: The global object index (into shape.objects)

        Returns:
            The ObjectState for that keyframe
        """
        # Count how many objects before this one have any matters bits set
        obj_num = 0
        for i in range(object_index):
            if seq.vis_matters.test(i) or seq.frame_matters.test(i) or seq.mat_frame_matters.test(i):
                obj_num += 1
        index = seq.base_object_state + obj_num * seq.num_keyframes + keyframe_num
        return self._object_states[index]

    def get_vis_keyframes(self, seq: ShapeSequence, object_index: int) -> List[float]:
        """Get all vis keyframe values for an object in a sequence.

        More efficient than calling get_object_state() per keyframe since the
        combined-matters slot is computed once.

        Args:
            seq: The sequence
            object_index: The global object index (into shape.objects)

        Returns:
            List of vis values, one per keyframe
        """
        obj_num = 0
        for i in range(object_index):
            if seq.vis_matters.test(i) or seq.frame_matters.test(i) or seq.mat_frame_matters.test(i):
                obj_num += 1
        base = seq.base_object_state + obj_num * seq.num_keyframes
        return [self._object_states[base + kf].vis for kf in range(seq.num_keyframes)]

    def get_arbitrary_scale(self, seq: ShapeSequence, keyframe_num: int, scale_num: int) -> tuple:
        """Get arbitrary scale keyframe for a sequence.

        Returns:
            Tuple of (scale_factors, rotation) where scale_factors is (x,y,z) and
            rotation is a TQuaternionF
        """
        index = seq.base_scale + scale_num * seq.num_keyframes + keyframe_num
        return (self._node_arbitrary_scale_factors[index],
                self._node_arbitrary_scale_rots[index].to_quat_f())

    def get_sub_shape_for_node(self, node_index) -> int:
        for x in range(len(self._sub_shape_first_node)):
            start = self._sub_shape_first_node[x]
            end = start + self._sub_shape_num_nodes[x]
            if (node_index >= start) and (node_index < end):
                return x
        return -1
    
    def get_sub_shape_for_object(self, object_index) -> int:
        for x in range(len(self._sub_shape_first_object)):
            start = self._sub_shape_first_object[x]
            end = start + self._sub_shape_num_objects[x]
            if (object_index >= start) and (object_index < end):
                return x
        return -1
    
    def get_sub_shape_details(self, sub_shape_index) -> List[ShapeDetail]:
        sub_shape_details = []
        for detail in self._details:
            if detail.sub_shape_num == sub_shape_index or detail.sub_shape_num < 0:
                sub_shape_details.append(detail)
        return sub_shape_details
    
    def read(self, stream: BinaryIO):
        reader = stream

        full_version = struct.unpack('<i', reader.read(4))[0] # version and exporter version packed as two 16-bit values
        version = full_version & 0xFF

        if version < 15:
            raise Exception(f"This DTS file is too old (version {version})")
        if version >= 27:
            raise Exception(f"This DTS file is too new (version {version}), please file an issue report with the problem file attached.")

        if version < 19:
            self._read_old_shape(reader, version, full_version >> 16)
        else:
            size_mem_buffer = struct.unpack('<i', reader.read(4))[0]
            start_u16 = struct.unpack('<i', reader.read(4))[0]
            start_u8 = struct.unpack('<i', reader.read(4))[0]

            buf = reader.read(size_mem_buffer * 4)
            ts_alloc = TSAlloc(buf, size_mem_buffer, start_u16, start_u8)

            self.assemble(ts_alloc, version)

            # sequences
            num_sequences = struct.unpack('<i', reader.read(4))[0]
            for _ in range(num_sequences):
                sequence = ShapeSequence()
                sequence.read(stream, version)
                self._sequences.append(sequence)

            # materials
            self._material_list.read(stream, version)

        # For version < 22, sequence base_rotation and base_translation are
        # indexed relative to the combined array (default node transforms +
        # animation keyframes). Our code stores only the animation portion in
        # _node_rotations/_node_translations, so subtract num_nodes to get the
        # correct index into the animation-only arrays.
        if version < 22:
            num_nodes = len(self._nodes)
            for seq in self._sequences:
                seq.base_rotation -= num_nodes
                seq.base_translation -= num_nodes

        # postprocess: copy mesh data for parented meshes
        for mesh in self._meshes:
            if isinstance(mesh, TSMesh) and mesh.parent_mesh >= 0:
                mesh.copy_vertex_data_from(self._meshes[mesh.parent_mesh])

    def _read_old_shape(self, stream: BinaryIO, version: int, exporter_version: int):
        """Read pre-v19 DTS format (Torque's readOldShape equivalent).

        Versions < 19 store data field-by-field rather than in a unified buffer.
        This method reads the old format and populates the shape directly,
        building per-mesh buffers for mesh parsing via TSMesh.assemble().
        """
        ri = lambda: struct.unpack('<i', stream.read(4))[0]
        rf = lambda: struct.unpack('<f', stream.read(4))[0]

        # Bounds (stored but not used by our importer)
        radius = rf()
        tube_radius = rf()
        center = [rf() for _ in range(3)]
        bounds = [rf() for _ in range(6)]

        # Nodes
        num_nodes = ri()
        for _ in range(num_nodes):
            node = ShapeNode()
            node.name_index = ri()
            node.parent_index = ri()
            if version < 17:
                stream.read(1)  # obsolete bool
            self._nodes.append(node)

        # Objects
        num_objects = ri()
        for _ in range(num_objects):
            obj = ShapeObject()
            obj.name_index = ri()
            obj.num_meshes = ri()
            obj.start_mesh_index = ri()
            obj.node_index = ri()
            self._objects.append(obj)

        # Decals (deprecated, skip data)
        num_decals = ri()
        for _ in range(num_decals):
            for _ in range(4):
                ri()

        # IFL materials
        num_ifl_materials = ri()
        self._ifl_materials = []
        for _ in range(num_ifl_materials):
            ifl = IflMaterial()
            ifl.name_index = ri()
            ifl.material_slot = ri()
            self._ifl_materials.append(ifl)

        # Sub shapes
        num_sub_shapes = ri()
        first_node = [ri() for _ in range(num_sub_shapes)]
        ri()  # toss
        first_object = [ri() for _ in range(num_sub_shapes)]
        ri()  # toss
        first_decal = [ri() for _ in range(num_sub_shapes)]

        self._sub_shape_first_node = first_node
        self._sub_shape_first_object = first_object

        # Compute subShapeNum arrays (from first arrays + total counts)
        for j in range(num_sub_shapes):
            next_val = first_node[j + 1] if j + 1 < num_sub_shapes else num_nodes
            self._sub_shape_num_nodes.append(next_val - first_node[j])
        for j in range(num_sub_shapes):
            next_val = first_object[j + 1] if j + 1 < num_sub_shapes else num_objects
            self._sub_shape_num_objects.append(next_val - first_object[j])

        # Version < 16: mesh index list (read and discard)
        if version < 16:
            sz = ri()
            for _ in range(sz):
                ri()

        # Version < 17: old keyframes (read for later rearrangement)
        old_keyframes = None
        if version < 17:
            sz = ri()
            old_keyframes = []
            for _ in range(sz):
                first_node_state = ri()
                first_object_state = ri()
                first_decal_state = ri()
                old_keyframes.append((first_node_state, first_object_state, first_decal_state))

        # Node states (rotations and translations interleaved)
        num_node_states = ri()
        all_rotations = []
        all_translations = []
        for _ in range(num_node_states):
            rot = struct.unpack('<4h', stream.read(8))
            all_rotations.append(TQuaternion16(rot[0], rot[1], rot[2], rot[3]))
            trans = struct.unpack('<3f', stream.read(12))
            all_translations.append(trans)

        # First num_nodes entries are default node transforms
        for i in range(min(num_nodes, num_node_states)):
            self._nodes[i].rotation = all_rotations[i]
            self._nodes[i].translation = all_translations[i]

        # Object states
        num_object_states = ri()
        for _ in range(num_object_states):
            vis = rf()
            frame = ri()
            mat_frame = ri()
            self._object_states.append(ObjectState(vis, frame, mat_frame))

        # Decal states (deprecated, skip)
        num_decal_states = ri()
        if version < 14:
            for _ in range(num_decals):
                ri()
        for _ in range(num_decal_states):
            ri()

        # Triggers (skip)
        num_triggers = ri()
        for _ in range(num_triggers):
            ri()
            ri()

        # Details
        num_details = ri()
        for _ in range(num_details):
            detail = ShapeDetail()
            detail.name_index = ri()
            detail.sub_shape_num = ri()
            detail.object_detail_num = ri()
            detail.size = rf()
            detail.average_error = -1.0
            detail.max_error = -1.0
            detail.poly_count = 0
            self._details.append(detail)

        # Sequences
        num_sequences = ri()
        for _ in range(num_sequences):
            seq = ShapeSequence()
            seq.read(stream, version)
            self._sequences.append(seq)

        # Meshes
        num_meshes = ri()
        for _ in range(num_meshes):
            mesh_type = ri()
            mesh = self._read_old_mesh(stream, mesh_type, version)
            self._meshes.append(mesh)

        # Names
        num_names = ri()
        for _ in range(num_names):
            name_len = ri()
            name = stream.read(name_len).decode('ascii', errors='replace')
            self._names.append(name)

        # Material list
        got_list = ri()
        if got_list:
            self._material_list.read(stream, version)

        # Detail skin arrays (skip for v < 23 — skins read separately below)
        # Allocate placeholder entries (not used by our importer)
        # Note: these are in the buffer but we handle skins in the mesh list

        # Skins
        num_skins = ri()
        for _ in range(num_skins):
            mesh = self._read_old_mesh(stream, MeshType.SkinMeshType, version)
            self._meshes.append(mesh)

        if num_skins > 0:
            ri()  # toss count
            for _ in range(num_details):
                ri()  # detailFirstSkin entries

        # Handle animation keyframe data
        if version >= 17:
            # Sequential layout: animation keyframes follow defaults directly
            for i in range(num_nodes, num_node_states):
                self._node_rotations.append(all_rotations[i])
                self._node_translations.append(all_translations[i])
        elif old_keyframes and num_node_states > 0:
            # Version < 17: rearrange keyframe-indexed data into sequential layout
            self._rearrange_old_keyframes(
                all_rotations, all_translations, old_keyframes,
                num_nodes, num_objects)

    def _rearrange_old_keyframes(self, all_rotations, all_translations,
                                  old_keyframes, num_nodes, num_objects):
        """Rearrange v<17 keyframe-indexed node states into sequential layout.

        In v<17, sequences reference keyframes which in turn reference node states.
        This converts to the v17+ sequential layout where each sequence's data is
        stored as: [node0_kf0, node0_kf1, ..., node1_kf0, node1_kf1, ...].
        """
        for seq in self._sequences:
            start_kf = getattr(seq, '_old_start_keyframe', 0)

            # Count animated nodes and objects
            animated_nodes = list(seq.rotation_matters)
            num_animated_nodes = len(animated_nodes)

            # Collect combined object matters for object state counting
            combined_obj = set(seq.vis_matters) | set(seq.frame_matters) | set(seq.mat_frame_matters)
            num_animated_objects = len(combined_obj)

            if num_animated_nodes > 0 and seq.num_keyframes > 0:
                # Set base_rotation/translation to current end of arrays
                seq.base_rotation = len(self._node_rotations)
                seq.base_translation = len(self._node_translations)

                # For each animated node, copy keyframes sequentially
                for node_offset in range(num_animated_nodes):
                    for kf in range(seq.num_keyframes):
                        kf_idx = start_kf + kf
                        if kf_idx < len(old_keyframes):
                            state_idx = old_keyframes[kf_idx][0] + node_offset  # firstNodeState + offset
                            if state_idx < len(all_rotations):
                                self._node_rotations.append(all_rotations[state_idx])
                                self._node_translations.append(all_translations[state_idx])
                            else:
                                # Out of range — use identity
                                self._node_rotations.append(TQuaternion16(0, 0, 0, TQuaternion16.MAX_VALUE))
                                self._node_translations.append((0.0, 0.0, 0.0))

            if num_animated_objects > 0 and seq.num_keyframes > 0:
                seq.base_object_state = len(self._object_states)
                # Object states are already in the _object_states array from the
                # earlier read, with the keyframe-based indices pointing into it.
                # For v<17, base_object_state was not set by sequence.read,
                # so set it from the first keyframe.
                if old_keyframes and start_kf < len(old_keyframes):
                    seq.base_object_state = old_keyframes[start_kf][1]  # firstObjectState

    @staticmethod
    def _build_old_mesh_buffer(buf32, buf16, buf8):
        """Pack three buffer lists into a TSAlloc-compatible buffer."""
        # Pack buf32 as little-endian 32-bit values
        packed32 = struct.pack(f'<{len(buf32)}i', *buf32) if buf32 else b''

        # Pack buf16 as little-endian 16-bit values, pad to 4-byte boundary
        pad16 = len(buf16) % 2
        if pad16:
            buf16 = buf16 + [0]
        packed16 = struct.pack(f'<{len(buf16)}h', *buf16) if buf16 else b''

        # Pack buf8, pad to 4-byte boundary
        pad8 = (4 - len(buf8) % 4) % 4
        packed8 = bytes(buf8) + b'\x00' * pad8 if buf8 else b''

        combined = packed32 + packed16 + packed8
        size_mem_buffer = len(combined) // 4
        start_u16 = len(packed32) // 4
        start_u8 = start_u16 + len(packed16) // 4

        return TSAlloc(combined, size_mem_buffer, start_u16, start_u8)

    def _read_old_mesh(self, stream: BinaryIO, mesh_type: int, version: int):
        """Read a mesh from the old (pre-v19) DTS format.

        Builds per-mesh TSAlloc buffers and calls the appropriate mesh.assemble().
        """
        ri = lambda: struct.unpack('<i', stream.read(4))[0]
        rf = lambda: struct.unpack('<f', stream.read(4))[0]

        mesh_type_masked = mesh_type & MeshType.TypeMask

        if mesh_type_masked == MeshType.NullMeshType:
            return TSNullMesh()

        # Build three buffer lists for this mesh
        buf32 = []
        buf16 = []
        buf8 = []
        guard32 = [0]
        guard16 = [0]
        guard8 = [0]

        def add_guard():
            buf32.append(guard32[0]); guard32[0] += 1
            buf16.append(guard16[0]); guard16[0] += 1
            buf8.append(guard8[0]); guard8[0] += 1

        def read_ints_to_buf32(n):
            for _ in range(n):
                buf32.append(ri())

        def read_shorts_to_buf16(n):
            data = struct.unpack(f'<{n}h', stream.read(n * 2))
            buf16.extend(data)

        # Standard mesh data (shared by all mesh types)
        add_guard()

        # numFrames, numMatFrames
        read_ints_to_buf32(2)
        # parentMesh = -1 (old format doesn't have parent meshes)
        buf32.append(-1)
        # bounds, center, radius placeholder (10 floats, will be computed)
        buf32.extend([0] * 10)

        # Vertices
        num_verts = ri()
        buf32.append(num_verts)
        read_ints_to_buf32(num_verts * 3)  # verts as raw float bits

        # Texture vertices
        num_tverts = ri()
        buf32.append(num_tverts)
        read_ints_to_buf32(num_tverts * 2)

        # Normals (count from stream is tossed, assumed same as verts)
        ri()  # toss count
        read_ints_to_buf32(num_verts * 3)

        # Primitives
        num_prims = ri()
        buf32.append(num_prims)
        if version < 18:
            # Old format: start/numElements as 32-bit, cast to 16-bit
            for _ in range(num_prims):
                a = ri()
                b = ri()
                buf16.append(a & 0xFFFF)
                buf16.append(b & 0xFFFF)
                read_ints_to_buf32(1)  # matIndex
        else:
            for _ in range(num_prims):
                read_shorts_to_buf16(2)  # start, numElements
                read_ints_to_buf32(1)    # matIndex

        # Indices
        num_indices = ri()
        buf32.append(num_indices)
        if version < 18:
            # Old format: indices as 32-bit, cast to 16-bit
            for _ in range(num_indices):
                idx = ri()
                buf16.append(idx & 0xFFFF)
        else:
            read_shorts_to_buf16(num_indices)

        # mergeIndices = 0 (none in old format)
        buf32.append(0)

        # vertsPerFrame, flags
        read_ints_to_buf32(2)

        add_guard()

        # Skin mesh extra data
        if mesh_type_masked == MeshType.SkinMeshType:
            # Initial verts
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz * 3)

            # Initial normals (count tossed)
            ri()  # toss
            read_ints_to_buf32(sz * 3)

            # Initial transforms (4x4 matrices)
            num_transforms = ri()
            buf32.append(num_transforms)
            read_ints_to_buf32(num_transforms * 16)

            # Vertex indices
            num_influences = ri()
            buf32.append(num_influences)
            read_ints_to_buf32(num_influences)

            # Bone indices
            ri()  # toss count (same as num_influences)
            read_ints_to_buf32(num_influences)

            # Weight (read after nodeIndex due to buffer ordering)
            # In old format: weights are read AFTER nodeIndex array
            # but in the buffer they come BEFORE nodeIndex
            # So we need to handle the ordering carefully.
            #
            # Buffer layout expected by TSSkinnedMesh.assemble:
            #   vertexIndices[num_influences]
            #   boneIndices[num_influences]
            #   weights[num_influences]     <- HERE
            #   nodeIndexCount
            #   nodeIndices[nodeIndexCount]
            #
            # Old format disk order:
            #   vertexIndices, boneIndices, (placeholder for weights),
            #   nodeIndexCount, nodeIndices, then weights

            # Allocate space for weights (will be filled below)
            weight_offset = len(buf32)
            buf32.extend([0] * num_influences)

            # Node indices
            num_bone_nodes = ri()
            buf32.append(num_bone_nodes)
            read_ints_to_buf32(num_bone_nodes)

            # Now read weights from stream and fill in the reserved space
            ri()  # toss count (same as num_influences)
            for j in range(num_influences):
                buf32[weight_offset + j] = ri()

            add_guard()

        # Sorted mesh extra data
        if mesh_type_masked == MeshType.SortedMeshType:
            # Clusters
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz * 8)

            # startCluster
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz)

            # firstVert
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz)

            # numVerts
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz)

            # firstTVerts
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz)

            # alwaysWriteZ
            always_write = struct.unpack('<?', stream.read(1))[0]
            buf32.append(1 if always_write else 0)

            add_guard()

        # Decal mesh extra data
        if mesh_type_masked == MeshType.DecalMeshType:
            # startPrimitive
            sz = ri()
            buf32.append(sz)
            read_ints_to_buf32(sz)

            if version >= 17:
                # Obsolete tvert data
                sz = ri()
                for _ in range(sz):
                    ri()
                sz = ri()
                for _ in range(sz):
                    ri()

            # materialIndex
            read_ints_to_buf32(1)

            add_guard()

        # Build TSAlloc from buffers and assemble the mesh
        ts_alloc = self._build_old_mesh_buffer(buf32, buf16, buf8)

        if mesh_type_masked == MeshType.StandardMeshType:
            mesh = TSMesh()
            mesh.assemble(ts_alloc, version)
            return mesh
        elif mesh_type_masked == MeshType.SkinMeshType:
            mesh = TSSkinnedMesh()
            mesh.assemble(ts_alloc, version)
            return mesh
        elif mesh_type_masked == MeshType.SortedMeshType:
            mesh = TSSortedMesh()
            mesh.assemble(ts_alloc, version)
            return mesh
        elif mesh_type_masked == MeshType.DecalMeshType:
            decal_mesh = TSDecalMesh()
            decal_mesh.assemble(ts_alloc, version)
            return TSNullMesh()  # Treat as null for export
        else:
            return TSNullMesh()

    def read_from_path(self, path: str):
        with open(path, "rb") as f:
            self.read(f)

    @staticmethod
    def _remap_matters(matters, node_map):
        """Remap a DSQ matters bitset from DSQ node indices to shape node indices.

        Returns:
            (shape_pairs, remapped) where shape_pairs is a list of
            (shape_node_idx, dsq_slot_num) sorted by shape_node_idx,
            and remapped is a new TSIntegerSet with shape node indices.
        """
        dsq_animated = list(matters)
        shape_pairs = []
        for dsq_num, dsq_idx in enumerate(dsq_animated):
            shape_idx = node_map.get(dsq_idx)
            if shape_idx is not None:
                shape_pairs.append((shape_idx, dsq_num))
        shape_pairs.sort(key=lambda p: p[0])

        remapped = TSIntegerSet()
        for shape_idx, _ in shape_pairs:
            remapped.set_bit(shape_idx)
        return shape_pairs, remapped

    def read_dsq(self, path: str, name_override: str = None):
        """Read a DSQ sequence file and merge its data into this shape."""
        with open(path, "rb") as f:
            version = struct.unpack('<I', f.read(4))[0] & 0xFF

            if version < 22:
                raise Exception(f"Unsupported DSQ version {version}")

            # Read node names (length-prefixed strings)
            num_node_names = struct.unpack('<I', f.read(4))[0]
            dsq_node_names = []
            for _ in range(num_node_names):
                name_len = struct.unpack('<I', f.read(4))[0]
                name = f.read(name_len).decode('ascii')
                dsq_node_names.append(name)

            # Build node_map: DSQ node index -> base shape node index (case-insensitive)
            shape_node_names_lower = {}
            for i, node in enumerate(self._nodes):
                if node.name_index >= 0:
                    shape_node_names_lower[self._names[node.name_index].lower()] = i

            node_map = {}
            for dsq_idx, name in enumerate(dsq_node_names):
                shape_idx = shape_node_names_lower.get(name.lower())
                if shape_idx is not None:
                    node_map[dsq_idx] = shape_idx

            # Legacy counts (read to advance file pointer)
            _legacy_object_count = struct.unpack('<I', f.read(4))[0]
            _old_shape_num_objects = struct.unpack('<I', f.read(4))[0]

            # Read keyframe arrays into temporary storage (version > 21)
            temp_rotations = []
            temp_translations = []
            temp_uniform_scales = []
            temp_aligned_scales = []
            temp_arbitrary_scale_rots = []
            temp_arbitrary_scale_factors = []
            temp_ground_translations = []
            temp_ground_rotations = []

            # Rotations (Quat16: 4 x int16 each)
            num_rots = struct.unpack('<I', f.read(4))[0]
            if num_rots > 0:
                data = struct.unpack(f'<{num_rots * 4}h', f.read(num_rots * 8))
                for i in range(0, num_rots * 4, 4):
                    temp_rotations.append(TQuaternion16(data[i], data[i+1], data[i+2], data[i+3]))

            # Translations (Point3F: 3 x float32 each)
            num_trans = struct.unpack('<I', f.read(4))[0]
            if num_trans > 0:
                data = struct.unpack(f'<{num_trans * 3}f', f.read(num_trans * 12))
                for i in range(0, num_trans * 3, 3):
                    temp_translations.append((data[i], data[i+1], data[i+2]))

            # Uniform scales (float32 each)
            num_uniform = struct.unpack('<I', f.read(4))[0]
            if num_uniform > 0:
                temp_uniform_scales = list(struct.unpack(f'<{num_uniform}f', f.read(num_uniform * 4)))

            # Aligned scales (Point3F: 3 x float32 each)
            num_aligned = struct.unpack('<I', f.read(4))[0]
            if num_aligned > 0:
                data = struct.unpack(f'<{num_aligned * 3}f', f.read(num_aligned * 12))
                for i in range(0, num_aligned * 3, 3):
                    temp_aligned_scales.append((data[i], data[i+1], data[i+2]))

            # Arbitrary scales (Quat16 rots + Point3F factors)
            num_arbitrary = struct.unpack('<I', f.read(4))[0]
            if num_arbitrary > 0:
                rot_data = struct.unpack(f'<{num_arbitrary * 4}h', f.read(num_arbitrary * 8))
                for i in range(0, num_arbitrary * 4, 4):
                    temp_arbitrary_scale_rots.append(TQuaternion16(rot_data[i], rot_data[i+1], rot_data[i+2], rot_data[i+3]))
                fac_data = struct.unpack(f'<{num_arbitrary * 3}f', f.read(num_arbitrary * 12))
                for i in range(0, num_arbitrary * 3, 3):
                    temp_arbitrary_scale_factors.append((fac_data[i], fac_data[i+1], fac_data[i+2]))

            # Ground frames (Point3F translations, then Quat16 rotations)
            num_ground = struct.unpack('<I', f.read(4))[0]
            if num_ground > 0:
                data = struct.unpack(f'<{num_ground * 3}f', f.read(num_ground * 12))
                for i in range(0, num_ground * 3, 3):
                    temp_ground_translations.append((data[i], data[i+1], data[i+2]))
                rot_data = struct.unpack(f'<{num_ground * 4}h', f.read(num_ground * 8))
                for i in range(0, num_ground * 4, 4):
                    temp_ground_rotations.append(TQuaternion16(rot_data[i], rot_data[i+1], rot_data[i+2], rot_data[i+3]))

            # Object states (always 0 for DSQ, but handle gracefully)
            num_object_states = struct.unpack('<I', f.read(4))[0]
            adj_object_states = len(self._object_states)
            for _ in range(num_object_states):
                vis = struct.unpack('<f', f.read(4))[0]
                frame = struct.unpack('<I', f.read(4))[0]
                mat_frame = struct.unpack('<I', f.read(4))[0]
                self._object_states.append(ObjectState(vis, frame, mat_frame))

            # Append ground frames (no per-node reordering needed)
            adj_ground = len(self._ground_translations)
            self._ground_translations.extend(temp_ground_translations)
            self._ground_rotations.extend(temp_ground_rotations)

            # Read sequences and append reordered keyframes
            num_sequences = struct.unpack('<I', f.read(4))[0]
            for _ in range(num_sequences):
                # Read name (length-prefixed string)
                name_len = struct.unpack('<I', f.read(4))[0]
                seq_name = f.read(name_len).decode('ascii')

                # Read sequence fields (skip name_index since DSQ uses string name)
                seq = ShapeSequence()
                seq.read(f, version, read_name_index=False)

                # Add name to shape's name table (use override if provided)
                seq.name_index = len(self._names)
                if name_override:
                    if num_sequences == 1:
                        self._names.append(name_override)
                    else:
                        self._names.append(f"{name_override}_{seq_name}")
                else:
                    self._names.append(seq_name)

                # Reorder and append rotation keyframes
                if seq.rotation_matters.count() > 0:
                    shape_pairs, seq.rotation_matters = self._remap_matters(seq.rotation_matters, node_map)
                    new_base = len(self._node_rotations)
                    for _, dsq_rot_num in shape_pairs:
                        src_offset = seq.base_rotation + dsq_rot_num * seq.num_keyframes
                        for kf in range(seq.num_keyframes):
                            self._node_rotations.append(temp_rotations[src_offset + kf])
                    seq.base_rotation = new_base

                # Reorder and append translation keyframes
                if seq.translation_matters.count() > 0:
                    shape_pairs, seq.translation_matters = self._remap_matters(seq.translation_matters, node_map)
                    new_base = len(self._node_translations)
                    for _, dsq_trans_num in shape_pairs:
                        src_offset = seq.base_translation + dsq_trans_num * seq.num_keyframes
                        for kf in range(seq.num_keyframes):
                            self._node_translations.append(temp_translations[src_offset + kf])
                    seq.base_translation = new_base

                # Reorder and append scale keyframes
                if seq.animates_scale() and seq.scale_matters.count() > 0:
                    shape_pairs, seq.scale_matters = self._remap_matters(seq.scale_matters, node_map)

                    if seq.animates_uniform_scale():
                        new_base = len(self._node_uniform_scales)
                        for _, dsq_scale_num in shape_pairs:
                            src_offset = seq.base_scale + dsq_scale_num * seq.num_keyframes
                            for kf in range(seq.num_keyframes):
                                self._node_uniform_scales.append(temp_uniform_scales[src_offset + kf])
                    elif seq.animates_aligned_scale():
                        new_base = len(self._node_aligned_scales)
                        for _, dsq_scale_num in shape_pairs:
                            src_offset = seq.base_scale + dsq_scale_num * seq.num_keyframes
                            for kf in range(seq.num_keyframes):
                                self._node_aligned_scales.append(temp_aligned_scales[src_offset + kf])
                    elif seq.animates_arbitrary_scale():
                        new_base = len(self._node_arbitrary_scale_rots)
                        for _, dsq_scale_num in shape_pairs:
                            src_offset = seq.base_scale + dsq_scale_num * seq.num_keyframes
                            for kf in range(seq.num_keyframes):
                                self._node_arbitrary_scale_rots.append(temp_arbitrary_scale_rots[src_offset + kf])
                                self._node_arbitrary_scale_factors.append(temp_arbitrary_scale_factors[src_offset + kf])

                    seq.base_scale = new_base

                # Adjust ground frame and object state offsets
                if seq.first_ground_frame >= 0:
                    seq.first_ground_frame += adj_ground
                seq.base_object_state += adj_object_states

                self._sequences.append(seq)

            # Read and discard triggers
            num_triggers = struct.unpack('<I', f.read(4))[0]
            f.read(num_triggers * 8)  # state (u32) + pos (f32) each

    def assemble(self, ts_alloc, version: int):
        num_nodes = ts_alloc.read32()
        num_objects = ts_alloc.read32()
        num_decals = ts_alloc.read32()
        num_sub_shapes = ts_alloc.read32()
        num_ifl_materials = ts_alloc.read32()

        if version < 22:
            num_node_rots = num_node_trans = ts_alloc.read32() - num_nodes
            num_node_uniform_scales = num_node_aligned_scales = num_node_arbitrary_scales = 0
        else:
            num_node_rots = ts_alloc.read32()
            num_node_trans = ts_alloc.read32()
            num_node_uniform_scales = ts_alloc.read32()
            num_node_aligned_scales = ts_alloc.read32()
            num_node_arbitrary_scales = ts_alloc.read32()

        num_ground_frames = ts_alloc.read32() if version > 23 else 0
        num_object_states = ts_alloc.read32()
        num_decal_states = ts_alloc.read32()
        num_triggers = ts_alloc.read32()
        num_details = ts_alloc.read32()
        num_meshes = ts_alloc.read32()

        num_skins = ts_alloc.read32() if version < 23 else 0

        num_names = ts_alloc.read32()
        m_smallest_visible_size = ts_alloc.read_float()
        m_smallest_visible_dl = ts_alloc.read32()

        ts_alloc.check_guard()

        radius = ts_alloc.read_float()
        tube_radius = ts_alloc.read_float()
        center = [ts_alloc.read_float() for _ in range(3)]
        bounds_min = [ts_alloc.read_float() for _ in range(3)]
        bounds_max = [ts_alloc.read_float() for _ in range(3)]

        ts_alloc.check_guard()

        # Node data
        for _ in range(num_nodes):
            node = ShapeNode()
            node.assemble(ts_alloc)
            self._nodes.append(node)
            
        ts_alloc.check_guard()

        # Object data
        for _ in range(num_objects):
            obj = ShapeObject()
            obj.assemble(ts_alloc)
            self._objects.append(obj)

        if num_skins > 0:
            for _ in range(num_skins):
                for _ in range(6):
                    ts_alloc.read32()

        ts_alloc.check_guard()

        # Deprecated decals
        for _ in range(num_decals):
            for _ in range(5):
                ts_alloc.read32()

        ts_alloc.check_guard()

        # IFL materials
        self._ifl_materials = []
        for _ in range(num_ifl_materials):
            ifl = IflMaterial()
            ifl.name_index = ts_alloc.read32()
            ifl.material_slot = ts_alloc.read32()
            ts_alloc.read32()  # firstFrame (unused)
            ts_alloc.read32()  # firstFrameOffTimeIndex (unused)
            ts_alloc.read32()  # numFrames (unused)
            self._ifl_materials.append(ifl)

        ts_alloc.check_guard()

        # Subshape reading
        for _ in range(num_sub_shapes):
            self._sub_shape_first_node.append(ts_alloc.read32())
        for _ in range(num_sub_shapes):
            self._sub_shape_first_object.append(ts_alloc.read32())
        for _ in range(num_sub_shapes):
            ts_alloc.read32()  # deprecated subShapeFirstDecal
        ts_alloc.check_guard()

        for _ in range(num_sub_shapes):
            self._sub_shape_num_nodes.append(ts_alloc.read32())
        for _ in range(num_sub_shapes):
            self._sub_shape_num_objects.append(ts_alloc.read32())
        for _ in range(num_sub_shapes):
            ts_alloc.read32()  # deprecated subShapeNumDecals
        ts_alloc.check_guard()

        # Default rotations and translations (bulk read for performance)
        if num_nodes > 0:
            rot_data = ts_alloc.read16_list(num_nodes * 4)
            for x in range(num_nodes):
                i = x * 4
                self._nodes[x].rotation = TQuaternion16(rot_data[i], rot_data[i+1], rot_data[i+2], rot_data[i+3])

        ts_alloc.align32()

        if num_nodes > 0:
            trans_data = ts_alloc.read_float_list(num_nodes * 3)
            for x in range(num_nodes):
                i = x * 3
                self._nodes[x].translation = (trans_data[i], trans_data[i+1], trans_data[i+2])

        # Node sequence data - store keyframe data for animations
        # Use bulk reads for performance (much faster than individual reads)

        # Translations are stored as Point3F (3 floats)
        if num_node_trans > 0:
            trans_data = ts_alloc.read_float_list(num_node_trans * 3)
            for i in range(0, num_node_trans * 3, 3):
                self._node_translations.append((trans_data[i], trans_data[i+1], trans_data[i+2]))

        # Rotations are stored as Quat16 (4 signed 16-bit values)
        if num_node_rots > 0:
            rot_data = ts_alloc.read16_list(num_node_rots * 4)
            for i in range(0, num_node_rots * 4, 4):
                self._node_rotations.append(TQuaternion16(rot_data[i], rot_data[i+1], rot_data[i+2], rot_data[i+3]))

        ts_alloc.align32()
        ts_alloc.check_guard()

        if version > 21:
            # Uniform scales - single float per keyframe
            if num_node_uniform_scales > 0:
                self._node_uniform_scales = ts_alloc.read_float_list(num_node_uniform_scales)

            # Aligned scales - Point3F (3 floats) per keyframe
            if num_node_aligned_scales > 0:
                scale_data = ts_alloc.read_float_list(num_node_aligned_scales * 3)
                for i in range(0, num_node_aligned_scales * 3, 3):
                    self._node_aligned_scales.append((scale_data[i], scale_data[i+1], scale_data[i+2]))

            # Arbitrary scales - scale factors (Point3F) and rotation (Quat16)
            if num_node_arbitrary_scales > 0:
                scale_data = ts_alloc.read_float_list(num_node_arbitrary_scales * 3)
                for i in range(0, num_node_arbitrary_scales * 3, 3):
                    self._node_arbitrary_scale_factors.append((scale_data[i], scale_data[i+1], scale_data[i+2]))
                rot_data = ts_alloc.read16_list(num_node_arbitrary_scales * 4)
                for i in range(0, num_node_arbitrary_scales * 4, 4):
                    self._node_arbitrary_scale_rots.append(TQuaternion16(rot_data[i], rot_data[i+1], rot_data[i+2], rot_data[i+3]))

            ts_alloc.align32()
            ts_alloc.check_guard()

        if version > 23:
            # Ground transform keyframes
            if num_ground_frames > 0:
                trans_data = ts_alloc.read_float_list(num_ground_frames * 3)
                for i in range(0, num_ground_frames * 3, 3):
                    self._ground_translations.append((trans_data[i], trans_data[i+1], trans_data[i+2]))
                rot_data = ts_alloc.read16_list(num_ground_frames * 4)
                for i in range(0, num_ground_frames * 4, 4):
                    self._ground_rotations.append(TQuaternion16(rot_data[i], rot_data[i+1], rot_data[i+2], rot_data[i+3]))
            ts_alloc.align32()
            ts_alloc.check_guard()

        for _ in range(num_object_states):
            vis = ts_alloc.read_float()
            frame = ts_alloc.read32()
            mat_frame = ts_alloc.read32()
            self._object_states.append(ObjectState(vis, frame, mat_frame))
        ts_alloc.check_guard()

        for _ in range(num_decal_states):
            ts_alloc.read32()
        ts_alloc.check_guard()

        for _ in range(num_triggers):
            ts_alloc.read32()
            ts_alloc.read32()
        ts_alloc.check_guard()

        for _ in range(num_details):
            detail = ShapeDetail()
            detail.assemble(ts_alloc, version)
            self._details.append(detail)

        ts_alloc.check_guard()

        if version >= 27:
            raise NotImplementedError("Vertex format")

        # Meshes
        for _ in range(num_meshes):
            mesh_type_raw = ts_alloc.read32()

            mesh_type = mesh_type_raw & MeshType.TypeMask
            mesh_flags = mesh_type_raw & ~MeshType.TypeMask

            if mesh_type == MeshType.StandardMeshType:
                mesh = TSMesh()
                mesh.assemble(ts_alloc, version)
                self._meshes.append(mesh)
            elif mesh_type == MeshType.NullMeshType:
                mesh = TSNullMesh()
                self._meshes.append(mesh)
            elif mesh_type == MeshType.SkinMeshType:
                mesh = TSSkinnedMesh()
                mesh.assemble(ts_alloc, version)
                self._meshes.append(mesh)
            elif mesh_type == MeshType.SortedMeshType:
                mesh = TSSortedMesh()
                mesh.assemble(ts_alloc, version)
                self._meshes.append(mesh)
            elif mesh_type == MeshType.DecalMeshType:
                # Decal meshes are deprecated and don't contain exportable geometry.
                # We parse them to advance the buffer pointers but append a null mesh.
                decal_mesh = TSDecalMesh()
                decal_mesh.assemble(ts_alloc, version)
                self._meshes.append(TSNullMesh())  # Treat as null for export purposes
            else:
                raise NotImplementedError(f"Can't parse mesh of type {mesh_type}")

        ts_alloc.check_guard()

        # Names
        for _ in range(num_names):
            chars = []
            while True:
                b = ts_alloc.read8()
                if b == 0:
                    break
                chars.append(chr(b))
            self._names.append(''.join(chars))

        ts_alloc.align32()
        ts_alloc.check_guard()

        if version < 23:
            # read skinned meshes from old versions (versions 19-22)
            # Note: There are 2 guards in this section

            # Read detail first skin and detail num skins arrays
            num_details = len(self._details)
            ts_alloc.skip32(num_details)  # detail first skin
            ts_alloc.skip32(num_details)  # detail num skins

            # Guard #1 - after detail arrays
            ts_alloc.check_guard()

            # Read skinned meshes
            for _ in range(num_skins):
                mesh = TSSkinnedMesh()
                mesh.assemble(ts_alloc, version)
                self._meshes.append(mesh)

            # Guard #2 - after reading skins
            ts_alloc.check_guard()
