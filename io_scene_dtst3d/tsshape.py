import struct
from typing import List, BinaryIO

from io_scene_dtst3d.tsmesh import *
from io_scene_dtst3d.tsalloc import *
from io_scene_dtst3d.tsmateriallist import *
from io_scene_dtst3d.integerset import *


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

    def read(self, stream : BinaryIO, version):
        reader = stream

        self.name_index = struct.unpack('<i', reader.read(4))[0]
        if version > 21:
            self.flags = struct.unpack('<L', reader.read(4))[0]
        else:
            self.flags = 0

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
        else:
            self.base_rotation = struct.unpack('<i', reader.read(4))[0]
            self.base_translation = self.base_rotation
            self.base_object_state = struct.unpack('<i', reader.read(4))[0]
            base_decal_state = struct.unpack('<i', reader.read(4))[0] # DEPRECATED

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
        dummy_set.read(stream) # DEPRECATED: decals
        dummy_set.read(stream) # DEPRECATED: Ifl materials

        self.vis_matters.read(stream)
        self.frame_matters.read(stream)
        self.mat_frame_matters.read(stream)
        
        

class TSShape:
    def __init__(self):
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

        if version < 19:
            raise Exception("This DTS file is too old")
        if version >= 27:
            raise Exception(f"This DTS file is too new (version {version}), please file an issue report with the problem file attached.")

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

        # postprocess: copy mesh data for parented meshes
        for mesh in self._meshes:
            if isinstance(mesh, TSMesh) and mesh.parent_mesh >= 0:
                mesh.copy_vertex_data_from(self._meshes[mesh.parent_mesh])

    def read_from_path(self, path: str):
        with open(path, "rb") as f:
            self.read(f)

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

        # Deprecated IFL materials
        for _ in range(num_ifl_materials):
            for _ in range(5):
                ts_alloc.read32()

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
            for _ in range(3):
                ts_alloc.read32()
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
