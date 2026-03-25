import struct
from typing import List, BinaryIO

from io_scene_dtst3d.tsalloc import *

class TSDrawPrimitiveType:
    Triangles = 0 << 30
    Strip = 1 << 30
    Fan = 2 << 30

    Indexed = 1 << 29
    NoMaterial = 1 << 28

    MaterialMask = ~(Strip|Fan|Triangles|Indexed|NoMaterial)
    TypeMask     = Strip|Fan|Triangles

class TSDrawPrimitive:
    def __init__(self, start, num_elements, material_and_flags):
        self.start = start
        self.num_elements = num_elements
        self.material_index = material_and_flags

        self.has_no_material = (material_and_flags & TSDrawPrimitiveType.NoMaterial) == TSDrawPrimitiveType.NoMaterial
        self.type = material_and_flags & TSDrawPrimitiveType.TypeMask
        self.material_index = material_and_flags & TSDrawPrimitiveType.MaterialMask

class TSNullMesh:
    pass

class TSMesh:
    def __init__(self):
            self._vertices: List[tuple[float, float, float]] = []
            self._tvertices: List[tuple[float, float]] = []
            self._t2vertices: List[tuple[float, float]] = []
            self._colors: List[tuple[float, float, float, float]] = []
            self._normals: List[tuple[float, float, float]] = []
            self._primitives: List[TSDrawPrimitive] = []
            self._indices: List[int] = []
            self._parent_mesh: int = -1

    @property
    def vertices(self) -> List[tuple[float, float, float]]:
        return self._vertices
    
    @property
    def normals(self) -> List[tuple[float, float, float]]:
        return self._normals
    
    @property
    def tvertices(self) -> List[tuple[float, float]]:
        return self._tvertices
    
    @property
    def t2vertices(self) -> List[tuple[float, float]]:
        return self._t2vertices
    
    @property
    def colors(self) -> List[tuple[float, float, float, float]]:
        return self._colors
    
    @property
    def primitives(self) -> List[TSDrawPrimitive]:
        return self._primitives
    
    @property
    def indices(self) -> List[int]:
        return self._indices

    @property
    def parent_mesh(self) -> int:
        return self._parent_mesh
    
    def copy_vertex_data_from(self, other):
        """Copies mesh vertex data from a parent mesh"""
        self._vertices = other._vertices.copy()
        self._tvertices = other._tvertices.copy()
        self._t2vertices = other._t2vertices.copy()
        self._colors = other._colors.copy()
        self._normals = other._normals.copy()

    def assemble(self, ts_alloc, version):
        ts_alloc.check_guard()

        num_frames = ts_alloc.read32()
        num_mat_names = ts_alloc.read32()
        parent_mesh = ts_alloc.read32()

        self._parent_mesh = parent_mesh

        bounds = [ts_alloc.read_float() for _ in range(6)]
        center = [ts_alloc.read_float() for _ in range(3)]
        radius = ts_alloc.read_float()

        vert_offset = 0
        offset_num_verts = 0
        offset_vert_size = 0

        if version >= 27:
            vert_offset = ts_alloc.read32()
            offset_num_verts = ts_alloc.read32()
            offset_vert_size = ts_alloc.read32()

        # verts and texture coords
        num_verts = ts_alloc.read32()

        if parent_mesh < 0:
            verts_buffer = ts_alloc.read_float_list(num_verts*3)
            for x in range(0, num_verts*3, 3):
                vertex = (verts_buffer[x], verts_buffer[x+1], verts_buffer[x+2])
                self._vertices.append(vertex)

        num_tverts = ts_alloc.read32()
        if parent_mesh < 0:
            tverts_buffer = ts_alloc.read_float_list(num_tverts*2)
            for x in range(0, num_tverts*2, 2):
                tvertex = (tverts_buffer[x], tverts_buffer[x+1])
                self._tvertices.append(tvertex)

        # 2nd texture channel and colors
        if version > 25:
            num_t2verts = ts_alloc.read32()
            if parent_mesh < 0:
                t2verts_buffer = ts_alloc.read_float_list(num_t2verts*2)
                for x in range(0, num_t2verts*2, 2):
                    tvertex = (t2verts_buffer[x], t2verts_buffer[x+1])
                    self._t2vertices.append(tvertex)

            num_vcolors = ts_alloc.read32()
            if parent_mesh < 0:
                vcolors = ts_alloc.read32_list(num_vcolors)
                for packed_color in vcolors:
                    red   =  packed_color & 0xFF
                    green = (packed_color >> 8)  & 0xFF
                    blue  = (packed_color >> 16) & 0xFF
                    alpha = (packed_color >> 24) & 0xFF

                    self._colors.append((red / 255.0, green / 255.0, blue / 255.0, alpha / 255.0))

        # normals
        if parent_mesh < 0:
            normals_buffer = ts_alloc.read_float_list(num_verts*3)
            for x in range(0, num_verts*3, 3):
                normal = (normals_buffer[x], normals_buffer[x+1], normals_buffer[x+2])
                self._normals.append(normal)

        if version > 21 and parent_mesh < 0:
            ts_alloc.skip8(num_verts) # encoded normals, skip

        # primitives and indices
        sz_prim_in = 0
        sz_ind_in = 0

        starts = []
        elements = []
        material_indices = []
        
        if version > 25:
            # mesh primitives (start, numElements) and indices are stored as 32 bit values
            sz_prim_in = ts_alloc.read32()
            for _ in range(sz_prim_in):
                starts.append(ts_alloc.read32())
                elements.append(ts_alloc.read32())
                material_indices.append(ts_alloc.read32())

            sz_ind_in = ts_alloc.read32()
            self._indices.extend(ts_alloc.read32_list(sz_ind_in))                
        else:
            # mesh primitives (start, numElements) indices are stored as 16 bit values
            sz_prim_in = ts_alloc.read32()
            for _ in range(sz_prim_in):
                starts.append(ts_alloc.read16())
                elements.append(ts_alloc.read16())
            for _ in range(sz_prim_in):
                material_indices.append(ts_alloc.read32())

            sz_ind_in = ts_alloc.read32()
            self._indices.extend(ts_alloc.read16_list(sz_ind_in))

        # setup primitives from data
        for x in range(sz_prim_in):
            start = starts[x]
            num_elements = elements[x]
            material_index = material_indices[x]

            prim = TSDrawPrimitive(start, num_elements, material_index)
            self._primitives.append(prim)
            
        # merge indices (deprecated)
        num_merge_indices = ts_alloc.read32()
        ts_alloc.skip16(num_merge_indices)

        ts_alloc.align32()

        verts_per_frame = ts_alloc.read32()
        flags = ts_alloc.read32()

        ts_alloc.check_guard()

class TSSkinnedMesh(TSMesh):
    def __init__(self):
        super().__init__()
        self._initial_transforms = []  # List of 4x4 matrices (as 16-float tuples)
        self._vertex_indices = []      # Per-influence: which vertex
        self._bone_indices = []        # Per-influence: which bone (local index)
        self._weights = []             # Per-influence: weight value
        self._node_indices = []        # Maps local bone index → global node index

    @property
    def initial_transforms(self):
        return self._initial_transforms

    @property
    def vertex_indices(self):
        return self._vertex_indices

    @property
    def bone_indices(self):
        return self._bone_indices

    @property
    def weights(self):
        return self._weights

    @property
    def node_indices(self):
        return self._node_indices

    def assemble(self, ts_alloc, version):
        super().assemble(ts_alloc, version)

        maxBones = -1 if version < 27 else ts_alloc.read32()

        if version < 27:
            # get initial verts (bind-pose positions, same as base verts)
            sz = ts_alloc.read32()
            if self._parent_mesh < 0:
                ts_alloc.skip32(sz * 3)  # initial verts

            if version > 21:
                if self._parent_mesh < 0:
                    ts_alloc.skip32(sz * 3)  # normals
                    ts_alloc.skip8(sz)  # encoded normals
            else:
                if self._parent_mesh < 0:
                    ts_alloc.skip32(sz * 3)  # normals

        # Initial transforms (inverse bind matrices), 4x4 matrix per bone
        num_transforms = ts_alloc.read32()
        for _ in range(num_transforms):
            mat = tuple(ts_alloc.read_float_list(16))
            self._initial_transforms.append(mat)

        # Skinning influences: vertex index, bone index, weight (all same count)
        num_influences = ts_alloc.read32()
        self._vertex_indices = ts_alloc.read32_list(num_influences)
        self._bone_indices = ts_alloc.read32_list(num_influences)
        self._weights = ts_alloc.read_float_list(num_influences)

        # Node index mapping: local bone index → global node index
        num_nodes = ts_alloc.read32()
        self._node_indices = ts_alloc.read32_list(num_nodes)

        ts_alloc.check_guard()

class TSSortedMesh(TSMesh):
    def __init__(self):
        super().__init__()

    def assemble(self, ts_alloc, version):
        super().assemble(ts_alloc, version)

        # Read sorted mesh specific data
        num_clusters = ts_alloc.read32()
        # Each cluster is 8 S32s: startPrimitive, endPrimitive, normal.x, normal.y, normal.z, k, frontCluster, backCluster
        ts_alloc.skip32(num_clusters * 8)

        sz = ts_alloc.read32()
        ts_alloc.skip32(sz)  # startCluster array

        sz = ts_alloc.read32()
        ts_alloc.skip32(sz)  # firstVerts array

        sz = ts_alloc.read32()
        ts_alloc.skip32(sz)  # numVerts array

        sz = ts_alloc.read32()
        ts_alloc.skip32(sz)  # firstTVerts array

        always_write_depth = ts_alloc.read32()

        ts_alloc.check_guard()


class TSDecalMesh:
    """
    Decal mesh type - deprecated in DTS format.

    Decal meshes don't contain their own geometry; they reference a target mesh
    and project decals onto it using texture generation coordinates. Since decals
    are deprecated and can't be meaningfully exported, we just skip over the data.
    """
    def __init__(self):
        pass

    def assemble(self, ts_alloc, version):
        # For version < 20, there's extra legacy mesh data
        if version < 20:
            ts_alloc.check_guard()
            ts_alloc.skip32(15)  # empty mesh data

        # Read primitives
        # Each primitive has: start (S16), numElements (S16), matIndex (S32)
        num_primitives = ts_alloc.read32()
        for _ in range(num_primitives):
            ts_alloc.skip16(2)   # start, numElements (S16)
            ts_alloc.skip32(1)   # matIndex (S32)
        # Note: C++ calls align32() here, but Python's align32() is a no-op
        # and standard mesh parsing works without it, so we skip it too

        # Read indices
        num_indices = ts_alloc.read32()
        ts_alloc.skip16(num_indices)
        # Note: Same as above - skip alignment to match Python's standard mesh behavior

        # For version < 20, more legacy mesh data
        if version < 20:
            ts_alloc.skip32(3)
            ts_alloc.check_guard()

        # Read startPrimitive array (also determines texgen array sizes)
        num_start_primitives = ts_alloc.read32()
        ts_alloc.skip32(num_start_primitives)

        # For version >= 19, read texgen arrays (Point4F = 4 floats each)
        if version >= 19:
            ts_alloc.skip32(num_start_primitives * 4)  # texgenS
            ts_alloc.skip32(num_start_primitives * 4)  # texgenT

        # Material index
        ts_alloc.skip32(1)

        ts_alloc.check_guard()
