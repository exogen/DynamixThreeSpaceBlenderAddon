from typing import List, BinaryIO
import struct

class TSMaterialFlags:
   # Texture wrapping
   SWrap = 1 << 0
   TWrap = 1 << 1
   # Blending modes
   Translucent = 1 << 2
   Additive = 1 << 3
   Subtractive = 1 << 4
   # Lighting
   SelfIlluminating = 1 << 5
   # Environment mapping
   NeverEnvMap = 1 << 6
   # Mipmapping
   NoMipMap = 1 << 7
   MipMapZeroBorder = 1 << 8
   # IFL (animated textures)
   IflMaterial = 1 << 27
   IflFrame = 1 << 28
   # Auxiliary texture maps
   DetailMapOnly = 1 << 29
   BumpMapOnly = 1 << 30
   ReflectanceMapOnly = 1 << 31
   AuxiliaryMap = DetailMapOnly | BumpMapOnly | ReflectanceMapOnly

   # Map flag bits to names for export
   FLAG_NAMES = {
      1 << 0: "SWrap",
      1 << 1: "TWrap",
      1 << 2: "Translucent",
      1 << 3: "Additive",
      1 << 4: "Subtractive",
      1 << 5: "SelfIlluminating",
      1 << 6: "NeverEnvMap",
      1 << 7: "NoMipMap",
      1 << 8: "MipMapZeroBorder",
      1 << 27: "IflMaterial",
      1 << 28: "IflFrame",
      1 << 29: "DetailMapOnly",
      1 << 30: "BumpMapOnly",
      1 << 31: "ReflectanceMapOnly",
   }

   @classmethod
   def get_flag_names(cls, flags: int) -> list:
      """Return list of flag names that are set in the given flags value."""
      return [name for bit, name in cls.FLAG_NAMES.items() if flags & bit]

class TSMaterial:
    def __init__(self, name):
        self.name: str = name
        self.flags: int = 0

    def read(self, stream:BinaryIO, version):
        self.flags = struct.unpack('<L', stream.read(4))[0]

class TSMaterialList:
    def __init__(self):
       self._materials : List[TSMaterial] = []

    @property
    def materials(self) -> List[TSMaterial]:
        return self._materials
    
    def read(self, stream:BinaryIO, version):
        reader = stream

        mat_list_version = struct.unpack('<B', reader.read(1))[0]
        if mat_list_version != 0x1:
            raise Exception(f"Cannot read materials list version {mat_list_version}")

        # read material names
        mat_count = struct.unpack('<i', reader.read(4))[0]
        for _ in range(mat_count):
            mat_name_length = struct.unpack('<B', reader.read(1))[0]
            mat_name_bytes = reader.read(mat_name_length)
            mat_name = mat_name_bytes.decode('utf-8')
            
            self._materials.append(TSMaterial(mat_name))

        # read flags
        for x in range(mat_count):
            self._materials[x].flags = struct.unpack('<i', reader.read(4))[0]

        # read reflection maps
        for x in range(mat_count):
            struct.unpack('<i', reader.read(4))[0]

        # read bump maps
        for x in range(mat_count):
            struct.unpack('<i', reader.read(4))[0]

        # read detail maps
        for x in range(mat_count):
            struct.unpack('<i', reader.read(4))[0]

        if version == 25:
            # unused
            for x in range(mat_count):
                struct.unpack('<i', reader.read(4))[0]

        # read detail scales (version > 11)
        if version > 11:
            for x in range(mat_count):
                struct.unpack('<f', reader.read(4))[0]

        # read reflection amounts (version > 20)
        if version > 20:
            for x in range(mat_count):
                struct.unpack('<f', reader.read(4))[0]