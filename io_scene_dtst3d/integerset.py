import struct
from typing import List, BinaryIO, Iterator

# The standard mathmatical set, where there are no duplicates.  However,
# this set uses bits instead of numbers.
class TSIntegerSet:
    def __init__(self):
        self.values: List[int] = [0] * 64

    def copy_from(self, other):
        self.values = other.values.copy()

    def read(self, stream : BinaryIO):
        reader = stream

        self.values = [0] * 64

        # numInts, unused
        struct.unpack('<L', reader.read(4))

        # sz
        sz = struct.unpack('<L', reader.read(4))[0]
        for x in range(sz):
            self.values[x] = struct.unpack('<L', reader.read(4))[0]

    def set_bit(self, index: int):
        """Set a bit at the given index."""
        word_index = index >> 5  # divide by 32
        bit_index = index & 31  # mod 32
        while word_index >= len(self.values):
            self.values.extend([0] * 32)
        self.values[word_index] |= (1 << bit_index)

    def test(self, index: int) -> bool:
        """Test if a bit is set."""
        word_index = index >> 5  # divide by 32
        bit_index = index & 31  # mod 32
        if word_index >= len(self.values):
            return False
        return (self.values[word_index] & (1 << bit_index)) != 0

    def count(self) -> int:
        """Count the number of bits set."""
        total = 0
        for word in self.values:
            # Count bits in each word
            total += bin(word).count('1')
        return total

    def __iter__(self) -> Iterator[int]:
        """Iterate through all set bit indices."""
        for word_index, word in enumerate(self.values):
            if word == 0:
                continue
            base = word_index << 5  # multiply by 32
            for bit in range(32):
                if word & (1 << bit):
                    yield base + bit

    def get_index_in_set(self, node_index: int) -> int:
        """Get the position of node_index within the set of set bits.

        For example, if bits 2, 5, and 7 are set:
        - get_index_in_set(2) returns 0
        - get_index_in_set(5) returns 1
        - get_index_in_set(7) returns 2
        - get_index_in_set(3) returns -1 (not in set)
        """
        if not self.test(node_index):
            return -1
        count = 0
        for idx in self:
            if idx == node_index:
                return count
            count += 1
        return -1