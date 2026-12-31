"""Read the bundled little-endian NanoVDB 32.x Int32 VoxelLink grid."""
from __future__ import annotations

from itertools import product
from math import prod
import mmap
from operator import index
from pathlib import Path
from struct import Struct
from typing import NamedTuple

import numpy as np

from streamjax.geometry.voxel_surface import prepare_voxel_surfaces


_MAGIC = b"NanoVDB0"
_MAJOR = 32
_INT32 = 4
_ABI_GRID = 672
_ABI_TREE = 64
_ABI_ROOT = 64
_ABI_ROOT_TILE = 32
_ABI_META = 176
_TILE_EDGE = 4096
_MIN_GRID = _ABI_GRID + _ABI_TREE + _ABI_ROOT
_INT_MAX = (1 << 31) - 1
_INT_MIN = -(1 << 31)
_UINT_MASK = (1 << 32) - 1

_U16 = Struct("<H")
_U32 = Struct("<I")
_I32 = Struct("<i")
_U64 = Struct("<Q")
_I64 = Struct("<q")
_XYZ = Struct("<3i")


# 描述各层节点的字节布局、子槽位和空间跨度。
class _Layout(NamedTuple):
    node_size: int
    slots: int
    bits: int
    edge: int
    table: int
    child_mask: int | None


# Int32 rows of pnanovdb_grid_type_constants, from the root's children down.
_UPPER = _Layout(270400, 32768, 5, 128, 8256, 4128)
_LOWER = _Layout(33856, 4096, 4, 8, 1088, 544)
_LEAF = _Layout(2144, 512, 3, 1, 96, None)
_LAYOUTS = (_UPPER, _LOWER, _LEAF)


# 以起止偏移表示可读取的缓冲区范围。
class _Region(NamedTuple):
    start: int
    end: int


# 保存根瓦片的子节点链接与常量值。
class _RootTile(NamedTuple):
    child: int | None
    value: int


# 在指定偏移按二进制布局读取单个字段。
def _read(layout, buffer, offset):
    return layout.unpack_from(buffer, offset)[0]


# 在访问缓冲区之前拒绝负长度和越界区间。
def _span(offset, size, begin, end, label):
    if size < 0 or offset < begin or offset > end or size > end - offset:
        raise ValueError(f"NanoVDB {label} extends outside its buffer")


# 从打包整数解出主、次和补丁版本号。
def _version(value):
    return value >> 21, (value >> 10) & 2047, value & 1023


# 只取高位的主版本以判断格式兼容性。
def _major(value):
    return value >> 21


# 校验文件标识并单独报告不支持的字节序。
def _check_magic(buffer, start):
    magic = buffer[start:start + len(_MAGIC)]
    if magic != _MAGIC:
        if magic == _MAGIC[::-1]:
            raise ValueError("stream-engine NanoVDB requires little-endian data")
        raise ValueError("stream-engine NanoVDB 32.x expects the NanoVDB0 magic")


# 解析原始网格的长度、序号、总数和版本。
def _raw_grid_header(buffer, start, end):
    _span(start, _MIN_GRID, 0, end, "grid header and tree")
    _check_magic(buffer, start)
    version = _version(_read(_U32, buffer, start + 16))
    if version[0] != _MAJOR:
        raise ValueError(f"stream-engine needs NanoVDB 32.x, found {'.'.join(map(str, version))}")
    grid_size = _read(_U64, buffer, start + 32)
    grid_index = _read(_U32, buffer, start + 24)
    grid_count = _read(_U32, buffer, start + 28)
    if grid_size < _MIN_GRID or grid_index >= grid_count:
        raise ValueError("invalid NanoVDB grid size or grid index/count")
    _span(start, grid_size, 0, end, "grid")
    return grid_size, grid_index, grid_count, version


# 依据首网格长度和索引字段判断是否可能为裸网格。
def _could_be_raw(buffer):
    if len(buffer) < _MIN_GRID or _major(_read(_U32, buffer, 16)) != _MAJOR:
        return False
    size = _read(_U64, buffer, 32)
    return (_MIN_GRID <= size <= len(buffer) and _read(_U32, buffer, 24) == 0
            and _read(_U32, buffer, 28) >= 1)


# 在连续的原始网格中定位指定序号的区间。
def _raw_grid(buffer, wanted):
    begin = 0
    chosen = None
    _, _, declared, _ = _raw_grid_header(buffer, begin, len(buffer))
    if declared > len(buffer) // _MIN_GRID:
        raise ValueError("NanoVDB grid count exceeds its buffer")
    for ordinal in range(declared):
        size, grid_index, grid_count, version = _raw_grid_header(buffer, begin, len(buffer))
        if grid_index != ordinal or grid_count != declared:
            raise ValueError("inconsistent grid order in the raw NanoVDB buffer")
        if ordinal == wanted:
            chosen = begin, begin + size, version
        begin += size
    if begin != len(buffer):
        raise ValueError("raw NanoVDB grid sizes do not cover the buffer")
    if chosen is None:
        raise ValueError(f"NanoVDB grid index {wanted} was not found")
    return chosen


def _file_grid(buffer, wanted):
    """Decode FileHeader plus all variable-length MetaData in each segment."""
    end = len(buffer)
    cursor = ordinal = 0
    while cursor < end:
        _span(cursor, 16, 0, end, "segment header")
        _check_magic(buffer, cursor)
        version = _version(_read(_U32, buffer, cursor + 8))
        if version[0] != _MAJOR:
            raise ValueError(f"stream-engine needs a NanoVDB 32.x container, found {'.'.join(map(str, version))}")
        count = _read(_U16, buffer, cursor + 12)
        codec = _read(_U16, buffer, cursor + 14)
        if codec:
            raise ValueError(f"unsupported NanoVDB segment codec {codec}; use an uncompressed export")
        if not count:
            raise ValueError("NanoVDB segment contains no grids")
        cursor += 16
        _span(cursor, count * (_ABI_META + 1), 0, end, "segment metadata")
        metadata = []
        for _ in range(count):
            _span(cursor, _ABI_META, 0, end, "grid metadata")
            size = _read(_U64, buffer, cursor)
            file_size = _read(_U64, buffer, cursor + 8)
            grid_type = _read(_U32, buffer, cursor + 32)
            name_size = _read(_U32, buffer, cursor + 136)
            item_codec = _read(_U16, buffer, cursor + 168)
            if item_codec:
                raise ValueError(f"unsupported NanoVDB grid codec {item_codec}; use an uncompressed export")
            if size != file_size or size < _MIN_GRID or not name_size:
                raise ValueError("invalid NanoVDB file/grid or name size in uncompressed metadata")
            cursor += _ABI_META
            _span(cursor, name_size, 0, end, "grid name")
            if buffer[cursor + name_size - 1] != 0:
                raise ValueError("NanoVDB grid name lacks a terminating NUL")
            cursor += name_size
            metadata.append((size, grid_type))

        for size, grid_type in metadata:
            _span(cursor, size, 0, end, "grid payload")
            if ordinal == wanted:
                payload_size, _, _, version = _raw_grid_header(buffer, cursor, cursor + size)
                if payload_size != size or grid_type != _read(_U32, buffer, cursor + 636):
                    raise ValueError("NanoVDB container metadata disagree with the selected grid")
                return cursor, cursor + size, version
            cursor += size
            ordinal += 1
    raise ValueError(f"NanoVDB grid index {wanted} was not found")


# 区分封装文件与裸数据并定位所需网格。
def _grid_span(buffer, grid_index):
    _span(0, 16, 0, len(buffer), "leading header")
    _check_magic(buffer, 0)
    if _could_be_raw(buffer):
        return _raw_grid(buffer, grid_index)
    if _major(_read(_U32, buffer, 8)) == _MAJOR:
        return _file_grid(buffer, grid_index)
    # This also reports truncated raw data or an incompatible version.
    return _raw_grid(buffer, grid_index)


def _root_key(coord):
    """Pack a signed XYZ coordinate into NanoVDB’s unsigned key for its 4096-cell-wide root tile."""
    x, y, z = ((axis & _UINT_MASK) >> 12 for axis in coord)
    return (x << 42) | (y << 21) | z


# 从根瓦片键恢复有符号三轴原点。
def _origin_from_key(key):
    block = (key >> 42, (key >> 21) & ((1 << 21) - 1), key & ((1 << 21) - 1))
    if any(axis >= 1 << 20 for axis in block):
        raise ValueError("NanoVDB root tile key exceeds the signed coordinate range")
    origin = tuple(axis << 12 for axis in block)
    return tuple(axis if axis <= _INT_MAX else axis - (1 << 32) for axis in origin)


# 校验用于树查询的整数坐标。
def _integer_coord(values, label):
    try:
        coord = tuple(map(index, values))
    except TypeError as error:
        raise ValueError(f"{label} must have three integer coordinates") from error
    if len(coord) != 3 or any(value < _INT_MIN or value > _INT_MAX for value in coord):
        raise ValueError(f"{label} must have three signed 32-bit coordinates")
    return coord


# 校验节点中读取的体元链接值。
def _link(value):
    if value < -1:
        raise ValueError(f"invalid stream-engine NanoVDB link index {value}")
    return value


# 把三个局部索引按本层位宽打包为槽号。
def _slot(coord, layout):
    limit = (1 << layout.bits) - 1
    x, y, z = ((axis // layout.edge) & limit for axis in coord)
    return (x << (2 * layout.bits)) | (y << layout.bits) | z


# 将子槽号解码为空间偏移并加到父节点原点。
def _offset_coord(coords, slot, layout):
    lower_bits = (1 << layout.bits) - 1
    subdivision = slot >> (2 * layout.bits), (slot >> layout.bits) & lower_bits, slot & lower_bits
    return tuple(start + offset * layout.edge for start, offset in zip(coords, subdivision, strict=True))


class HiStreamNanoVDB:
    """Read-only view of one Int32 grid whose inactive/background value is -1."""

    # 解析树结构并建立从根瓦片键到入口记录的索引。
    def __init__(self, buffer, start, end, version):
        self._buffer = buffer
        self.version = version
        if _read(_U32, buffer, start + 636) != _INT32:
            raise ValueError("stream-engine VoxelLink lookup requires a NanoVDB Int32 grid")

        name = buffer[start + 40:start + 296].split(b"\0", 1)[0]
        self.name = name.decode("utf-8", errors="replace")
        tree = start + _ABI_GRID
        root = tree + _read(_U64, buffer, tree + 24)
        _span(root, _ABI_ROOT, tree + _ABI_TREE, end, "root")
        if (root - start) % 32:
            raise ValueError("NanoVDB root is not aligned to its grid")
        self.index_bbox = _XYZ.unpack_from(buffer, root), _XYZ.unpack_from(buffer, root + 12)
        self.background = _read(_I32, buffer, root + 28)
        if self.background != -1:
            raise ValueError("stream-engine VoxelLink grid must use a -1 background")

        tile_count = _read(_U32, buffer, root + 24)
        root_end = root + _ABI_ROOT + tile_count * _ABI_ROOT_TILE
        _span(root, root_end - root, tree + _ABI_TREE, end, "root tiles")
        regions = []
        for level, layout in enumerate(_LAYOUTS):
            tree_level = 2 - level
            offset = _read(_U64, buffer, tree + 8 * tree_level)
            count = _read(_U32, buffer, tree + 32 + 4 * tree_level)
            node = tree + offset
            size = count * layout.node_size
            if count:
                _span(node, size, tree + _ABI_TREE, end, "node array")
                if (node - start) % 32:
                    raise ValueError("NanoVDB node array is not aligned to its grid")
            regions.append(_Region(node, node + size))
        self._regions = tuple(regions)
        occupied = sorted((region for region in (*regions, _Region(root, root_end)) if region.start < region.end))
        if any(left.end > right.start for left, right in zip(occupied, occupied[1:])):
            raise ValueError("overlapping node and root arrays in NanoVDB grid")

        self._tiles = {}
        for ordinal in range(tile_count):
            tile = root + _ABI_ROOT + ordinal * _ABI_ROOT_TILE
            key = _read(_U64, buffer, tile)
            _origin_from_key(key)
            relative = _read(_I64, buffer, tile + 8)
            if key in self._tiles:
                raise ValueError("duplicate root tile key in NanoVDB grid")
            if relative:
                child = self._checked_node(root + relative, 0)
                value = -1
            else:
                child, value = None, _link(_read(_I32, buffer, tile + 20))
            self._tiles[key] = _RootTile(child, value)

    # 验证节点地址处于合法区域后再交给读取逻辑。
    def _checked_node(self, address, level):
        region, layout = self._regions[level], _LAYOUTS[level]
        if not region.start <= address < region.end or (address - region.start) % layout.node_size:
            raise ValueError("NanoVDB child pointer does not identify a node of the expected level")
        return address

    # 只允许在缓冲区仍可用时访问底层数据。
    def _data(self):
        if self._buffer is None:
            raise ValueError("the NanoVDB grid is closed")
        return self._buffer

    # 释放持有的缓冲区，文件映射需显式关闭。
    def close(self):
        buffer, self._buffer = self._buffer, None
        if isinstance(buffer, mmap.mmap):
            buffer.close()

    # 将当前网格读取器交给上下文内的调用方。
    def __enter__(self):
        self._data()
        return self

    # 离开上下文时关闭网格读取器。
    def __exit__(self, *exc):
        self.close()

    def get_value(self, coord):
        """Return one VoxelLink index at signed integer grid coordinate (x,y,z)."""
        coord = _integer_coord(coord, "grid coordinate")
        return self._lookup_one(coord, self._data())

    def _lookup_one(self, coord, buffer):
        """Walk relative child offsets from a root tile to one signed VoxelLink value, including
        constant tiles.
        """
        tile = self._tiles.get(_root_key(coord))
        if tile is None:
            return self.background
        node = tile.child
        if node is None:
            return tile.value

        for level, layout in enumerate(_LAYOUTS):
            slot = _slot(coord, layout)
            if layout.child_mask is None:
                return _link(_read(_I32, buffer, node + layout.table + 4 * slot))
            word = _read(_U32, buffer, node + layout.child_mask + 4 * (slot >> 5))
            address = node + layout.table + 8 * slot
            if not word & (1 << (slot & 31)):
                return _link(_read(_I32, buffer, address))
            node = self._checked_node(node + _read(_I64, buffer, address), level + 1)
        raise RuntimeError("unreachable NanoVDB node level")

    def lookup(self, coords):
        """Query an integer array with final axis (x,y,z) and return np.int32 links."""
        data = self._data()
        coords = np.asarray(coords)
        if (not coords.ndim or coords.shape[-1] != 3 or not np.issubdtype(coords.dtype, np.integer)
                or np.any(coords < _INT_MIN) or np.any(coords > _INT_MAX)):
            raise ValueError("NanoVDB query coordinates must end in three signed 32-bit integers")
        flat = coords.reshape(-1, 3)
        result = np.fromiter((self._lookup_one(tuple(map(int, point)), data) for point in flat),
                             count=len(flat), dtype=np.int32)
        return result.reshape(coords.shape[:-1])

    def iter_link_cells(self, grid_shape, *, index_origin=(0, 0, 0), link_ids=None):
        """Yield (C-order cell, link) for nonnegative grid values inside an index box."""
        shape = _integer_coord(grid_shape, "grid shape")
        origin = _integer_coord(index_origin, "index origin")
        if min(shape) < 1:
            raise ValueError("NanoVDB destination grid shape must be positive")
        limit = tuple(start + count for start, count in zip(origin, shape, strict=True))
        if max(limit) > _INT_MAX + 1:
            raise ValueError("NanoVDB destination box exceeds signed coordinates")
        buffer = self._data()
        allowed = None if link_ids is None else frozenset(map(index, link_ids))
        if allowed is not None and not allowed:
            return

        # 逐轴测试节点立方体与请求窗口是否相交。
        def intersects(base, size):
            return all(start < high and start + size > low
                       for start, low, high in zip(base, origin, limit, strict=True))

        # 在裁剪范围内展开常值节点，生成线性索引和链接。
        def emit(base, size, value):
            if not intersects(base, size) or (allowed is not None and value not in allowed):
                return
            ranges = (range(max(start, low) - low, min(start + size, high) - low)
                      for start, low, high in zip(base, origin, limit, strict=True))
            for x, y, z in product(*ranges):
                yield (x * shape[1] + y) * shape[2] + z, value

        # 跳过空槽，递归展开有子节点或有效链接的区域。
        def walk(base, node, level):
            layout = _LAYOUTS[level]
            if layout.child_mask is None:
                values = np.frombuffer(buffer, dtype="<i4", count=layout.slots, offset=node + layout.table).copy()
                for slot in np.flatnonzero(values != -1):
                    start = _offset_coord(base, int(slot), layout)
                    if intersects(start, 1):
                        yield from emit(start, 1, _link(int(values[slot])))
                return
            children = np.unpackbits(
                np.frombuffer(buffer, dtype="u1", count=layout.slots // 8, offset=node + layout.child_mask),
                bitorder="little",
            ).astype(bool)
            entries = np.frombuffer(buffer, dtype="<i4", count=2 * layout.slots, offset=node + layout.table)[::2].copy()
            for slot in np.flatnonzero(children | (entries != -1)):
                slot = int(slot)
                start = _offset_coord(base, slot, layout)
                if not intersects(start, layout.edge):
                    continue
                if children[slot]:
                    offset = _read(_I64, buffer, node + layout.table + 8 * slot)
                    child = self._checked_node(node + offset, level + 1)
                    yield from walk(start, child, level + 1)
                else:
                    yield from emit(start, layout.edge, _link(int(entries[slot])))

        for key, tile in self._tiles.items():
            base = _origin_from_key(key)
            if intersects(base, _TILE_EDGE):
                if tile.child is None:
                    if tile.value >= 0:
                        yield from emit(base, _TILE_EDGE, tile.value)
                else:
                    yield from walk(base, tile.child, 0)


def load_histream_nanovdb(path, *, grid_index=0):
    """Open a raw little-endian handle or an uncompressed 32.x NanoVDB container.

    The returned view can be used as a context manager. Pass immutable
    buffer bytes or a file path, which is mapped read-only.
    """
    grid_index = index(grid_index)
    if grid_index < 0:
        raise ValueError("NanoVDB grid_index must be nonnegative")
    if isinstance(path, (bytes, bytearray, memoryview)):
        buffer = bytes(path)
    else:
        with Path(path).open("rb") as source:
            source.seek(0, 2)
            if not source.tell():
                raise ValueError("NanoVDB grid file is empty")
            buffer = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        return HiStreamNanoVDB(buffer, *_grid_span(buffer, grid_index))
    except BaseException:
        if isinstance(buffer, mmap.mmap):
            buffer.close()
        raise


def load_histream_nanovdb_surfaces(nanovdb_grid, voxel_links, grid_shape, *, index_origin=(0, 0, 0),
                                   grid_index=0, max_entries=8_000_000):
    """Join native NanoVDB VoxelLink IDs to an NPZ triangle candidate table.

    The exchange file holds vertices, material_id, link_ids, offsets and
    facets. Link IDs omitted from the table retain their original box.
    index_origin is the NanoVDB coordinate of output cell (0,0,0); triangles
    already use the prepared scene's world-space coordinate system.
    """
    shape = _integer_coord(grid_shape, "grid shape")
    if min(shape) < 1 or prod(shape) > _INT_MAX:
        raise ValueError("NanoVDB destination shape must fit 32-bit C-order cell indices")
    with np.load(voxel_links, allow_pickle=False) as source:
        vertices, material, links, offsets, facets = (
            source[key] for key in ("vertices", "material_id", "link_ids", "offsets", "facets"))
    if (links.ndim != 1 or facets.ndim != 1 or offsets.shape != (len(links) + 1,)
            or not all(np.issubdtype(values.dtype, np.integer) for values in (links, offsets, facets))
            or np.any(links < 0) or np.any(links > _INT_MAX)
            or offsets[0] != 0 or offsets[-1] != len(facets) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("invalid NanoVDB VoxelLink triangle indices or offsets")
    rows = {int(link): tuple(dict.fromkeys(map(int, facets[left:right])))
            for link, left, right in zip(links, offsets[:-1], offsets[1:], strict=True)}
    if len(rows) != len(links):
        raise ValueError("the NanoVDB triangle exchange contains duplicate VoxelLink IDs")
    if np.any(facets < 0) or np.any(facets >= len(vertices)):
        raise ValueError("the NanoVDB triangle exchange references an unavailable triangle")
    width = 1
    cell_faces = {}
    with load_histream_nanovdb(nanovdb_grid, grid_index=grid_index) as grid:
        for cell, link in grid.iter_link_cells(shape, index_origin=index_origin, link_ids=rows):
            row = rows[link]
            width = max(width, len(row))
            if max_entries is not None and (len(cell_faces) + 1) * width > max_entries:
                raise ValueError("NanoVDB VoxelLink triangle candidate table exceeds max_entries")
            cell_faces[cell] = row
    return prepare_voxel_surfaces(vertices, material, cell_faces, shape, max_entries=max_entries)

