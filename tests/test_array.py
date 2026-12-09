from typing import Any

import dask.array as da
import numpy as np
import pytest
from funlib.geometry import Coordinate, Roi

from funlib.persistence.arrays import Array


@pytest.mark.parametrize("array_constructor", [np.zeros, da.zeros])
def test_constructor(array_constructor):
    data = array_constructor((10, 10, 10), dtype=np.float32)
    offset = Coordinate(0, 0, 0)

    # consistent configurations
    Array(data, offset, (1, 1, 1))
    Array(data, offset, (1, 1, 2))
    Array(data, offset, (1, 5, 2))
    Array(data, offset, (10, 5, 2))
    Array(data, (1, 1, 1), (1, 1, 1))
    Array(data, offset, (2, 2, 2))

    # dims don't match
    with pytest.raises(ValueError):
        Array(data, offset, (1, 1))

    Array(data, offset, (1, 1, 3))
    Array(data, offset, (1, 1, 4))

    Array(data, (1, 1, 1), (1, 1, 2))


def test_dtype():
    for dtype in [np.float32, np.uint8, np.uint64]:
        assert Array(np.zeros((1,), dtype=dtype), (0,), (1,)).dtype == dtype


def test_getitem():
    a = Array(np.arange(0, 10).reshape(2, 5), (0, 0), (1, 1))

    assert a[Coordinate((0, 0))] == 0
    assert a[0, 0] == 0
    assert a[Coordinate((0, 1))] == 1
    assert a[0, 1] == 1
    assert a[Coordinate((0, 2))] == 2
    assert a[0, 2] == 2
    assert a[Coordinate((1, 0))] == 5
    assert a[1, 0] == 5
    assert a[Coordinate((1, 1))] == 6
    assert a[1, 1] == 6
    with pytest.raises(IndexError):
        a[Coordinate((1, 5))]
    with pytest.raises(IndexError):
        a[1, 5]
    with pytest.raises(IndexError):
        a[Coordinate((2, 5))]
    with pytest.raises(IndexError):
        a[2, 5]
    with pytest.raises(IndexError):
        a[Coordinate((-1, 0))]
    with pytest.raises(IndexError):
        a[Coordinate((0, -1))]

    # Test negative indexes
    assert a[0, -1] == 4
    assert a[-1, 0] == 5

    b = a[Roi((1, 1), (1, 4))]
    np.testing.assert_array_equal(b, [[6, 7, 8, 9]])


def test_setitem():
    # set entirely with numpy array

    a = Array(np.zeros((2, 5)), (0, 0), (1, 1))

    data = np.arange(0, 10).reshape(2, 5)
    a[Roi((0, 0), (2, 5))] = data
    assert a[Coordinate((0, 0))] == a._source_data[0, 0] == 0
    assert a[Coordinate((0, 1))] == a._source_data[0, 1] == 1
    assert a[Coordinate((0, 2))] == a._source_data[0, 2] == 2
    assert a[Coordinate((1, 0))] == a._source_data[1, 0] == 5
    assert a[Coordinate((1, 1))] == a._source_data[1, 1] == 6
    assert a[Coordinate((1, 4))] == a._source_data[1, 4] == 9

    # set entirely with numpy array and channels

    a = Array(np.zeros((3, 2, 5)), (0, 0), (1, 1))

    a[Roi((0, 0), (2, 5))] = np.arange(0, 3 * 10).reshape(3, 2, 5)
    np.testing.assert_array_equal(a[Coordinate((0, 0))], [0, 10, 20])
    np.testing.assert_array_equal(a[Coordinate((0, 1))], [1, 11, 21])
    np.testing.assert_array_equal(a[Coordinate((1, 4))], [9, 19, 29])

    # set entirely with scalar

    a = Array(np.zeros((2, 5)), (0, 0), (1, 1))

    a[Roi((0, 0), (2, 5))] = 42
    assert a[Coordinate((0, 0))] == 42
    assert a[Coordinate((1, 4))] == 42

    # set partially with scalar and channels

    a = Array(np.arange(0, 3 * 10).reshape(3, 2, 5), (0, 0), (1, 1))

    a[Roi((0, 0), (2, 2))] = 42
    np.testing.assert_array_equal(a[Coordinate((0, 0))], [42, 42, 42])
    np.testing.assert_array_equal(a[Coordinate((0, 1))], [42, 42, 42])
    np.testing.assert_array_equal(a[Coordinate((0, 2))], [2, 12, 22])
    np.testing.assert_array_equal(a[Coordinate((1, 2))], [7, 17, 27])
    np.testing.assert_array_equal(a[Coordinate((1, 3))], [8, 18, 28])
    np.testing.assert_array_equal(a[Coordinate((1, 4))], [9, 19, 29])

    # set partially with Array

    a = Array(np.zeros((2, 5)), (0, 0), (1, 1))
    b = Array(np.arange(0, 10).reshape(2, 5), (0, 0), (1, 1))

    a[Roi((0, 0), (1, 5))] = b[Roi((0, 0), (1, 5))]
    assert a[Coordinate((0, 0))] == 0
    assert a[Coordinate((0, 1))] == 1
    assert a[Coordinate((0, 2))] == 2
    assert a[Coordinate((1, 0))] == 0
    assert a[Coordinate((1, 1))] == 0
    assert a[Coordinate((1, 4))] == 0

    a = Array(np.zeros((2, 5)), (0, 0), (1, 1))
    b = Array(np.arange(0, 10).reshape(2, 5), (0, 0), (1, 1))

    a[Roi((0, 0), (1, 5))] = b[Roi((1, 0), (1, 5))]
    assert a[Coordinate((0, 0))] == 5
    assert a[Coordinate((0, 1))] == 6
    assert a[Coordinate((0, 4))] == 9
    assert a[Coordinate((1, 0))] == 0
    assert a[Coordinate((1, 1))] == 0
    assert a[Coordinate((1, 2))] == 0

    a[Roi((1, 0), (1, 5))] = b[Roi((0, 0), (1, 5))]
    assert a[Coordinate((0, 0))] == 5
    assert a[Coordinate((0, 1))] == 6
    assert a[Coordinate((0, 4))] == 9
    assert a[Coordinate((1, 0))] == 0
    assert a[Coordinate((1, 1))] == 1
    assert a[Coordinate((1, 2))] == 2


def test_to_ndarray():
    a = Array(np.arange(0, 10).reshape(2, 5), (0, 0), (1, 1))

    b = a.to_ndarray(Roi((0, 0), (1, 5)))
    compare = np.array([[0, 1, 2, 3, 4]])
    np.testing.assert_array_equal(b, compare)

    b = a.to_ndarray(Roi((1, 0), (1, 5)))
    compare = np.array([[5, 6, 7, 8, 9]])
    np.testing.assert_array_equal(b, compare)

    b = a.to_ndarray(Roi((0, 0), (2, 2)))
    compare = np.array([[0, 1], [5, 6]])
    np.testing.assert_array_equal(b, compare)

    b = a.to_ndarray(Roi((0, 0), (5, 5)), fill_value=1)
    compare = np.array(
        [
            [0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    np.testing.assert_array_equal(b, compare)


def test_to_ndarray_with_slices():
    a = Array(
        np.arange(0, 10 * 10).reshape(10, 2, 5), (0, 0), (1, 1), lazy_op=slice(0, 1)
    )

    b = a.to_ndarray(Roi((0, 0), (1, 5)))
    compare = np.array([[[0, 1, 2, 3, 4]]])
    np.testing.assert_array_equal(b, compare)

    b = a.to_ndarray(Roi((1, 0), (1, 5)))
    compare = np.array([[[5, 6, 7, 8, 9]]])
    np.testing.assert_array_equal(b, compare)

    b = a.to_ndarray(Roi((0, 0), (2, 2)))
    compare = np.array([[[0, 1], [5, 6]]])
    np.testing.assert_array_equal(b, compare)

    b = a.to_ndarray(Roi((0, 0), (5, 5)), fill_value=1)
    compare = np.array(
        [
            [
                [0, 1, 2, 3, 4],
                [5, 6, 7, 8, 9],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ]
        ]
    )
    np.testing.assert_array_equal(b, compare)


def test_adapters():
    a = Array(np.arange(0, 10 * 10).reshape(10, 2, 5), (0, 0), (1, 1))
    assert a.dtype == int

    a = Array(
        np.arange(0, 10 * 10).reshape(10, 2, 5), (0, 0), (1, 1), lazy_op=lambda x: x > 2
    )
    assert a.dtype == bool

    a = Array(
        np.arange(0, 10 * 10).reshape(10, 2, 5),
        (0, 0),
        (1, 1),
        lazy_op=lambda x: x + 0.5,
    )
    assert a.dtype == float


def test_slicing():
    a = Array(np.arange(0, 4 * 4).reshape(4, 2, 2), (0, 0), (1, 1))

    a.lazy_op(np.s_[0:3, 1, :])
    assert a.shape == (3, 2)
    assert a.axis_names == ["c0^", "d1"], a.axis_names
    assert a.units == [""]

    a.lazy_op(np.s_[2, :])
    assert a.shape == (2,)
    assert a.axis_names == ["d1"]
    assert a.units == [""]

    a[:] = 42

    assert all([x == 42 for x in a._source_data[2, 1, :]]), a._source_data[2, 1, :]

    # test with list indexing
    a = Array(np.arange(0, 4 * 4).reshape(4, 2, 2), (0, 0), (1, 1))

    a.lazy_op(np.s_[[0, 1, 2], 1, :])
    assert a.shape == (3, 2)
    assert a.axis_names == ["c0^", "d1"]
    assert a.units == [""]

    a.lazy_op(np.s_[2, :])
    assert a.shape == (2,)
    assert a.axis_names == ["d1"]
    assert a.units == [""]

    a[:] = 42

    assert all([x == 42 for x in a._source_data[2, 1, :]]), a._source_data[:]

    # test weird case
    a = Array(np.arange(0, 4 * 4).reshape(4, 2, 2), (0, 0), (1, 1))

    a.lazy_op(np.s_[[2, 2, 2], 1, :])
    assert a.shape == (3, 2)
    assert a.axis_names == ["c0^", "d1"]
    assert a.units == [""]

    a[:, :] = np.array([42, 43, 44]).reshape(3, 1)
    assert all([x == 44 for x in a._source_data[2, 1, :]]), a._source_data[2, 1, :]

    # test_bool_indexing
    a = Array(np.arange(0, 4 * 4).reshape(4, 2, 2), (0, 0), (1, 1))

    a.lazy_op(np.s_[np.array([True, True, True, False]), 1, :])
    assert a.shape == (3, 2)
    assert a.axis_names == ["c0^", "d1"]
    assert a.units == [""]

    with pytest.raises(RuntimeError):
        a[:, :] = np.array([42, 43, 44]).reshape(3, 1)


def test_slicing_channel_dim_last():
    a = Array(
        np.arange(0, 4 * 4).reshape(2, 2, 4),
        (0, 0),
        (1, 1),
        types=["space", "time", "channel"],
    )
    assert a.roi == Roi((0, 0), (2, 2))

    a.lazy_op(np.s_[1, :, 0:3])
    assert a.roi == Roi((0,), (2,))
    assert a.shape == (2, 3)
    assert a.axis_names == ["d1", "c0^"], a.axis_names
    assert a.types == ["time", "channel"], a.types
    assert a.units == [""]

    a.lazy_op(np.s_[:, 2])
    assert a.roi == Roi((0,), (2,))
    assert a.shape == (2,)
    assert a.axis_names == ["d1"]
    assert a.types == ["time"]
    assert a.units == [""]

    a[:] = 42

    assert all([x == 42 for x in a._source_data[1, :, 2]]), a._source_data[1, :, 2]

    # test with list indexing
    a = Array(
        np.arange(0, 4 * 4).reshape(2, 2, 4),
        (0, 0),
        (1, 1),
        axis_names=["d0", "d1", "c0^"],
    )

    a.lazy_op(np.s_[[0, 1], 1, :])
    assert a.roi == Roi((0,), (2,))
    assert a.shape == (2, 4)
    assert a.axis_names == ["d0", "c0^"]
    assert a.types == ["space", "channel"]
    assert a.units == [""]

    a.lazy_op(np.s_[1, :])
    assert a.roi == Roi(tuple(), tuple())
    assert a.shape == (4,)
    assert a.axis_names == ["c0^"]
    assert a.types == ["channel"]
    assert a.units == []

    a[:] = 42

    assert all([x == 42 for x in a._source_data[1, 1, :]]), a._source_data[1, 1, :]

    # test weird case
    a = Array(
        np.arange(0, 4 * 4).reshape(4, 2, 2),
        (0, 0),
        (1, 1),
        types=["time", "space", "channel"],
    )

    a.lazy_op(np.s_[[2, 2, 2], 1, :])
    # assert a.roi == None  # TODO: This doesn't make sense???
    assert a.shape == (3, 2)
    assert a.axis_names == ["d0", "c0^"]
    assert a.types == ["time", "channel"]
    assert a.units == [""]

    a[:, :] = np.array([42, 43, 44]).reshape(3, 1)
    assert all([x == 44 for x in a._source_data[2, 1, :]]), a._source_data[2, 1, :]

    # test_bool_indexing
    a = Array(
        np.arange(0, 4 * 4).reshape(2, 2, 4),
        (0, 0),
        (1, 1),
        axis_names=["d0", "d1", "c0^"],
        types=["time", "space", "channel"],
    )

    a.lazy_op(np.s_[1, :, np.array([True, True, True, False])])
    assert a.roi == Roi((0,), (2,))
    assert a.shape == (2, 3)
    assert a.axis_names == ["d1", "c0^"]
    assert a.types == ["space", "channel"]
    assert a.units == [""]

    with pytest.raises(RuntimeError):
        a[:, :] = np.array([42, 43, 44]).reshape(3, 1)


def test_lazy_op():
    a = Array(
        np.arange(0, 4 * 4).reshape(4, 2, 2),
        (0, 0),
        (1, 1),
        types=["space", "channel", "time"],
    )
    assert a.roi == Roi((0, 0), (4, 2))
    assert a.shape == (4, 2, 2)

    a.lazy_op(Roi((2, 0), (2, 2)))
    assert a.roi == Roi((2, 0), (2, 2))
    assert a.shape == (2, 2, 2)
    assert a.axis_names == ["d0", "c0^", "d1"]

    a.lazy_op(np.s_[:, 0, :])
    assert a.roi == Roi((2, 0), (2, 2))
    assert a.shape == (2, 2)
    assert a.axis_names == ["d0", "d1"]

    a.lazy_op(Roi((2, 0), (1, 2)))
    assert a.roi == Roi((2, 0), (1, 2))
    assert a.shape == (1, 2)

    assert a.dtype == int
    a.lazy_op(lambda b: b > 2)
    assert a.dtype == bool


def test_writeable():
    a = Array(
        np.arange(0, 4 * 4).reshape(4, 2, 2),
        (0, 0),
        (1, 1),
        types=["space", "channel", "time"],
    )
    assert a.is_writeable

    a.lazy_op(np.s_[0:3, 1, :])
    assert a.shape == (3, 2)
    assert a.axis_names == ["d0", "d1"]
    assert a.is_writeable

    a.lazy_op(Roi((0, 0), (2, 2)))
    assert a.shape == (2, 2)
    assert a.axis_names == ["d0", "d1"]
    assert a.is_writeable

    a.lazy_op(lambda b: b > 2)
    assert a.shape == (2, 2)
    assert a.axis_names == ["d0", "d1"]
    assert not a.is_writeable


def test_to_pixel_world_space_coordinate():
    offset = Coordinate(1, -1, 2)
    shape = Coordinate(10, 10, 10)
    voxel_size = Coordinate(1, 2, 1)
    data = np.zeros(shape=shape)

    arr = Array(data=data, offset=offset, voxel_size=voxel_size)
    world_loc = Coordinate(1, -1, 2)
    pixel_loc = Coordinate(0, 0, 0)
    assert arr.to_pixel_space(world_loc) == pixel_loc
    assert arr.to_world_space(pixel_loc) == world_loc

    world_loc = np.array([1.5, 0, 2.5])
    pixel_loc = np.array([0.5, 0.5, 0.5])
    np.testing.assert_array_equal(arr.to_pixel_space(world_loc), pixel_loc)
    np.testing.assert_array_equal(arr.to_world_space(pixel_loc), world_loc)

    arr.lazy_op(np.s_[:, 0])
    world_loc = Coordinate(1, 2)
    pixel_loc = Coordinate(0, 0)
    assert arr.to_pixel_space(world_loc) == pixel_loc
    assert arr.to_world_space(pixel_loc) == world_loc

    world_loc = np.array([1.5, 2.5])
    pixel_loc = np.array([0.5, 0.5])
    np.testing.assert_array_equal(arr.to_pixel_space(world_loc), pixel_loc)
    np.testing.assert_array_equal(arr.to_world_space(pixel_loc), world_loc)


def test_to_pixel_world_space_roi():
    offset = Coordinate(1, -1, 2)
    shape = Coordinate(10, 10, 10)
    data = np.zeros(shape=shape)
    voxel_size = Coordinate(1, 2, 1)
    arr = Array(data=data, offset=offset, voxel_size=voxel_size)

    world_loc = Roi((1, -1, 2), (10, 20, 10))
    pixel_loc = Roi((0, 0, 0), (10, 10, 10))
    assert arr.to_pixel_space(world_loc) == pixel_loc
    assert arr.to_world_space(pixel_loc) == world_loc


@pytest.mark.parametrize(
    "key, uncollapsed, names, shape",
    [
        (np.s_[1], [False, True, True], ["b", "c"], (3, 4)),
        (np.s_[0, 1], [False, False, True], ["c"], (4,)),
        (np.s_[:, 1, 2], [True, False, False], ["a"], (2,)),
        (np.s_[0, :, 2], [False, True, False], ["b"], (3,)),
    ],
    ids=["[1]", "[0, 1]", "[:, 1, 2]", "[0, :, 2]"],
)
def test_lazy_op_ints_collapse_the_dimensions_they_index(
    key, uncollapsed, names, shape
):
    array = Array(np.zeros((2, 3, 4)), axis_names=["a", "b", "c"])
    array.lazy_op(key)
    assert array.uncollapsed_dims() == uncollapsed
    assert array.axis_names == names
    assert array.shape == shape


def _thread_recording_dask_array(seen: set, shape=(4, 4), chunks=(1, 4)):
    """A dask array of zeros whose every chunk records the thread computing it."""
    import threading

    def chunk(block):
        seen.add(threading.get_ident())
        return block

    return da.zeros(shape, chunks=chunks, dtype=np.float32).map_blocks(
        chunk, dtype=np.float32
    )


def test_scheduler_default_is_dasks():
    """Not passing `scheduler` leaves the choice to dask, as before 0.8."""
    a = Array(np.zeros((2, 2)), (0, 0), (1, 1))
    assert a.scheduler is None


@pytest.mark.parametrize("scheduler", [None, "single-threaded", "threads"])
def test_scheduler_is_honoured_on_reads(scheduler):
    import threading

    seen: set = set()
    data = _thread_recording_dask_array(seen, shape=(16, 4), chunks=(1, 4))
    a = Array(data, (0, 0), (1, 1), scheduler=scheduler)
    assert a.scheduler == scheduler

    # the three read paths: roi, coordinate, plain index
    assert a[Roi((0, 0), (16, 4))].shape == (16, 4)
    assert a[Coordinate((3, 1))] == 0
    assert a[0, 0] == 0
    assert a.to_ndarray(Roi((0, 0), (16, 4))).shape == (16, 4)

    if scheduler == "single-threaded":
        assert seen == {threading.get_ident()}
    # with None or "threads" dask may use any threads; only the result is asserted


def test_to_ndarray_of_a_roi_beside_the_array_is_all_fill_value():
    a = Array(np.ones((2, 2)), (0, 0), (1, 1))
    np.testing.assert_array_equal(
        a.to_ndarray(Roi((2, 0), (1, 2)), fill_value=5), [[5, 5]]
    )


def test_attrs_of_an_in_memory_array_keep_what_is_put_in_them():
    a = Array(np.zeros((2, 2)), (0, 0), (1, 1))
    assert a.attrs == {}
    a.attrs["custom"] = "metadata"
    assert a.attrs == {"custom": "metadata"}


def _read_roi(array, roi):
    return array[roi]


def _write_roi(array, roi):
    array[roi] = 1


@pytest.mark.parametrize(
    "access, error, match",
    [
        (_read_roi, IndexError, "is not contained in this array"),
        (_write_roi, IndexError, "is not contained in this array"),
        (Array.to_pixel_space, ValueError, "is not included in this array"),
    ],
    ids=["read", "write", "to_pixel_space"],
)
def test_a_roi_reaching_outside_the_array_is_refused(access, error, match):
    a = Array(np.zeros((4, 4)), (0, 0), (1, 1))
    with pytest.raises(error, match=match):
        access(a, Roi((2, 2), (4, 4)))


def test_metadata_for_the_wrong_number_of_physical_dimensions_is_refused():
    with pytest.raises(ValueError, match="are not compatible"):
        Array(np.zeros((2, 4, 4)), offset=(0,), types=["channel", "space", "space"])


def test_an_array_takes_no_new_attributes():
    a = Array(np.zeros((2, 2)), (0, 0), (1, 1))
    with pytest.raises(TypeError, match="is frozen"):
        a.bogus = 1


COMPLETE_METADATA: dict[str, Any] = {
    "offset": (0, 0),
    "voxel_size": (1, 1),
    "axis_names": ["y", "x"],
    "units": ["nm", "nm"],
    "types": ["space", "space"],
}


def test_strict_metadata_accepts_an_array_with_every_field():
    array = Array(np.zeros((4, 4)), strict_metadata=True, **COMPLETE_METADATA)

    assert array.axis_names == ["y", "x"]
    assert array.units == ["nm", "nm"]


@pytest.mark.parametrize("missing", sorted(COMPLETE_METADATA))
def test_strict_metadata_requires_every_field(missing):
    given = {k: v for k, v in COMPLETE_METADATA.items() if k != missing}

    with pytest.raises(ValueError, match="requires all metadata attributes"):
        Array(np.zeros((4, 4)), strict_metadata=True, **given)


class _BlockChunked:
    """An array that is not a dask array but reports dask-style ``chunks``, a
    tuple of block sizes per axis, as an xarray ``DataArray`` over dask does."""

    def __init__(self, data: da.Array):
        self._data = data
        self.shape = data.shape
        self.dtype = data.dtype
        self.ndim = data.ndim
        self.chunks = data.chunks

    def __getitem__(self, key):
        return np.asarray(self._data[key])


def test_per_axis_block_sizes_are_not_a_stored_chunking():
    source = _BlockChunked(da.zeros((8, 8), chunks=(4, 4)))
    assert source.chunks == ((4, 4), (4, 4))

    array = Array(source, (0, 0), (1, 1))

    # no stored layout is recorded, so both shapes are the dask view's own
    view_chunks = Coordinate(blocks[0] for blocks in array.data.chunks)
    assert array.chunk_shape == view_chunks
    assert array.inner_chunk_shape == view_chunks
