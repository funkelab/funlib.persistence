import logging
from collections.abc import Sequence
from functools import reduce
from typing import Any

import dask.array as da
import numpy as np
from dask.array.optimization import fuse_slice
from funlib.geometry import Coordinate, Roi
from zarr import Array as ZarrArray

from .freezable import Freezable
from .lazy_ops import LazyOp
from .metadata import MetaData
from .utils import interleave


def stored_chunks(data) -> tuple[int, ...] | None:
    """How ``data`` is stored: its shard shape when sharded, else its chunk shape.
    ``None`` for data that records no stored chunking (a dask or numpy array). A
    zarr array records both; so does anything else carrying ``chunks`` and
    ``shards`` attributes, such as an OME image array."""
    if isinstance(data, da.Array):
        return None
    shards = getattr(data, "shards", None)
    if shards is not None:
        return tuple(int(s) for s in shards)
    chunks = getattr(data, "chunks", None)
    # a tuple of block sizes per axis (dask-style) chunks a view, it is no stored layout
    if chunks is None or any(isinstance(c, tuple) for c in chunks):
        return None
    return tuple(int(c) for c in chunks)


logger = logging.getLogger(__name__)


class Array(Freezable):
    """A thin wrapper around a dask array containing additional metadata such
    as the voxel size, offset, and axis names.

    Args:

        data (``np.ndarray``):

            The numpy array like object to wrap.

        offset (``Optional[Sequence[int]]``):

            The offset of the array in world units. Defaults to 0 for
            every dimension if not provided

        voxel_size (``Optional[Sequence[int]]``):

            The size of a voxel. If not provided the voxel size is
            assumed to be 1 in all dimensions.

        axis_names (``Optional[Sequence[str]]``):

            The name of each axis. If not provided, the axis names
            are given names ["c1", "c2", "c3", ...]

        units (``Optional[Sequence[str]]``):

            The units of each spatial dimension.

        types (``Optional[Sequence[str]]``):

            The type of each dimension. Can be "space", "channel", or "time".
            We treat both "space" and "time" as spatial dimensions for indexing with
            Roi and Coordinate classes in world units.
            If not provided, we fall back on the axis names and assume "channel"
            for any axis name that ends with "^" and "space" otherwise. If neither
            are provided we assume "space" for all dimensions.
            Note that the axis name parsing is depricated and will be removed in
            future versions and we highly recommend providing the types directly.

        chunks (`tuple[int]` or `str` or `int`, optional):

            See https://docs.dask.org/en/stable/generated/dask.array.from_array.html for
            details.

        lazy_op (``Optional[LazyOp]``):

            The lazy_op to use for this array. If you would like apply multiple
            lazy_ops, please look into either the `.lazy_op` method or the
            `SequentialLazyOp` class.

        strict_metadata (``bool``):

            If True, then all metadata fields must be provided, including
            offset, voxel_size, axis_names, units, and types. Metadata
            can either be passed in or read from array attributes.

        scheduler (``Optional[str]``):

            The dask scheduler used to compute reads (`__getitem__` and
            `to_ndarray`); writes do not go through dask. `None` (the default)
            leaves the choice to dask, which uses its threaded scheduler for
            arrays. Pass `"single-threaded"` when the caller already
            parallelises array access (one process or thread per block, as
            daisy does), where dask's own thread pool only adds contention
            and can deadlock. See
            https://docs.dask.org/en/stable/scheduler-overview.html for the
            available schedulers.

    """

    data: da.Array

    def __init__(
        self,
        data,
        offset: Sequence[int] | None = None,
        voxel_size: Sequence[int] | None = None,
        axis_names: Sequence[str] | None = None,
        units: Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        chunks: int | Sequence[int] | str | None = "auto",
        lazy_op: LazyOp | None = None,
        strict_metadata: bool = False,
        scheduler: str | None = None,
    ):
        self.scheduler = scheduler
        if not isinstance(data, da.Array):
            self.data = da.from_array(data, chunks=chunks)
        else:
            self.data = data
        self._uncollapsed_dims = [True for _ in self.data.shape]
        self._source_data = data
        self._metadata = MetaData(
            offset=Coordinate(offset) if offset is not None else None,
            voxel_size=Coordinate(voxel_size) if voxel_size is not None else None,
            axis_names=list(axis_names) if axis_names is not None else None,
            units=list(units) if units is not None else None,
            types=list(types) if types is not None else None,
            shape=self._source_data.shape,
            strict=strict_metadata,
        )

        # used for custom metadata unrelated to indexing with physical units
        # only used if not reading from zarr and there is no built in `.attrs`
        self._attrs: dict[str, Any] = {}

        # whether the view's chunks still sit on the stored chunk grid (see
        # `_keeps_chunk_grid`); `chunk_shape` is reported only while they do
        self._on_chunk_grid = True
        self.lazy_ops: list[LazyOp] = []
        if lazy_op is not None:
            self.apply_lazy_ops(lazy_op)
            self.lazy_ops = [lazy_op]

        self.freeze()

        self.validate(strict_metadata)

    @property
    def attrs(self) -> dict:
        """
        Return dict that can be used to store custom metadata. Will be persistent
        for zarr arrays. If reading from zarr, any existing metadata (such as
        voxel_size, axis_names, etc.) will also be exposed here.
        """
        if isinstance(self._source_data, ZarrArray):
            return self._source_data.attrs
        else:
            return self._attrs

    def _stored_unit(self, unit: Sequence[int]) -> Coordinate:
        """A per-axis unit of the source array over this view's uncollapsed axes."""
        return Coordinate(
            c for c, u in zip(unit, self._uncollapsed_dims, strict=False) if u
        )

    @property
    def chunk_shape(self) -> Coordinate | None:
        """The write-safe chunk shape of a stored source (a zarr array, or any
        data carrying ``chunks`` and ``shards``): the shard shape if sharded,
        else the chunk shape, whatever the dask view is chunked by
        (``data.chunksize`` shows that). For data that records no stored
        chunking it is the view's own chunk shape. ``None`` for a view that is not writeable or
        that lazy operations moved off the stored chunk grid."""
        if not self.is_writeable or not self._on_chunk_grid:
            return None
        stored = stored_chunks(self._source_data)
        if stored is not None:
            return self._stored_unit(stored)
        return self._dask_chunk_shape()

    @property
    def inner_chunk_shape(self) -> Coordinate | None:
        """Chunk shape for efficient reads: the stored chunk of a stored source,
        smaller than the write-safe :attr:`chunk_shape` in the case of sharding,
        whatever the dask view is chunked by; for data that records no stored
        chunking the view's own chunk shape. ``None`` for a view that lazy operations
        moved off the stored chunk grid."""
        if not self._on_chunk_grid:
            return None
        if stored_chunks(self._source_data) is not None:
            return self._stored_unit(self._source_data.chunks)
        return self._dask_chunk_shape()

    @property
    def shard_shape(self) -> Coordinate | None:
        """The shard shape in the case of sharded datasets. ``None`` for non
        sharded or unwritable datasets, or off the stored chunk grid. See
        https://zarr.readthedocs.io/en/stable/user-guide/performance.html#sharding
        """
        shards = getattr(self._source_data, "shards", None)
        if shards is None or not self.is_writeable or not self._on_chunk_grid:
            return None
        return Coordinate(
            s
            for s, uncollapsed in zip(shards, self._uncollapsed_dims, strict=False)
            if uncollapsed
        )

    def _dask_chunk_shape(self) -> Coordinate:
        return Coordinate(self.data.chunksize)  # ty: ignore[missing-union-attribute]

    def _keeps_chunk_grid(self, lazy_op) -> bool:
        """Whether a lazy op leaves this view's chunks on the stored chunk grid:
        dropping or truncating axes does, a start, a step, a selection list, a
        mask or an arbitrary callable does not. A ``Roi`` does if it begins on
        a chunk boundary."""
        if isinstance(lazy_op, Roi):
            if (
                not all(self.uncollapsed_dims(physical=True))
                or lazy_op.dims != self.spatial_dims
            ):
                return True  # apply_lazy_ops refuses the op, with its own message
            unit = self.chunk_shape
            if unit is None:
                return False
            physical = [
                c
                for c, t in zip(unit, self.types, strict=False)
                if t in ["space", "time"]
            ]
            begin = (lazy_op.offset - self.offset) / self.voxel_size
            return all(b % c == 0 for b, c in zip(begin, physical, strict=False))
        if not isinstance(lazy_op, tuple):
            lazy_op = (lazy_op,)
        for a in lazy_op:
            if isinstance(a, int):
                continue
            if isinstance(a, slice):
                if a.start in (None, 0) and a.step in (None, 1):
                    continue
            return False
        return True

    def uncollapsed_dims(self, physical: bool = False) -> list[bool]:
        """
        We support lazy slicing of arrays, such as `x = Array(np.ones(5,5,5))` and
        `x.lazy_op(np.s![0, :, :])`. This will result in the first dimension being
        collapsed and future slicing operations will need to be 2D.
        We use `_uncollapsed_dims` to keep track of which dimensions are sliceable.
        """
        if physical:
            return [
                x
                for x, t in zip(
                    self._uncollapsed_dims, self._metadata.types, strict=False
                )
                if t in ["space", "time"]
            ]
        else:
            return self._uncollapsed_dims

    @property
    def offset(self) -> Coordinate:
        """Get the offset of this array in world units."""
        return Coordinate(
            [
                self._metadata.offset[ii]
                for ii, uncollapsed in enumerate(self.uncollapsed_dims(physical=True))
                if uncollapsed
            ]
        )

    @property
    def voxel_size(self) -> Coordinate:
        """Get the size of a voxel in world units."""
        return Coordinate(
            [
                self._metadata.voxel_size[ii]
                for ii, uncollapsed in enumerate(self.uncollapsed_dims(physical=True))
                if uncollapsed
            ]
        )

    @property
    def units(self) -> list[str]:
        return [
            self._metadata.units[ii]
            for ii, uncollapsed in enumerate(self.uncollapsed_dims(physical=True))
            if uncollapsed
        ]

    @property
    def axis_names(self) -> list[str]:
        return [
            self._metadata.axis_names[ii]
            for ii, uncollapsed in enumerate(self.uncollapsed_dims(physical=False))
            if uncollapsed
        ]

    @property
    def types(self) -> list[str]:
        return [
            self._metadata.types[ii]
            for ii, uncollapsed in enumerate(self.uncollapsed_dims(physical=False))
            if uncollapsed
        ]

    @property
    def physical_shape(self):
        return tuple(
            self.data.shape[ii]
            for ii, axis_type in enumerate(self.types)
            if axis_type in ["space", "time"]
        )

    @property
    def roi(self):
        """
        Get the Roi associated with this data.
        """
        return Roi(
            self.offset,
            self.voxel_size * Coordinate(self.physical_shape),
        )

    @property
    def dims(self):
        return sum(self.uncollapsed_dims())

    @property
    def channel_dims(self):
        return self.dims - self.voxel_size.dims

    @property
    def spatial_dims(self):
        return self.voxel_size.dims

    @property
    def shape(self):
        """Get the shape in voxels of this array,
        This is equivalent to::

            array.data.shape
        """

        return self.data.shape

    @property
    def dtype(self):
        """Get the dtype of this array."""
        return self.data.dtype

    @property
    def is_writeable(self):
        return len(self.lazy_ops) == 0 or all(
            [
                self._is_slice(lazy_op, writeable=True) or isinstance(lazy_op, Roi)
                for lazy_op in self.lazy_ops
            ]
        )

    def apply_lazy_ops(self, lazy_op):
        # decided before the op moves the offset, recorded only once it applied
        on_chunk_grid = self._on_chunk_grid and self._keeps_chunk_grid(lazy_op)
        if self._is_slice(lazy_op):
            if not isinstance(lazy_op, tuple):
                lazy_op = (lazy_op,)
            # Pair each entry with the dimension it indexes BEFORE collapsing any: the
            # previous in-place walk re-counted uncollapsed dims after each collapse,
            # so a tuple with two or more ints collapsed the wrong dimensions.
            dims = [i for i, uc in enumerate(self._uncollapsed_dims) if uc]
            for a, i in zip(lazy_op, dims, strict=False):
                if isinstance(a, int):
                    self._uncollapsed_dims[i] = False
            self.data = self.data[lazy_op]
        elif isinstance(lazy_op, Roi):
            assert all(self.uncollapsed_dims(physical=True)), (
                "Lazily slicing with a Roi is not yet supported with some collapsed dimensions."
            )
            assert lazy_op.dims == self.spatial_dims, (
                "Must provide a Roi with the same number of dimensions as this array."
            )
            slices = self.__slices(lazy_op, use_lazy_slices=False)
            self.data = self.data[slices]
            self._metadata._offset = lazy_op.offset
        elif callable(lazy_op):
            self.data = lazy_op(self.data)
        else:
            raise TypeError(
                f"LazyOp {lazy_op} is not a supported lazy_op. "
                f"Supported lazy_ops are: {LazyOp}"
            )
        self._on_chunk_grid = on_chunk_grid

    def lazy_op(self, lazy_op: LazyOp):
        """Apply an lazy operation to this array.

        Args:

            lazy_op (``LazyOp``):

                The lazy operation to apply to this array. Common lazy operations include
                slicing (e.g. `array.lazy_op(np.s_[0, :, :])`), thresholding (e.g. `array.lazy_op(lambda d: d > 0.5)`),
                or normalizing (e.g. `array.lazy_op(lambda d: d / 255)`).
                Note that the lazy operation must come in the form of a slicing operation or a callable that
                takes a dask array and returns a dask array.
                A read through a callable computes it on every dask block the read touches, and the
                default view is chunked as the data is stored (one block per shard of a sharded
                zarr v3 array), so a read through `lambda d: d / 255` decodes and transforms every
                shard it touches whole, up to 2**ndim of them for a small read across shard
                boundaries, each at the callable's output dtype. Plain slices and integer indices
                fuse into the read and do not. Open with `open_ds(..., chunks="inner")` (one
                block per stored chunk) or a smaller `chunks=` where that cost matters.
                Lazy operations that would change the shape of the array may make it impossible to properly query
                the data with `Coordinate` or `Roi` objects. In these cases, it may be more appropriate to recreate
                the array with the appropriate metadata. For example:
                `sub_array = Array(array.data[::2, ::2, ::2], array.offset, array.voxel_size * 2, ...)`
        """
        self.apply_lazy_ops(lazy_op)
        self.lazy_ops.append(lazy_op)

    def __getitem__(self, key) -> np.ndarray:
        """Get a sub-array or a single value.

        Args:

            key (:class:`Roi` or :class:`Coordinate` or any numpy compatible key):

                The `Roi`, `Coordinate`, or numpy compatible key indicating the data
                you want to read.

        Returns:

            A numpy array containing the data requested by the key. If using a :class:`Roi`
            or :class:`Coordinate`, the data will be returned in world units. If using
            a numpy compatible key, the data will be sliced as a regular numpy array.
        """

        if isinstance(key, Roi):
            roi = key

            if not self.roi.contains(roi):
                raise IndexError(
                    f"Requested roi {roi} is not contained in this array {self.roi}."
                )

            return self.data[self.__slices(roi, use_lazy_slices=False)].compute(
                scheduler=self.scheduler
            )

        elif isinstance(key, Coordinate):
            coordinate = key

            if not self.roi.contains(coordinate):
                raise IndexError("Requested coordinate is not contained in this array.")

            index = self.__index(coordinate)
            return self.data[index].compute(scheduler=self.scheduler)

        else:
            return self.data[key].compute(scheduler=self.scheduler)

    def __setitem__(self, key: Roi | slice | tuple, value: np.ndarray | float | int):
        """Set the data of this array.

        Args:

            key (:class:`Roi` or any numpy compatible key):

                The region to write to. Can be a `Roi` for world-unit indexing,
                or any numpy-compatible key (e.g. ``np.s_[:]``, a slice, a tuple
                of slices).

            value (``ndarray`` or scalar):

                The value to write. Can be a numpy array or a scalar that will
                be broadcast.
        """

        if self.is_writeable:
            if isinstance(key, Roi):
                roi = key

                if not self.roi.contains(roi):
                    raise IndexError(
                        f"Requested roi {roi} is not contained in this array {self.roi}."
                    )

                region_slices = self.__slices(roi)
                self._source_data[region_slices] = value
            else:
                lazy_slices = [
                    lazy_op for lazy_op in self.lazy_ops if self._is_slice(lazy_op)
                ]

                region_slices = reduce(fuse_slice, [*lazy_slices, key])

                self._source_data[region_slices] = value

            # If the source data is an in-memory numpy array, writing to the numpy
            # array does not always result in the dask array reading the new data.
            # It seems to be a caching issue. To work around this, we create a new
            # dask array from the source data.
            if isinstance(self._source_data, np.ndarray):
                self.data = da.from_array(self._source_data)

        else:
            raise RuntimeError(
                "This array is not writeable since you have applied a custom callable "
                "lazy_op that may or may not be invertable, or you have used a"
                "boolean array. Please use a list of ints to specify the axes you "
                "want if you want to write to this array."
            )

    def to_ndarray(self, roi: Roi, fill_value=0) -> np.ndarray:
        """An alternative implementation of `__getitem__` that supports
        using fill values to request data that may extend outside the
        roi covered by self.

        Args:

            roi (:class:`Roi`, optional):

                If given, copy only the data represented by this ROI. This is
                equivalent to::

                    array[roi].to_ndarray()

            fill_value (scalar, optional):

                The value to use to fill in values that are outside the ROI
                provided by this data. Defaults to 0.
        """

        shape = roi.shape / self.voxel_size
        data = np.zeros(self.shape[: self.channel_dims] + shape, dtype=self.data.dtype)
        if fill_value != 0:
            data[:] = fill_value

        array = Array(data, roi.offset, self.voxel_size, scheduler=self.scheduler)

        shared_roi = self.roi.intersect(roi)

        if not shared_roi.empty:
            array[shared_roi] = self[shared_roi]

        return data

    def __slices(
        self, roi, use_lazy_slices: bool = True, check_chunk_align: bool = False
    ):
        """Get the voxel slices for the given roi."""

        voxel_roi = (roi - self.offset) / self.voxel_size

        if check_chunk_align:
            chunk_shape = self.chunk_shape
            assert chunk_shape is not None, "this view has no chunk grid to align to"
            for d in range(roi.dims):
                end_of_array = roi.get_end()[d] == self.roi.get_end()[d]

                begin_align_with_chunks = voxel_roi.begin[d] % chunk_shape[d] == 0
                shape_align_with_chunks = voxel_roi.shape[d] % chunk_shape[d] == 0

                assert begin_align_with_chunks and (
                    shape_align_with_chunks or end_of_array
                ), (
                    f"ROI {roi} (in voxels: {voxel_roi}) does not align with "
                    f"chunks of size {chunk_shape} (mismatch in dimension {d})"
                )

        roi_slices = tuple(
            interleave(
                voxel_roi.to_slices(),
                (slice(None),) * self.channel_dims,
                [axis_type in ["space", "time"] for axis_type in self.types],
            )
        )

        lazy_slices = (
            [lazy_op for lazy_op in self.lazy_ops if self._is_slice(lazy_op)]
            if use_lazy_slices
            else []
        )

        combined_slice = reduce(fuse_slice, [*lazy_slices, roi_slices])

        return combined_slice

    def _is_slice(self, lazy_op: LazyOp, writeable: bool = False) -> bool:
        if isinstance(lazy_op, slice) or isinstance(lazy_op, int):
            return True
        elif isinstance(lazy_op, list) and all([isinstance(a, int) for a in lazy_op]):
            return True
        elif isinstance(lazy_op, tuple) and all(
            [self._is_slice(a, writeable) for a in lazy_op]  # ty: ignore[invalid-argument-type]  # tuple elements are not narrowed
        ):
            return True
        elif (
            isinstance(lazy_op, np.ndarray)
            and lazy_op.dtype == bool
            and lazy_op.ndim == 1
        ):
            # Boolean indexing is not supported when storing regions of dask arrays
            # because dask `fuse_slice` can't combine the boolean indexing with slicing operations
            return not writeable
        return False

    def __index(self, coordinate):
        """Get the voxel slices for the given coordinate."""

        index = tuple((coordinate - self.offset) / self.voxel_size)
        if self.channel_dims > 0:
            index = (Ellipsis,) + index
        return index

    def validate(self, strict: bool = False):
        self._metadata.validate(strict)
        assert len(self.axis_names) == len(self._source_data.shape), (
            f"Axis names must be provided for every dimension. Got ({self.axis_names}) "
            f"but expected {len(self.shape)} to match the data shape: {self.shape}"
        )
        if self.chunk_shape is not None:
            assert self.chunk_shape.dims == len(self._source_data.shape), (
                f"Chunk shape ({self.chunk_shape}) must have the same "
                f"number of dimensions as the data ({self.shape})"
            )

    def to_pixel_space(
        self, world_loc: Roi | Coordinate | Sequence[int | float] | np.ndarray
    ) -> Roi | Coordinate | np.ndarray:
        """Convert a point or roi in world space into the pixel space of this array.
        Works on sequences of floats by returning a numpy array that is not guaranteed
        to be aligned with pixels.

        Args:
            world_loc (Roi | Coordinate | Sequence[int | float]):  The world space
                point or roi to convert to pixel space

        Raises:
            ValueError: If the world location falls outside the array's roi

        Returns:
            Roi | Coordinate | np.ndarray: The point or roi converted into the pixel
                space of the array. If the input was a Coordinate or Roi, returns
                the same type of object. If the input was a sequence of python numbers,
                returns a numpy array with the result, which may or may not be integers.
        """
        if not self.roi.contains(world_loc):
            raise ValueError(
                f"Given world location {world_loc} is not included in this array with world ROI {self.roi}"
            )
        if isinstance(world_loc, (Roi, Coordinate)):
            return (world_loc - self.roi.offset) / self.voxel_size
        else:
            return (np.array(world_loc) - np.array(self.roi.offset)) / np.array(
                self.voxel_size
            )

    def to_world_space(
        self, pixel_loc: Roi | Coordinate | Sequence[int | float] | np.ndarray
    ) -> Roi | Coordinate | np.ndarray:
        """Convert a point or roi from pixel space in this array to the world
        coordinate system defined by this array's roi and voxel size.
        Works on Coordiantes and Rois, as well as sequences of ints or floats.

        Args:
            pixel_loc (Roi | Coordinate | Sequence[int | float]): A location in pixel space
                of this array's data.

        Returns:
            Roi | Coordinate: The world location of the given pixel location. If the input
                was a Roi or Coordinate, return the same type of object. If it was a
                sequence of python numbers, return a numpy array that may be int or float.
        """
        if isinstance(pixel_loc, (Roi, Coordinate)):
            return pixel_loc * self.voxel_size + self.roi.offset
        return np.array(pixel_loc) * np.array(self.voxel_size) + np.array(
            self.roi.offset
        )
