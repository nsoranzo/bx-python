"""
Tests for `bx.binned_array`.
"""

from pathlib import Path

import pytest
from numpy import (
    allclose,
    array_equal,
    concatenate,
    full,
    nan,
    ndarray,
    zeros,
)
from numpy.random import default_rng

from bx.binned_array import (
    BinnedArray,
    BinnedArrayWriter,
    FileBinnedArray,
)

# Bigger values take longer, but excercise more bins
CHUNK_SIZE_RANDOM = 945
CHUNK_SIZE_ZEROS = 897
# CHUNK_SIZE_RANDOM=9456
# CHUNK_SIZE_ZEROS=8972

rng = default_rng()


@pytest.fixture(scope="module")
def source_target():
    source = []
    for _ in range(13):
        if rng.random() < 0.5:
            source = concatenate((source, rng.random(CHUNK_SIZE_RANDOM)))
        else:
            source = concatenate((source, zeros(CHUNK_SIZE_ZEROS, "f")))
    source = source.astype("f")
    # Set on target
    target = BinnedArray(128, nan, len(source))
    for i in range(len(source)):
        # if not isNaN( source[i] ):
        target[i] = source[i]
    return source, target


def test_simple(source_target):
    source, target = source_target
    # Verify
    for i in range(len(source)):
        assert (
            source[i] == target[i]
        ), f"No match, index: {i}, source: {source[i]:f}, target: {target[i]:f}, len( source ): {len(source)}"
    # Verify with slices
    for _ in range(10):
        a = int(rng.random() * len(source))
        b = int(rng.random() * len(source))
        if b < a:
            a, b = b, a
        assert allclose(source[a:b], target[a:b]), "No match, index: {}:{}, source: {}, target: {}".format(
            a,
            b,
            ",".join(map(str, source[a : a + 10])),
            ",".join(map(str, target[a : a + 10])),
        )


@pytest.mark.parametrize("typecode", ["f", "d"])
def test_empty_slice(tmp_path: Path, typecode: str) -> None:
    target = BinnedArray(128, nan, 1000, typecode=typecode)
    target[200] = 1.0
    path = tmp_path / "binned_array"
    with path.open("wb") as f:
        target.to_file(f)
    with path.open("rb") as f:
        for binned_array in (target, FileBinnedArray(f)):
            # Empty slices in a bin without values, in one with values, and at the end
            for i in (0, 200, 1000):
                result = binned_array[i:i]
                assert result.shape == (0,)
                assert result.dtype == typecode


@pytest.mark.parametrize("typecode", ["f", "d"])
def test_slice_with_unset_bins(typecode: str) -> None:
    # Only the second of the 8 bins has values
    source = full(1000, 0.1, typecode)
    source[200] = 1.0
    target = BinnedArray(128, 0.1, len(source), typecode=typecode)
    target[200] = 1.0
    # Within an unset bin, across unset bins, and across set and unset bins
    for start, end in ((10, 20), (300, 700), (100, 300), (0, 1000)):
        result = target[start:end]
        assert result.dtype == typecode
        assert array_equal(result, source[start:end])


def test_file(tmp_path: Path, source_target: tuple[ndarray, BinnedArray]) -> None:
    source, target = source_target
    path = tmp_path / "binned_array"
    # With a file (zlib)
    with path.open("wb") as f:
        target.to_file(f)
    target2 = FileBinnedArray(path.open("rb"))
    for i in range(len(source)):
        assert source[i] == target2[i], f"No match, index: {i}, source: {source[i]}, target: {target2[i]}"
    # Verify with slices
    target2 = FileBinnedArray(path.open("rb"))
    for _ in range(10):
        a = int(rng.random() * len(source))
        b = int(rng.random() * len(source))
        if b < a:
            a, b = b, a
        assert allclose(source[a:b], target[a:b]), "No match, index: {}:{}, source: {}, target: {}".format(
            a,
            b,
            ",".join(map(str, source[a : a + 10])),
            ",".join(map(str, target2[a : a + 10])),
        )


def test_file_lzo(tmp_path: Path, source_target: tuple[ndarray, BinnedArray]) -> None:
    source, target = source_target
    path = tmp_path / "binned_array"
    # With a file (lzo)
    with path.open("wb") as f:
        target.to_file(f, comp_type="lzo")
    target3 = FileBinnedArray(path.open("rb"))
    # Verify
    for i in range(len(source)):
        assert source[i] == target3[i], f"No match, index: {i}, source: {source[i]}, target: {target3[i]}"
    # Verify with slices
    target3 = FileBinnedArray(path.open("rb"))
    for _ in range(10):
        a = int(rng.random() * len(source))
        b = int(rng.random() * len(source))
        if b < a:
            a, b = b, a
        assert allclose(source[a:b], target3[a:b]), "No match, index: {}:{}, source: {}, target: {}".format(
            a,
            b,
            ",".join(map(str, source[a : a + 10])),
            ",".join(map(str, target3[a : a + 10])),
        )


def test_binned_array_writer(tmp_path: Path, source_target: tuple[ndarray, BinnedArray]) -> None:
    source, target = source_target
    path = tmp_path / "binned_array"
    # Test with ba writer
    with path.open("wb") as f:
        w = BinnedArrayWriter(f, 128, comp_type="lzo")
        for val in source:
            w.write(val)
        w.finish()
    # Verify
    target4 = FileBinnedArray(path.open("rb"))
    for i in range(len(source)):
        assert allclose(source[i], target4[i]), f"No match, index: {i}, source: {source[i]}, target: {target4[i]}"
