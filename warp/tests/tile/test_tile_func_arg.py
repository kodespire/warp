# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for passing tiles of various storage types to @wp.func."""

import unittest
from typing import Any
from unittest import mock

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

BLOCK_DIM = 64
TILE_M = 4
TILE_N = 4


# ---- Helper functions used by tests ----


@wp.func
def scale_tile(t: wp.tile[float, TILE_M, TILE_N]):
    """Multiply every element of a tile by 2."""
    return t * 2.0


@wp.func
def pass_through_tile(t: wp.tile[float, TILE_M, TILE_N]):
    """Return a tile unchanged (tests direct return of parameter)."""
    return t


@wp.func
def add_tiles(
    a: wp.tile[float, TILE_M, TILE_N],
    b: wp.tile[float, TILE_M, TILE_N],
):
    """Add two tiles element-wise."""
    return a + b


@wp.func
def scale_then_pass_through(t: wp.tile[float, TILE_M, TILE_N]):
    """Chain two @wp.func calls: scale then pass through."""
    s = scale_tile(t)
    return pass_through_tile(s)


@wp.func
def inplace_add_func(
    a: wp.tile[float, TILE_M, TILE_N],
    b: wp.tile[float, TILE_M, TILE_N],
):
    """Modify a in place (a += b) and return a."""
    a += b
    return a


@wp.func
def modify_tile_no_return(t: wp.tile[float, TILE_M, TILE_N]):
    """Write into a tile in place without returning it. Used for both register and shared tiles."""
    t += wp.tile_ones(dtype=float, shape=(TILE_M, TILE_N), storage="register") * 5.0


# ---- Forward tests ----


def test_shared_tile_func_arg(test, device):
    """Pass a shared tile into a @wp.func, get a scaled copy back."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_tile(t)
        wp.tile_store(out, r)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 6.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_register_tile_func_arg(test, device):
    """Pass a register tile into a @wp.func, get a scaled copy back."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = scale_tile(t)
        wp.tile_store(out, r)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 5.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 10.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_pass_through_shared_tile(test, device):
    """Return a shared tile directly from a @wp.func (tests cross-storage assignment)."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = pass_through_tile(t)
        wp.tile_store(out, r)

    inp_data = np.arange(TILE_M * TILE_N, dtype=np.float32).reshape(TILE_M, TILE_N)
    inp = wp.array(inp_data, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_array_equal(out.numpy(), inp_data)


def test_mixed_storage_func_args(test, device):
    """Pass one shared tile and one register tile to the same @wp.func."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(
        input_a: wp.array2d[float],
        input_b: wp.array2d[float],
        out: wp.array2d[float],
    ):
        i = wp.tid()
        a = wp.tile_load(input_a, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        b = wp.tile_load(input_b, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = add_tiles(a, b)
        wp.tile_store(out, r)

    inp_a = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 2.0, device=device)
    inp_b = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp_a, inp_b, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 5.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_nested_func_calls(test, device):
    """Chain two @wp.func calls with tile args (tests template propagation)."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_then_pass_through(t)
        wp.tile_store(out, r)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 4.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 8.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_shared_tile_inplace_no_return(test, device):
    """Modify a shared tile inside a @wp.func without returning it.

    The caller should see the mutation because shared tiles live in shared memory.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        modify_tile_no_return(t)
        wp.tile_store(out, t)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 8.0  # 3.0 + 5.0
    np.testing.assert_array_equal(out.numpy(), expected)


def test_register_tile_inplace_no_return(test, device):
    """Modify a register tile inside a @wp.func without returning it.

    Register tiles are now passed by reference (previously by value), so the
    caller should see the in-place mutation.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        modify_tile_no_return(t)
        wp.tile_store(out, t)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    expected = np.ones((TILE_M, TILE_N), dtype=np.float32) * 8.0  # 3.0 + 5.0
    np.testing.assert_array_equal(out.numpy(), expected)


# ---- Gradient tests ----


def test_nested_func_calls_grad(test, device):
    """Test gradient propagation through chained tile functions.

    f(x) = sum(2*x), df/dx = 2.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(input: wp.array2d[float], loss: wp.array1d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_then_pass_through(t)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp = wp.array(np.full((TILE_M, TILE_N), 4.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    np.testing.assert_allclose(inp.grad.numpy(), np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), rtol=1e-5)


def test_shared_tile_func_grad(test, device):
    """Test gradient propagation through a function with a shared tile argument.

    f(x) = sum(2*x), df/dx = 2.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(input: wp.array2d[float], loss: wp.array1d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = scale_tile(t)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    np.testing.assert_allclose(inp.grad.numpy(), np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), rtol=1e-5)


def test_register_tile_func_grad(test, device):
    """Test gradient propagation through a function with a register tile argument.

    f(x) = sum(2*x), df/dx = 2.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(input: wp.array2d[float], loss: wp.array1d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = scale_tile(t)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    np.testing.assert_allclose(inp.grad.numpy(), np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), rtol=1e-5)


def test_mixed_storage_func_grad(test, device):
    """Test gradient propagation through mixed tile storage.

    f(a, b) = sum(a + b), df/da = df/db = 1.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(
        input_a: wp.array2d[float],
        input_b: wp.array2d[float],
        loss: wp.array1d[float],
    ):
        i = wp.tid()
        a = wp.tile_load(input_a, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        b = wp.tile_load(input_b, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        r = add_tiles(a, b)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp_a = wp.array(np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), device=device, requires_grad=True)
    inp_b = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp_a, inp_b, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    expected_grad = np.ones((TILE_M, TILE_N), dtype=np.float32)
    np.testing.assert_allclose(inp_a.grad.numpy(), expected_grad, rtol=1e-5)
    np.testing.assert_allclose(inp_b.grad.numpy(), expected_grad, rtol=1e-5)


def test_inplace_modify_func_grad(test, device):
    """Test gradient propagation through an in-place tile update.

    f(a, b) = sum(a + b) computed via a += b; return a.
    df/da = df/db = 1.0 for every element.
    """

    @wp.kernel(module="unique")
    def compute(
        input_a: wp.array2d[float],
        input_b: wp.array2d[float],
        loss: wp.array1d[float],
    ):
        i = wp.tid()
        a = wp.tile_load(input_a, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        b = wp.tile_load(input_b, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        r = inplace_add_func(a, b)
        s = wp.tile_sum(r)
        wp.tile_store(loss, s)

    inp_a = wp.array(np.full((TILE_M, TILE_N), 2.0, dtype=np.float32), device=device, requires_grad=True)
    inp_b = wp.array(np.full((TILE_M, TILE_N), 3.0, dtype=np.float32), device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[inp_a, inp_b, loss], block_dim=BLOCK_DIM, device=device)

    tape.backward(loss=loss)
    expected_grad = np.ones((TILE_M, TILE_N), dtype=np.float32)
    np.testing.assert_allclose(inp_a.grad.numpy(), expected_grad, rtol=1e-5)
    np.testing.assert_allclose(inp_b.grad.numpy(), expected_grad, rtol=1e-5)


# ---- @wp.func_native tests ----


def test_native_func_shared_tile(test, device):
    """Pass a shared tile to a @wp.func_native and read from it."""

    snippet = """
    // Extract element [0,0] of the tile and write to out[0]
    auto val = tile_extract(t, 0, 0);
    if (threadIdx.x == 0) {
        out[0] = val;
    }
    """

    @wp.func_native(snippet)
    def read_tile_native(t: wp.tile[float, TILE_M, TILE_N], out: wp.array[float]): ...

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        read_tile_native(t, out)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 7.0, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy()[0], 7.0)


def test_native_func_register_tile(test, device):
    """Pass a register tile to a @wp.func_native and read from it."""

    snippet = """
    auto val = tile_extract(t, 0, 0);
    if (threadIdx.x == 0) {
        out[0] = val;
    }
    """

    @wp.func_native(snippet)
    def read_tile_native(t: wp.tile[float, TILE_M, TILE_N], out: wp.array[float]): ...

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="register")
        read_tile_native(t, out)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 3.0, device=device)
    out = wp.zeros(1, dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    np.testing.assert_allclose(out.numpy()[0], 3.0)


def test_native_func_inplace_modify_tile(test, device):
    """Modify a shared tile in-place inside a @wp.func_native via reference."""

    snippet = """
    // Add 10.0 to element [0,0] of the tile via shared memory pointer
    auto& data = t.data;
    if (threadIdx.x == 0) {
        data.ptr[0] += wp::float32(10.0);
    }
    __syncthreads();
    """

    @wp.func_native(snippet)
    def modify_tile_native(t: wp.tile[float, TILE_M, TILE_N]): ...

    @wp.kernel(enable_backward=False, module="unique")
    def compute(input: wp.array2d[float], out: wp.array2d[float]):
        i = wp.tid()
        t = wp.tile_load(input, shape=(TILE_M, TILE_N), offset=(0, 0), storage="shared")
        modify_tile_native(t)
        wp.tile_store(out, t)

    inp = wp.array(np.ones((TILE_M, TILE_N), dtype=np.float32) * 5.0, device=device)
    out = wp.zeros((TILE_M, TILE_N), dtype=float, device=device)

    wp.launch_tiled(compute, dim=[1], inputs=[inp, out], block_dim=BLOCK_DIM, device=device)

    result = out.numpy()
    test.assertAlmostEqual(result[0, 0], 15.0)  # 5.0 + 10.0
    test.assertAlmostEqual(result[0, 1], 5.0)  # unchanged


# ---- Generic tile @wp.func tests (GH-2580) ----


@wp.func
def generic_doubled(t: Any):
    return t + t


@wp.func
def generic_inplace_double(t: Any):
    t += t


@wp.func
def generic_tile_sum_scalar(t: Any):
    return wp.tile_sum(t)[0]


@wp.func
def generic_lane_value(t: Any):
    return wp.untile(t)


@wp.func
def generic_inner_add(t: Any):
    return t + t


@wp.func
def generic_outer_scale(t: Any):
    return generic_inner_add(t) * 3.0


@wp.func
def generic_transpose(t: Any):
    return wp.tile_transpose(t)


@wp.func
def generic_subview(t: Any):
    return wp.tile_view(t, offset=(0, 0), shape=(2, 2))


@wp.func
def generic_tile_float(t: wp.tile[float]):
    return t * 2.0


@wp.func
def generic_tile_any_dtype(t: wp.tile[Any]):
    return t + t


@wp.func
def generic_tile_fixed_shape(t: wp.tile[Any, 4]):
    return t + t


def test_generic_tile_different_shapes(test, device):
    """Instantiate a generic @wp.func separately for tiles of different shapes and dtypes."""

    @wp.kernel(module="unique")
    def compute(
        in24: wp.array2d[float],
        in42: wp.array2d[float],
        in_flat24: wp.array[float],
        out4: wp.array[float],
        out8: wp.array[float],
        out24: wp.array2d[float],
        out42: wp.array2d[float],
        out_flat24: wp.array[float],
        out_sums: wp.array[float],
        out_void_f32: wp.array[wp.float32],
        out_void_f64: wp.array[wp.float64],
    ):
        a = wp.tile_ones(dtype=float, shape=4)
        b = wp.tile_ones(dtype=float, shape=8)
        wp.tile_store(out4, generic_doubled(a))
        wp.tile_store(out8, generic_doubled(b))

        # Same element count with different shapes, plus (2, 4) vs (24,) signature collision check
        t24 = wp.tile_load(in24, shape=(2, 4))
        t42 = wp.tile_load(in42, shape=(4, 2))
        t_flat24 = wp.tile_load(in_flat24, shape=24)
        wp.tile_store(out24, generic_doubled(t24))
        wp.tile_store(out42, generic_doubled(t42))
        wp.tile_store(out_flat24, generic_doubled(t_flat24))

        # Scalar-returning reduction across two shapes in one kernel
        out_sums[0] = generic_tile_sum_scalar(a)
        out_sums[1] = generic_tile_sum_scalar(b)

        # Void-returning generic function across different dtypes and shapes
        v32 = wp.tile_ones(dtype=wp.float32, shape=4)
        v64 = wp.tile_ones(dtype=wp.float64, shape=8)
        generic_inplace_double(v32)
        generic_inplace_double(v64)
        wp.tile_store(out_void_f32, v32)
        wp.tile_store(out_void_f64, v64)

    np24 = np.arange(8, dtype=np.float32).reshape(2, 4)
    np42 = np.arange(8, dtype=np.float32).reshape(4, 2)
    np_flat24 = np.arange(24, dtype=np.float32)

    in24 = wp.array(np24, device=device)
    in42 = wp.array(np42, device=device)
    in_flat24 = wp.array(np_flat24, device=device)
    out4 = wp.zeros(8, dtype=float, device=device)
    out8 = wp.zeros(8, dtype=float, device=device)
    out24 = wp.zeros((2, 4), dtype=float, device=device)
    out42 = wp.zeros((4, 2), dtype=float, device=device)
    out_flat24 = wp.zeros(24, dtype=float, device=device)
    out_sums = wp.zeros(2, dtype=float, device=device)
    out_void_f32 = wp.zeros(4, dtype=wp.float32, device=device)
    out_void_f64 = wp.zeros(8, dtype=wp.float64, device=device)

    wp.launch_tiled(
        compute,
        dim=[1],
        inputs=[in24, in42, in_flat24],
        outputs=[out4, out8, out24, out42, out_flat24, out_sums, out_void_f32, out_void_f64],
        block_dim=1,
        device=device,
    )

    np.testing.assert_array_equal(out4.numpy(), np.array([2, 2, 2, 2, 0, 0, 0, 0], dtype=np.float32))
    np.testing.assert_array_equal(out8.numpy(), np.full(8, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out24.numpy(), 2.0 * np24)
    np.testing.assert_array_equal(out42.numpy(), 2.0 * np42)
    np.testing.assert_array_equal(out_flat24.numpy(), 2.0 * np_flat24)
    np.testing.assert_array_equal(out_sums.numpy(), np.array([4.0, 8.0], dtype=np.float32))
    np.testing.assert_array_equal(out_void_f32.numpy(), np.full(4, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out_void_f64.numpy(), np.full(8, 2.0, dtype=np.float64))


def test_generic_tile_untile_multiple_block_dims(test, device):
    """Instantiate a generic @wp.func calling wp.untile() across multiple block widths."""

    @wp.kernel(module="unique")
    def copy_lanes(out: wp.array2d[int]):
        block, lane = wp.tid()
        t = wp.tile(lane)
        out[block, lane] = generic_lane_value(t)

    with mock.patch.object(wp.config, "enable_cpu_blocks", True):
        for width in (8, 16, 8):
            out = wp.zeros((1, width), dtype=int, device=device)
            wp.launch_tiled(copy_lanes, dim=[1], outputs=[out], block_dim=width, device=device)
            np.testing.assert_array_equal(out.numpy()[0], np.arange(width, dtype=np.int32))


def test_generic_tile_nested_and_grad(test, device):
    """Differentiate nested generic @wp.func calls over two tile shapes in one kernel."""

    @wp.kernel(module="unique")
    def compute(
        in4: wp.array[float],
        in8: wp.array[float],
        out4: wp.array[float],
        out8: wp.array[float],
        loss: wp.array[float],
    ):
        a = wp.tile_load(in4, shape=4)
        b = wp.tile_load(in8, shape=8)
        ra = generic_outer_scale(a)
        rb = generic_outer_scale(b)
        wp.tile_store(out4, ra)
        wp.tile_store(out8, rb)
        loss[0] = generic_tile_sum_scalar(ra) + generic_tile_sum_scalar(rb)

    in4 = wp.array(np.arange(1, 5, dtype=np.float32), device=device, requires_grad=True)
    in8 = wp.array(np.arange(1, 9, dtype=np.float32), device=device, requires_grad=True)
    out4 = wp.zeros(4, dtype=float, device=device, requires_grad=True)
    out8 = wp.zeros(8, dtype=float, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch_tiled(compute, dim=[1], inputs=[in4, in8], outputs=[out4, out8, loss], block_dim=1, device=device)

    np.testing.assert_allclose(out4.numpy(), 6.0 * np.arange(1, 5, dtype=np.float32), rtol=1e-5)
    np.testing.assert_allclose(out8.numpy(), 6.0 * np.arange(1, 9, dtype=np.float32), rtol=1e-5)

    tape.backward(loss=loss)
    np.testing.assert_allclose(in4.grad.numpy(), np.full(4, 6.0, dtype=np.float32), rtol=1e-5)
    np.testing.assert_allclose(in8.grad.numpy(), np.full(8, 6.0, dtype=np.float32), rtol=1e-5)


def test_generic_tile_layout_strides_storage(test, device):
    """Specialize generic tile functions across layout, strides, ownership, and storage promotion."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(
        inp4: wp.array2d[float],
        inp6: wp.array2d[float],
        out_t1: wp.array2d[float],
        out_t2: wp.array2d[float],
        out_r1: wp.array2d[float],
        out_r2: wp.array2d[float],
        out_v1: wp.array2d[float],
        out_v2: wp.array2d[float],
    ):
        a = wp.tile_load(inp4, shape=(4, 4), storage="shared")
        t1 = generic_transpose(a)
        t2 = generic_transpose(t1)
        wp.tile_store(out_t1, t1)
        wp.tile_store(out_t2, t2)

        # Two register tiles promoted to shared storage inside the generic helper
        r1 = wp.tile_load(inp4, shape=(4, 4))
        r2 = wp.tile_load(inp4, shape=(4, 4))
        wp.tile_store(out_r1, generic_transpose(r1))
        wp.tile_store(out_r2, generic_transpose(r2))

        # Same (4, 4) shape with different strides: (6, 1) view vs (4, 1) dense
        big = wp.tile_load(inp6, shape=(6, 6), storage="shared")
        v_strided = wp.tile_view(big, offset=(0, 0), shape=(4, 4))
        t_dense = wp.tile_load(inp4, shape=(4, 4), storage="shared")
        wp.tile_store(out_v1, generic_subview(v_strided))
        wp.tile_store(out_v2, generic_subview(t_dense))

    np4 = np.arange(16, dtype=np.float32).reshape(4, 4)
    np6 = (np.arange(36, dtype=np.float32) + 100.0).reshape(6, 6)
    inp4 = wp.array(np4, device=device)
    inp6 = wp.array(np6, device=device)
    out_t1 = wp.zeros((4, 4), dtype=float, device=device)
    out_t2 = wp.zeros((4, 4), dtype=float, device=device)
    out_r1 = wp.zeros((4, 4), dtype=float, device=device)
    out_r2 = wp.zeros((4, 4), dtype=float, device=device)
    out_v1 = wp.zeros((2, 2), dtype=float, device=device)
    out_v2 = wp.zeros((2, 2), dtype=float, device=device)

    wp.launch_tiled(
        compute,
        dim=[1],
        inputs=[inp4, inp6],
        outputs=[out_t1, out_t2, out_r1, out_r2, out_v1, out_v2],
        block_dim=BLOCK_DIM,
        device=device,
    )

    np.testing.assert_array_equal(out_t1.numpy(), np4.T)
    np.testing.assert_array_equal(out_t2.numpy(), np4)
    np.testing.assert_array_equal(out_r1.numpy(), np4.T)
    np.testing.assert_array_equal(out_r2.numpy(), np4.T)
    np.testing.assert_array_equal(out_v1.numpy(), np6[:2, :2])
    np.testing.assert_array_equal(out_v2.numpy(), np4[:2, :2])


def test_generic_tile_subscript_annotations(test, device):
    """Specialize generic wp.tile[...] annotations across shapes and dtypes."""

    @wp.kernel(enable_backward=False, module="unique")
    def compute(
        out_f4: wp.array[float],
        out_f8: wp.array[float],
        out_d8: wp.array[wp.float64],
        out_s4_f: wp.array[float],
        out_s4_d: wp.array[wp.float64],
    ):
        a = wp.tile_ones(dtype=float, shape=4)
        b = wp.tile_ones(dtype=float, shape=8)
        c = wp.tile_ones(dtype=wp.float64, shape=8)
        d = wp.tile_ones(dtype=wp.float64, shape=4)
        wp.tile_store(out_f4, generic_tile_float(a))
        wp.tile_store(out_f8, generic_tile_float(b))
        wp.tile_store(out_d8, generic_tile_any_dtype(c))
        wp.tile_store(out_s4_f, generic_tile_fixed_shape(a))
        wp.tile_store(out_s4_d, generic_tile_fixed_shape(d))

    out_f4 = wp.zeros(4, dtype=float, device=device)
    out_f8 = wp.zeros(8, dtype=float, device=device)
    out_d8 = wp.zeros(8, dtype=wp.float64, device=device)
    out_s4_f = wp.zeros(4, dtype=float, device=device)
    out_s4_d = wp.zeros(4, dtype=wp.float64, device=device)

    wp.launch_tiled(
        compute,
        dim=[1],
        outputs=[out_f4, out_f8, out_d8, out_s4_f, out_s4_d],
        block_dim=1,
        device=device,
    )

    np.testing.assert_array_equal(out_f4.numpy(), np.full(4, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out_f8.numpy(), np.full(8, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out_d8.numpy(), np.full(8, 2.0, dtype=np.float64))
    np.testing.assert_array_equal(out_s4_f.numpy(), np.full(4, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(out_s4_d.numpy(), np.full(4, 2.0, dtype=np.float64))

    @wp.kernel(enable_backward=False, module="unique")
    def bad_shape(out: wp.array[float]):
        b = wp.tile_ones(dtype=float, shape=8)
        wp.tile_store(out, generic_tile_fixed_shape(b))

    with test.assertRaises(wp.WarpCodegenError):
        wp.launch_tiled(bad_shape, dim=[1], outputs=[out_f8], block_dim=1, device=device)


devices = get_test_devices()


class TestTileFuncArg(unittest.TestCase):
    pass


add_function_test(TestTileFuncArg, "test_shared_tile_func_arg", test_shared_tile_func_arg, devices=devices)
add_function_test(TestTileFuncArg, "test_register_tile_func_arg", test_register_tile_func_arg, devices=devices)
add_function_test(TestTileFuncArg, "test_pass_through_shared_tile", test_pass_through_shared_tile, devices=devices)
add_function_test(TestTileFuncArg, "test_mixed_storage_func_args", test_mixed_storage_func_args, devices=devices)
add_function_test(TestTileFuncArg, "test_nested_func_calls", test_nested_func_calls, devices=devices)
add_function_test(
    TestTileFuncArg, "test_shared_tile_inplace_no_return", test_shared_tile_inplace_no_return, devices=devices
)
add_function_test(
    TestTileFuncArg, "test_register_tile_inplace_no_return", test_register_tile_inplace_no_return, devices=devices
)
add_function_test(TestTileFuncArg, "test_shared_tile_func_grad", test_shared_tile_func_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_register_tile_func_grad", test_register_tile_func_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_mixed_storage_func_grad", test_mixed_storage_func_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_nested_func_calls_grad", test_nested_func_calls_grad, devices=devices)
add_function_test(TestTileFuncArg, "test_inplace_modify_func_grad", test_inplace_modify_func_grad, devices=devices)
add_function_test(
    TestTileFuncArg, "test_native_func_shared_tile", test_native_func_shared_tile, devices=get_cuda_test_devices()
)
add_function_test(
    TestTileFuncArg, "test_native_func_register_tile", test_native_func_register_tile, devices=get_cuda_test_devices()
)
add_function_test(
    TestTileFuncArg,
    "test_native_func_inplace_modify_tile",
    test_native_func_inplace_modify_tile,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestTileFuncArg, "test_generic_tile_different_shapes", test_generic_tile_different_shapes, devices=devices
)
add_function_test(
    TestTileFuncArg,
    "test_generic_tile_untile_multiple_block_dims",
    test_generic_tile_untile_multiple_block_dims,
    devices=devices,
)
add_function_test(
    TestTileFuncArg, "test_generic_tile_nested_and_grad", test_generic_tile_nested_and_grad, devices=devices
)
add_function_test(
    TestTileFuncArg,
    "test_generic_tile_layout_strides_storage",
    test_generic_tile_layout_strides_storage,
    devices=devices,
)
add_function_test(
    TestTileFuncArg,
    "test_generic_tile_subscript_annotations",
    test_generic_tile_subscript_annotations,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
