//! Host-side caller code for the GPU 1-WL pipeline.
//!
//! The candidate matrix is still built on the GPU, but Ullman's control-heavy
//! backtracking search runs on the CPU with the matrix held in ordinary memory.
//! Keeping the search in-process avoids the per-step kernel launches and
//! device-to-host readbacks that made the previous GPU solver slow.

mod weisfeiler_lehman;

use crate::{
    gpu::weisfeiler_lehman::same_histogram,
    graph::Graph,
    isomorphism::{Mapping, check_degree, ullman},
};
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::sync::OnceLock;

use weisfeiler_lehman::{build_candidate_matrix_kernel, refine_fixpoint_kernel};

/// Color type used by both the CPU and GPU implementations.
pub type Color = u32;

const CUBE_DIM: u32 = 256;

/// GPU friendly CSR buffers for one graph.
struct GpuGraph {
    out_offsets: Handle,
    out_offsets_len: usize,
    out_cols: Handle,
    out_cols_len: usize,
    in_offsets: Handle,
    in_offsets_len: usize,
    in_cols: Handle,
    in_cols_len: usize,
}

/// Finds an isomorphism using GPU 1-WL and CPU Ullman search.
pub fn find_isomorphism(graph_a: &Graph, graph_b: &Graph) -> Option<Mapping> {
    assert_eq!(
        graph_a.num_vertices, graph_b.num_vertices,
        "1-WL refinement requires graphs with the same vertex count"
    );

    if graph_a.num_vertices == 0 {
        return Some(Mapping::new(Vec::new()));
    }

    if graph_a.num_vertices != graph_b.num_vertices || graph_a.num_edges() != graph_b.num_edges() {
        return None;
    }

    let graph_a_t = graph_a.transpose();
    let graph_b_t = graph_b.transpose();

    if !check_degree(graph_a, graph_b, &graph_a_t, &graph_b_t) {
        return None;
    }

    let client = cached_client();

    let (colors_a, colors_b) = refine_colors(&client, graph_a, graph_b, &graph_a_t, &graph_b_t)?;

    let matrix_handle = build_candidate_matrix_handle(&client, &colors_a, &colors_b);
    let n = graph_a.num_vertices as usize;
    let words_per_row = words_per_row(n);
    let matrix = read_u32_buffer(&client, &matrix_handle);

    ullman::find_isomorphism(
        graph_a,
        graph_b,
        &graph_a_t,
        &graph_b_t,
        &matrix,
        words_per_row,
    )
}

/// Refines colors using an existing client.
fn refine_colors(
    client: &Client,
    graph_a: &Graph,
    graph_b: &Graph,
    graph_a_t: &Graph,
    graph_b_t: &Graph,
) -> Option<(Vec<Color>, Vec<Color>)> {
    assert_eq!(
        graph_a.num_vertices, graph_b.num_vertices,
        "1-WL refinement requires graphs with the same vertex count"
    );

    let n = graph_a.num_vertices as usize;

    if n == 0 {
        return Some((Vec::new(), Vec::new()));
    }

    let buffers_a = upload_graph(client, graph_a, graph_a_t);
    let buffers_b = upload_graph(client, graph_b, graph_b_t);

    let current_a = create_u32_buffer(client, &vec![0u32; n]);
    let current_b = create_u32_buffer(client, &vec![0u32; n]);
    let next_a = create_u32_buffer(client, &vec![0u32; n]);
    let next_b = create_u32_buffer(client, &vec![0u32; n]);
    let changed = create_u32_buffer(client, &[0u32]);

    refine_fixpoint_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(256),
        buffer_arg(&buffers_a.out_offsets, buffers_a.out_offsets_len),
        buffer_arg(&buffers_a.out_cols, buffers_a.out_cols_len),
        buffer_arg(&buffers_a.in_offsets, buffers_a.in_offsets_len),
        buffer_arg(&buffers_a.in_cols, buffers_a.in_cols_len),
        buffer_arg(&buffers_b.out_offsets, buffers_b.out_offsets_len),
        buffer_arg(&buffers_b.out_cols, buffers_b.out_cols_len),
        buffer_arg(&buffers_b.in_offsets, buffers_b.in_offsets_len),
        buffer_arg(&buffers_b.in_cols, buffers_b.in_cols_len),
        buffer_arg(&current_a, n),
        buffer_arg(&current_b, n),
        buffer_arg(&next_a, n),
        buffer_arg(&next_b, n),
        buffer_arg(&changed, 1),
        n,
        n,
    );

    let colors_a = read_u32_buffer(client, &current_a);
    let colors_b = read_u32_buffer(client, &current_b);

    if !same_histogram(&colors_a, &colors_b) {
        return None;
    }

    return Some((colors_a, colors_b));
}

/// Builds the candidate matrix using an existing client.
fn build_candidate_matrix_handle(
    client: &Client,
    colors_a: &[Color],
    colors_b: &[Color],
) -> Handle {
    assert_eq!(
        colors_a.len(),
        colors_b.len(),
        "candidate matrix requires equal color-vector lengths"
    );

    let n = colors_a.len();

    if n == 0 {
        return create_u32_buffer(client, &[]);
    }

    let words_per_row = words_per_row(n);
    let matrix_len = n * words_per_row;

    let colors_a_handle = create_u32_buffer(client, colors_a);
    let colors_b_handle = create_u32_buffer(client, colors_b);
    let matrix_handle = create_u32_buffer(client, &vec![0u32; matrix_len]);

    build_candidate_matrix_kernel::launch(
        client,
        launch_count(n),
        launch_dim(),
        buffer_arg(&colors_a_handle, n),
        buffer_arg(&colors_b_handle, n),
        buffer_arg(&matrix_handle, matrix_len),
        n,
        words_per_row,
    );

    matrix_handle
}

/// Uploads the original and transposed CSR buffers of one graph.
fn upload_graph(client: &Client, graph: &Graph, graph_t: &Graph) -> GpuGraph {
    GpuGraph {
        out_offsets: create_u32_buffer(client, &graph.row_offsets),
        out_offsets_len: graph.row_offsets.len(),
        out_cols: create_u32_buffer(client, &graph.col_indices),
        out_cols_len: graph.col_indices.len(),
        in_offsets: create_u32_buffer(client, &graph_t.row_offsets),
        in_offsets_len: graph_t.row_offsets.len(),
        in_cols: create_u32_buffer(client, &graph_t.col_indices),
        in_cols_len: graph_t.col_indices.len(),
    }
}

/// Number of `u32` words in one bit-matrix row.
fn words_per_row(n: usize) -> usize {
    n.div_ceil(u32::BITS as usize)
}

/// Creates a GPU buffer initialized with `data`.
fn create_u32_buffer(client: &Client, data: &[u32]) -> Handle {
    client.create_from_slice(u32::as_bytes(data))
}

/// Creates a `BufferArg` with the length measured in `u32` elements.
fn buffer_arg(handle: &Handle, len: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

/// Number of cubes needed to cover `work_items` threads.
fn launch_count(work_items: usize) -> CubeCount {
    let cubes = work_items.div_ceil(CUBE_DIM as usize) as u32;
    CubeCount::Static(cubes, 1, 1)
}

fn launch_dim() -> CubeDim {
    CubeDim::new_1d(CUBE_DIM)
}

/// Reads a GPU buffer back into a `Vec<u32>`.
fn read_u32_buffer(client: &Client, handle: &Handle) -> Vec<u32> {
    let bytes = client
        .read_one(handle.clone())
        .expect("GPU buffer read failed");
    u32::from_bytes(&bytes).to_vec()
}

fn cached_client() -> Client {
    static CLIENT: OnceLock<Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| cubecl::Device::default().client())
        .clone()
}
