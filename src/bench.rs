// Author: Hasan  Login: xhasanm00
// Project: GAL - Parallelization / Graph Isomorphism (FIT VUT)

//! Benchmark mode: `cargo run --release -- bench <dir> [repeats] > bench.csv`
//!
//! Reads `<dir>/pairs.csv` (columns `pair,expected`) and the graph files
//! `<dir>/<pair>_A.txt` and `<dir>/<pair>_B.txt`, times the CPU and GPU
//! solvers on every pair, and prints one CSV row per run on stdout.
//! Progress messages go to stderr, so redirecting stdout gives a clean CSV.

use std::time::Instant;

use crate::{
    gpu,
    graph::{Graph, read_graph_file},
    isomorphism,
};

type Solver = fn(&Graph, &Graph) -> bool;

fn cpu_solver(a: &Graph, b: &Graph) -> bool {
    isomorphism::find_isomorphism(a, b).is_some()
}

fn gpu_solver(a: &Graph, b: &Graph) -> bool {
    // The GPU entry point asserts equal vertex counts; the CPU one just answers "no".
    a.num_vertices == b.num_vertices && gpu::find_isomorphism(a, b).is_some()
}

pub fn run(dir: &str, repeats: usize) -> Result<(), Box<dyn std::error::Error>> {
    let list = std::fs::read_to_string(format!("{dir}/pairs.csv"))?;

    let mut pairs = Vec::new();
    for line in list.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let (name, expected) = line.split_once(',').ok_or("bad line in pairs.csv")?;
        let a = read_graph_file(format!("{dir}/{name}_A.txt"), false)?;
        let b = read_graph_file(format!("{dir}/{name}_B.txt"), false)?;
        pairs.push((name.to_string(), expected.trim().to_string(), a, b));
    }

    let solvers: [(&str, Solver); 2] = [("cpu", cpu_solver), ("gpu", gpu_solver)];

    // Warm-up: the first GPU call also pays for device and kernel setup, so
    // run every solver once on the first pair and discard the timing.
    if let Some((_, _, a, b)) = pairs.first() {
        for (_, solve) in &solvers {
            solve(a, b);
        }
    }

    println!("pair,n,arcs,expected,algo,repeat,result,correct,time_ms");
    for (name, expected, a, b) in &pairs {
        eprintln!("benchmarking {name} ({repeats} runs per solver)");
        for (algo, solve) in &solvers {
            for repeat in 1..=repeats {
                let start = Instant::now();
                let isomorphic = solve(a, b);
                let time_ms = start.elapsed().as_secs_f64() * 1000.0;

                let result = if isomorphic { "isomorphic" } else { "not isomorphic" };
                println!(
                    "{name},{},{},{expected},{algo},{repeat},{result},{},{time_ms:.4}",
                    a.num_vertices,
                    a.num_edges(),
                    result == expected,
                );
            }
        }
    }
    Ok(())
}