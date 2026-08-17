//! Benchmarking and the PePR figure of merit (PLAN 2.7, PLAN_MATH §6).
//!
//! `PePR = accuracy / (latency_s · mem_GB · energy_Ws)` with
//! `energy_Ws = tdp_watts · latency_s` (modeled, not measured; default TDP
//! 65 W). Latency is the median of `runs` timed executions after `warmup`
//! un-timed runs; `peak_tensor_bytes` is the total tensor footprint
//! (`Σ numel · bytes_per_elem`, an upper bound of the working set, not a true
//! peak). `accuracy` is a fraction in [0,1] — when an `accuracy_delta` (max
//! per-element |Δ| vs the baseline graph) is provided it is modeled as
//! `accuracy = 1 − delta`, clamped.

use super::backend::Backend;
use super::executor::Executor;
use super::graph::Graph;
use anyhow::Result;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct BenchResult {
    pub phase: String,
    pub backend: String,
    /// Median latency over the timed runs, in milliseconds.
    pub latency_ms: f64,
    /// Σ numel · bytes_per_elem over all tensors.
    pub peak_tensor_bytes: u64,
    /// Max per-element |Δ| of the final output vs the baseline graph, if any.
    pub accuracy_delta: Option<f64>,
    /// accuracy / (latency_s · mem_GB · energy_Ws); see module docs.
    pub pepr: f64,
}

#[derive(Debug, Clone)]
pub struct Benchmark {
    pub warmup: u32,
    pub runs: u32,
    pub tdp_watts: f64,
}

impl Default for Benchmark {
    fn default() -> Self {
        Benchmark {
            warmup: 1,
            runs: 20,
            tdp_watts: 65.0,
        }
    }
}

/// Median of a sorted sample (odd → middle; even → f64 mean of the two
/// middles, avoiding double rounding).
pub fn median(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty(), "median of an empty sample");
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("latency samples must be finite"));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

impl Benchmark {
    pub fn new(warmup: u32, runs: u32, tdp_watts: f64) -> Self {
        Benchmark {
            warmup,
            runs,
            tdp_watts,
        }
    }

    pub fn run<B: Backend>(
        &self,
        graph: &mut Graph,
        backend: &mut B,
        phase: &str,
        accuracy_delta: Option<f64>,
    ) -> Result<BenchResult> {
        for _ in 0..self.warmup {
            let mut exec = Executor::new(graph, &mut *backend);
            exec.prepare()?;
            exec.run()?;
        }
        let mut samples = Vec::with_capacity(self.runs as usize);
        for _ in 0..self.runs {
            let mut exec = Executor::new(graph, &mut *backend);
            let start = std::time::Instant::now();
            exec.run()?;
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let latency_ms = median(&samples);

        let peak_tensor_bytes: u64 = graph
            .tensors()
            .iter()
            .map(|t| t.numel().max(0) as u64 * t.dtype().size() as u64)
            .sum();

        let accuracy = accuracy_delta
            .map(|d| (1.0 - d).clamp(0.0, 1.0))
            .unwrap_or(1.0);
        let latency_s = latency_ms / 1000.0;
        let mem_gb = peak_tensor_bytes as f64 / 1e9;
        let energy_ws = self.tdp_watts * latency_s;
        let pepr = accuracy / (latency_s * mem_gb * energy_ws);

        Ok(BenchResult {
            phase: phase.to_string(),
            backend: backend.name().to_string(),
            latency_ms,
            peak_tensor_bytes,
            accuracy_delta,
            pepr,
        })
    }
}
