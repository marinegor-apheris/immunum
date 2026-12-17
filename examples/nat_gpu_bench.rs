//! The single-pass model's batched forward pass on CPU (Burn's flex backend) and on a GPU
//! (Burn's CUDA backend, `--features cuda`). Reads one sequence per line from the file given.
//!
//! ```sh
//! cargo run --release --features cuda --example nat_gpu_bench -- sequences.txt [batch] [cpu-limit]
//! ```

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a file with one sequence per line");
    let batch: usize = args
        .next()
        .map_or(64, |value| value.parse().expect("batch size"));
    let cpu_limit: usize = args
        .next()
        .map_or(usize::MAX, |value| value.parse().expect("cpu limit"));
    let sequences: Vec<String> = std::fs::read_to_string(path)
        .expect("readable file")
        .lines()
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
        .collect();
    let report = |name: &str, seconds: f64, count: usize| {
        println!(
            "{name}: {count} sequences, batch {batch}: {seconds:.3} s, {:.0} sequences/s, {:.2} ms/sequence",
            count as f64 / seconds,
            seconds * 1000.0 / count as f64
        );
    };
    let cpu_count = sequences.len().min(cpu_limit);
    report(
        "cpu (flex, one thread)",
        immunum::nat_forward_seconds(&sequences[..cpu_count], batch, 2, false),
        cpu_count,
    );
    let (seconds, numbered) =
        immunum::nat_end_to_end_seconds(&sequences[..cpu_count], batch, 2, false);
    report(
        "cpu end to end (forward + Viterbi + post-processing)",
        seconds,
        cpu_count,
    );
    println!("  numbered {numbered} of {cpu_count}");
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "rocm",
        feature = "vulkan"
    ))]
    {
        let (seconds, numbered) = immunum::nat_end_to_end_seconds(&sequences, batch, 3, true);
        report(
            "cuda end to end (forward + Viterbi + post-processing)",
            seconds,
            sequences.len(),
        );
        println!("  numbered {numbered} of {}", sequences.len());
    }
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "rocm",
        feature = "vulkan"
    ))]
    report(
        "cuda",
        immunum::nat_forward_seconds(&sequences, batch, 3, true),
        sequences.len(),
    );
}
