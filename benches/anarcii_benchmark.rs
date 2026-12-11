//! The two numbering methods on the same sequences: alignment and the ANARCII model.
//!
//! ```sh
//! cargo bench --no-default-features --features anarcii --bench anarcii-benchmark
//! ```
//!
//! `number` is the latency of one call on one chain. `reads` is the throughput over the first
//! 200 sequencing reads of `fixtures/SRR_HKL_10k.fasta`, which are all short enough for the
//! model. The first call on the `anarcii` method loads the model; the warm-up of each
//! benchmark absorbs that.

use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use immunum::types::Chain;
use immunum::{read_input, Annotator, Method, Scheme};

const FASTA: &str = "fixtures/SRR_HKL_10k.fasta";

/// How many reads the throughput benchmark numbers in one iteration
const READS: usize = 200;

// One chain of each type, as fixtures/anarcii_golden.jsonl holds them
const CHAINS: [(&str, &str); 3] = [
    (
        "heavy",
        "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS",
    ),
    (
        "kappa",
        "DIVMTQSPDSLAVSLGERATINCKSSQSVLYSSNSKNYLAWYQDKPGQPPKLLIYWASTRESGVPDRFSGSGSGTDFTLTISSLQAEDVAVYYCQQYYSTPYSFGQGTKLEIK",
    ),
    (
        "lambda",
        "QSVLTQPPSVSEAPRQTVTISCSGNSFNIGRYPVNWYQQLPGKAPKLLIYYNNLRFSGVSDRFSGSKSGTSASLAIRDLLSEDEADYYCSTWDDTLKGWVFGGGTKVTVL",
    ),
];

fn annotators() -> [(&'static str, Annotator); 2] {
    let chains = [Chain::IGH, Chain::IGK, Chain::IGL];
    [
        (
            "alignment",
            Annotator::with_method(&chains, Scheme::IMGT, Some(0.0), Method::Alignment)
                .expect("an annotator that numbers by alignment"),
        ),
        (
            "anarcii_antibody",
            Annotator::with_method(&chains, Scheme::IMGT, Some(0.0), Method::AnarciiAntibody)
                .expect("an annotator that numbers with the model"),
        ),
    ]
}

fn bench_number(c: &mut Criterion) {
    let mut group = c.benchmark_group("number");
    for (method, annotator) in annotators() {
        for (chain, sequence) in CHAINS {
            group.bench_function(format!("{method}/{chain}"), |bencher| {
                bencher.iter(|| {
                    let _ = black_box(&annotator).number(black_box(sequence));
                });
            });
        }
    }
    group.finish();
}

fn bench_reads(c: &mut Criterion) {
    let records = read_input(Some(FASTA)).expect("the FASTA fixture to read");
    let sequences: Vec<String> = records
        .into_iter()
        .take(READS)
        .map(|record| record.sequence)
        .collect();

    let mut group = c.benchmark_group("reads");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));
    group.throughput(Throughput::Elements(sequences.len() as u64));
    for (method, annotator) in annotators() {
        group.bench_function(method, |bencher| {
            bencher.iter_batched(
                || sequences.clone(),
                |sequences| {
                    for sequence in &sequences {
                        let _ = annotator.number(sequence);
                    }
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, bench_number, bench_reads);
criterion_main!(benches);
