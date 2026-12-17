//! Batched `nat` numbering against numbering one sequence at a time, and the GPU against the CPU.
//!
//! `Annotator::number_batch` (the batched decode behind the GPU-only `number_many`, run here on the
//! CPU) runs the sequences of a batch together, padded to one width with the
//! padding masked in the encoder. Every row must come out as the sequence alone does. Confidences
//! may differ in the last float digits, so they are compared with a tolerance.

#![cfg(feature = "anarcii")]

use std::path::Path;

use immunum::{Annotator, Chain, Method, NumberingResult, Scheme, SequenceError};
use serde_json::Value;

type Outcome = Result<NumberingResult, SequenceError>;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(name)
}

fn golden_sequences(name: &str) -> Vec<String> {
    std::fs::read_to_string(fixture(name))
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let value: Value = serde_json::from_str(line).unwrap();
            value["sequence"].as_str().unwrap().to_string()
        })
        .collect()
}

fn validation_sequences(name: &str, step: usize) -> Vec<String> {
    std::fs::read_to_string(fixture(&format!("validation/{name}")))
        .unwrap()
        .lines()
        .skip(1)
        .step_by(step)
        .map(|line| line.split(',').nth(1).unwrap().to_string())
        .collect()
}

fn describe(sequence: &str, outcome: &Outcome) -> String {
    match outcome {
        Ok(result) => format!(
            "{} {}..={} {:?}",
            result.chain,
            result.query_start,
            result.query_end,
            result
                .residues(sequence)
                .unwrap()
                .map(|(position, residue)| format!("{position}{residue}"))
                .collect::<Vec<_>>()
        ),
        Err(error) => format!("error {} {error}", error.kind()),
    }
}

fn assert_same(label: &str, sequence: &str, alone: &Outcome, batched: &Outcome) {
    assert_eq!(
        describe(sequence, alone),
        describe(sequence, batched),
        "{label}: {sequence}"
    );
    if let (Ok(a), Ok(b)) = (alone, batched) {
        assert!(
            (a.confidence - b.confidence).abs() < 1e-4,
            "{label}: confidence {} alone, {} batched, for {sequence}",
            a.confidence,
            b.confidence
        );
    }
}

const ALL: [Chain; 7] = [
    Chain::IGH,
    Chain::IGK,
    Chain::IGL,
    Chain::TRA,
    Chain::TRB,
    Chain::TRG,
    Chain::TRD,
];

fn annotator(method: Method, chains: &[Chain]) -> Annotator {
    Annotator::with_method(chains, Scheme::IMGT, Some(0.0), method).unwrap()
}

const GOLDEN: [&str; 4] = [
    "anarcii_golden.jsonl",
    "anarcii_tcr_golden.jsonl",
    "anarcii_vnar_golden.jsonl",
    "anarcii_antibody_speed_golden.jsonl",
];

/// Every golden sequence, plus invalid, empty, over-limit and short non-antibody ones
fn mixed_batch() -> Vec<String> {
    let mut sequences: Vec<String> = GOLDEN.iter().flat_map(|g| golden_sequences(g)).collect();
    sequences.push("QVQLVQ*".to_string());
    sequences.push("A".repeat(250));
    sequences.push("GSGSGSGSGSGSGSGSGSGSGSGSGSGS".to_string());
    sequences.push(String::new());
    sequences
}

fn check_batch(annotator: &Annotator, label: &str, sequences: &[String]) {
    let refs: Vec<&str> = sequences.iter().map(String::as_str).collect();
    let batched = annotator.number_batch(&refs);
    assert_eq!(batched.len(), sequences.len(), "{label}");
    for (sequence, batched) in sequences.iter().zip(&batched) {
        assert_same(label, sequence, &annotator.number(sequence), batched);
    }
}

#[test]
fn a_batch_of_different_lengths_numbers_like_each_sequence_alone() {
    for method in [Method::Nat, Method::NatCpu] {
        check_batch(&annotator(method, &ALL), method.name(), &mixed_batch());
    }
    // A chain restriction goes through the batch too
    check_batch(
        &annotator(Method::Nat, &[Chain::IGH]),
        "nat IGH",
        &mixed_batch(),
    );
}

#[test]
fn a_batch_keeps_the_order_whatever_the_lengths() {
    let sequences = mixed_batch();
    let reversed: Vec<String> = sequences.iter().rev().cloned().collect();
    let annotator = annotator(Method::Nat, &ALL);
    let forward: Vec<&str> = sequences.iter().map(String::as_str).collect();
    let backward: Vec<&str> = reversed.iter().map(String::as_str).collect();
    let (a, b) = (
        annotator.number_batch(&forward),
        annotator.number_batch(&backward),
    );
    for (index, sequence) in sequences.iter().enumerate() {
        assert_same(
            "order",
            sequence,
            &a[index],
            &b[sequences.len() - 1 - index],
        );
    }
}

#[test]
fn an_empty_batch_and_a_batch_of_one() {
    let annotator = annotator(Method::Nat, &ALL);
    assert!(annotator.number_batch(&[]).is_empty());
    let sequence = golden_sequences("anarcii_golden.jsonl").remove(0);
    check_batch(&annotator, "one", &[sequence]);
}

#[test]
fn errors_come_back_per_sequence() {
    let annotator = annotator(Method::Nat, &ALL);
    let good = golden_sequences("anarcii_golden.jsonl").remove(0);
    let long = "A".repeat(600);
    let results = annotator.number_batch(&[&good, "QVQLVQ*", &long, "", &good]);
    assert!(results[0].is_ok() && results[4].is_ok());
    assert_eq!(
        results[1].as_ref().err().unwrap().kind(),
        "invalid_sequence"
    );
    // A sequence over 200 residues is cut to a slice, never refused for its length; poly-alanine
    // holds no domain, so it is refused for that
    let refusal = results[2].as_ref().err().unwrap();
    assert_ne!(refusal.kind(), "sequence_too_long", "{refusal}");
    assert!(results[3].is_err());
}

const CH1: &str = "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSC";
const LINKER: &str = "GGGGSGGGGSGGGGS";

/// Constructs of one to several domains, from 200 to over 700 residues
fn long_constructs() -> Vec<String> {
    let heavy = validation_sequences("ab_H_imgt.csv", 400);
    let kappa = validation_sequences("ab_K_imgt.csv", 300);
    let nar = validation_sequences("vnar_imgt.csv", 3);
    let mut constructs = Vec::new();
    for (h, k) in heavy.iter().zip(&kappa) {
        constructs.push(format!("{h}{CH1}"));
        constructs.push(format!("{h}{LINKER}{k}"));
        constructs.push(format!("{LINKER}{CH1}{h}{CH1}{LINKER}{k}"));
        constructs.push(format!("{h}{LINKER}{k}{LINKER}{h}{LINKER}{k}{LINKER}{h}"));
    }
    constructs.extend(nar.iter().map(|n| format!("{n}{CH1}")));
    constructs
}

#[test]
fn a_long_sequence_is_cut_to_one_slice_and_numbered_like_alone() {
    let constructs = long_constructs();
    assert!(constructs.iter().any(|c| c.len() > 512));
    assert!(constructs.iter().all(|c| c.len() > 200));
    for method in [Method::NatCpu, Method::Nat] {
        let annotator = annotator(method, &ALL);
        check_batch(&annotator, method.name(), &constructs);
        // Every one numbers a domain inside the sequence, with positions covering its span
        for construct in &constructs {
            let result = annotator.number(construct).unwrap();
            assert!(result.query_end < construct.len());
            assert_eq!(
                result.positions.len(),
                result.query_end + 1 - result.query_start
            );
            assert!(
                result.query_end + 1 - result.query_start <= 200,
                "{construct}"
            );
        }
    }
}

#[test]
fn a_domain_with_a_long_construct_around_it_keeps_its_span() {
    let annotator = annotator(Method::NatCpu, &ALL);
    for h in validation_sequences("ab_H_imgt.csv", 300) {
        let alone = annotator.number(&h).unwrap();
        for prefix in [0, 60, 130] {
            let sequence = format!("{}{h}{CH1}", "G".repeat(prefix));
            let result = annotator.number(&sequence).unwrap();
            assert_eq!(result.chain, alone.chain, "{sequence}");
            // The slice moves nothing but, at most, a residue the glycines make look like the start
            assert!(
                result.query_start.abs_diff(alone.query_start + prefix) <= 1,
                "{sequence}"
            );
            assert!(
                result.query_end.abs_diff(alone.query_end + prefix) <= 1,
                "{sequence}"
            );
        }
    }
}

#[test]
fn the_validation_sets_number_alike_in_batches() {
    // Many sequences in one batch
    for file in ["ab_H_imgt.csv", "ab_K_imgt.csv", "tcr_B_imgt.csv"] {
        check_batch(
            &annotator(Method::Nat, &ALL),
            file,
            &validation_sequences(file, 12),
        );
    }
}

/// `nat:gpu`, when this build and machine have a GPU: the same numbering as the CPU, in batches
/// and one at a time. Without one, building the annotator is the error.
#[test]
fn the_gpu_numbers_like_the_cpu_or_refuses_up_front() {
    match Annotator::with_method(&ALL, Scheme::IMGT, Some(0.0), Method::NatGpu) {
        Err(error) => {
            assert_eq!(error.kind(), "device_unavailable", "{error}");
            assert!(error.to_string().contains("nat:gpu"), "{error}");
        }
        Ok(gpu) => {
            let cpu = annotator(Method::NatCpu, &ALL);
            let mut sequences = mixed_batch();
            sequences.extend(validation_sequences("ab_H_imgt.csv", 40));
            let refs: Vec<&str> = sequences.iter().map(String::as_str).collect();
            let on_cpu = cpu.number_batch(&refs);
            let on_gpu = gpu.number_many(&refs).unwrap();
            for ((sequence, a), b) in sequences.iter().zip(&on_cpu).zip(&on_gpu) {
                assert_same("nat:gpu", sequence, a, b);
            }
            for sequence in sequences.iter().take(6) {
                assert_same(
                    "nat:gpu one",
                    sequence,
                    &cpu.number(sequence),
                    &gpu.number(sequence),
                );
            }
        }
    }
}

/// `number_many` is for the GPU methods: `nat` and `nat:cpu` refuse it up front.
#[test]
fn number_many_refuses_the_cpu_methods_up_front() {
    for method in [Method::Nat, Method::NatCpu] {
        let error = annotator(method, &ALL)
            .number_many(&["QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYYMHWVRQAPGQGLEWMGIINPSGGSTSYAQKFQG"])
            .expect_err(method.name());
        assert_eq!(error.kind(), "number_many_needs_gpu");
        let text = error.to_string();
        assert!(
            text.contains("`number_many` is for the GPU methods (`nat:gpu`)"),
            "{text}"
        );
        assert!(text.contains("number()"), "{text}");
        assert!(text.contains("immunum.polars.number"), "{text}");
    }
}

/// `nat:gpu` `number_many` numbers like `number`, per-sequence errors included.
#[test]
fn nat_gpu_number_many_equals_number() {
    let Ok(gpu) = Annotator::with_method(&ALL, Scheme::IMGT, Some(0.0), Method::NatGpu) else {
        return; // no GPU here
    };
    let sequences = mixed_batch();
    let refs: Vec<&str> = sequences.iter().map(String::as_str).collect();
    let many = gpu.number_many(&refs).unwrap();
    for (sequence, got) in sequences.iter().zip(&many).take(24) {
        assert_same("nat:gpu", sequence, &gpu.number(sequence), got);
    }
    assert_eq!(many.len(), sequences.len());
}
