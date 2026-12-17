//! Batched numbering against numbering one sequence at a time, and the GPU against the CPU.
//!
//! `Annotator::number_batch` (the batched decode behind the GPU-only `number_many`, run here on the
//! CPU) decodes sequences together as padded batches. Every row must come out
//! as the sequence alone does: the same chain, the same numbered residues, the same error. The
//! confidences may differ in the last float digits (a padded matrix product adds in another
//! order), so they are compared with a tolerance.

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

/// The sequences of one golden file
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

/// Every `step`th sequence of a validation CSV (second column)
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

/// Panics unless `batched` is what `alone` is, for the `sequence`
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

fn annotator(method: Method, chains: &[Chain]) -> Annotator {
    Annotator::with_method(chains, Scheme::IMGT, Some(0.0), method).unwrap()
}

const IG: [Chain; 3] = [Chain::IGH, Chain::IGK, Chain::IGL];
const TCR: [Chain; 4] = [Chain::TRA, Chain::TRB, Chain::TRG, Chain::TRD];

/// (method, its chains, golden file)
fn families() -> Vec<(Method, &'static [Chain], &'static str)> {
    vec![
        (Method::AnarciiAntibody, &IG, "anarcii_golden.jsonl"),
        (Method::BurnAntibody, &IG, "anarcii_golden.jsonl"),
        (
            Method::AnarciiAntibodySpeed,
            &IG,
            "anarcii_antibody_speed_golden.jsonl",
        ),
        (Method::AnarciiTcr, &TCR, "anarcii_tcr_golden.jsonl"),
        (
            Method::AnarciiTcrSpeed,
            &TCR,
            "anarcii_tcr_speed_golden.jsonl",
        ),
        (
            Method::AnarciiVnar,
            &[Chain::IGH],
            "anarcii_vnar_golden.jsonl",
        ),
    ]
}

/// A batch of every sequence of the golden file, of every length it holds, plus an invalid one, a
/// sequence past the model's context, and a short one that is no antibody.
fn mixed_batch(golden: &str) -> Vec<String> {
    let mut sequences = golden_sequences(golden);
    sequences.push("QVQLVQ*".to_string());
    // Two domains in a row: past the context, so it is cut to a slice (the same one alone or batched)
    let two = format!("{}{}", sequences[0], sequences[1]);
    sequences.push(two);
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
    for (method, chains, golden) in families() {
        check_batch(
            &annotator(method, chains),
            method.name(),
            &mixed_batch(golden),
        );
    }
}

#[test]
fn a_batch_keeps_the_order_whatever_the_lengths() {
    let sequences = golden_sequences("anarcii_golden.jsonl");
    let reversed: Vec<String> = sequences.iter().rev().cloned().collect();
    let annotator = annotator(Method::AnarciiAntibody, &IG);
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
    let annotator = annotator(Method::AnarciiAntibody, &IG);
    assert!(annotator.number_batch(&[]).is_empty());
    let sequence = golden_sequences("anarcii_golden.jsonl").remove(0);
    check_batch(&annotator, "one", &[sequence]);
}

#[test]
fn the_validation_sets_number_alike_in_batches() {
    // Many sequences in one batch
    for (file, method, chains) in [
        ("ab_H_imgt.csv", Method::AnarciiAntibody, &IG[..]),
        ("ab_K_imgt.csv", Method::BurnAntibodySpeed, &IG[..]),
        ("tcr_B_imgt.csv", Method::AnarciiTcr, &TCR[..]),
    ] {
        check_batch(
            &annotator(method, chains),
            file,
            &validation_sequences(file, 12),
        );
    }
}

/// `number_many` is for the GPU methods: every other method refuses it up front, with the way to
/// number one sequence and many on the CPU.
#[test]
fn number_many_refuses_every_cpu_method_up_front() {
    let sequences = golden_sequences("anarcii_golden.jsonl");
    let refs: Vec<&str> = sequences.iter().map(String::as_str).collect();
    let mut methods: Vec<(Method, &[Chain])> = vec![
        (Method::Alignment, &IG[..]),
        (Method::Nat, &IG[..]),
        (Method::NatCpu, &IG[..]),
        (Method::BurnTcrSpeed, &TCR[..]),
    ];
    methods.extend(
        families()
            .into_iter()
            .map(|(method, chains, _)| (method, chains)),
    );
    for (method, chains) in methods {
        let error = annotator(method, chains)
            .number_many(&refs)
            .expect_err(method.name());
        assert_eq!(error.kind(), "number_many_needs_gpu", "{method:?}");
        let text = error.to_string();
        assert!(
            text.contains("`number_many` is for the GPU methods"),
            "{text}"
        );
        assert!(text.contains("number()"), "{text}");
        assert!(text.contains("immunum.polars.number"), "{text}");
        if method != Method::Alignment {
            let gpu = format!("`{}:gpu`", method.name().trim_end_matches(":cpu"));
            assert!(text.contains(&gpu), "{text}");
        }
    }
    // Even an empty list is refused
    assert!(annotator(Method::Alignment, &IG[..])
        .number_many(&[])
        .is_err());
}

/// The GPU methods, when this build and machine have a GPU: the same numbering as the CPU.
/// Without one, building the annotator is the error, before any sequence is numbered.
#[test]
fn the_gpu_numbers_like_the_cpu_or_refuses_up_front() {
    for (cpu, chains, golden) in families() {
        let gpu_method: Method = format!("{}:gpu", cpu.name()).parse().unwrap();
        let built = Annotator::with_method(chains, Scheme::IMGT, Some(0.0), gpu_method);
        match built {
            Err(error) => {
                assert_eq!(error.kind(), "device_unavailable", "{error}");
                assert!(error.to_string().contains(":gpu"), "{error}");
            }
            Ok(gpu) => {
                let cpu = annotator(cpu, chains);
                let mut sequences = mixed_batch(golden);
                sequences.extend(validation_sequences("ab_H_imgt.csv", 40));
                let refs: Vec<&str> = sequences.iter().map(String::as_str).collect();
                let on_cpu = cpu.number_batch(&refs);
                let on_gpu = gpu.number_many(&refs).unwrap();
                for ((sequence, a), b) in sequences.iter().zip(&on_cpu).zip(&on_gpu) {
                    assert_same(gpu_method.name(), sequence, a, b);
                }
                // and what each sequence gets alone
                for (sequence, b) in sequences.iter().zip(&on_gpu).take(8) {
                    assert_same(gpu_method.name(), sequence, &cpu.number(sequence), b);
                }
                // One call is a batch of one
                for sequence in sequences.iter().take(4) {
                    assert_same(
                        gpu_method.name(),
                        sequence,
                        &cpu.number(sequence),
                        &gpu.number(sequence),
                    );
                }
            }
        }
    }
}
