//! The single-pass inference: one forward pass, the two slot calls, and the Viterbi.
//!
//! The pass follows the design: the encoder reads the sequence and the two slots at
//! once, the head scores every label at every position, and the numbering is read off
//! in plain Rust — a chain call at the chain slot, a species call at the species slot,
//! and a Viterbi over the residue positions that forbids the IMGT numbers from going
//! backwards. That constraint is the point of the redesign: a sequence-to-sequence
//! model can number backwards, and nothing in its decoder stops it; here a decrease
//! costs more than it can win back, so it never survives the read-off.
//!
//! One refinement on the design's "the number may not decrease": the Viterbi's
//! position labels increase strictly. Two residues never share an integer position —
//! insertions are what sit between them — and a repeated position is exactly what the
//! post-processing rejects as a duplicate, so the stricter read-off only ever avoids
//! numberings that would be refused anyway.
//!
//! What the Viterbi reads and writes is the label stream the ANARCII post-processing
//! already consumes: one chain call, then one label per residue. The translation is
//! small because the vocabularies agree everywhere but the chain letters, and the
//! species call, which has no ANARCII counterpart, never enters the stream.

use crate::alignment::AlignedPosition;
use crate::anarcii::postprocess;
use crate::anarcii::tokenizer::encode;
use crate::anarcii::{Failure, ModelKind, ModelNumbering};
use crate::nat::weights;
use crate::nat::weights::{max_residues, NatDevice};
use crate::nat::{
    chain_id, chain_of_id, Chain, NatNumbering, NatOptions, Species, CHAIN_LETTERS, CHAIN_SLOT,
    EOS, INSERTION, LAST_CHAIN_LETTER, LAST_POSITION, OUTPUT_VOCAB, POSITIONS, SKIP, SPECIES_NAMES,
    SPECIES_SLOT,
};

/// The cost, in log-probability units, of the DP's SKIP transition once a position has
/// been chosen: the shipping walk breaks there, so this is the decode-time penalty for
/// early termination. 0 disables it (the unconstrained best path).
pub(crate) const SKIP_BREAK_PENALTY: f32 = 3.0;

/// Transition scores for the Viterbi: how plausible it is that IMGT position `q` follows
/// position `p`, or that an insertion follows `p`. There is one table, embedded from
/// `resources/nat/transitions.json`, and `scripts/train_nat.py` reads the same file to
/// train the model against it. The checkpoint's manifest is not consulted. The JSON file
/// that `IMMUNUM_NAT_TRANSITIONS` names, when the variable is set, replaces the table:
/// that is for experiments.
pub(crate) struct Transitions {
    /// For every target position, the listed predecessors (0 is "not started") and the
    /// score of that step. A forward step that is not listed scores `floor`.
    into: Vec<Vec<(u8, f32)>>,
    /// The score of an insertion while at each position.
    insertion: [f32; 129],
    /// The score of any forward step the table does not list.
    floor: f32,
    /// The score of the numbering ending at each position, so that stopping mid-domain is
    /// expensive. A table without `end` rows scores every ending 0.
    end: [f32; 129],
}

/// The table for `chain`: its own if the file has one, else the file's `shared` table.
fn transitions_for(chain: Chain) -> Option<&'static Transitions> {
    static TABLES: std::sync::OnceLock<std::collections::HashMap<String, Transitions>> =
        std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(load_transitions);
    let name = match chain {
        Chain::IGH => "IGH",
        Chain::IGK => "IGK",
        Chain::IGL => "IGL",
        Chain::TRA => "TRA",
        Chain::TRB => "TRB",
        Chain::TRG => "TRG",
        Chain::TRD => "TRD",
    };
    tables.get(name).or_else(|| tables.get("shared"))
}

fn load_transitions() -> std::collections::HashMap<String, Transitions> {
    let mut tables = std::collections::HashMap::new();
    let json: serde_json::Value = match std::env::var("IMMUNUM_NAT_TRANSITIONS") {
        Ok(path) => {
            let text =
                std::fs::read_to_string(&path).expect("the transition table file is readable");
            serde_json::from_str(&text).expect("the transition table is JSON")
        }
        // The one table: resources/nat/transitions.json, which the training reads too.
        Err(_) => serde_json::from_slice(weights::embedded_transitions())
            .expect("the embedded transition table is JSON"),
    };
    let floor = json["floor"].as_f64().expect("floor") as f32;
    let weight = json["weight"].as_f64().unwrap_or(1.0) as f32;
    for (name, table) in json["tables"].as_object().expect("tables") {
        let mut into = vec![Vec::new(); 129];
        for entry in table["step"].as_array().expect("step") {
            let from = entry[0].as_u64().expect("from") as u8;
            let to = entry[1].as_u64().expect("to") as usize;
            into[to].push((from, weight * entry[2].as_f64().expect("score") as f32));
        }
        let mut insertion = [weight * floor; 129];
        for entry in table["insertion"].as_array().expect("insertion") {
            insertion[entry[0].as_u64().expect("from") as usize] =
                weight * entry[1].as_f64().expect("score") as f32;
        }
        // Endings: the listed scores, the floor for the rest; none at all when the table has no `end` rows.
        let mut end = [0.0f32; 129];
        if let Some(rows) = table.get("end").and_then(|rows| rows.as_array()) {
            end = [weight * floor; 129];
            for entry in rows {
                end[entry[0].as_u64().expect("from") as usize] =
                    weight * entry[1].as_f64().expect("score") as f32;
            }
        }
        tables.insert(
            name.clone(),
            Transitions {
                into,
                insertion,
                floor: weight * floor,
                end,
            },
        );
    }
    tables
}

/// Time the forward pass of the single-pass model over `sequences`, batched: the sequences
/// of one length share a batch (the encoder takes no padding), at most `batch_size` of them.
/// One untimed pass first, for the kernels' compilation and autotuning; then `repeats` timed
/// passes whose logits are all copied to the host, as the Viterbi needs them there. Returns
/// the best pass's seconds. `cuda` runs on GPU 0, else on Burn's CPU backend.
pub(crate) fn time_forward(
    sequences: &[String],
    batch_size: usize,
    repeats: usize,
    cuda: bool,
) -> f64 {
    use burn::tensor::kind::Int;
    use burn::tensor::{Device, Tensor, TensorData};
    use std::collections::BTreeMap;

    let device = if cuda {
        assert!(
            weights::gpu_status().is_ok(),
            "no usable GPU: {:?}",
            weights::gpu_status()
        );
        weights::gpu_device()
    } else {
        weights::device()
    };
    let model = weights::load(&device);
    let mut by_length: BTreeMap<usize, Vec<Vec<i64>>> = BTreeMap::new();
    for sequence in sequences {
        let mut input = encode(sequence);
        input.push(CHAIN_SLOT);
        input.push(SPECIES_SLOT);
        by_length
            .entry(input.len())
            .or_default()
            .push(input.into_iter().map(i64::from).collect());
    }
    let pass = |device: &Device| {
        let mut checksum = 0.0f32;
        for (length, group) in &by_length {
            for chunk in group.chunks(batch_size) {
                let ids: Vec<i64> = chunk.iter().flatten().copied().collect();
                let src = Tensor::<2, Int>::from_ints(
                    TensorData::new(ids, [chunk.len(), *length]),
                    device,
                );
                let logits: Vec<f32> = model
                    .forward(src)
                    .to_data()
                    .try_to_vec()
                    .expect("float32 logits");
                checksum += logits[0];
            }
        }
        checksum
    };
    let _ = pass(&device);
    (0..repeats)
        .map(|_| {
            let start = std::time::Instant::now();
            let checksum = pass(&device);
            assert!(checksum.is_finite());
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Like [`time_forward`] with everything after it included: each sequence's logits go through
/// the chain and species calls, the Viterbi and the post-processing, as `align` does. Returns
/// the best pass's seconds and how many sequences came out numbered.
pub(crate) fn time_end_to_end(
    sequences: &[String],
    batch_size: usize,
    repeats: usize,
    cuda: bool,
) -> (f64, usize) {
    use burn::tensor::kind::Int;
    use burn::tensor::{Device, Tensor, TensorData};
    use std::collections::BTreeMap;

    let device = if cuda {
        assert!(
            weights::gpu_status().is_ok(),
            "no usable GPU: {:?}",
            weights::gpu_status()
        );
        weights::gpu_device()
    } else {
        weights::device()
    };
    let model = weights::load(&device);
    let options = NatOptions::default();
    let mut by_length: BTreeMap<usize, Vec<Vec<u16>>> = BTreeMap::new();
    for sequence in sequences {
        if sequence.len() > max_residues() {
            continue;
        }
        let src = encode(sequence);
        by_length.entry(src.len()).or_default().push(src);
    }
    let pass = |device: &Device| {
        let mut numbered = 0usize;
        for (length, group) in &by_length {
            let width = length + 2;
            for chunk in group.chunks(batch_size) {
                let ids: Vec<i64> = chunk
                    .iter()
                    .flat_map(|src| src.iter().copied().chain([CHAIN_SLOT, SPECIES_SLOT]))
                    .map(i64::from)
                    .collect();
                let src =
                    Tensor::<2, Int>::from_ints(TensorData::new(ids, [chunk.len(), width]), device);
                let logits: Vec<f32> = model
                    .forward(src)
                    .to_data()
                    .try_to_vec()
                    .expect("float32 logits");
                for (index, src) in chunk.iter().enumerate() {
                    let rows =
                        &logits[index * width * OUTPUT_VOCAB..(index + 1) * width * OUTPUT_VOCAB];
                    numbered += usize::from(number_from_logits(src, rows, &options).is_ok());
                }
            }
        }
        numbered
    };
    let _ = pass(&device);
    let mut best = f64::INFINITY;
    let mut numbered = 0;
    for _ in 0..repeats {
        let start = std::time::Instant::now();
        numbered = pass(&device);
        best = best.min(start.elapsed().as_secs_f64());
    }
    (best, numbered)
}

/// Numbers `sequence` with the single-pass model, or says why it couldn't.
///
/// The chain call is restricted to `options.allowed_chains` when it is not empty, the
/// way the annotator infills the chains it was built with; the species call is
/// restricted to `options.allowed_species` the same way, when it is given. Like the
/// [`align`](crate::anarcii::align) of the ANARCII backend, no rule on the score is
/// applied here: the score is reported, and the annotator compares the confidence it
/// gives with its own minimum.
pub(crate) fn align(sequence: &str, options: &NatOptions) -> Result<NatNumbering, Failure> {
    // The model reads a bounded context, so anything longer is refused before it runs,
    // as the ANARCII backend refuses it.
    let maximum = max_residues();
    if sequence.len() > maximum {
        return Err(Failure {
            score: 0.0,
            reason: format!("Sequence is longer than {maximum} residues."),
        });
    }

    let device = weights::device_of(options.device);
    let model = weights::model(options.device);

    // The input ids: `[<SOS>, residues, <EOS>]` with the two slots after them.
    let src = encode(sequence);
    let mut input = src.clone();
    input.push(CHAIN_SLOT);
    input.push(SPECIES_SLOT);
    let logits = model.logits(&input, &device);
    number_from_logits(&src, &logits, options)
}

/// The most sequences one batch holds: on the GPU a bigger batch is cheaper per sequence all
/// the way up (the steps are launch-bound).
const MAX_BATCH: usize = 256;

/// [`align`] for many sequences at once: one result per sequence, in order, each the numbering
/// the sequence gets alone, an error included.
///
/// The sequences that fit the model's context run sorted by length, in batches of at most
/// [`MAX_BATCH`], each padded with `<PAD>` to one width (the key padding masked in the encoder)
/// and run as one forward pass whose logits come back in one read. On the GPU the width rounds
/// up to a multiple of 8 and the rows to a power of two, so the backend sees few distinct shapes.
pub(crate) fn align_many(
    sequences: &[&str],
    options: &NatOptions,
) -> Vec<Result<NatNumbering, Failure>> {
    let maximum = max_residues();
    let mut results: Vec<Option<Result<NatNumbering, Failure>>> =
        (0..sequences.len()).map(|_| None).collect();
    let mut todo: Vec<usize> = Vec::new();
    for (index, sequence) in sequences.iter().enumerate() {
        if sequence.len() > maximum {
            results[index] = Some(Err(Failure {
                score: 0.0,
                reason: format!("Sequence is longer than {maximum} residues."),
            }));
        } else {
            todo.push(index);
        }
    }
    let picked: Vec<&str> = todo.iter().map(|&index| sequences[index]).collect();
    forward_many(&picked, options.device, |row, src, own| {
        results[todo[row]] = Some(number_from_logits(src, own, options));
    });
    results
        .into_iter()
        .map(|result| result.expect("every sequence has a result"))
        .collect()
}

/// Run the forward pass over `sequences` in padded batches and hand `each` the model's rows for
/// each: its index in `sequences`, the encoded sequence (`<SOS>`, residues, `<EOS>`) and the logits
/// of that sequence and its two slots, `[(src.len() + 2) * OUTPUT_VOCAB]`.
///
/// The sequences run sorted by length, in batches of at most [`MAX_BATCH`], each padded with
/// `<PAD>` to one width (the key padding masked in the encoder) and run as one forward pass whose
/// logits come back in one read. On the GPU the width rounds up to a multiple of 8 and the rows to
/// a power of two, so the backend sees few distinct shapes. Every sequence must fit the model's
/// context.
fn forward_many(sequences: &[&str], on: NatDevice, mut each: impl FnMut(usize, &[u16], &[f32])) {
    if sequences.is_empty() {
        return;
    }
    let device = weights::device_of(on);
    let model = weights::model(on);
    let mut order: Vec<usize> = (0..sequences.len()).collect();
    // Stable, so equal lengths keep their order
    order.sort_by_key(|&index| sequences[index].len());
    for chunk in order.chunks(MAX_BATCH) {
        let sources: Vec<Vec<u16>> = chunk
            .iter()
            .map(|&index| encode(sequences[index]))
            .collect();
        // Each row: `[<SOS>, residues, <EOS>, chain slot, species slot]`, its slots after
        // its own `<EOS>`
        let inputs: Vec<Vec<u16>> = sources
            .iter()
            .map(|src| {
                let mut input = src.clone();
                input.push(CHAIN_SLOT);
                input.push(SPECIES_SLOT);
                input
            })
            .collect();
        let longest = inputs
            .iter()
            .map(Vec::len)
            .max()
            .expect("a batch is never empty");
        let (rows, width) = match on {
            NatDevice::Cpu => (inputs.len(), longest),
            NatDevice::Gpu => (
                inputs.len().next_power_of_two(),
                longest
                    .next_multiple_of(8)
                    .min(weights::position_rows().max(longest)),
            ),
        };
        let logits = model.logits_batch(&inputs, rows, width, &device);
        let stride = width * OUTPUT_VOCAB;
        for (row, (&index, src)) in chunk.iter().zip(&sources).enumerate() {
            each(
                index,
                src,
                &logits[row * stride..row * stride + (src.len() + 2) * OUTPUT_VOCAB],
            );
        }
    }
}

/// How well each of `sequences` reads as a variable domain to the single-pass model: the mean,
/// over its residues, of the largest logit among the IMGT position labels (the skip, insertion,
/// chain and species labels left out). The numbering's own score is the mean of the largest logit
/// over every label; leaving the skip label out keeps a stretch the model would only skip over
/// from scoring as well as one it numbers confidently. Used by [`window`](crate::nat::window) to
/// choose the slice of a long sequence, which the ANARCII package does with its first decoder
/// step.
///
/// On the data the thresholds were calibrated on (see `nat::window`), the Cys...Trp...Cys stretches
/// of the validation fixtures score 5.3 to 8.2, those of constant domains and of random sequences
/// 2.3 to 5.2.
pub(crate) fn window_scores(sequences: &[&str], on: NatDevice) -> Vec<f32> {
    let mut scores = vec![0.0f32; sequences.len()];
    forward_many(sequences, on, |index, src, logits| {
        let residues = src.len() - 2;
        let total: f32 = (1..=residues)
            .map(|position| {
                logits[position * OUTPUT_VOCAB..(position + 1) * OUTPUT_VOCAB]
                    [usize::from(POSITIONS)..=usize::from(LAST_POSITION)]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .sum();
        scores[index] = total / residues.max(1) as f32;
    });
    scores
}

/// Everything after the forward pass: the chain and species calls, the Viterbi read-off and
/// the post-processing. `src` is the encoded sequence (`<SOS>`, residues, `<EOS>`) and
/// `logits` the model's rows for it with the two slots after, `[(src.len() + 2) * OUTPUT_VOCAB]`.
fn number_from_logits(
    src: &[u16],
    logits: &[f32],
    options: &NatOptions,
) -> Result<NatNumbering, Failure> {
    let residues = src.len() - 2;
    let row = |position: usize| &logits[position * OUTPUT_VOCAB..(position + 1) * OUTPUT_VOCAB];

    // The chain call from the chain slot's row, and the species call from its own.
    let chain = chain_call(row(residues + 2), &options.allowed_chains);
    let species = species_call(row(residues + 3), options.allowed_species.as_deref());

    // The per-residue labels, read off with the monotonic Viterbi. Row 0 is the
    // `<SOS>`, the residues sit at rows 1 to `residues`, and the `<EOS>` at
    // `residues + 1` labels nothing.
    let emissions: Vec<Vec<f32>> = (1..=residues)
        .map(|position| log_softmax(row(position)))
        .collect();
    let labels = viterbi_with(&emissions, transitions_for(chain));

    // The stream post-processing reads: the chain call first, then one label per
    // residue, then the end of the numbering. The top logit of a step is the largest
    // logit of the row that produced it, over the whole vocabulary — every residue
    // label scores its own row — which keeps the score's meaning: the mean of the top
    // logits over the steps that count.
    let mut predicted = Vec::with_capacity(src.len());
    let mut top_logits = Vec::with_capacity(src.len());
    predicted.push(chain_id(chain));
    top_logits.push(max_of(row(residues + 2)));
    for (label, position) in labels.into_iter().zip(1..=residues) {
        predicted.push(label);
        top_logits.push(max_of(row(position)));
    }
    predicted.resize(src.len(), EOS);
    top_logits.resize(src.len(), 0.0);

    // The per-kind vocabulary the chain call decides, and the ids translated into it.
    let kind = kind_of(chain);
    translate(&mut predicted, chain);

    let numbering = postprocess::align(&src, &predicted, &top_logits, kind)?;
    // One state per numbered residue: the position, or an insertion between positions.
    let states: Vec<AlignedPosition> = numbering
        .numbering
        .iter()
        .filter(|entry| entry.residue != '-')
        .map(|entry| match entry.insertion {
            Some(_) => AlignedPosition::Insertion(),
            None => AlignedPosition::Aligned(entry.position),
        })
        .collect();
    // The reference can report a `query_end` past the last residue it placed when the
    // sequence runs on past IMGT 128. The result's `query_end` is the last numbered
    // residue, so the span and the states agree.
    let query_end = numbering.query_start + states.len().saturating_sub(1);
    Ok(NatNumbering {
        inner: ModelNumbering {
            chain: numbering.chain,
            score: numbering.score,
            query_start: numbering.query_start,
            query_end,
            states,
        },
        species,
    })
}

/// The largest logit of a row, over the whole vocabulary.
fn max_of(row: &[f32]) -> f32 {
    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// The log-softmax of a row, over the whole vocabulary: the emissions the Viterbi
/// adds up.
fn log_softmax(row: &[f32]) -> Vec<f32> {
    let max = max_of(row);
    let sum: f32 = row.iter().map(|logit| (logit - max).exp()).sum();
    let normalizer = max + sum.ln();
    row.iter().map(|logit| logit - normalizer).collect()
}

/// The chain call: the best-scoring chain letter among the allowed ones.
///
/// Masking the disallowed letters to negative infinity before an argmax, as the design
/// describes it, is this loop: only the allowed letters are ever considered. An empty
/// allow-list considers them all.
fn chain_call(row: &[f32], allowed: &[Chain]) -> Chain {
    let mut best: Option<(f32, Chain)> = None;
    for id in CHAIN_LETTERS..=LAST_CHAIN_LETTER {
        let Some(chain) = chain_of_id(id) else {
            continue;
        };
        if !allowed.is_empty() && !allowed.contains(&chain) {
            continue;
        }
        let score = row[usize::from(id)];
        if best.is_none_or(|(best, _)| score > best) {
            best = Some((score, chain));
        }
    }
    best.map(|(_, chain)| chain)
        .expect("every chain has a letter, so the allow-list is never empty of them")
}

/// The species call: the best-scoring species token among the allowed ones, or every
/// one of them when nothing is pinned.
fn species_call(row: &[f32], allowed: Option<&[Species]>) -> Species {
    let mut best: Option<(f32, Species)> = None;
    for species in SPECIES_NAMES {
        if let Some(allowed) = allowed {
            if !allowed.contains(&species) {
                continue;
            }
        }
        let score = row[usize::from(species.id())];
        if best.is_none_or(|(best, _)| score > best) {
            best = Some((score, species));
        }
    }
    best.map(|(_, species)| species)
        .expect("the species vocabulary is never empty")
}

/// The ANARCII checkpoint whose vocabulary reads the chain call: the antibody one for
/// H, L and K, the TCR one for A, B, G and D. The residue labels share their ids with
/// both vocabularies; only the chain letters sit elsewhere.
fn kind_of(chain: Chain) -> ModelKind {
    match chain {
        Chain::IGH | Chain::IGL | Chain::IGK => ModelKind::AntibodyAccuracy,
        Chain::TRA | Chain::TRB | Chain::TRG | Chain::TRD => ModelKind::TcrAccuracy,
    }
}

/// Moves the chain letters of `predicted` into the per-kind vocabulary `kind_of`
/// chose: in the antibody vocabulary the antibody letters already agree, and the TCR
/// letters sit three ids lower. Only the chain call can be a chain letter — the
/// Viterbi never writes one — but a TCR translation moves any that appears, so a
/// stray one still reads as what it is.
fn translate(predicted: &mut [u16], chain: Chain) {
    if matches!(chain, Chain::TRA | Chain::TRB | Chain::TRG | Chain::TRD) {
        for id in predicted.iter_mut() {
            if (CHAIN_LETTERS + 3..=LAST_CHAIN_LETTER).contains(id) {
                *id -= 3;
            }
        }
    }
}

/// One step of the read-off: the label the best path chose at a row, and the numeric
/// position it was at before the row.
#[derive(Clone, Copy, Default)]
struct Choice {
    /// The label id the path chose at this row.
    label: u16,
    /// The numeric position the path was at before this row, 0 for none.
    previous: u8,
}

/// Reads one label per row of `emissions` off with the Viterbi, over the labels a
/// residue can carry: [`SKIP`], the IMGT positions and [`INSERTION`].
///
/// The dynamic program's state is the position the path has reached, from none to 128.
/// A position label moves the state strictly upwards — two residues never share an
/// integer position, and the post-processing rejects a repeated one as a duplicate.
/// `<SKIP>` and the insertion token leave the state alone, and the insertion token
/// needs a position to attach to, so it cannot open the numbering. Every path's score
/// is the sum of its emissions; the best one is traced back through the choices.
///
/// The emissions are log-softmax'd per row, so the sums are log-probabilities and the
/// best path is the most likely one under the constraint — not the per-position
/// argmax, which the constraint can overrule.
/// Whether an insertion run may anchor at IMGT `position`, the Viterbi's state when it
/// considers an insertion label. The anchor is the position before the run, and inside a
/// CDR only the third residue of each CDR may anchor one — any other in-range anchor is
/// what the post-processing refuses the whole numbering for ("Forbidden cdr insertion
/// predicted"). Masking those transitions in the DP lets the path take its next-best
/// choice there instead of producing a numbering that is refused whole.
fn insertion_anchor_is_legal(position: u8) -> bool {
    use postprocess::{CDR_INSERTION_STARTS, CDR_RANGES};
    CDR_INSERTION_STARTS.contains(&position)
        || !CDR_RANGES
            .iter()
            .any(|&(start, end)| (start..=end).contains(&position))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn viterbi(emissions: &[Vec<f32>]) -> Vec<u16> {
    viterbi_with(emissions, None)
}

/// The Viterbi with optional transition scores added to the emissions.
///
/// The shipping walk ends the numbering at the first `SKIP` after it started, so a path
/// that skips a residue in the middle of the domain throws the rest of the domain away.
/// When the best path does that, the decode is run again with `SKIP` forbidden up to the
/// last residue that path numbered: the skipped residue then has to be an insertion or a
/// shifted position, and the numbering reaches the end of the domain. The first path stays
/// when there is no such path.
pub(crate) fn viterbi_with(emissions: &[Vec<f32>], transitions: Option<&Transitions>) -> Vec<u16> {
    let first = viterbi_core(emissions, transitions, None).0;
    let is_position = |label: u16| (POSITIONS..POSITIONS + 128).contains(&label);
    let Some(last) = first.iter().rposition(|&label| is_position(label)) else {
        return first;
    };
    let started = first
        .iter()
        .position(|&label| is_position(label))
        .unwrap_or(last);
    let internal_skip = first[started..=last].contains(&SKIP);
    if !internal_skip {
        return first;
    }
    match viterbi_core(emissions, transitions, Some(last)) {
        (labels, true) => labels,
        (_, false) => first,
    }
}

/// The Viterbi proper. With `no_skip_through`, a `SKIP` is forbidden once numbering has
/// started, up to and including that row. The flag is whether a path exists.
fn viterbi_core(
    emissions: &[Vec<f32>],
    transitions: Option<&Transitions>,
    no_skip_through: Option<usize>,
) -> (Vec<u16>, bool) {
    /// The states: no position yet, then 1 to 128.
    const STATES: usize = 129;
    /// The label id of IMGT position `position`.
    const fn position_id(position: u8) -> u16 {
        POSITIONS + position as u16 - 1
    }

    // The best score of a path over the rows so far, ending at each state, and every
    // row's choices, which the backtrace walks from the end.
    let mut best = [f32::NEG_INFINITY; STATES];
    best[0] = 0.0;
    let mut tables: Vec<[Choice; STATES]> = Vec::with_capacity(emissions.len());

    for (row_index, row) in emissions.iter().enumerate() {
        let emission = |id: u16| row[usize::from(id)];
        let skips_forbidden = no_skip_through.is_some_and(|through| row_index <= through);
        let mut next = [f32::NEG_INFINITY; STATES];
        let mut next_choices = [Choice::default(); STATES];

        // A position label: reachable from any strictly smaller state, which is a
        // running maximum over the previous states.
        let mut best_so_far = f32::NEG_INFINITY;
        let mut best_previous = 0u8;
        for position in 1..=128u8 {
            let state = usize::from(position);
            if best[state - 1] > best_so_far {
                best_so_far = best[state - 1];
                best_previous = (state - 1) as u8;
            }
            // Without a table any smaller state is an equally good predecessor. With one,
            // an unlisted forward step scores the floor and a listed one its own score.
            let mut arrive = best_so_far;
            let mut previous = best_previous;
            if let Some(table) = transitions {
                arrive += table.floor;
                for &(from, step) in &table.into[state] {
                    let candidate = best[usize::from(from)] + step;
                    if candidate > arrive {
                        arrive = candidate;
                        previous = from;
                    }
                }
            }
            let score = emission(position_id(position)) + arrive;
            if score > next[state] {
                next[state] = score;
                next_choices[state] = Choice {
                    label: position_id(position),
                    previous,
                };
            }
        }

        // `<SKIP>` and, once a position exists, the insertion token: the state stays.
        for (state, score) in best.iter().enumerate() {
            if *score == f32::NEG_INFINITY {
                continue;
            }
            // The shipping walk breaks at the first SKIP once numbering has started, so
            // that transition is where an early-terminated numbering is actually chosen.
            // Charging it `SKIP_BREAK_PENALTY` in the DP makes the path break only when
            // continuing really wins — the loss cannot express this, because the penalty
            // applies to the *predicted* SKIP, not to a true-SKIP target row (which the
            // teacher almost never has inside a span).
            let skip = emission(SKIP) + score - if state > 0 { SKIP_BREAK_PENALTY } else { 0.0 };
            if skip > next[state] && !(skips_forbidden && state > 0) {
                next[state] = skip;
                next_choices[state] = Choice {
                    label: SKIP,
                    previous: state as u8,
                };
            }
            if state > 0 && insertion_anchor_is_legal(state as u8) {
                let insertion = emission(INSERTION)
                    + score
                    + transitions.map_or(0.0, |table| table.insertion[state]);
                if insertion > next[state] {
                    next[state] = insertion;
                    next_choices[state] = Choice {
                        label: INSERTION,
                        previous: state as u8,
                    };
                }
            }
        }

        best = next;
        tables.push(next_choices);
    }

    // The best final state, with the score of the numbering ending there, and the path
    // back through every row's choices.
    let ending = |state: usize| best[state] + transitions.map_or(0.0, |table| table.end[state]);
    let mut state = (0..STATES)
        .max_by(|a, b| ending(*a).total_cmp(&ending(*b)))
        .expect("the states are never empty");
    let reachable = ending(state).is_finite();
    let mut labels = vec![EOS; emissions.len()];
    for (index, table) in tables.iter().enumerate().rev() {
        let choice = table[state];
        labels[index] = choice.label;
        state = usize::from(choice.previous);
    }
    (labels, reachable)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of emissions from sparse `(id, value)` pairs; every other label scores
    /// negative infinity, so only the listed ones are ever chosen.
    fn row(entries: &[(u16, f32)]) -> Vec<f32> {
        let mut row = vec![f32::NEG_INFINITY; OUTPUT_VOCAB];
        for (id, value) in entries {
            row[usize::from(*id)] = *value;
        }
        row
    }

    /// The label id of IMGT position `position`, for the tests.
    fn position(position: u8) -> u16 {
        POSITIONS + position as u16 - 1
    }

    #[test]
    fn an_empty_row_list_labels_nothing() {
        assert!(viterbi(&[]).is_empty());
    }

    /// A table that lists one step, 9 to 11, and scores everything else at the floor.
    fn table_listing_nine_to_eleven() -> Transitions {
        let mut into = vec![Vec::new(); 129];
        into[11].push((9u8, -0.01f32));
        Transitions {
            into,
            insertion: [-9.2; 129],
            floor: -9.2,
            end: [0.0; 129],
        }
    }

    #[test]
    fn a_listed_step_beats_an_unlisted_one_the_emissions_cannot_tell_apart() {
        // After 9 the rows score 10 and 11 alike; the table knows 9 is followed by 11.
        let emissions = vec![
            row(&[(position(9), -0.1)]),
            row(&[(position(10), -1.0), (position(11), -1.0)]),
        ];
        let table = table_listing_nine_to_eleven();
        assert_eq!(
            viterbi_with(&emissions, Some(&table)),
            vec![position(9), position(11)]
        );
    }

    #[test]
    fn an_unlisted_step_costs_the_floor_but_is_not_forbidden() {
        // The row is sure of 10: the unlisted step 9 to 10 pays the floor and still wins
        // over the listed step to an 11 the row scores far lower.
        let emissions = vec![
            row(&[(position(9), -0.1)]),
            row(&[(position(10), -0.1), (position(11), -20.0)]),
        ];
        let table = table_listing_nine_to_eleven();
        assert_eq!(
            viterbi_with(&emissions, Some(&table)),
            vec![position(9), position(10)]
        );
    }

    #[test]
    fn an_ending_score_can_keep_the_numbering_from_stopping_or_continuing_somewhere_unlikely() {
        // After 9 the last row either continues to 11 (listed, but the row is unsure) or
        // is skipped, which costs the break penalty. Alone, 11 wins; when the table says a
        // numbering almost never ends at 11 and often at 9, the skip does.
        let emissions = vec![
            row(&[(position(9), -0.1)]),
            row(&[(SKIP, -0.2), (position(11), -2.0)]),
        ];
        assert_eq!(
            viterbi_with(&emissions, Some(&table_listing_nine_to_eleven())),
            vec![position(9), position(11)]
        );
        let mut table = table_listing_nine_to_eleven();
        table.end = [-9.2; 129];
        table.end[9] = 0.0;
        assert_eq!(
            viterbi_with(&emissions, Some(&table)),
            vec![position(9), SKIP]
        );
    }

    #[test]
    fn the_embedded_checkpoint_table_parses_when_it_has_one() {
        // Whatever the embedded manifest holds, with or without `transitions`, loading
        // must not panic; a chain then has its own table, the shared one, or none.
        let _ = transitions_for(Chain::IGH);
    }

    #[test]
    fn the_best_legal_path_beats_the_greedy_one_when_the_greedy_one_descends() {
        // Greedy picks 5, 3, 6; 3 descends below 5, so the Viterbi must pay for 8 at
        // the last row — 6 again would be the duplicate the post-processing rejects —
        // and 5, 6, 8 at -0.1 - 2.0 - 1.0 beats every other legal path, among them
        // 1, 3, 6 at -3.0 - 0.1 - 0.1.
        let emissions = vec![
            row(&[(position(5), -0.1), (position(1), -3.0), (SKIP, -8.0)]),
            row(&[(position(3), -0.1), (position(6), -2.0), (SKIP, -8.0)]),
            row(&[(position(6), -0.1), (position(8), -1.0), (SKIP, -8.0)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(
            labels,
            vec![position(5), position(6), position(8)],
            "the descent from 5 to 3 is forbidden"
        );
    }

    #[test]
    fn an_insertion_never_opens_the_numbering() {
        // The first row's best label is the insertion token, but no position has been
        // reached, so the path takes the second best, a position, and the next row
        // continues upward from it.
        let emissions = vec![
            row(&[(INSERTION, -0.1), (position(7), -1.0), (SKIP, -5.0)]),
            row(&[(position(8), -0.1), (position(7), -2.0), (SKIP, -5.0)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(labels, vec![position(7), position(8)]);
    }

    #[test]
    fn an_insertion_after_a_position_attaches_to_it() {
        let emissions = vec![
            row(&[(position(7), -0.5), (SKIP, -5.0)]),
            row(&[(INSERTION, -0.1), (SKIP, -5.0)]),
            row(&[(position(8), -0.5), (SKIP, -5.0)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(labels, vec![position(7), INSERTION, position(8)]);
    }

    #[test]
    fn a_skip_keeps_the_position_and_can_precede_it() {
        // A SKIP before the first position is free; the path opens at 9 and continues.
        let emissions = vec![
            row(&[(SKIP, -0.1)]),
            row(&[(position(9), -0.2), (SKIP, -1.5)]),
            row(&[(position(10), -0.2)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(labels, vec![SKIP, position(9), position(10)]);
    }

    #[test]
    fn a_skip_inside_the_domain_is_decoded_again_without_it() {
        // 9, SKIP, 10, 11 beats every skip-free path when the middle residue's best other
        // label is bad, so the first decode breaks the numbering at residue 2. The second
        // decode forbids that skip: the residue becomes an insertion and the numbering
        // reaches the last residue.
        let emissions = vec![
            row(&[(position(9), -0.1)]),
            row(&[(SKIP, -0.1), (INSERTION, -4.0), (position(10), -6.0)]),
            row(&[(position(10), -0.1)]),
            row(&[(position(11), -0.1)]),
        ];
        let labels = viterbi(&emissions);
        assert!(!labels.contains(&SKIP), "{labels:?}");
        assert_eq!(labels[3], position(11));
    }

    #[test]
    fn a_skip_after_a_position_pays_the_break_penalty() {
        // Without the penalty the greedy path 9, skip, 10 (-0.7) would beat
        // 9, 10, 11 (-1.2); with it, the internal skip costs SKIP_BREAK_PENALTY and the
        // unbroken path wins.
        let emissions = vec![
            row(&[(position(9), -0.1)]),
            row(&[(SKIP, -0.5), (position(10), -1.0)]),
            row(&[(position(10), -0.1), (position(11), -0.1)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(labels, vec![position(9), position(10), position(11)]);
    }

    #[test]
    fn an_insertion_never_anchors_inside_a_cdr_but_outside_its_starts() {
        // The greedy path anchors the insertion at 31, mid-CDR-1 — the anchor the
        // post-processing refuses whole numberings over. The strict read-off pays for
        // the position at the second row instead, and the run anchors at 32, legal.
        let emissions = vec![
            row(&[(position(31), -0.1)]),
            row(&[(position(32), -1.2), (INSERTION, -0.1)]),
            row(&[(position(32), -0.1), (INSERTION, -0.3)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(labels, vec![position(31), position(32), INSERTION]);
    }

    #[test]
    fn a_position_label_is_not_repeated_even_across_a_skip() {
        // Without the penalty the greedy path 5, skip, 5 would be legal-but-duplicate;
        // with it, the path skips before numbering opens and takes 5 at the last row:
        // skip, skip, 5 = -3.2 beats skip, skip, 6 = -3.3 and 5, skip, 6 = -3.4.
        let emissions = vec![
            row(&[(position(5), -0.1), (SKIP, -3.0)]),
            row(&[(SKIP, -0.1)]),
            row(&[(position(5), -0.1), (position(6), -0.2)]),
        ];
        let labels = viterbi(&emissions);
        assert_eq!(labels, vec![SKIP, SKIP, position(5)]);
    }

    #[test]
    fn the_positions_never_decrease_whatever_the_emissions() {
        // A property of the read-off over the stub model's real emissions: whatever
        // the random weights score, the path never descends and never repeats.
        let device = weights::device();
        let model = weights::load(&device);
        let sequence = "QVQLVQSGAEVKKPGASVKVSCKASGYTFT".repeat(3);
        let src = encode(&sequence);
        let mut input = src.clone();
        input.push(CHAIN_SLOT);
        input.push(SPECIES_SLOT);
        let logits = model.logits(&input, &device);
        let residues = src.len() - 2;
        let emissions: Vec<Vec<f32>> = (1..=residues)
            .map(|position| {
                log_softmax(&logits[position * OUTPUT_VOCAB..(position + 1) * OUTPUT_VOCAB])
            })
            .collect();
        let labels = viterbi(&emissions);
        assert_eq!(labels.len(), residues);
        let mut position = 0u8;
        for label in labels {
            match label {
                SKIP => {}
                INSERTION => assert!(position >= 1),
                id => {
                    let number = (id - POSITIONS + 1) as u8;
                    assert!(number > position, "the path descended to {number}");
                    position = number;
                }
            }
        }
    }

    #[test]
    fn the_chain_call_reads_the_best_letter() {
        let row = row(&[
            (chain_id(Chain::IGL), 1.0),
            (chain_id(Chain::IGH), 3.0),
            (chain_id(Chain::TRB), 2.0),
        ]);
        assert_eq!(chain_call(&row, &[]), Chain::IGH);
        // Restricted to the light chains, the heavy chain's lead is invisible.
        assert_eq!(chain_call(&row, &[Chain::IGL, Chain::IGK]), Chain::IGL);
        assert_eq!(chain_call(&row, &[Chain::IGK]), Chain::IGK);
    }

    #[test]
    fn the_chain_call_of_a_pinned_list_is_always_one_of_it() {
        // With a flat row — random weights, no signal — a single pinned chain is the
        // call, which is the property the annotator's chain check relies on.
        let row = vec![0.5f32; OUTPUT_VOCAB];
        for chain in [
            Chain::IGH,
            Chain::IGK,
            Chain::IGL,
            Chain::TRA,
            Chain::TRB,
            Chain::TRG,
            Chain::TRD,
        ] {
            assert_eq!(chain_call(&row, &[chain]), chain);
        }
    }

    #[test]
    fn the_species_call_reads_the_best_token_and_honors_the_pin() {
        let row = row(&[
            (Species::Human.id(), 1.0),
            (Species::Mouse.id(), 3.0),
            (Species::Unknown.id(), 2.0),
        ]);
        assert_eq!(species_call(&row, None), Species::Mouse);
        assert_eq!(species_call(&row, Some(&[Species::Human])), Species::Human);
        assert_eq!(
            species_call(&row, Some(&[Species::Rat, Species::Mouse])),
            Species::Mouse
        );
    }

    #[test]
    fn the_translation_moves_the_tcr_letters_into_the_tcr_vocabulary() {
        let mut predicted = vec![chain_id(Chain::TRB), position(5), SKIP, INSERTION];
        translate(&mut predicted, Chain::TRB);
        assert_eq!(predicted, vec![134, position(5), SKIP, INSERTION]);

        // The antibody letters already sit where the antibody vocabulary has them.
        let mut predicted = vec![chain_id(Chain::IGH), position(5)];
        translate(&mut predicted, Chain::IGH);
        assert_eq!(predicted, vec![133, position(5)]);
    }

    #[test]
    fn the_kind_follows_the_chain_call() {
        assert_eq!(kind_of(Chain::IGH), ModelKind::AntibodyAccuracy);
        assert_eq!(kind_of(Chain::IGL), ModelKind::AntibodyAccuracy);
        assert_eq!(kind_of(Chain::TRB), ModelKind::TcrAccuracy);
        assert_eq!(kind_of(Chain::TRD), ModelKind::TcrAccuracy);
    }

    #[test]
    fn a_random_model_still_produces_a_numbering_or_a_reason() {
        // The whole path over the random-init stub: whatever the weights say, the
        // result is a numbering with a finite score or a failure with a reason.
        let sequence = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYGLNWVRQAPGQGLEWMG".repeat(2);
        match align(&sequence, &NatOptions::default()) {
            Ok(numbering) => {
                assert!(numbering.inner.score.is_finite());
                assert!(!numbering.inner.states.is_empty());
                assert!(Species::from_id(numbering.species.id()).is_some());
            }
            Err(failure) => assert!(failure.score.is_finite()),
        }
    }

    #[test]
    fn a_pinned_chain_is_the_chain_a_surviving_numbering_carries() {
        // Whatever the random weights call, a single allowed chain pins the result —
        // when the labels survive the post-processing at all.
        let sequence = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYGLNWVRQAPGQGLEWMG".repeat(2);
        for chain in [Chain::IGH, Chain::IGL] {
            let options = NatOptions {
                allowed_chains: vec![chain],
                allowed_species: None,
                ..NatOptions::default()
            };
            if let Ok(numbering) = align(&sequence, &options) {
                assert_eq!(numbering.inner.chain, chain);
            }
        }
    }

    #[test]
    fn a_sequence_past_the_limit_is_refused_before_the_model_runs() {
        let sequence = "A".repeat(max_residues() + 1);
        let failure = align(&sequence, &NatOptions::default()).expect_err("a long sequence");
        assert_eq!(failure.score, 0.0);
        assert!(failure.reason.contains(&max_residues().to_string()));
    }

    #[test]
    fn an_empty_sequence_is_refused_by_the_post_processing() {
        let failure = align("", &NatOptions::default()).expect_err("an empty sequence");
        assert_eq!(failure.reason, "Model predicted no position.");
    }
}
