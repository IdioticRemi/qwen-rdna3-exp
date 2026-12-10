use super::{Warmup, assert_no_validation_errors, device_buffer};
use qx_gguf::MappedModel;
use qx_model::decode::{Decode, Fusions, Layer, LayerInputs, Position, Replay, WIDE, WIDTH, head, ple, view};
use qx_model::ops::{hc_gdn::*, opt::*};
use qx_model::weights::GpuTensor;
use qx_vk::{Buffer, Gpu, GpuOptions, Recorder};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::path::Path;

const REPS: usize = 64;

macro_rules! node {
    ($rec:expr, $marks:expr, $name:expr, $key:expr, $record:expr) => {{
        $record?;
        if $marks {
            $rec.timestamp(format!("{}\t{}", $name, $key))?;
        }
        $rec.barrier();
    }};
}

fn dest(gpu: &Gpu, words: u32) -> Buffer {
    device_buffer(gpu, 4 * u64::from(words))
}

fn upload<T: bytemuck::Pod>(gpu: &mut Gpu, data: &[T]) -> Buffer {
    let mut buffer = device_buffer(gpu, std::mem::size_of_val(data) as u64);
    gpu.upload(&mut buffer, data).unwrap();
    buffer
}

fn random_input(gpu: &mut Gpu, rng: &mut StdRng, n: u32) -> Buffer {
    upload(
        gpu,
        &(0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect::<Vec<_>>(),
    )
}

struct Sample {
    layer: Layer,
    inputs: Vec<(Buffer, Buffer)>,
    next_gamma: GpuTensor,
}

impl Sample {
    fn new(gpu: &mut Gpu, model: &MappedModel, decode: &Decode, id: u32, rng: &mut StdRng) -> Self {
        let layer = Layer::upload(gpu, model, id).unwrap();
        let inputs = (0..8)
            .map(|_| {
                let raw = random_input(gpu, rng, WIDE);
                let norm = dest(gpu, WIDE);
                gpu.run(|r| decode.normalize(r, (&raw).into(), layer.attention_gamma(), (&norm).into()))
                    .unwrap();
                (raw, norm)
            })
            .collect();
        let next_gamma =
            GpuTensor::upload(gpu, model, &format!("blk.{}.hc_attn_norm.weight", id + 1)).unwrap();
        Self {
            layer,
            inputs,
            next_gamma,
        }
    }

    fn record<'a>(
        &'a self,
        r: &mut Recorder<'a>,
        decode: &'a Decode,
        position: &'a Position,
        rep: usize,
        direct_indexer: bool,
        replay: Replay,
    ) -> qx_vk::Result<()> {
        let (residual, norm) = &self.inputs[rep % self.inputs.len()];
        decode
            .record(
                r,
                &self.layer,
                LayerInputs {
                    residual: residual.into(),
                    norm: norm.into(),
                    next_gamma: Some(self.next_gamma.all()),
                    position,
                    direct_indexer,
                    replay,
                    layer_marks: true,
                },
            )
            .map_err(vk_error)
    }
}

fn vk_error(e: anyhow::Error) -> qx_vk::Error {
    qx_vk::Error::Invalid(format!("{e:#}"))
}

fn print_samples(rep: usize, layers: &[Sample], timestamps: &[(String, f64)]) {
    let mut targets = layers
        .iter()
        .map(|layer| (layer.layer.kind(), layer.layer.id))
        .chain([("PLE", 1), ("HEAD", 40)]);
    let mut target = targets.next().unwrap();
    let mut layer_begin = 0.0;
    let mut slot = 0;
    let mut prev = 0.0;
    for (name, ns) in &timestamps[1..] {
        let (kind, id) = target;
        println!(
            "node\t{kind}\t{id}\t{rep}\t{slot}\t{name}\t{:.3}",
            (ns - prev) / 1000.0
        );
        slot += 1;
        if name.starts_with("FFN HC post")
            || name.starts_with("argmax")
            || name.starts_with("PLE residual sum")
        {
            println!("total\t{kind}\t{id}\t{rep}\t{:.3}", (ns - layer_begin) / 1000.0);
            layer_begin = *ns;
            slot = 0;
            if let Some(next) = targets.next() {
                target = next;
            }
        }
        prev = *ns;
    }
}

#[test]
#[ignore = "requires gfx1100 and part of the local model through cargo xtask test-gpu"]
fn decode_chains() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    let model = MappedModel::open(path).unwrap();
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let warmup = Warmup::new(&mut gpu);
    let decode = Decode::new(&mut gpu).unwrap();
    let position = Position::new(&gpu).unwrap();
    let mut rng = StdRng::seed_from_u64(20261210);
    let layers: Vec<_> = [2, 3, 4, 5, 7, 8, 11, 15]
        .into_iter()
        .map(|id| Sample::new(&mut gpu, &model, &decode, id, &mut rng))
        .collect();
    let head = head::Head::new(&mut gpu, &model).unwrap();
    let ple = ple::Ple::new(&mut gpu, &model).unwrap();
    let lookup = random_input(&mut gpu, &mut rng, WIDTH);
    for (preheat, direct_indexer) in [(0, false), (4, false), (0, true)] {
        warmup.spin(&mut gpu);
        let reports: Vec<_> = (0..REPS + 4)
            .map(|rep: usize| {
                position
                    .write(u32::try_from(rep.saturating_sub(4)).unwrap(), 0)
                    .unwrap();
                gpu.run(|r| {
                    warmup.record(r, preheat)?;
                    r.timestamp("begin")?;
                    r.barrier();
                    for l in &layers {
                        // Representative layer IDs aren't all adjacent, so each replay starts
                        // with a separately initialized residual and norm.
                        l.record(
                            r,
                            &decode,
                            &position,
                            rep.saturating_sub(4),
                            direct_indexer,
                            Replay {
                                marks: true,
                                fusions: Fusions::default(),
                            },
                        )?;
                    }
                    ple.record(r, decode.output().into(), (&lookup).into(), true, true)
                        .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                    head.record(r, decode.output().into(), true, true)
                        .map_err(|e| qx_vk::Error::Invalid(format!("{e:#}")))?;
                    Ok(())
                })
                .unwrap()
            })
            .skip(4)
            .collect();
        println!("decode_mode\t{preheat}\t{direct_indexer}");
        for (rep, report) in reports.iter().enumerate() {
            print_samples(rep, &layers, &report.timestamps);
        }
    }
    drop(gpu);
    assert_no_validation_errors();
}

#[path = "matched.rs"]
mod matched;
