//! Phase 2 decode timing on gfx1100. Run through xtask, which owns the GPU lock.

use qx_kernels::vec_add;
use qx_vk::{Buffer, Gpu, GpuOptions, Kernel, KernelOptions, MemoryKind, Recorder, Result};
use std::time::Duration;

#[path = "layer_timing/decode.rs"]
mod decode;

const DISPATCHES: u32 = 200;
const WARM_WORDS: u32 = 12 * 1024 * 1024;
const WARM_DISPATCHES: u32 = 16;

fn device_buffer(gpu: &Gpu, bytes: u64) -> Buffer {
    Buffer::new(gpu, bytes, MemoryKind::Device).unwrap()
}

fn assert_no_validation_errors() {
    let errors = qx_vk::validation_error_count();
    println!("validation_errors\t{errors}");
    assert_eq!(errors, 0);
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    f64::midpoint(samples[(samples.len() - 1) / 2], samples[mid])
}

struct Warmup {
    kernel: Kernel,
    a: Buffer,
    b: Buffer,
    c: Buffer,
}

impl Warmup {
    fn new(gpu: &mut Gpu) -> Self {
        let allocate = || device_buffer(gpu, 4 * u64::from(WARM_WORDS));
        let warm = Self {
            kernel: Kernel::new(gpu, &vec_add::META, &KernelOptions::default()).unwrap(),
            a: allocate(),
            b: allocate(),
            c: allocate(),
        };
        gpu.run(|r| {
            r.fill(&warm.a, 1.0f32.to_bits())?;
            r.fill(&warm.b, 2.0f32.to_bits())
        })
        .unwrap();
        warm
    }

    fn record<'a>(&'a self, r: &mut Recorder<'a>, dispatches: u32) -> Result<()> {
        let push = vec_add::Push {
            n: WARM_WORDS,
            alpha: 1.0,
        };
        for _ in 0..dispatches {
            r.dispatch(
                &self.kernel,
                &[&self.a, &self.b, &self.c],
                &push,
                [self.kernel.groups_x(WARM_WORDS), 1, 1],
            )?;
            r.barrier();
        }
        Ok(())
    }

    fn spin(&self, gpu: &mut Gpu) {
        let mut ns = 0.0;
        while ns < 200_000_000.0 {
            let report = gpu
                .run(|r| {
                    r.timestamp("warm_start")?;
                    self.record(r, WARM_DISPATCHES)?;
                    r.timestamp("warm_end")
                })
                .unwrap();
            ns += report.span_ns("warm_start", "warm_end").unwrap();
        }
        println!("warmup_gpu_ms\t{:.3}", ns / 1e6);
    }
}

#[derive(Clone, Copy, Debug)]
enum FloorMode {
    EndsOnly,
    EndsWithBarriers,
    PerNode,
    Isolated,
}

#[test]
#[ignore = "requires gfx1100 through cargo xtask test-gpu"]
fn dispatch_floor() {
    let mut gpu = Gpu::new(GpuOptions::default()).unwrap();
    let warmup = Warmup::new(&mut gpu);
    let stride = 1024;
    let out = device_buffer(&gpu, u64::from(DISPATCHES) * stride);
    // Independent output slices let the no-barrier control run without write hazards.
    let push = vec_add::Push { n: 1, alpha: 1.0 };
    for warm in [false, true] {
        if warm {
            warmup.spin(&mut gpu);
        }
        for mode in [
            FloorMode::EndsOnly,
            FloorMode::EndsWithBarriers,
            FloorMode::PerNode,
            FloorMode::Isolated,
        ] {
            let count = if matches!(mode, FloorMode::Isolated) {
                1
            } else {
                DISPATCHES
            };
            let reps = if warm { 25 } else { 7 };
            let mut averages = Vec::new();
            let mut first = Vec::new();
            for rep in 0..reps {
                if !warm {
                    std::thread::sleep(Duration::from_millis(350));
                }
                let report = gpu
                    .run(|r| {
                        if warm {
                            warmup.record(r, WARM_DISPATCHES)?;
                        }
                        r.timestamp("begin")?;
                        if matches!(mode, FloorMode::PerNode) {
                            r.barrier();
                        }
                        for i in 0..count {
                            let output = out.slice(u64::from(i) * stride, 4)?;
                            r.dispatch_ranges(
                                &warmup.kernel,
                                &[(&warmup.a).into(), (&warmup.b).into(), output],
                                &push,
                                [1, 1, 1],
                            )?;
                            if matches!(mode, FloorMode::PerNode) {
                                r.timestamp(i.to_string())?;
                            }
                            if matches!(mode, FloorMode::EndsWithBarriers | FloorMode::Isolated)
                                || (matches!(mode, FloorMode::PerNode) && i + 1 < count)
                            {
                                r.barrier();
                            }
                        }
                        if !matches!(mode, FloorMode::PerNode) {
                            r.timestamp("end")?;
                        }
                        Ok(())
                    })
                    .unwrap();
                let mean = report.timestamps.last().unwrap().1 / (1000.0 * f64::from(count));
                let first_us = if matches!(mode, FloorMode::PerNode | FloorMode::Isolated) {
                    report.timestamps[1].1 / 1000.0
                } else {
                    f64::NAN
                };
                println!("floor_sample\t{warm}\t{mode:?}\t{rep}\t{mean:.4}\t{first_us:.4}");
                averages.push(mean);
                first.push(first_us);
            }
            println!(
                "floor_median\t{warm}\t{mode:?}\t{:.4}\t{:.4}",
                median(averages),
                median(first),
            );
        }
    }
    drop(gpu);
    assert_no_validation_errors();
}
