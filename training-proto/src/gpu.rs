//! 識別器の wgpu 版(Metal、Vulkan、DirectX 12)。計算の内容は [`crate::critics::Critics::generator_pass`] と同じ。
//!
//! 切り出しの数と長さを固定して作るので、バッファと計算の段取りは最初に1回だけ用意する。波形から各識別器の
//! 入力を作る部分(周期の並べ替え、スペクトログラム)と、その逆伝播は CPU で行う。損失の値そのものは求めず、
//! 波形への勾配だけを返す。シェーダーは素直に書いただけで、まだ調整していない。

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::critics::{Critics, Kind, SLOPE};
use crate::stft::Spectrum;

const ROW: u32 = 64 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    ci: u32,
    h: u32,
    w: u32,
    co: u32,
    oh: u32,
    ow: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    flags: u32,
    row: u32,
    unused: u32,
    coef: f32,
    slope: f32,
    pad: [f32; 2],
}

struct Pass {
    pipeline: usize,
    bind: wgpu::BindGroup,
    elements: u32,
}

struct Net {
    input: wgpu::Buffer,
    /// 層の出力と、本物の音声の側の特徴の置き場(出力の層にはない)。
    copies: Vec<(wgpu::Buffer, wgpu::Buffer, u64)>,
    forward: Vec<Pass>,
    backward: Vec<Pass>,
    gradient: wgpu::Buffer,
    staging: wgpu::Buffer,
    input_len: usize,
}

pub struct GpuCritics {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: [wgpu::ComputePipeline; 3],
    nets: Vec<Net>,
    crops: usize,
    size: usize,
    pub adapter: String,
}

impl GpuCritics {
    /// `crops` 本、長さ `size` の切り出し専用に用意する。`weight` は特徴の一致の重み。
    pub fn new(critics: &Critics, crops: usize, size: usize, weight: f32) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter =
            pollster::block_on(instance.request_adapter(&options)).context("使える GPU が見つかりません")?;
        let info = adapter.get_info();
        // 大きい層は既定の上限(1つ128 MB)を超えるので、GPU が許す上限まで使う。
        let descriptor = wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))?;
        let module = device.create_shader_module(wgpu::include_wgsl!("critics.wgsl"));
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = [pipeline("forward"), pipeline("seed"), pipeline("backward")];
        let limit = device.limits().max_storage_buffer_binding_size;
        let storage = |len: usize| -> Result<wgpu::Buffer> {
            let bytes = 4 * len as u64;
            if bytes > limit {
                bail!(
                    "この GPU では1つのバッファが {limit} バイトまでです({bytes} バイト必要)。--crops を減らしてください"
                );
            }
            let usage =
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
            Ok(device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            }))
        };
        let constant = |data: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let uniform = |p: Params| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&p),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        // seed と forward は使わない束縛があるので、自動で作られる配置に合わせて番号を詰めずに渡す。
        let bind_at = |pipeline: usize, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipelines[pipeline].get_bind_group_layout(0),
                entries: &entries,
            })
        };

        let (count, layers) = (critics.nets.len() as f32, critics.feature_layers() as f32);
        let mut nets = Vec::new();
        for net in &critics.nets {
            let first = match &net.kind {
                Kind::Period(p) => (size.div_ceil(*p), *p),
                Kind::Spectrogram(stft) => (stft.frames(size), stft.bins()),
            };
            let mut dims = vec![first];
            for conv in &net.convs {
                dims.push(conv.out(*dims.last().expect("入力の大きさがある")));
            }
            let input_len = crops * first.0 * first.1;
            let input = storage(input_len)?;
            let gradient = storage(input_len)?;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4 * input_len as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let last = net.convs.len() - 1;
            let (mut acts, mut reals, mut deltas, mut weights) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (l, conv) in net.convs.iter().enumerate() {
                let len = crops * conv.co * dims[l + 1].0 * dims[l + 1].1;
                acts.push(storage(len)?);
                deltas.push(storage(len)?);
                if l < last {
                    reals.push(storage(len)?);
                }
                weights.push((constant(&conv.w), constant(&conv.b)));
            }
            let (mut forward, mut backward) = (Vec::new(), Vec::new());
            for (l, conv) in net.convs.iter().enumerate() {
                let ((h, w), (oh, ow)) = (dims[l], dims[l + 1]);
                let mut p = Params {
                    n: crops as u32,
                    ci: conv.ci as u32,
                    h: h as u32,
                    w: w as u32,
                    co: conv.co as u32,
                    oh: oh as u32,
                    ow: ow as u32,
                    kh: conv.kernel.0 as u32,
                    kw: conv.kernel.1 as u32,
                    sh: conv.stride.0 as u32,
                    sw: conv.stride.1 as u32,
                    ph: conv.pad.0 as u32,
                    pw: conv.pad.1 as u32,
                    flags: if l < last { 1 } else { 0 },
                    row: ROW,
                    slope: SLOPE,
                    ..Default::default()
                };
                let outputs = (crops * conv.co * oh * ow) as u32;
                let source = if l == 0 { &input } else { &acts[l - 1] };
                forward.push(Pass {
                    pipeline: 0,
                    bind: bind_at(
                        0,
                        &[
                            (0, &uniform(p)),
                            (1, source),
                            (2, &weights[l].0),
                            (3, &weights[l].1),
                            (5, &acts[l]),
                        ],
                    ),
                    elements: outputs,
                });
                if l == last {
                    p.coef = 2.0 / (crops * oh * ow) as f32 / count;
                    backward.push(Pass {
                        pipeline: 1,
                        bind: bind_at(1, &[(0, &uniform(p)), (1, &acts[l]), (5, &deltas[l])]),
                        elements: outputs,
                    });
                }
                // 入力側へ戻す。層 l-1 の出力に対しては、特徴の一致の勾配と活性化も掛ける。
                let inputs = (crops * conv.ci * h * w) as u32;
                if l == 0 {
                    p.flags = 0;
                    backward.push(Pass {
                        pipeline: 2,
                        bind: bind_at(
                            2,
                            &[
                                (0, &uniform(p)),
                                (1, &deltas[0]),
                                (2, &weights[0].0),
                                (3, &input),
                                (4, &input),
                                (5, &gradient),
                            ],
                        ),
                        elements: inputs,
                    });
                } else {
                    p.flags = 2;
                    p.coef = weight / inputs as f32 / layers;
                    let entries = [
                        (0, &uniform(p)),
                        (1, &deltas[l]),
                        (2, &weights[l].0),
                        (3, &acts[l - 1]),
                        (4, &reals[l - 1]),
                        (5, &deltas[l - 1]),
                    ];
                    backward.push(Pass { pipeline: 2, bind: bind_at(2, &entries), elements: inputs });
                }
            }
            // backward は、出力の層の勾配(seed)が先頭で、あとは層の逆順に実行する。
            let seed = backward.remove(backward.len() - 2);
            backward.reverse();
            backward.insert(0, seed);
            let copies = acts.iter().zip(&reals).map(|(a, r)| (a.clone(), r.clone(), a.size())).collect();
            nets.push(Net { input, copies, forward, backward, gradient, staging, input_len });
        }
        Ok(Self {
            device,
            queue,
            pipelines,
            nets,
            crops,
            size,
            adapter: format!("{} ({:?})", info.name, info.backend),
        })
    }

    fn run(&self, encoder: &mut wgpu::CommandEncoder, passes: &[Pass]) {
        // 入力と出力に同じバッファを使う段があるので、段ごとに区切る。
        for pass in passes {
            let mut compute = encoder.begin_compute_pass(&Default::default());
            compute.set_pipeline(&self.pipelines[pass.pipeline]);
            compute.set_bind_group(0, &pass.bind, &[]);
            compute.dispatch_workgroups(pass.elements.min(ROW).div_ceil(64), pass.elements.div_ceil(ROW), 1);
        }
    }

    /// 波形 `[crops × size]` を各識別器の入力にして送る。逆伝播で使うスペクトルを返す。
    fn upload(&self, critics: &Critics, waves: &[f32]) -> Vec<Vec<Option<Spectrum>>> {
        assert_eq!(waves.len(), self.crops * self.size, "切り出しの数か長さが、用意したものと違います");
        critics
            .nets
            .par_iter()
            .zip(&self.nets)
            .map(|(net, gpu)| {
                let mut all = Vec::with_capacity(gpu.input_len);
                let mut spectra = Vec::with_capacity(self.crops);
                for wave in waves.chunks_exact(self.size) {
                    let (input, _, spectrum) = net.input(wave);
                    all.extend_from_slice(&input);
                    spectra.push(spectrum);
                }
                self.queue.write_buffer(&gpu.input, 0, bytemuck::cast_slice(&all));
                spectra
            })
            .collect()
    }

    /// 本物の音声の切り出しを通し、特徴を GPU に置く。固定した識別器では、声ごとに1回で済む。
    pub fn set_real(&self, critics: &Critics, real: &[f32]) {
        self.upload(critics, real);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for net in &self.nets {
            self.run(&mut encoder, &net.forward);
            for (act, real, bytes) in &net.copies {
                encoder.copy_buffer_to_buffer(act, 0, real, 0, *bytes);
            }
        }
        self.queue.submit([encoder.finish()]);
    }

    /// 生成した切り出しに対する `敵対的損失 + weight × 特徴の一致` の、波形への勾配。
    pub fn generator_grad(&self, critics: &Critics, fake: &[f32]) -> Result<Vec<f32>> {
        let spectra = self.upload(critics, fake);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for net in &self.nets {
            self.run(&mut encoder, &net.forward);
            self.run(&mut encoder, &net.backward);
            encoder.copy_buffer_to_buffer(&net.gradient, 0, &net.staging, 0, net.staging.size());
        }
        self.queue.submit([encoder.finish()]);
        for net in &self.nets {
            net.staging.slice(..).map_async(wgpu::MapMode::Read, |result| result.expect("読み戻しの準備"));
        }
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let mut grad = vec![0.0; fake.len()];
        for ((net, gpu), spectra) in critics.nets.iter().zip(&self.nets).zip(&spectra) {
            let view = gpu.staging.slice(..).get_mapped_range()?;
            let values: &[f32] = bytemuck::cast_slice(&view);
            let per = gpu.input_len / self.crops;
            grad.par_chunks_exact_mut(self.size).zip(values.par_chunks_exact(per)).zip(spectra).for_each(
                |((dwave, d), spectrum)| match (&net.kind, spectrum) {
                    (Kind::Spectrogram(stft), Some(spectrum)) => stft.backward(spectrum, d, dwave),
                    _ => dwave.iter_mut().zip(d).for_each(|(a, b)| *a += b),
                },
            );
            drop(view);
            gpu.staging.unmap();
        }
        Ok(grad)
    }
}
