//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here, with their output computed.
//!
//! Three kinds of stream, all computed here:
//!
//! * Convolution with an impulse response, block of B = 512 or 1024 frames.
//!   The response arrives in the hardware's frequency-domain form: segments of
//!   2B floats, each B complex bins (real, imaginary; bins 0 to B-1 of a 2B-point
//!   FFT, the Nyquist bin left out) of the window `[h(p-1), h(p)]`, where h(p)
//!   is the response's p-th run of B samples and h(-1) is zero. So segment 0
//!   inverts to B zeros then h(0), and each segment's first half repeats the
//!   previous one's second half. Found from the GDK's convolution sample data
//!   (its two responses invert that way to within the dropped Nyquist bin) and
//!   matched to how the title activates its streams (`sub_14003B770`). An
//!   optional last segment that starts with the word 0xFFFFACE1 is the
//!   hardware's table for skipping quiet bins; it is not part of the response
//!   and is ignored (the full response is used). We invert each segment once at
//!   activation (the dropped Nyquist bin is recovered from the half that must
//!   equal the previous segment), then run a uniformly partitioned overlap-save
//!   convolution: output block n is the input convolved with h, no latency, the
//!   inverse FFT scaled by 1/2B so the wet level is that of h itself. That scale
//!   is inferred (the sample mixes wet and dry at equal weights and its
//!   responses have energy near 1), not measured on the console.
//! * Forward FFT of one block (B = 512, 1024 or 2048), optionally windowed by a
//!   multiplier block: B floats out, bins 0 to B/2-1 as (real, imaginary), or
//!   (magnitude, phase) with the polar option. Unnormalized.
//! * Inverse FFT: the reverse, scaled by 1/B.
//!
//! The title's convolution effect (`sub_1443B2A40`) writes the output block
//! over the voice's own channels, so a stream answered with silence silences
//! every sound that runs through it.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod fft;

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use fft::{C, Fft};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
const FORWARD_FFT: u32 = 2;
const INVERSE_FFT: u32 = 3;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;
const DEINTERLEAVED: u32 = 2;
const POLAR: u32 = 4;
const STEREO_RESPONSE: u32 = 8;
/// First word of the hardware's bin-skipping table after a response.
const REDUCTION_SIGNATURE: u32 = 0xFFFF_ACE1;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    options: u32,
    engine: Engine,
    status: Box<Status>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    /// Output gain at the block's first frame and after its last.
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    /// Forward FFT only: a block the input is multiplied by first (a window).
    multiplier: *const f32,
}

enum Engine {
    Convolve {
        fft: Fft,
        /// One per channel.
        channels: Vec<Convolver>,
        scratch: Vec<C>,
    },
    Forward {
        fft: Fft,
        scratch: Vec<C>,
    },
    Inverse {
        fft: Fft,
        scratch: Vec<C>,
    },
}

/// Uniformly partitioned overlap-save convolution of one channel.
struct Convolver {
    /// Spectra (bins 0 to B) of `[h(p), zeros]`, one per run of B samples.
    segments: Vec<Vec<C>>,
    /// Spectra (bins 0 to B) of the last inputs' windows `[x(n-1), x(n)]`, a ring.
    history: Vec<Vec<C>>,
    /// Where the newest window is in `history`.
    newest: usize,
    previous: Vec<f32>,
    sum: Vec<C>,
}

impl Convolver {
    fn new(response: &[Vec<f32>], fft: &Fft, scratch: &mut [C]) -> Convolver {
        let b = fft.len() / 2;
        let segments: Vec<Vec<C>> = response
            .iter()
            .map(|h| {
                for (i, s) in scratch.iter_mut().enumerate() {
                    *s = C::new(if i < b { h[i] } else { 0.0 }, 0.0);
                }
                fft.forward(scratch);
                scratch[..=b].to_vec()
            })
            .collect();
        Convolver {
            history: vec![vec![C::ZERO; b + 1]; segments.len()],
            segments,
            newest: 0,
            previous: vec![0.0; b],
            sum: vec![C::ZERO; b + 1],
        }
    }

    /// One block in, one block out (`input` and `output` are B frames of this channel).
    fn block(
        &mut self,
        fft: &Fft,
        scratch: &mut [C],
        input: impl Fn(usize) -> f32,
        mut output: impl FnMut(usize, f32),
    ) {
        let b = fft.len() / 2;
        let count = self.segments.len();
        if count == 0 {
            (0..b).for_each(|i| output(i, 0.0));
            return;
        }
        for i in 0..b {
            let x = input(i);
            scratch[i] = C::new(self.previous[i], 0.0);
            scratch[b + i] = C::new(x, 0.0);
            self.previous[i] = x;
        }
        fft.forward(scratch);
        self.newest = (self.newest + 1) % count;
        self.history[self.newest].copy_from_slice(&scratch[..=b]);
        self.sum.fill(C::ZERO);
        for (p, segment) in self.segments.iter().enumerate() {
            let x = &self.history[(self.newest + count - p) % count];
            for ((acc, &xk), &hk) in self.sum.iter_mut().zip(x).zip(segment) {
                let m = xk.mul(hk);
                acc.re += m.re;
                acc.im += m.im;
            }
        }
        scratch[..=b].copy_from_slice(&self.sum);
        for k in 1..b {
            scratch[2 * b - k] = self.sum[k].conj();
        }
        fft.inverse(scratch);
        let scale = 1.0 / (2 * b) as f32;
        for i in 0..b {
            output(i, scratch[b + i].re * scale);
        }
    }
}

/// The time-domain response, in runs of `b` samples, from the hardware's
/// segments (see the module comment). Trailing silent runs are dropped.
fn response_from_segments(floats: &[f32], b: usize, fft: &Fft, scratch: &mut [C]) -> Vec<Vec<f32>> {
    let width = 2 * b;
    let mut runs: Vec<Vec<f32>> = Vec::new();
    let mut previous = vec![0f32; b];
    for segment in floats.chunks_exact(width) {
        if segment[0].to_bits() == REDUCTION_SIGNATURE {
            break;
        }
        for k in 0..b {
            scratch[k] = C::new(segment[2 * k], segment[2 * k + 1]);
        }
        // Bin 0 of a real signal is real; the Nyquist bin is not stored.
        scratch[0].im = 0.0;
        scratch[b] = C::ZERO;
        for k in 1..b {
            scratch[width - k] = scratch[k].conj();
        }
        fft.inverse(scratch);
        let scale = 1.0 / width as f32;
        // The missing Nyquist bin adds c * (-1)^m over the whole window; the
        // first half must equal the previous run, which gives c.
        let sign = |n: usize| if n % 2 == 0 { 1.0f32 } else { -1.0 };
        let nyquist = (0..b)
            .map(|n| (scratch[n].re * scale - previous[n]) * sign(n))
            .sum::<f32>()
            / b as f32;
        let run: Vec<f32> = (0..b)
            .map(|n| scratch[b + n].re * scale - nyquist * sign(b + n))
            .collect();
        previous.copy_from_slice(&run);
        runs.push(run);
    }
    while runs
        .last()
        .is_some_and(|r| r.iter().all(|v| v.abs() < 1e-9))
    {
        runs.pop();
    }
    runs
}

/// Blocks computed, and the time spent on them (for the runtime's counters).
pub static COMPUTED: AtomicU64 = AtomicU64::new(0);
pub static NANOS: AtomicU64 = AtomicU64::new(0);

#[xh_guest::guest]
pub extern "win64" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

#[xh_guest::guest]
pub extern "win64" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        matches!(kind, FORWARD_FFT | INVERSE_FFT)
            && channels == 1
            && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

#[xh_guest::guest]
pub extern "win64" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let ir = desc.ir;
    let engine = engine(
        kind,
        options,
        frames as usize,
        channels as usize,
        ir,
        desc.ir_floats as usize,
    );
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        options,
        engine,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

#[xh_guest::guest]
pub extern "win64" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Blocks answered with silence: those of a convolution whose response is
/// missing or empty (for the runtime's counters).
pub static BLOCKS: AtomicU64 = AtomicU64::new(0);

/// The stream's engine, with the response (if any) read from title memory now:
/// the hardware takes its copy at activation, and titles may free theirs.
fn engine(
    kind: u32,
    options: u32,
    frames: usize,
    channels: usize,
    ir: *const f32,
    ir_floats: usize,
) -> Engine {
    match kind {
        CONVOLUTION => {
            let fft = Fft::new(2 * frames);
            let mut scratch = vec![C::ZERO; 2 * frames];
            let stereo_response = channels == 2 && options & STEREO_RESPONSE != 0;
            let read = |c: usize| -> Vec<Vec<f32>> {
                if ir.is_null() || ir_floats == 0 {
                    return Vec::new();
                }
                // SAFETY: the title's response: `ir_floats` floats per channel it holds.
                let floats =
                    unsafe { std::slice::from_raw_parts(ir.add(c * ir_floats), ir_floats) };
                response_from_segments(
                    floats,
                    frames,
                    &Fft::new(2 * frames),
                    &mut vec![C::ZERO; 2 * frames],
                )
            };
            let first = read(0);
            let second = if stereo_response { Some(read(1)) } else { None };
            let peak = first.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
            let energy: f32 = first.iter().flatten().map(|v| v * v).sum();
            tracing::info!(
                frames,
                channels,
                options,
                ir_floats,
                runs = first.len(),
                seconds = (first.len() * frames) as f32 / 48_000.0,
                peak,
                energy,
                "audio DSP convolution activated"
            );
            let mut list = vec![Convolver::new(&first, &fft, &mut scratch)];
            if channels == 2 {
                list.push(Convolver::new(
                    second.as_ref().unwrap_or(&first),
                    &fft,
                    &mut scratch,
                ));
            }
            Engine::Convolve {
                fft,
                channels: list,
                scratch,
            }
        }
        FORWARD_FFT => Engine::Forward {
            fft: Fft::new(frames),
            scratch: vec![C::ZERO; frames],
        },
        _ => Engine::Inverse {
            fft: Fft::new(frames),
            scratch: vec![C::ZERO; frames],
        },
    }
}

/// Computes one block of `stream` into the command's output.
fn compute(stream: &mut Stream, command: &Command) -> bool {
    let (frames, channels, options) = (
        stream.frames as usize,
        stream.channels as usize,
        stream.options,
    );
    if command.input.is_null() || command.output.is_null() {
        return false;
    }
    // SAFETY: the title's blocks: one block of the stream each, in the memory
    // it registered with the DSP. Input and output never overlap in a block.
    let (input, output) = unsafe {
        (
            std::slice::from_raw_parts(command.input, frames * channels),
            std::slice::from_raw_parts_mut(command.output, frames * channels),
        )
    };
    match &mut stream.engine {
        Engine::Convolve {
            fft,
            channels: list,
            scratch,
        } => {
            if list.iter().all(|c| c.segments.is_empty()) {
                output.fill(0.0);
                return false;
            }
            let deinterleaved = options & DEINTERLEAVED != 0 || channels == 1;
            let at = |c: usize, i: usize| {
                if deinterleaved {
                    c * frames + i
                } else {
                    i * channels + c
                }
            };
            for (c, conv) in list.iter_mut().enumerate() {
                conv.block(
                    fft,
                    scratch,
                    |i| input[at(c, i)],
                    |i, v| output[at(c, i)] = v,
                );
            }
            let (begin, end) = (command.gains[0], command.gains[1]);
            if begin != 1.0 || end != 1.0 {
                let step = (end - begin) / frames as f32;
                for c in 0..channels {
                    for i in 0..frames {
                        output[at(c, i)] *= begin + i as f32 * step;
                    }
                }
            }
        }
        Engine::Forward { fft, scratch } => {
            for (i, s) in scratch.iter_mut().enumerate() {
                let w = if command.multiplier.is_null() {
                    1.0
                } else {
                    // SAFETY: one block, like the input.
                    unsafe { *command.multiplier.add(i) }
                };
                *s = C::new(input[i] * w, 0.0);
            }
            fft.forward(scratch);
            for k in 0..frames / 2 {
                let z = scratch[k];
                let (a, b) = if options & POLAR != 0 {
                    (z.re.hypot(z.im), z.im.atan2(z.re))
                } else {
                    (z.re, z.im)
                };
                output[2 * k] = a;
                output[2 * k + 1] = b;
            }
        }
        Engine::Inverse { fft, scratch } => {
            let n = frames;
            for k in 0..n / 2 {
                let (a, b) = (input[2 * k], input[2 * k + 1]);
                scratch[k] = if options & POLAR != 0 {
                    C::new(a * b.cos(), a * b.sin())
                } else {
                    C::new(a, b)
                };
            }
            scratch[0].im = 0.0;
            scratch[n / 2] = C::ZERO;
            for k in 1..n / 2 {
                scratch[n - k] = scratch[k].conj();
            }
            fft.inverse(scratch);
            let scale = 1.0 / n as f32;
            for (o, s) in output.iter_mut().zip(scratch.iter()) {
                *o = s.re * scale;
            }
        }
    }
    true
}

/// Completes the command at once, its output computed.
#[xh_guest::guest]
pub extern "win64" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let started = std::time::Instant::now();
    if compute(stream, command) {
        COMPUTED.fetch_add(1, Relaxed);
    } else {
        BLOCKS.fetch_add(1, Relaxed);
    }
    NANOS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            multiplier: std::ptr::null(),
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        // An all-zero response: silence, counted as such.
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
    /// The hardware's segments for `h`, made with a plain DFT in f64 (not the
    /// module's FFT): segment p is the 2b-point DFT of `[h(p-1), h(p)]`, bins
    /// 0 to b-1, interleaved real and imaginary.
    fn hardware_segments(h: &[f32], b: usize) -> Vec<f32> {
        let runs = h.len().div_ceil(b);
        let run = |p: isize, i: usize| -> f64 {
            if p < 0 {
                return 0.0;
            }
            h.get(p as usize * b + i).copied().unwrap_or(0.0) as f64
        };
        let n = 2 * b;
        let mut out = Vec::with_capacity(runs * n);
        for p in 0..runs as isize {
            let window: Vec<f64> = (0..n)
                .map(|m| if m < b { run(p - 1, m) } else { run(p, m - b) })
                .collect();
            for k in 0..b {
                let (mut re, mut im) = (0f64, 0f64);
                for (m, &v) in window.iter().enumerate() {
                    if v == 0.0 {
                        continue;
                    }
                    let a = -2.0 * std::f64::consts::PI * ((k * m) % n) as f64 / n as f64;
                    re += v * a.cos();
                    im += v * a.sin();
                }
                out.push(re as f32);
                out.push(im as f32);
            }
        }
        out
    }

    fn direct(x: &[f32], h: &[f32]) -> Vec<f32> {
        (0..x.len())
            .map(|i| {
                (0..h.len().min(i + 1))
                    .map(|j| x[i - j] as f64 * h[j] as f64)
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn convolution_matches_direct_convolution_with_the_title_layout() {
        let b = 512;
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                8,
                2,
                &mut dsp
            ),
            S_OK
        );
        // A decaying stereo response of 2.5 runs, with the hardware's
        // bin-skipping table after each channel (which must be ignored).
        let len = b * 5 / 2;
        let left: Vec<f32> = noise(len, 1)
            .iter()
            .enumerate()
            .map(|(i, v)| v * (-(i as f32) / 300.0).exp())
            .collect();
        let right: Vec<f32> = noise(len, 2)
            .iter()
            .enumerate()
            .map(|(i, v)| v * (-(i as f32) / 200.0).exp())
            .collect();
        let table = |segs: &mut Vec<f32>| {
            let mut block = vec![0f32; 2 * b];
            block[0] = f32::from_bits(REDUCTION_SIGNATURE);
            block[1] = f32::from_bits(0x0008_0180);
            segs.extend(block);
        };
        let mut l = hardware_segments(&left, b);
        table(&mut l);
        let mut r = hardware_segments(&right, b);
        table(&mut r);
        let per_channel = l.len();
        let ir: Vec<f32> = l.into_iter().chain(r).collect();
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: DEINTERLEAVED | STEREO_RESPONSE,
            frames: b as u32,
            channels: 2,
            ir_floats: per_channel as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let blocks = 6;
        let xl = noise(blocks * b, 3);
        let xr = noise(blocks * b, 4);
        let (mut yl, mut yr) = (Vec::new(), Vec::new());
        for n in 0..blocks {
            let mut input = xl[n * b..(n + 1) * b].to_vec();
            input.extend_from_slice(&xr[n * b..(n + 1) * b]);
            let mut output = vec![9f32; 2 * b];
            let command = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                multiplier: std::ptr::null(),
            };
            let mut ticket = 0;
            assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
            assert_eq!(ticket, n as u32 + 1);
            yl.extend_from_slice(&output[..b]);
            yr.extend_from_slice(&output[b..]);
        }
        for (got, want) in [(yl, direct(&xl, &left)), (yr, direct(&xr, &right))] {
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let level = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
            assert!(
                worst < 1e-4 * level.max(1.0),
                "worst error {worst} at level {level}"
            );
        }

        // Gains ramp the output from the first gain to the second.
        let input = vec![0f32; 2 * b];
        let mut output = vec![0f32; 2 * b];
        let command = Command {
            gains: [0.0, 0.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            multiplier: std::ptr::null(),
        };
        assert_eq!(
            XDspSubmitCommand(stream, &command, std::ptr::null_mut()),
            S_OK
        );
        assert!(
            output.iter().all(|&v| v == 0.0),
            "a zero gain leaves silence"
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn forward_and_inverse_fft_blocks() {
        let b = 512;
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                0,
                8,
                1,
                &mut dsp
            ),
            S_OK
        );
        let activate = |kind| {
            let desc = StreamDesc {
                kind,
                options: 0,
                frames: b as u32,
                channels: 1,
                ir_floats: 0,
                ir: std::ptr::null(),
            };
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            stream
        };
        let (forward, inverse) = (activate(FORWARD_FFT), activate(INVERSE_FFT));
        let x = noise(b, 5);
        let window: Vec<f32> = (0..b)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / b as f32).cos())
            .collect();
        let mut spectrum = vec![0f32; b];
        let command = Command {
            gains: [1.0, 1.0],
            input: x.as_ptr(),
            output: spectrum.as_mut_ptr(),
            multiplier: window.as_ptr(),
        };
        assert_eq!(
            XDspSubmitCommand(forward, &command, std::ptr::null_mut()),
            S_OK
        );
        for k in [0usize, 1, 7, 100, b / 2 - 1] {
            let (mut re, mut im) = (0f64, 0f64);
            for i in 0..b {
                let a = -2.0 * std::f64::consts::PI * ((k * i) % b) as f64 / b as f64;
                let v = (x[i] * window[i]) as f64;
                re += v * a.cos();
                im += v * a.sin();
            }
            assert!(
                (spectrum[2 * k] as f64 - re).abs() < 1e-3
                    && (spectrum[2 * k + 1] as f64 - im).abs() < 1e-3,
                "bin {k}"
            );
        }
        // Back again: the windowed block, less its (dropped) Nyquist bin.
        let mut back = vec![0f32; b];
        let command = Command {
            gains: [1.0, 1.0],
            input: spectrum.as_ptr(),
            output: back.as_mut_ptr(),
            multiplier: std::ptr::null(),
        };
        assert_eq!(
            XDspSubmitCommand(inverse, &command, std::ptr::null_mut()),
            S_OK
        );
        let nyquist: f32 = (0..b)
            .map(|i| x[i] * window[i] * if i % 2 == 0 { 1.0 } else { -1.0 })
            .sum::<f32>()
            / b as f32;
        for i in 0..b {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            assert!(
                (back[i] - (x[i] * window[i] - nyquist * sign)).abs() < 1e-4,
                "sample {i}"
            );
        }
        assert_eq!(XDspDeactivate(forward), S_OK);
        assert_eq!(XDspDeactivate(inverse), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
