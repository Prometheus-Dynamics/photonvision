//! One camera, read through the Styx service. Detection runs on ISP output 0 (the NV12 picture the
//! PiSP back end or the soft ISP made, at the camera's full size), paired with ISP output 1 (the
//! pyramid level, 640x400) by frame id: one ISP job publishes both, they share the raw frame's
//! sequence, carry the same metadata and the same made-by. The control socket sets controls and
//! lists cameras. PV never opens a camera itself.
//!
//! Socket metadata carries the exposure and four diagnostic stamps, the
//! controls in force and the made-by byte. The Java record keeps four stage slots.
//!
//! The vision thread only detects: both streams are encoded on threads of their own, at most
//! [`STREAM_FPS`] frames a second, only while someone watches, and from the newest frame only (a
//! slow viewer never holds up capture or detection).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::collections::VecDeque;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use styx_control_client::ControlClient;
use styx_controls::{Control, ControlValue, FrameMetadata, Hop, MadeBy};
use styx_format::FourCc;
use styx_frame::FrameLease;
use styx_jpeg::{JpegEncoder, PlanarInput};
use styx_socket::{Frame, Next, ReadError, Reader, StreamEnd, Torn};

use crate::calibrate::{Board, BoardDetection, BoardDetector, PreviewPass};
use crate::config::PipelineConfig;
use crate::detect::{Detections, Detector, Overlay};
use crate::geometry::{Rotation, rotate_plane};
use crate::overlay::{self, BoardOverlay, Canvas};
use crate::pack::{self, BoardRecord, FrameRecord, STAGES};

/// The raw preview: downscales frames wider than 640 pixels, rotates per session orientation,
/// 30 fps, JPEG quality 70 (encoded off the vision thread in full colour for NV12/I420).
const PREVIEW_SCALE_WIDTH: u32 = 640;
const SNAPSHOT_QUALITY: u8 = 85;
const PREVIEW_QUALITY: u8 = 70;
/// Most frames a second either stream sends (the link to the viewer is the limit, not the
/// camera: 120 fps of JPEGs swamps it).
pub const STREAM_FPS: f32 = 30.0;
const PROCESSED_QUALITY: u8 = 70;
/// A stream nobody asked for in this long stops being produced.
const WATCH_TIMEOUT_NS: u64 = 2_000_000_000;
/// How long `open` waits for the service to answer a socket (its offer comes on connect).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// The environment variable naming the service's control socket; the service's default.
const CONTROL_SOCKET_ENV: &str = "PHOTON_STYX_CONTROL_SOCKET";
const DEFAULT_CONTROL_SOCKET: &str = "/run/styx/control.sock";
/// The socket of ISP output 1 for a camera: the camera's socket with `.isp1.sock` in place of
/// `.sock` (the service's `isp_socket`).
const LEVEL_EXTENSION: &str = "isp1.sock";

/// Control kinds for [`Session::set_control`] (mirrored in `StyxJNI.java`).
pub const CONTROL_EXPOSURE_US: i32 = 1;
pub const CONTROL_GAIN: i32 = 2;
pub const CONTROL_AE: i32 = 3;
pub const CONTROL_EV: i32 = 4;
pub const CONTROL_FPS: i32 = 5;
pub const CONTROL_AWB: i32 = 6;
pub const CONTROL_COLOUR_TEMPERATURE: i32 = 7;
pub const CONTROL_RED_GAIN: i32 = 8;
pub const CONTROL_BLUE_GAIN: i32 = 9;
pub const CONTROL_BRIGHTNESS: i32 = 10;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the pairer emits for detection: an ISP output 0 frame with its output 1 level when they
/// paired, or the frame alone (`None`) when its level did not arrive in time.
pub type Emit<F, L> = (F, Option<L>);

/// Pairs a camera's ISP output 0 frames with their output 1 levels by frame id, whichever of the
/// two arrives first. Pure: the readers feed it, and the tests drive it with plain values.
///
/// - Each side is held until its partner arrives, or until the next output 0 frame id arrives,
///   whichever comes first. A frame still unpaired then goes to detection without its level, so
///   no frame waits longer than the next one. A level held past its frame's time is dropped.
/// - A level pairs only with the frame of its own id and the same made-by.
/// - An id going backwards (a restart of the camera's sequence), or a stall or resume edge, emits
///   the held frame unpaired and drops the held level ([`Pairer::flush`]).
/// - A camera's own frame (made by the camera, not an ISP) is never a level.
pub struct Pairer<F, L> {
    frame: Option<(u64, MadeBy, F)>,
    level: Option<(u64, MadeBy, L)>,
    last_frame: Option<u64>,
    paired: u64,
    unpaired: u64,
    dropped: u64,
}

impl<F, L> Default for Pairer<F, L> {
    fn default() -> Self {
        Self { frame: None, level: None, last_frame: None, paired: 0, unpaired: 0, dropped: 0 }
    }
}

impl<F, L> Pairer<F, L> {
    /// An output 0 frame `id`, made by `made`. Returns what is now ready for detection.
    pub fn push_frame(&mut self, id: u64, made: MadeBy, frame: F) -> Vec<Emit<F, L>> {
        let mut out = Vec::new();
        if self.last_frame.is_some_and(|last| id < last) {
            // The sequence went backwards: the camera restarted.
            out.extend(self.flush());
        }
        self.last_frame = Some(id);
        // The held frame's level did not come before this frame: it goes to detection alone.
        if let Some((_, _, previous)) = self.frame.take() {
            self.unpaired += 1;
            out.push((previous, None));
        }
        if let Some((lid, lmade, level)) = self.level.take() {
            if lid == id && lmade == made {
                self.paired += 1;
                out.push((frame, Some(level)));
                return out;
            }
            if lid <= id {
                // Its frame went by, or it disagrees on made-by: dropped.
                self.dropped += 1;
            } else {
                // A level for a later frame: held for that frame.
                self.level = Some((lid, lmade, level));
            }
        }
        self.frame = Some((id, made, frame));
        out
    }

    /// An output 1 level `id`, made by `made`. Returns what is now ready for detection.
    pub fn push_level(&mut self, id: u64, made: MadeBy, level: L) -> Vec<Emit<F, L>> {
        if made == MadeBy::Camera {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some((fid, fmade, frame)) = self.frame.take() {
            if fid == id && fmade == made {
                self.paired += 1;
                out.push((frame, Some(level)));
                return out;
            }
            if fid > id {
                // Late: its frame already went to detection (or never existed).
                self.dropped += 1;
                self.frame = Some((fid, fmade, frame));
                return out;
            }
            // The held frame's level is not this one (older, or another made-by): the frame goes alone.
            self.unpaired += 1;
            out.push((frame, None));
        }
        match self.level.take() {
            Some((lid, lmade, held)) if lid > id => {
                // A newer level is held: this one is late for it.
                self.dropped += 1;
                self.level = Some((lid, lmade, held));
            }
            Some((_, _, _)) => {
                // An older level, replaced by this one.
                self.dropped += 1;
                self.level = Some((id, made, level));
            }
            None => self.level = Some((id, made, level)),
        }
        out
    }

    /// Emits the held frame unpaired and drops the held level: a stall or resume edge, or a
    /// restart. The counts stay.
    pub fn flush(&mut self) -> Vec<Emit<F, L>> {
        let mut out = Vec::new();
        if let Some((_, _, frame)) = self.frame.take() {
            self.unpaired += 1;
            out.push((frame, None));
        }
        if self.level.take().is_some() {
            self.dropped += 1;
        }
        self.last_frame = None;
        out
    }

    /// (paired, frames sent without a level, levels dropped).
    pub fn counts(&self) -> (u64, u64, u64) {
        (self.paired, self.unpaired, self.dropped)
    }
}

/// A frame for the processed stream: a share of the level (or of the raw frame when no level
/// came) and what to draw on it.
struct Job {
    frame: FrameLease<()>,
    overlays: Vec<Overlay>,
    board_overlay: Option<BoardOverlay>,
    draw: bool,
    full_width: usize,
    full_height: usize,
    rotation: Rotation,
}

struct RawJob {
    frame: Frame,
    rotation: Rotation,
}

#[derive(Default)]
struct RawScratch {
    src_y: Vec<u8>,
    src_u: Vec<u8>,
    src_v: Vec<u8>,
    rot_y: Vec<u8>,
    rot_u: Vec<u8>,
    rot_v: Vec<u8>,
}

enum ExtractedPlanes {
    I420 { w: usize, h: usize, cw: usize, ch: usize, format: styx_format::MediaFormat },
    Gray { w: usize, h: usize, format: styx_format::MediaFormat },
}

/// Extracts Y (and U/V for NV12/I420) from `frame`, downscaling integer-step to at most
/// `max_width` wide, into `scratch.src_*`. Called while holding the frame lease so the ring slot
/// can be released before rotation and JPEG encoding.
fn extract_raw_planes(frame: &FrameLease<()>, max_width: usize, scratch: &mut RawScratch) -> Option<ExtractedPlanes> {
    let format = *frame.format();
    let w = format.resolution.width.get() as usize;
    let h = format.resolution.height.get() as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let step = if w > max_width { w.div_ceil(max_width) } else { 1 };
    let read = frame.read()?;
    match format.code {
        FourCc::NV12 => {
            let y_plane = read.plane(0)?;
            let uv_plane = read.plane(1)?;
            let sw = (w / step) & !1;
            let sh = (h / step) & !1;
            if sw == 0 || sh == 0 {
                return None;
            }
            let (cw, ch) = (sw / 2, sh / 2);
            scratch.src_y.clear();
            scratch.src_y.reserve(sw * sh);
            if step == 1 {
                for y in 0..sh {
                    let row = y * y_plane.stride;
                    scratch.src_y.extend_from_slice(y_plane.data.get(row..row + sw)?);
                }
            } else {
                for y in 0..sh {
                    let row = (y * step) * y_plane.stride;
                    let src_row = y_plane.data.get(row..row + sw * step)?;
                    for x in 0..sw {
                        scratch.src_y.push(src_row[x * step]);
                    }
                }
            }
            scratch.src_u.clear();
            scratch.src_u.reserve(cw * ch);
            scratch.src_v.clear();
            scratch.src_v.reserve(cw * ch);
            for cy in 0..ch {
                let row = (cy * step) * uv_plane.stride;
                let uv_row = uv_plane.data.get(row..row + cw * step * 2)?;
                for cx in 0..cw {
                    let off = cx * step * 2;
                    scratch.src_u.push(uv_row[off]);
                    scratch.src_v.push(uv_row[off + 1]);
                }
            }
            Some(ExtractedPlanes::I420 { w: sw, h: sh, cw, ch, format })
        }
        FourCc::I420 | FourCc::YU12 => {
            let y_plane = read.plane(0)?;
            let u_plane = read.plane(1)?;
            let v_plane = read.plane(2)?;
            let sw = (w / step) & !1;
            let sh = (h / step) & !1;
            if sw == 0 || sh == 0 {
                return None;
            }
            let (cw, ch) = (sw / 2, sh / 2);
            scratch.src_y.clear();
            scratch.src_y.reserve(sw * sh);
            for y in 0..sh {
                let row = (y * step) * y_plane.stride;
                let src_row = y_plane.data.get(row..row + sw * step)?;
                if step == 1 {
                    scratch.src_y.extend_from_slice(src_row);
                } else {
                    for x in 0..sw {
                        scratch.src_y.push(src_row[x * step]);
                    }
                }
            }
            scratch.src_u.clear();
            scratch.src_u.reserve(cw * ch);
            scratch.src_v.clear();
            scratch.src_v.reserve(cw * ch);
            for cy in 0..ch {
                let u_row_off = (cy * step) * u_plane.stride;
                let v_row_off = (cy * step) * v_plane.stride;
                let u_row = u_plane.data.get(u_row_off..u_row_off + cw * step)?;
                let v_row = v_plane.data.get(v_row_off..v_row_off + cw * step)?;
                if step == 1 {
                    scratch.src_u.extend_from_slice(u_row);
                    scratch.src_v.extend_from_slice(v_row);
                } else {
                    for cx in 0..cw {
                        scratch.src_u.push(u_row[cx * step]);
                        scratch.src_v.push(v_row[cx * step]);
                    }
                }
            }
            Some(ExtractedPlanes::I420 { w: sw, h: sh, cw, ch, format })
        }
        _ => {
            let y_plane = read.plane(0)?;
            let sw = w / step;
            let sh = h / step;
            if sw == 0 || sh == 0 {
                return None;
            }
            scratch.src_y.clear();
            scratch.src_y.reserve(sw * sh);
            for y in 0..sh {
                let row = (y * step) * y_plane.stride;
                let src_row = y_plane.data.get(row..row + sw * step)?;
                if step == 1 {
                    scratch.src_y.extend_from_slice(src_row);
                } else {
                    for x in 0..sw {
                        scratch.src_y.push(src_row[x * step]);
                    }
                }
            }
            Some(ExtractedPlanes::Gray { w: sw, h: sh, format })
        }
    }
}

fn encode_extracted_raw(
    encoder: &mut JpegEncoder,
    planes: ExtractedPlanes,
    rotation: Rotation,
    scratch: &mut RawScratch,
    jpeg: &mut Vec<u8>,
) -> Result<(), String> {
    match planes {
        ExtractedPlanes::I420 { w, h, cw, ch, format } => {
            encoder.set_source(format.color, format.range);
            let (rw, rh) = rotate_plane(&scratch.src_y, w, h, rotation, &mut scratch.rot_y);
            let (rcw, _) = rotate_plane(&scratch.src_u, cw, ch, rotation, &mut scratch.rot_u);
            let _ = rotate_plane(&scratch.src_v, cw, ch, rotation, &mut scratch.rot_v);
            let input = PlanarInput::I420 {
                y: &scratch.rot_y,
                u: &scratch.rot_u,
                v: &scratch.rot_v,
                width: rw,
                height: rh,
                y_stride: rw,
                c_stride: rcw,
            };
            encoder.encode(&input, jpeg).map_err(|e| format!("{e:?}"))
        }
        ExtractedPlanes::Gray { w, h, format } => {
            encoder.set_source(format.color, format.range);
            let (rw, rh) = rotate_plane(&scratch.src_y, w, h, rotation, &mut scratch.rot_y);
            let input = PlanarInput::Gray {
                y: &scratch.rot_y,
                width: rw,
                height: rh,
                stride: rw,
            };
            encoder.encode(&input, jpeg).map_err(|e| format!("{e:?}"))
        }
    }
}

/// The raw preview's encoder thread and its hand-offs (full-colour NV12/I420 or greyscale,
/// downscaled and rotated off the vision thread, only while someone watches).
struct RawPreview {
    job: Mutex<Option<RawJob>>,
    job_ready: Condvar,
    out: Mutex<Latest>,
    out_ready: Condvar,
    watched_until: AtomicU64,
    last_offer: AtomicU64,
    stop: AtomicBool,
}

impl RawPreview {
    fn new() -> Self {
        Self {
            job: Mutex::new(None),
            job_ready: Condvar::new(),
            out: Mutex::new(Latest { seq: 0, taken: 0, jpeg: Vec::new() }),
            out_ready: Condvar::new(),
            watched_until: AtomicU64::new(0),
            last_offer: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        }
    }

    fn due(&self, now: u64) -> bool {
        if now > self.watched_until.load(Ordering::Relaxed) {
            return false;
        }
        let interval = (1e9 / f64::from(STREAM_FPS)) as u64;
        let last = self.last_offer.load(Ordering::Relaxed);
        if now.saturating_sub(last) + interval / 8 < interval {
            return false;
        }
        self.last_offer.store(now, Ordering::Relaxed);
        true
    }

    fn put(&self, job: RawJob) {
        let replaced = lock(&self.job).replace(job);
        self.job_ready.notify_one();
        drop(replaced);
    }

    fn run(&self) {
        let mut encoder = JpegEncoder::new(PREVIEW_QUALITY);
        // SAFETY: setpriority on this thread (who = 0 is the calling thread on Linux).
        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
        let mut scratch = RawScratch::default();
        let mut jpeg = Vec::new();
        loop {
            let job = {
                let mut slot = lock(&self.job);
                loop {
                    if self.stop.load(Ordering::Acquire) {
                        return;
                    }
                    if let Some(job) = slot.take() {
                        break job;
                    }
                    slot = self.job_ready.wait(slot).unwrap_or_else(|e| e.into_inner());
                }
            };
            let extracted = extract_raw_planes(job.frame.lease(), PREVIEW_SCALE_WIDTH as usize, &mut scratch);
            let intact = job.frame.check().is_ok();
            // Release the ring frame back to styx-service before rotation and JPEG encoding.
            drop(job.frame);
            if !intact {
                continue;
            }
            let Some(planes) = extracted else {
                continue;
            };
            if let Err(e) = encode_extracted_raw(&mut encoder, planes, job.rotation, &mut scratch, &mut jpeg) {
                eprintln!("photonstyx: raw preview encode failed: {e}");
                continue;
            }
            let mut out = lock(&self.out);
            out.seq += 1;
            std::mem::swap(&mut out.jpeg, &mut jpeg);
            drop(out);
            self.out_ready.notify_all();
        }
    }
}

struct Latest {
    seq: u64,
    taken: u64,
    jpeg: Vec<u8>,
}

/// The processed stream's encoder thread and its hand-offs.
struct Processed {
    job: Mutex<Option<Job>>,
    job_ready: Condvar,
    out: Mutex<Latest>,
    out_ready: Condvar,
    /// CLOCK_MONOTONIC ns until which someone watches (see [`WATCH_TIMEOUT_NS`]).
    watched_until: AtomicU64,
    /// CLOCK_MONOTONIC ns of the last frame handed to the encoder (the rate cap).
    last_offer: AtomicU64,
    stop: AtomicBool,
}

impl Processed {
    fn new() -> Self {
        Self {
            job: Mutex::new(None),
            job_ready: Condvar::new(),
            out: Mutex::new(Latest { seq: 0, taken: 0, jpeg: Vec::new() }),
            out_ready: Condvar::new(),
            watched_until: AtomicU64::new(0),
            last_offer: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        }
    }

    /// Read-only check whether the vision thread should hand a frame over (watched, and due by the
    /// rate cap) without advancing `last_offer`.
    fn is_due(&self, now: u64) -> bool {
        if now > self.watched_until.load(Ordering::Relaxed) {
            return false;
        }
        let interval = (1e9 / f64::from(STREAM_FPS)) as u64;
        let last = self.last_offer.load(Ordering::Relaxed);
        // A little slack, so a 60 fps camera is not halved to 20 fps by jitter.
        now.saturating_sub(last) + interval / 8 >= interval
    }

    fn mark_offered(&self, now: u64) {
        self.last_offer.store(now, Ordering::Relaxed);
    }

    fn put(&self, job: Job) {
        let replaced = lock(&self.job).replace(job);
        self.job_ready.notify_one();
        drop(replaced);
    }

    fn run(&self) {
        let mut encoder = JpegEncoder::new(PROCESSED_QUALITY);
        // Lower than the vision thread (as Styx's preview thread is).
        // SAFETY: setpriority on this thread (who = 0 is the calling thread on Linux).
        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
        let (mut src_luma, mut luma, mut u, mut v, mut jpeg) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        loop {
            let job = {
                let mut slot = lock(&self.job);
                loop {
                    if self.stop.load(Ordering::Acquire) {
                        return;
                    }
                    if let Some(job) = slot.take() {
                        break job;
                    }
                    slot = self.job_ready.wait(slot).unwrap_or_else(|e| e.into_inner());
                }
            };
            let Some((raw_w, raw_h)) = copy_luma(&job.frame, &mut src_luma) else {
                continue;
            };
            // The frame's buffer goes back to the service before rotation, drawing and encoding.
            drop(job.frame);
            let (width, height) = rotate_plane(&src_luma, raw_w, raw_h, job.rotation, &mut luma);
            let scale_x = width as f64 / job.full_width.max(1) as f64;
            let scale_y = height as f64 / job.full_height.max(1) as f64;
            let mut canvas = Canvas::grey(std::mem::take(&mut luma), width, height, std::mem::take(&mut u), std::mem::take(&mut v));
            if job.draw {
                overlay::draw(&mut canvas, &job.overlays, scale_x, scale_y);
            }
            if let Some(board_overlay) = &job.board_overlay {
                overlay::draw_board(&mut canvas, board_overlay, scale_x, scale_y);
            }
            let (cw, _) = Canvas::chroma_size(width, height);
            let input = PlanarInput::I420 {
                y: &canvas.y,
                u: &canvas.u,
                v: &canvas.v,
                width,
                height,
                y_stride: width,
                c_stride: cw,
            };
            let encoded = encoder.encode(&input, &mut jpeg);
            (luma, u, v) = (canvas.y, canvas.u, canvas.v);
            if let Err(e) = encoded {
                eprintln!("photonstyx: processed stream encode failed: {e:?}");
                continue;
            }
            let mut out = lock(&self.out);
            out.seq += 1;
            std::mem::swap(&mut out.jpeg, &mut jpeg);
            drop(out);
            self.out_ready.notify_all();
        }
    }
}

/// A board detection for both the packed snapshot record and the live processed preview overlay.
/// Coordinates are rotated into `rotation`'s frame. A failed detection is logged and reported as
/// not found, so one bad frame never stops the stream.
fn detect_board_with_overlay(
    detector: &mut BoardDetector,
    frame: &FrameLease<()>,
    width: i32,
    height: i32,
    rotation: Rotation,
) -> (BoardRecord, Option<BoardOverlay>) {
    let inner = detector.inner_size();
    board_record_and_overlay(inner, detector.detect_preview(frame), width, height, rotation)
}

/// [`detect_board_with_overlay`] for a detection already made, on a `width` x `height` image.
fn board_record_and_overlay(
    (inner_cols, inner_rows): (usize, usize),
    detected: Result<Option<BoardDetection>, String>,
    width: i32,
    height: i32,
    rotation: Rotation,
) -> (BoardRecord, Option<BoardOverlay>) {
    let (wf, hf) = (f64::from(width), f64::from(height));
    match detected {
        Ok(Some(found)) => {
            let ids: Vec<i32> = found.ids.iter().map(|&id| id as i32).collect();
            let mut corners: Vec<[f64; 2]> = found.corners.iter().map(|c| [c.u, c.v]).collect();
            let mut marker_quads = found.marker_quads;
            if rotation != Rotation::Deg0 {
                for c in &mut corners {
                    let (u, v) = rotation.rotate_point(c[0], c[1], wf, hf);
                    *c = [u, v];
                }
                for quad in &mut marker_quads {
                    for k in 0..4 {
                        let (u, v) = rotation.rotate_point(quad[2 * k], quad[2 * k + 1], wf, hf);
                        quad[2 * k] = u;
                        quad[2 * k + 1] = v;
                    }
                }
            }
            let overlay = BoardOverlay {
                valid: found.valid,
                inner_cols,
                inner_rows,
                ids: ids.clone(),
                corners: corners.clone(),
                marker_quads,
            };
            let record = if found.valid {
                BoardRecord {
                    found: true,
                    ids,
                    corners,
                }
            } else {
                BoardRecord::default()
            };
            (record, Some(overlay))
        }
        Ok(None) => (BoardRecord::default(), None),
        Err(e) => {
            eprintln!("photonstyx: board detection failed: {e}");
            (BoardRecord::default(), None)
        }
    }
}

/// Encodes `frame` at full resolution (rotated per `rotation`) as a JPEG for a calibration snapshot.
fn encode_full_snapshot_jpeg(frame: &FrameLease<()>, rotation: Rotation) -> Option<Vec<u8>> {
    let mut scratch = RawScratch::default();
    let planes = extract_raw_planes(frame, usize::MAX, &mut scratch)?;
    let mut encoder = JpegEncoder::new(SNAPSHOT_QUALITY);
    let mut jpeg = Vec::new();
    match encode_extracted_raw(&mut encoder, planes, rotation, &mut scratch, &mut jpeg) {
        Ok(()) => Some(jpeg),
        Err(e) => {
            eprintln!("photonstyx: calibration snapshot JPEG encode failed: {e}");
            None
        }
    }
}

/// The luma plane of `frame` packed into `out`, every row and column: no decimation, the level
/// is already the size the processed stream shows. Expand limited luma before
/// drawing so the overlay colours stay in the canvas's full-range JFIF space.
fn copy_luma(frame: &FrameLease<()>, out: &mut Vec<u8>) -> Option<(usize, usize)> {
    let width = frame.format().resolution.width.get() as usize;
    let height = frame.format().resolution.height.get() as usize;
    let plane = *frame.layouts().first()?;
    let read = frame.read()?;
    let data = read.bytes();
    out.clear();
    out.reserve(width * height);
    for y in 0..height {
        let row = plane.offset + y * plane.stride;
        out.extend_from_slice(data.get(row..row + width)?);
    }
    if frame.format().range == styx_format::ColorRange::Limited {
        for y in out {
            let level = u32::from(y.saturating_sub(16));
            *y = ((level * 298 + 128) >> 8).min(255) as u8;
        }
    }
    Some((width, height))
}

/// The four stage hops the packed result carries before detection: the sensor, the dequeue, the
/// ISP's finish and the queue, each CLOCK_MONOTONIC ns, or `None` where the frame did not get
/// one. Keep the four diagnostic stages in the Java wire layout. Styx's
/// exposure stamp is already reflected in the separate capture time.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HopStamps {
    pub sensor: Option<u64>,
    pub dequeued: Option<u64>,
    pub isp_done: Option<u64>,
    pub queued: Option<u64>,
}

/// The record's made-by code (`pack::MADE_*`) for a frame's made-by.
pub fn made_code(made: Option<MadeBy>) -> i32 {
    match made {
        None => pack::MADE_UNKNOWN,
        Some(MadeBy::Camera) => pack::MADE_CAMERA,
        Some(MadeBy::Pisp) => pack::MADE_PISP,
        Some(MadeBy::Soft) => pack::MADE_SOFT,
    }
}

/// The frame's hop stamps, from its metadata. A stamp of 0 on the wire is absent (Styx's
/// `FrameHops::get`), and the record's stage is then 0, which the Java side reads as absent.
pub fn frame_hops(meta: &FrameMetadata) -> HopStamps {
    HopStamps {
        sensor: meta.hops.get(Hop::Sensor),
        dequeued: meta.hops.get(Hop::Dequeued),
        isp_done: meta.hops.get(Hop::IspDone),
        queued: meta.hops.get(Hop::Queued),
    }
}

/// The hop stamps as the four stage fields of the record (CLOCK_BOOTTIME, `0` where unstamped).
pub fn hop_stages(hops: HopStamps, boot_offset: i64) -> [i64; 4] {
    let boot = |mono: Option<u64>| mono.map_or(0, |ns| ns as i64 + boot_offset);
    [boot(hops.sensor), boot(hops.dequeued), boot(hops.isp_done), boot(hops.queued)]
}

/// Styx sets the frame time to the exposure middle when known and otherwise
/// passes through the backend timestamp. Hop::Sensor stays the receiver stamp.
/// Convert from CLOCK_MONOTONIC to CLOCK_BOOTTIME exactly once.
fn capture_time_ns(meta: &FrameMetadata, boot_offset: i64) -> i64 {
    meta.sensor_timestamp_ns as i64 + boot_offset
}

/// The service's crop of the sensor's pixel array, as `[x, y, width, height]`, when the frame has one.
fn crop_of(meta: &FrameMetadata) -> Option<[i32; 4]> {
    match meta.control(Control::Crop) {
        ControlValue::Crop(Some(rect)) => Some([rect.x as i32, rect.y as i32, rect.width as i32, rect.height as i32]),
        _ => None,
    }
}

/// One write to the service: a standard control, or a 3A control by its name on the service's
/// socket (the service's 3A loop owns those; it refuses them when its loop is off).
#[derive(Debug, Clone, PartialEq)]
pub enum Write {
    Standard(Control, ControlValue),
    Named(&'static str, String),
}

/// The writes a JNI control kind asks for. The Java side's units are kept (times, frames a
/// second, kelvin, microseconds); Styx's are thousandths and millihertz.
///
/// The 3A controls are forwarded by name to the service, which applies them when its 3A loop is
/// on (`aaa = true`) and refuses them with its reason when it is off: AE on/off (`ae`), EV (`ev`),
/// AWB on/off (`awb`), red and blue gain (`red_gain`, `blue_gain`). The caller shows a refusal as
/// the control managed by the service; an accepted write clears it.
pub fn writes_for(kind: i32, value: f64) -> Result<Vec<Write>, String> {
    let milli = |v: f64| (v * 1000.0).round().max(0.0) as u32;
    let text = |v: f64| format!("{v}");
    let on_off = |v: f64| if v != 0.0 { "on".to_string() } else { "off".to_string() };
    Ok(match kind {
        CONTROL_EXPOSURE_US => vec![Write::Standard(Control::Exposure, ControlValue::Manual(value.max(0.0) as u32))],
        CONTROL_GAIN => vec![Write::Standard(Control::Gain, ControlValue::Manual(milli(value)))],
        CONTROL_AE => vec![Write::Named("ae", on_off(value))],
        CONTROL_EV => vec![Write::Named("ev", text(value))],
        CONTROL_FPS => vec![Write::Standard(Control::FrameRate, ControlValue::Manual(milli(value)))],
        CONTROL_AWB => {
            if value != 0.0 {
                // Hand gains and colour temperature back to styx-aaa when enabling AWB so prior
                // manual WB settings do not keep the service pinned in manual white balance.
                vec![
                    Write::Named("red_gain", "auto".to_string()),
                    Write::Named("blue_gain", "auto".to_string()),
                    Write::Named("colour_temperature", "auto".to_string()),
                    Write::Named("awb", "on".to_string()),
                ]
            } else {
                vec![Write::Named("awb", "off".to_string())]
            }
        }
        // styx-service takes colour_temperature as integer kelvin (1000..=20000) in its 3A loop.
        CONTROL_COLOUR_TEMPERATURE => {
            let kelvin = value.round().clamp(1_000.0, 20_000.0) as u32;
            vec![Write::Named("colour_temperature", kelvin.to_string())]
        }
        // styx-service takes red_gain / blue_gain as positive integer milli-gains (1000 = 1.0x).
        CONTROL_RED_GAIN => vec![Write::Named("red_gain", milli(value).max(1).to_string())],
        CONTROL_BLUE_GAIN => vec![Write::Named("blue_gain", milli(value).max(1).to_string())],
        // styx-service takes brightness in -1.0..=1.0 (0.0 neutral) wired into ISP gamma/contrast.
        CONTROL_BRIGHTNESS => {
            let clamped = if value.is_finite() {
                value.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            vec![Write::Named("brightness", format!("{clamped:.4}"))]
        }
        other => return Err(format!("unknown control {other}")),
    })
}

/// The service's control socket: `PHOTON_STYX_CONTROL_SOCKET`, else the service's default.
pub(crate) fn control_socket() -> PathBuf {
    std::env::var_os(CONTROL_SOCKET_ENV).map_or_else(|| PathBuf::from(DEFAULT_CONTROL_SOCKET), PathBuf::from)
}

/// Connects to a service socket on its own thread (the reader's connect blocks until the
/// producer's offer), reporting within [`CONNECT_TIMEOUT`].
fn connect_socket(path: PathBuf) -> mpsc::Receiver<Result<Reader, String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = UnixStream::connect(&path)
            .map_err(|e| format!("{}: {e}", path.display()))
            .and_then(|socket| Reader::connect(socket).map_err(|e| format!("{}: {e:?}", path.display())));
        let _ = tx.send(result);
    });
    rx
}

fn connect_within(path: PathBuf) -> Result<Reader, String> {
    connect_socket(path)
        .recv_timeout(CONNECT_TIMEOUT)
        .map_err(|_| "the service did not answer".to_string())?
}

/// How long a reader keeps trying to connect again after a run-time change: the service opens the
/// camera again in the new mode first (its own bound for a switch's first frame is 2 s plus a frame
/// period).
const RECONNECT_TIMEOUT: Duration = Duration::from_secs(8);

/// [`connect_within`], tried again until [`RECONNECT_TIMEOUT`] while the socket refuses (a
/// change in progress).
fn reconnect_within(path: &std::path::Path) -> Result<Reader, String> {
    let deadline = Instant::now() + RECONNECT_TIMEOUT;
    loop {
        match connect_within(path.to_path_buf()) {
            Ok(reader) => return Ok(reader),
            Err(e) if Instant::now() >= deadline => return Err(e),
            Err(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// The end code a Styx service writes when it ends a camera's frame sockets for a run-time
/// change (a mode switch, the ISP's outputs changed): the camera goes on, and its readers connect
/// again on the same paths for the new frames. Styx `next` 48186131's `StreamEnd` predates the
/// named variant and reads it as `Unknown(4)`; later Styx (e.g. `ed278c84`) decodes code 4 as
/// `StreamEnd::Reconfigured`.
const ENDED_RECONFIGURED: u32 = 4;

/// Whether `error` is the end of a run-time change, after which the camera goes on.
fn reconfigured(error: &ReadError) -> bool {
    matches!(
        error,
        ReadError::Ended(StreamEnd::Reconfigured | StreamEnd::Unknown(ENDED_RECONFIGURED))
    )
}

/// Whether `error` means the producer cut this reader off (`ConsumerFault` — e.g. slow detection
/// or a JVM GC pause held a buffer past the ring's keep window at high FPS) or replaced its pool.
/// In both cases the camera is still running: drop the reader and any frames held from it, and
/// connect again.
fn cut_off(error: &ReadError) -> bool {
    matches!(
        error,
        ReadError::Ended(StreamEnd::ConsumerFault) | ReadError::PoolChanged { .. }
    )
}

/// What a reader gave: a frame, a stall or resume edge, the stream ended for a run-time change,
/// the producer cut this reader off, or nothing before the deadline.
#[allow(clippy::large_enum_variant)]
enum Got {
    Frame(Frame),
    Edge,
    Reconfigured,
    CutOff,
    Timeout,
}

/// How [`drain_levels`] ended: still open, ended for a run-time reconfigure, or cut off by the
/// producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelEnd {
    Open,
    Reconfigured,
    CutOff,
}

/// Result of detecting on one frame: a packed record, or a discarded torn frame/level whose SHM
/// buffer was reused by the producer while detection ran.
enum DetectOutcome {
    Record(Vec<u8>),
    FrameTorn(Torn),
    LevelTorn(Torn),
}

/// Reads the newest available frame of `reader` before `deadline`, dropping older already-queued
/// frames so high-FPS streams do not fall behind the ring's keep window. A stall or resume edge is
/// returned as such, so the pairing can flush.
fn next_from(reader: &mut Reader, deadline: Instant) -> Result<Got, String> {
    loop {
        match reader.next_event() {
            Ok(Next::Frame(mut newest)) => loop {
                match reader.next_event() {
                    Ok(Next::Frame(newer)) => newest = newer,
                    Ok(Next::Idle) => return Ok(Got::Frame(newest)),
                    Ok(Next::Stalled(_)) | Ok(Next::Resumed { .. }) => return Ok(Got::Edge),
                    Err(e) if reconfigured(&e) => return Ok(Got::Reconfigured),
                    Err(e) if cut_off(&e) => return Ok(Got::CutOff),
                    Err(ReadError::Ended(_)) => return Err("the camera stopped".into()),
                    Err(e) => return Err(format!("the camera failed: {e:?}")),
                }
            },
            Ok(Next::Idle) => {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Ok(Got::Timeout);
                }
                reader.wait(Some(left)).map_err(|e| format!("the camera's socket: {e}"))?;
            }
            Ok(Next::Stalled(_)) | Ok(Next::Resumed { .. }) => return Ok(Got::Edge),
            Err(e) if reconfigured(&e) => return Ok(Got::Reconfigured),
            Err(e) if cut_off(&e) => return Ok(Got::CutOff),
            Err(ReadError::Ended(_)) => return Err("the camera stopped".into()),
            Err(e) => return Err(format!("the camera failed: {e:?}")),
        }
    }
}

/// Takes every level the ISP output 1 reader has ready, without waiting, into `pairer`. A level
/// stream ended for a run-time change returns [`LevelEnd::Reconfigured`] (reconnects when ISP
/// output 0 does); a cut-off level stream returns [`LevelEnd::CutOff`] so the session can
/// reconnect ISP output 1 immediately without losing ISP output 0.
fn drain_levels(
    reader: &mut Reader,
    pairer: &mut Pairer<Frame, Frame>,
) -> Result<(Vec<Emit<Frame, Frame>>, LevelEnd), String> {
    let mut out = Vec::new();
    loop {
        match reader.next_event() {
            Ok(Next::Frame(frame)) => {
                if let Some(made) = MadeBy::of(frame.user()) {
                    out.extend(pairer.push_level(frame.lease().id(), made, frame));
                }
            }
            Ok(Next::Idle) => return Ok((out, LevelEnd::Open)),
            Ok(Next::Stalled(_)) | Ok(Next::Resumed { .. }) => out.extend(pairer.flush()),
            Err(e) if reconfigured(&e) => {
                out.extend(pairer.flush());
                return Ok((out, LevelEnd::Reconfigured));
            }
            Err(e) if cut_off(&e) => {
                out.extend(pairer.flush());
                return Ok((out, LevelEnd::CutOff));
            }
            Err(e) => return Err(format!("the level stream failed: {e:?}")),
        }
    }
}

struct Capture {
    /// ISP output 0 (NV12): the detection frames.
    frames: Option<Reader>,
    /// ISP output 1: the pyramid level. `None` when the service publishes none.
    levels: Option<Reader>,
    pairer: Pairer<Frame, Frame>,
    /// Packed records of the frames detected and not yet taken by `process`, in order.
    ready: VecDeque<Vec<u8>>,
    detector: Option<Detector>,
    processed_enabled: bool,
    draw: bool,
    sequence: i64,
    /// A board detection asked for on the next frame (taken by `process`).
    board_request: Option<Board>,
    /// Cached calibration-board detector for continuous live preview overlay on the processed
    /// stream (and reused for full-res snapshots when the board matches).
    board_preview: Option<BoardDetector>,
    /// Which image the live preview detects on, frame to frame (level or full frame).
    preview_pass: PreviewPass,
    /// The made-by of the last frame (diagnostics: PiSP or soft, per camera).
    made_by: Option<MadeBy>,
    /// The next frame's crop replaces [`Session::crop`] (set when the streams come back after a
    /// run-time change, whose mode may be another window of the sensor).
    crop_stale: bool,
    /// Run-time changes the readers came back from (diagnostics).
    reconfigures: u64,
}

pub struct Session {
    capture: Mutex<Capture>,
    /// The camera's id on the service (what the control socket names it by).
    camera: String,
    control: Mutex<ControlClient>,
    /// Where the opened mode's frames sit in the sensor's full field (`x, y, width, height`),
    /// when the mode is a window of it; read from the first frame, and again after a run-time
    /// change.
    crop: Mutex<Option<[i32; 4]>>,
    /// ISP output 0's socket and ISP output 1's (the level), connected again after a run-time
    /// change.
    isp0: PathBuf,
    level_path: PathBuf,
    /// Active output rotation (`Rotation as u8`), applied to streams and detected coordinates.
    rotation: AtomicU8,
    raw: Arc<RawPreview>,
    raw_thread: Mutex<Option<JoinHandle<()>>>,
    processed: Arc<Processed>,
    processed_thread: Mutex<Option<JoinHandle<()>>>,
    /// Full-resolution JPEG captured on the most recent accepted calibration board snapshot.
    snapshot_jpeg: Mutex<Option<Vec<u8>>>,
}

fn clock_ns(clock: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes one timespec through a valid pointer.
    unsafe { libc::clock_gettime(clock, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

pub fn monotonic_ns() -> u64 {
    clock_ns(libc::CLOCK_MONOTONIC)
}

pub fn boottime_ns() -> u64 {
    clock_ns(libc::CLOCK_BOOTTIME)
}

/// Ids of the cameras the service lists, as `open` takes them.
pub fn list_cameras() -> Vec<String> {
    match ControlClient::new(control_socket()).list() {
        Ok(listing) => listing.cameras.into_iter().map(|c| c.id).collect(),
        Err(e) => {
            eprintln!("photonstyx: cannot list cameras: {e}");
            Vec::new()
        }
    }
}

impl Session {
    /// Open `camera` (an id from [`list_cameras`]; empty takes the first listed) through the
    /// service: its ISP output 0 for the detection frames (the camera must have an ISP, `isp` in
    /// the service config) and, when published, its ISP output 1 for the pyramid level. `width` and `height` must be the service's mode (the service owns the mode
    /// and the rate; `fps` is not sent). A camera with no level detects on the full frame.
    pub fn open(camera: &str, width: u32, height: u32, fps: u32) -> Result<Self, String> {
        let _ = fps;
        let mut control = ControlClient::new(control_socket());
        let camera = if camera.is_empty() {
            control
                .list()
                .map_err(|e| format!("cannot list cameras: {e}"))?
                .cameras
                .into_iter()
                .next()
                .ok_or("the service lists no camera")?
                .id
        } else {
            camera.to_string()
        };
        let line = control.camera(&camera).map_err(|e| format!("camera '{camera}': {e}"))?;
        let socket = line
            .socket
            .clone()
            .ok_or_else(|| format!("camera '{camera}' is not publishing a frame socket"))?;
        let isp0 = socket.with_extension("isp0.sock");
        if !isp0.exists() {
            return Err(format!(
                "camera '{camera}' publishes no ISP output 0 ({}): the service's camera needs `isp` set",
                isp0.display()
            ));
        }
        let mut frames = connect_within(isp0.clone())?;
        // The first frame gives the mode's crop and checks the mode asked for (the ISP's size).
        let first = loop {
            match next_from(&mut frames, Instant::now() + Duration::from_millis(2000))? {
                Got::Frame(frame) => break frame,
                // A change in progress as the camera is opened: its new frames are on a new ring.
                Got::Reconfigured => frames = reconnect_within(&isp0)?,
                _ => return Err("the camera sent no frame".into()),
            }
        };
        let format = first.lease().format();
        if width != 0 && height != 0 && (format.resolution.width.get(), format.resolution.height.get()) != (width, height) {
            return Err(format!(
                "camera '{camera}' is {}x{} on the service's ISP output, not {width}x{height}",
                format.resolution.width.get(),
                format.resolution.height.get()
            ));
        }
        let crop = FrameMetadata::from_bytes(first.user()).and_then(|meta| crop_of(&meta));
        drop(first);

        let level_path = socket.with_extension(LEVEL_EXTENSION);
        let levels = if level_path.exists() {
            match connect_within(level_path.clone()) {
                Ok(reader) => Some(reader),
                Err(e) => {
                    eprintln!("photonstyx: no pyramid level ({e}): detecting on the full frame");
                    None
                }
            }
        } else {
            None
        };

        let raw = Arc::new(RawPreview::new());
        let raw_thread = {
            let raw = raw.clone();
            std::thread::Builder::new()
                .name("photonstyx-raw".into())
                .spawn(move || raw.run())
                .map_err(|e| format!("cannot start the preview: {e}"))?
        };
        let processed = Arc::new(Processed::new());
        let thread = {
            let processed = processed.clone();
            std::thread::Builder::new()
                .name("photonstyx-processed".into())
                .spawn(move || processed.run())
                .map_err(|e| format!("cannot start the processed stream: {e}"))?
        };
        Ok(Self {
            camera,
            control: Mutex::new(control),
            crop: Mutex::new(crop),
            isp0,
            level_path,
            rotation: AtomicU8::new(Rotation::Deg0 as u8),
            capture: Mutex::new(Capture {
                frames: Some(frames),
                levels,
                pairer: Pairer::default(),
                ready: VecDeque::new(),
                detector: None,
                processed_enabled: false,
                draw: true,
                sequence: 0,
                board_request: None,
                board_preview: None,
                preview_pass: PreviewPass::default(),
                made_by: None,
                crop_stale: false,
                reconfigures: 0,
            }),
            raw,
            raw_thread: Mutex::new(Some(raw_thread)),
            processed,
            processed_thread: Mutex::new(Some(thread)),
            snapshot_jpeg: Mutex::new(None),
        })
    }

    /// The mode's window in the sensor's full field (`x, y, width, height`), or `None` for a
    /// full-field mode.
    pub fn crop(&self) -> Option<[i32; 4]> {
        *lock(&self.crop)
    }

    /// Switches the camera's mode at run time (see [`crate::modes::switch`]). Once the service
    /// answers `switched`, the new mode's crop is read from its first ISP output 0 frame, so
    /// [`Self::crop`] is the new mode's when this returns; the session's own readers connect again
    /// as their streams end.
    pub fn switch_mode(&self, width: u32, height: u32, fps_milli: u32, format: Option<&str>) -> Result<String, String> {
        let answer = crate::modes::switch(&self.camera, width, height, fps_milli, format)?;
        if answer.starts_with("switched") {
            let crop = reconnect_within(&self.isp0).ok().and_then(|mut reader| {
                loop {
                    match next_from(&mut reader, Instant::now() + Duration::from_secs(2)) {
                        Ok(Got::Frame(frame)) => {
                            return Some(FrameMetadata::from_bytes(frame.user()).and_then(|meta| crop_of(&meta)));
                        }
                        Ok(Got::Edge) => {}
                        _ => return None,
                    }
                }
            });
            match crop {
                Some(crop) => *lock(&self.crop) = crop,
                None => eprintln!("photonstyx: no frame after the switch: the crop is read from the next one"),
            }
        }
        Ok(answer)
    }

    /// Run-time changes (mode switches, ISP output changes) the session's readers came back
    /// from.
    pub fn reconfigures(&self) -> u64 {
        lock(&self.capture).reconfigures
    }

    /// Connects the readers again after the service ended the camera's sockets for a run-time
    /// change: ISP output 0 on its path, and ISP output 1 when the service publishes it now. Frames
    /// held for pairing were flushed first; the next frame's crop is read again.
    fn reconnect(&self, capture: &mut Capture) -> Result<(), String> {
        self.reconnect_readers(capture)?;
        capture.reconfigures += 1;
        Ok(())
    }

    /// Reconnects both readers after the producer cut this reader off (`ConsumerFault` / `Torn`)
    /// or replaced its pool. Drops any stale raw-preview job held from the cut-off reader first so
    /// its SHM hold is released immediately.
    fn recover_cut_off(&self, capture: &mut Capture) -> Result<(), String> {
        self.reconnect_readers(capture)
    }

    fn reconnect_readers(&self, capture: &mut Capture) -> Result<(), String> {
        capture.frames = None;
        capture.levels = None;
        lock(&self.raw.job).take();
        capture.frames = Some(
            reconnect_within(&self.isp0)
                .map_err(|e| format!("the camera did not come back after reconnecting: {e}"))?,
        );
        self.reconnect_levels(capture);
        capture.crop_stale = true;
        Ok(())
    }

    /// Reconnects ISP output 1 when available; falls back to full-frame detection on failure.
    fn reconnect_levels(&self, capture: &mut Capture) {
        capture.levels = None;
        if self.level_path.exists() {
            match connect_within(self.level_path.clone()) {
                Ok(reader) => capture.levels = Some(reader),
                Err(e) => eprintln!("photonstyx: no pyramid level after reconnecting ({e}): detecting on the full frame"),
            }
        }
    }

    /// The made-by of the last frame (PiSP or soft), `None` before the first frame.
    pub fn made_by(&self) -> Option<MadeBy> {
        lock(&self.capture).made_by
    }

    /// Stop the readers, then the streams.
    pub fn stop(&self) {
        {
            let mut capture = lock(&self.capture);
            capture.frames.take();
            capture.levels.take();
            capture.pairer.flush();
        }
        self.raw.stop.store(true, Ordering::Release);
        self.raw.job_ready.notify_all();
        lock(&self.raw.job).take();
        if let Some(thread) = lock(&self.raw_thread).take() {
            let _ = thread.join();
        }
        self.processed.stop.store(true, Ordering::Release);
        self.processed.job_ready.notify_all();
        lock(&self.processed.job).take();
        if let Some(thread) = lock(&self.processed_thread).take() {
            let _ = thread.join();
        }
    }

    /// Replace the detector and the stream settings. Configuring a tag pipeline also clears any
    /// leftover calibration board preview so calibration overlays can never leak out of calibration.
    pub fn configure(&self, config: &PipelineConfig) -> Result<(), String> {
        let detector = Detector::new(config)?;
        let mut capture = lock(&self.capture);
        capture.detector = Some(detector);
        capture.processed_enabled = config.processed_stream;
        capture.draw = config.draw;
        capture.board_preview = None;
        capture.board_request = None;
        Ok(())
    }

    /// Set the session's output rotation (`0`, `90`, `180` or `270` degrees CCW).
    pub fn set_rotation(&self, degrees: i32) -> Result<(), String> {
        let rot = Rotation::from_degrees(degrees)?;
        self.rotation.store(rot as u8, Ordering::Relaxed);
        Ok(())
    }

    /// Detect `board` on the next frame (calibration snapshots). The result rides in that frame's
    /// record (see `pack.rs`) and its full-resolution JPEG is held for [`Self::take_board_snapshot_jpeg`];
    /// a later request replaces an unanswered one.
    pub fn request_board(&self, board: Board) {
        lock(&self.capture).board_request = Some(board);
    }

    /// Enable or disable continuous calibration-board preview detection on the processed stream.
    /// `None` disables preview immediately; an identical board reuses the cached [`BoardDetector`].
    pub fn set_board_preview(&self, board: Option<Board>) {
        let mut capture = lock(&self.capture);
        match board {
            None => {
                capture.board_preview = None;
                capture.preview_pass = PreviewPass::default();
            }
            Some(board) => {
                if !capture
                    .board_preview
                    .as_ref()
                    .is_some_and(|existing| existing.matches(&board))
                {
                    capture.board_preview = Some(BoardDetector::new(board));
                    capture.preview_pass = PreviewPass::default();
                }
            }
        }
    }

    /// Takes the full-resolution JPEG captured alongside the most recent accepted board snapshot.
    pub fn take_board_snapshot_jpeg(&self) -> Option<Vec<u8>> {
        lock(&self.snapshot_jpeg).take()
    }

    /// Apply a control (`CONTROL_*`) through the service's control socket. Standard controls go
    /// by their names; the 3A controls go by theirs, and the service's answer (its refusal when
    /// its 3A loop is off) is the error. Returns the value asked for; the frames' metadata carries
    /// the value in force.
    pub fn set_control(&self, kind: i32, value: f64) -> Result<f64, String> {
        let writes = writes_for(kind, value)?;
        let mut control = lock(&self.control);
        for write in writes {
            match write {
                Write::Standard(name, value) => control.set(&self.camera, name, value, 0),
                Write::Named(name, text) => control.set_named(&self.camera, name, &text, 0),
            }
            .map_err(|e| format!("control {kind}: {e}"))?;
        }
        Ok(value)
    }

    /// The next packed record: an ISP output 0 frame detected with its level (ISP output 1, the
    /// same frame id), or without one when its level did not come in time. Waits up to `timeout`
    /// for a frame. `Ok(None)` on timeout.
    ///
    /// Pairing may release more than one frame per read, so the records wait in a queue and go out
    /// one per call.
    ///
    /// SEAM D: sliced delivery (dev's `lease.progress()` and `wait_complete`, which overlap the
    /// detection with the sensor's readout) is not on Styx `next` 48186131: the socket hands over
    /// whole frames only. It waits for Lemnos's FRAME-IN-PROGRESS and a later Styx item.
    pub fn process(&self, timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        let deadline = Instant::now() + timeout;
        let mut capture = lock(&self.capture);
        loop {
            if let Some(record) = capture.ready.pop_front() {
                return Ok(Some(record));
            }
            if !self.step(&mut *capture, deadline)? {
                return Ok(None);
            }
        }
    }

    /// Reads one event from ISP output 0 (or a stall edge) and pairs it. Returns `false` on
    /// timeout. Everything emitted by the pairing is detected into the queue.
    fn step(&self, capture: &mut Capture, deadline: Instant) -> Result<bool, String> {
        let got = {
            let frames = capture.frames.as_mut().ok_or("the camera is stopped")?;
            next_from(frames, deadline)?
        };
        let emitted = match got {
            Got::Timeout => return Ok(false),
            Got::Edge => capture.pairer.flush(),
            Got::Reconfigured => {
                // The old mode's frames still held for pairing go out unpaired; the readers then
                // connect again for the new mode's (or the new outputs') frames.
                let out = capture.pairer.flush();
                self.reconnect(capture)?;
                out
            }
            Got::CutOff => {
                // The producer cut this reader off (e.g. detection or a JVM pause exceeded the
                // ring's keep window at high FPS). Drop any frames still held from the cut-off
                // reader and reconnect cleanly instead of failing the session.
                eprintln!("photonstyx: ISP0 reader cut off by producer; dropping held frames and reconnecting");
                let _ = capture.pairer.flush();
                self.recover_cut_off(capture)?;
                return Ok(true);
            }
            Got::Frame(frame) => {
                if capture.crop_stale {
                    capture.crop_stale = false;
                    *lock(&self.crop) = FrameMetadata::from_bytes(frame.user()).and_then(|meta| crop_of(&meta));
                }
                // Levels that are ready now go first: they may pair with the frame held from the last call.
                let mut out = match capture.levels.as_mut() {
                    Some(levels) => {
                        let (out, end) = drain_levels(levels, &mut capture.pairer)?;
                        match end {
                            LevelEnd::Open => {}
                            LevelEnd::Reconfigured => {
                                // Its new stream is connected with ISP output 0's, when that ends.
                                capture.levels = None;
                            }
                            LevelEnd::CutOff => {
                                eprintln!("photonstyx: ISP1 level reader cut off by producer; reconnecting");
                                self.reconnect_levels(capture);
                            }
                        }
                        out
                    }
                    None => Vec::new(),
                };
                let made = MadeBy::of(frame.user()).ok_or("the frame's made-by is not a version this build reads")?;
                let id = frame.lease().id();
                out.extend(capture.pairer.push_frame(id, made, frame));
                out
            }
        };
        let mut frame_torn: Option<Torn> = None;
        for (frame, level) in emitted {
            match self.detect(capture, frame, level)? {
                DetectOutcome::Record(record) => capture.ready.push_back(record),
                DetectOutcome::FrameTorn(torn) => {
                    frame_torn = Some(torn);
                    // Break so any remaining emitted frames from the cut-off reader drop before
                    // we reconnect.
                    break;
                }
                DetectOutcome::LevelTorn(torn) => {
                    eprintln!(
                        "photonstyx: level buffer {} was reused during detection; dropping frame and reconnecting level stream",
                        torn.buffer
                    );
                    self.reconnect_levels(capture);
                }
            }
        }
        if let Some(torn) = frame_torn {
            eprintln!(
                "photonstyx: frame buffer {} was reused during detection; dropping frame and reconnecting",
                torn.buffer
            );
            let _ = capture.pairer.flush();
            self.recover_cut_off(capture)?;
        }
        Ok(true)
    }

    /// Detects on one ISP output 0 frame with its level (or none) and packs its record.
    ///
    /// If the producer reused the frame's or level's SHM buffer while detection ran (e.g. a slow
    /// frame or JVM GC pause at high FPS), returns [`DetectOutcome::FrameTorn`] or
    /// [`DetectOutcome::LevelTorn`] without mutating sequence numbers, calibration snapshot
    /// requests, or preview streams so the caller can drop the frame and reconnect cleanly.
    fn detect(&self, capture: &mut Capture, frame: Frame, level: Option<Frame>) -> Result<DetectOutcome, String> {
        if let Err(torn) = frame.check() {
            return Ok(DetectOutcome::FrameTorn(torn));
        }
        if let Some(Err(torn)) = level.as_ref().map(Frame::check) {
            return Ok(DetectOutcome::LevelTorn(torn));
        }

        let taken = monotonic_ns();
        // Hops and frame time are CLOCK_MONOTONIC. The result is on CLOCK_BOOTTIME
        // (PhotonVision's latency).
        let boot_offset = boottime_ns() as i64 - monotonic_ns() as i64;
        let boot = |mono: Option<u64>| mono.map_or(0, |ns| ns as i64 + boot_offset);

        let meta = FrameMetadata::from_bytes(frame.user()).ok_or("the frame's metadata is not a version this build reads")?;
        let made = MadeBy::of(frame.user());
        let picture = frame.lease();
        let (width, height) = (picture.format().resolution.width.get() as i32, picture.format().resolution.height.get() as i32);
        let capture_nanos = capture_time_ns(&meta, boot_offset);
        let hops = frame_hops(&meta);

        let level_lease = level.as_ref().map_or(picture, |l| l.lease());
        let rotation = Rotation::from_u8(self.rotation.load(Ordering::Relaxed));
        let (rot_w, rot_h) = rotation.size(width as usize, height as usize);
        let detect_start = monotonic_ns();
        let calibration_active =
            capture.board_preview.is_some() || capture.board_request.is_some();
        // Skip AprilTag detection while calibrating so calibration preview gets the full CPU budget.
        let detections = if calibration_active {
            Detections::default()
        } else {
            match capture.detector.as_mut() {
                Some(detector) => detector.process(picture, level_lease, rotation)?,
                None => Detections::default(),
            }
        };
        let processed_due = (capture.processed_enabled || capture.board_preview.is_some())
            && self.processed.is_due(detect_start);
        let mut frame_board_overlay: Option<BoardOverlay> = None;
        let mut new_snapshot_jpeg: Option<Option<Vec<u8>>> = None;
        let mut consumed_board_request = false;
        let board = if let Some(board_cfg) = capture.board_request.as_ref() {
            // Snapshot capture always runs at full resolution (`picture`) for maximum calibration
            // accuracy, reusing the cached preview detector whenever the board matches.
            let (rec, overlay) = if let Some(preview) = capture
                .board_preview
                .as_mut()
                .filter(|d| d.matches(board_cfg))
            {
                detect_board_with_overlay(preview, picture, width, height, rotation)
            } else {
                let mut one_shot = BoardDetector::new(board_cfg.clone());
                detect_board_with_overlay(&mut one_shot, picture, width, height, rotation)
            };
            frame_board_overlay = overlay;
            consumed_board_request = true;
            new_snapshot_jpeg = Some(if rec.found {
                encode_full_snapshot_jpeg(picture, rotation)
            } else {
                None
            });
            Some(rec)
        } else if processed_due {
            // Live calibration preview: synchronously, on THIS frame (corners draw onto the frame
            // they were found on, no lag). On the 640x400 level first, and on the full frame
            // (`picture`, what a snapshot detects on) only when the level found markers but no
            // board, or now and then when it finds nothing (`PreviewPass`): a board from ~0.6 m out,
            // which the level loses and a snapshot still takes (`preview_level_first_finds_the_far_board`).
            // With no board in view the level is searched, and the full frame one frame in 16
            // (`preview_detection_cost`).
            if let Some(preview_detector) = capture.board_preview.as_mut() {
                let inner = preview_detector.inner_size();
                let (detected, from_full) = if level.is_some() {
                    match capture.preview_pass.detect(preview_detector, level_lease, picture) {
                        Ok((found, from_full)) => (Ok(found), from_full),
                        Err(e) => (Err(e), false),
                    }
                } else {
                    (preview_detector.detect_preview(picture), true)
                };
                let (dw, dh) = if from_full {
                    (width, height)
                } else {
                    (
                        level_lease.format().resolution.width.get() as i32,
                        level_lease.format().resolution.height.get() as i32,
                    )
                };
                let (_rec, mut overlay) = board_record_and_overlay(inner, detected, dw, dh, rotation);
                // A level detection is in the level's pixels: scaled to the full frame's, where the
                // overlay draws.
                if let Some(ov) = overlay.as_mut() {
                    let (rot_dw, rot_dh) = rotation.size(dw as usize, dh as usize);
                    if rot_dw != rot_w || rot_dh != rot_h {
                        let sx = rot_w as f64 / rot_dw.max(1) as f64;
                        let sy = rot_h as f64 / rot_dh.max(1) as f64;
                        for c in &mut ov.corners {
                            c[0] *= sx;
                            c[1] *= sy;
                        }
                        for quad in &mut ov.marker_quads {
                            for k in 0..4 {
                                quad[2 * k] *= sx;
                                quad[2 * k + 1] *= sy;
                            }
                        }
                    }
                }
                frame_board_overlay = overlay;
            }
            None
        } else {
            None
        };
        if let Err(torn) = frame.check() {
            return Ok(DetectOutcome::FrameTorn(torn));
        }
        if let Some(Err(torn)) = level.as_ref().map(Frame::check) {
            return Ok(DetectOutcome::LevelTorn(torn));
        }
        let detect_end = monotonic_ns();

        capture.sequence += 1;
        capture.made_by = made;
        let record_sequence = capture.sequence;
        if consumed_board_request {
            capture.board_request = None;
        }
        if let Some(jpeg) = new_snapshot_jpeg {
            *lock(&self.snapshot_jpeg) = jpeg;
        }

        // The streams: the processed stream takes a share of the level (or the picture); the raw
        // preview prefers the 640x400 NV12 level (full colour, no downscale) and holds the ring
        // frame until its planes are copied out. Neither waits on the other.
        if processed_due {
            self.processed.mark_offered(detect_end);
            self.processed.put(Job {
                frame: level_lease.share(),
                overlays: detections.overlays.clone(),
                board_overlay: frame_board_overlay,
                draw: capture.draw,
                full_width: rot_w,
                full_height: rot_h,
                rotation,
            });
        }
        if self.raw.due(detect_end) {
            self.raw.put(RawJob {
                frame: level.unwrap_or(frame),
                rotation,
            });
        }

        let mut stages = [0i64; STAGES];
        stages[..4].copy_from_slice(&hop_stages(hops, boot_offset));
        stages[4] = boot(Some(taken));
        stages[5] = boot(Some(detect_start));
        stages[6] = boot(Some(detect_end));
        let mut record = FrameRecord {
            sequence: record_sequence,
            capture_nanos,
            processing_nanos: (detect_end - detect_start) as i64,
            stages,
            width: rot_w as i32,
            height: rot_h as i32,
            multi: detections.multi,
            targets: detections.targets,
            made_by: made_code(made),
            board,
        };
        record.stages[7] = boot(Some(monotonic_ns()));
        Ok(DetectOutcome::Record(pack::encode(&record)))
    }

    /// The newest raw JPEG (full colour when NV12/I420, rotated per session orientation),
    /// waiting up to `timeout` for a new one.
    pub fn raw_jpeg(&self, timeout: Duration) -> Option<Vec<u8>> {
        self.raw
            .watched_until
            .store(monotonic_ns() + WATCH_TIMEOUT_NS, Ordering::Relaxed);
        let guard = lock(&self.raw.out);
        let (mut latest, _) = self
            .raw
            .out_ready
            .wait_timeout_while(guard, timeout, |l| l.seq == l.taken)
            .unwrap_or_else(|e| e.into_inner());
        if latest.seq == latest.taken {
            return None;
        }
        latest.taken = latest.seq;
        Some(latest.jpeg.clone())
    }

    /// The next processed JPEG (the frame with the detections drawn), waiting up to `timeout`.
    pub fn processed_jpeg(&self, timeout: Duration) -> Option<Vec<u8>> {
        self.processed
            .watched_until
            .store(monotonic_ns() + WATCH_TIMEOUT_NS, Ordering::Relaxed);
        let guard = lock(&self.processed.out);
        let (mut latest, _) = self
            .processed
            .out_ready
            .wait_timeout_while(guard, timeout, |l| l.seq == l.taken)
            .unwrap_or_else(|e| e.into_inner());
        if latest.seq == latest.taken {
            return None;
        }
        latest.taken = latest.seq;
        Some(latest.jpeg.clone())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_from_the_socket_carries_all_four_hops() {
        let mut meta = FrameMetadata::default();
        meta.hops.set(Hop::Sensor, 1_000);
        meta.hops.set(Hop::Dequeued, 2_000);
        meta.hops.set(Hop::IspDone, 3_000);
        meta.hops.set(Hop::Queued, 4_000);
        assert_eq!(hop_stages(frame_hops(&meta), 0), [1_000, 2_000, 3_000, 4_000]);
    }

    #[test]
    fn an_absent_hop_is_zero_on_the_record() {
        let mut meta = FrameMetadata::default();
        meta.hops.set(Hop::Sensor, 1_000);
        let hops = frame_hops(&meta);
        assert_eq!(hops, HopStamps { sensor: Some(1_000), dequeued: None, isp_done: None, queued: None });
        assert_eq!(hop_stages(hops, 42), [1_042, 0, 0, 0]);
    }

    #[test]
    fn a_frame_with_no_hops_has_no_stages() {
        let meta = FrameMetadata { sensor_timestamp_ns: 123_456, ..FrameMetadata::default() };
        assert_eq!(frame_hops(&meta), HopStamps::default());
        assert_eq!(hop_stages(frame_hops(&meta), 42), [0, 0, 0, 0]);
    }

    #[test]
    fn capture_uses_the_styx_frame_time_and_keeps_the_receiver_stage() {
        // A global shutter, a rolling shutter and a backend without exposure timing.
        for middle in [Some(8_000_000), Some(10_500_000), None] {
            let stamp = middle.unwrap_or(10_000_000);
            let mut meta = FrameMetadata {
                sensor_timestamp_ns: stamp,
                exposure_us: 4_000,
                ..FrameMetadata::default()
            };
            if let Some(ns) = middle {
                meta.hops.set(Hop::Exposure, ns);
            }
            meta.hops.set(Hop::Sensor, 10_000_000);
            let mut wire = [0; styx_controls::WIRE_BYTES];
            assert_eq!(meta.to_bytes(&mut wire), wire.len());
            let read = FrameMetadata::from_bytes(&wire).unwrap();
            assert_eq!(capture_time_ns(&read, 42), stamp as i64 + 42);
            assert_eq!(hop_stages(frame_hops(&read), 42), [10_000_042, 0, 0, 0]);
        }
    }

    #[test]
    fn controls_use_the_services_units_and_names() {
        assert_eq!(writes_for(CONTROL_GAIN, 2.0).unwrap(), vec![Write::Standard(Control::Gain, ControlValue::Manual(2000))]);
        assert_eq!(writes_for(CONTROL_FPS, 30.0).unwrap(), vec![Write::Standard(Control::FrameRate, ControlValue::Manual(30_000))]);
        assert_eq!(writes_for(CONTROL_EXPOSURE_US, 8_000.0).unwrap(), vec![Write::Standard(Control::Exposure, ControlValue::Manual(8_000))]);
        assert!(writes_for(99, 0.0).unwrap_err().contains("unknown control"));
    }

    #[test]
    fn the_3a_controls_are_forwarded_by_name_to_the_services_loop() {
        assert_eq!(writes_for(CONTROL_AE, 0.0).unwrap(), vec![Write::Named("ae", "off".into())]);
        assert_eq!(writes_for(CONTROL_AE, 1.0).unwrap(), vec![Write::Named("ae", "on".into())]);
        assert_eq!(writes_for(CONTROL_EV, 0.5).unwrap(), vec![Write::Named("ev", "0.5".into())]);
        assert_eq!(writes_for(CONTROL_AWB, 0.0).unwrap(), vec![Write::Named("awb", "off".into())]);
        assert_eq!(
            writes_for(CONTROL_AWB, 1.0).unwrap(),
            vec![
                Write::Named("red_gain", "auto".into()),
                Write::Named("blue_gain", "auto".into()),
                Write::Named("colour_temperature", "auto".into()),
                Write::Named("awb", "on".into()),
            ]
        );
        assert_eq!(
            writes_for(CONTROL_COLOUR_TEMPERATURE, 4_500.0).unwrap(),
            vec![Write::Named("colour_temperature", "4500".into())]
        );
        assert_eq!(
            writes_for(CONTROL_COLOUR_TEMPERATURE, 500.0).unwrap(),
            vec![Write::Named("colour_temperature", "1000".into())]
        );
        assert_eq!(
            writes_for(CONTROL_COLOUR_TEMPERATURE, 50_000.0).unwrap(),
            vec![Write::Named("colour_temperature", "20000".into())]
        );
        assert_eq!(writes_for(CONTROL_RED_GAIN, 1.5).unwrap(), vec![Write::Named("red_gain", "1500".into())]);
        assert_eq!(writes_for(CONTROL_BLUE_GAIN, 2.0).unwrap(), vec![Write::Named("blue_gain", "2000".into())]);
        assert_eq!(writes_for(CONTROL_RED_GAIN, 1.1).unwrap(), vec![Write::Named("red_gain", "1100".into())]);
        assert_eq!(writes_for(CONTROL_BRIGHTNESS, -1.0).unwrap(), vec![Write::Named("brightness", "-1.0000".into())]);
        assert_eq!(writes_for(CONTROL_BRIGHTNESS, 0.0).unwrap(), vec![Write::Named("brightness", "0.0000".into())]);
        assert_eq!(writes_for(CONTROL_BRIGHTNESS, 1.0).unwrap(), vec![Write::Named("brightness", "1.0000".into())]);
        assert_eq!(writes_for(CONTROL_BRIGHTNESS, 2.5).unwrap(), vec![Write::Named("brightness", "1.0000".into())]);
        assert_eq!(writes_for(CONTROL_BRIGHTNESS, -3.0).unwrap(), vec![Write::Named("brightness", "-1.0000".into())]);
    }

    /// Emitted frames as (name, level name), for comparing whole outputs.
    fn names(out: Vec<Emit<&'static str, &'static str>>) -> Vec<(&'static str, Option<&'static str>)> {
        out.into_iter().map(|(f, l)| (f, l)).collect()
    }

    #[test]
    fn isp1_before_isp0_pairs_when_the_frame_arrives() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        assert!(pairer.push_level(5, MadeBy::Pisp, "l5").is_empty());
        assert_eq!(names(pairer.push_frame(5, MadeBy::Pisp, "f5")), vec![("f5", Some("l5"))]);
        assert_eq!(pairer.counts(), (1, 0, 0));
    }

    #[test]
    fn isp1_after_isp0_pairs_when_the_level_arrives_before_the_next_frame() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        assert!(pairer.push_frame(5, MadeBy::Pisp, "f5").is_empty());
        assert_eq!(names(pairer.push_level(5, MadeBy::Pisp, "l5")), vec![("f5", Some("l5"))]);
        assert_eq!(pairer.counts(), (1, 0, 0));
    }

    #[test]
    fn a_missing_level_sends_the_frame_alone_at_the_next_frame() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        assert!(pairer.push_frame(5, MadeBy::Pisp, "f5").is_empty());
        // No level 5: the next frame releases f5 without its level, and waits itself.
        assert_eq!(names(pairer.push_frame(6, MadeBy::Pisp, "f6")), vec![("f5", None)]);
        // Its level then pairs with f6.
        assert_eq!(names(pairer.push_level(6, MadeBy::Pisp, "l6")), vec![("f6", Some("l6"))]);
        assert_eq!(pairer.counts(), (1, 1, 0));
    }

    #[test]
    fn a_level_that_comes_after_its_frame_went_alone_is_dropped() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        pairer.push_frame(5, MadeBy::Pisp, "f5");
        assert_eq!(names(pairer.push_frame(6, MadeBy::Pisp, "f6")), vec![("f5", None)]);
        assert!(pairer.push_level(5, MadeBy::Pisp, "l5").is_empty());
        assert_eq!(pairer.counts(), (0, 1, 1));
    }

    #[test]
    fn a_held_level_with_no_frame_is_dropped_when_a_later_frame_comes() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        assert!(pairer.push_level(5, MadeBy::Pisp, "l5").is_empty());
        // Frame 6 comes and no frame 5: level 5 is dropped, frame 6 waits for its level.
        assert!(pairer.push_frame(6, MadeBy::Pisp, "f6").is_empty());
        assert_eq!(names(pairer.push_level(6, MadeBy::Pisp, "l6")), vec![("f6", Some("l6"))]);
        assert_eq!(pairer.counts(), (1, 0, 1));
    }

    #[test]
    fn a_level_for_a_later_frame_is_held_for_it() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        assert!(pairer.push_level(9, MadeBy::Soft, "l9").is_empty());
        // An older frame does not take it.
        assert_eq!(names(pairer.push_frame(8, MadeBy::Soft, "f8")), vec![]);
        // Frame 9 is the level's frame: they pair, and the older f8 goes alone.
        assert_eq!(names(pairer.push_frame(9, MadeBy::Soft, "f9")), vec![("f8", None), ("f9", Some("l9"))]);
        assert_eq!(pairer.counts(), (1, 1, 0));
        // A late level is held, like any other, until the next frame shows it has no frame.
        assert!(pairer.push_level(9, MadeBy::Soft, "l9b").is_empty());
        assert_eq!(pairer.counts(), (1, 1, 0));
        assert_eq!(names(pairer.push_frame(10, MadeBy::Soft, "f10")), vec![]);
        assert_eq!(pairer.counts(), (1, 1, 1));
    }

    #[test]
    fn a_camera_frame_is_never_a_level() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        assert!(pairer.push_level(3, MadeBy::Camera, "raw").is_empty());
        assert_eq!(names(pairer.push_frame(3, MadeBy::Pisp, "f3")), vec![]);
        assert_eq!(names(pairer.flush()), vec![("f3", None)]);
    }

    #[test]
    fn a_made_by_mismatch_does_not_pair() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        pairer.push_frame(3, MadeBy::Pisp, "f3");
        assert_eq!(names(pairer.push_level(3, MadeBy::Soft, "s3")), vec![("f3", None)]);
        assert_eq!(pairer.counts(), (0, 1, 0));
    }

    #[test]
    fn an_id_going_backwards_is_a_restart_and_emits_the_held_frame() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        pairer.push_frame(100, MadeBy::Pisp, "f100");
        // The camera restarted: frame 1 is the new sequence's first, and f100 goes alone.
        assert_eq!(names(pairer.push_frame(1, MadeBy::Pisp, "f1")), vec![("f100", None)]);
        assert_eq!(names(pairer.push_level(1, MadeBy::Pisp, "l1")), vec![("f1", Some("l1"))]);
    }

    #[test]
    fn a_stall_or_resume_edge_flushes_the_held_frame_and_drops_the_held_level() {
        let mut pairer: Pairer<&str, &str> = Pairer::default();
        pairer.push_frame(4, MadeBy::Pisp, "f4");
        assert_eq!(names(pairer.flush()), vec![("f4", None)]);
        pairer.push_level(5, MadeBy::Pisp, "l5");
        assert!(pairer.flush().is_empty());
        // Afterwards the stream pairs as usual.
        assert!(pairer.push_level(6, MadeBy::Pisp, "l6").is_empty());
        assert_eq!(names(pairer.push_frame(6, MadeBy::Pisp, "f6")), vec![("f6", Some("l6"))]);
    }

    #[test]
    fn the_luma_copy_is_the_whole_plane_not_a_decimation() {
        // A 4x2 grey frame: every pixel is copied, rows in order.
        use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};
        use styx_frame::{BufferSize, FrameEntry, FramePool, packed_layouts};
        let format = MediaFormat::new(FourCc::GREY, Resolution::new(4, 2).unwrap(), ColorSpace::Unknown, ColorRange::Unknown);
        let layouts = packed_layouts(format.code, 4, 2, None, None).unwrap();
        let pool: FramePool<()> = FramePool::host(1, BufferSize::new(layouts.span().unwrap(), 0)).unwrap();
        let mut lease = pool.acquire(FrameEntry::new(1, 0, format, layouts)).unwrap();
        lease.write().unwrap().bytes().copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut out = Vec::new();
        assert_eq!(copy_luma(&lease, &mut out), Some((4, 2)));
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn reconfigured_recognises_stream_end_reconfigured_and_unknown_code_4() {
        assert!(reconfigured(&ReadError::Ended(StreamEnd::Reconfigured)));
        assert!(reconfigured(&ReadError::Ended(StreamEnd::Unknown(
            ENDED_RECONFIGURED
        ))));
        assert!(!reconfigured(&ReadError::Ended(StreamEnd::Closed)));
        assert!(!reconfigured(&ReadError::Ended(StreamEnd::ConsumerFault)));
        assert!(!reconfigured(&ReadError::Ended(StreamEnd::Unknown(99))));
    }

    #[test]
    fn cut_off_recognises_consumer_fault_and_pool_changed() {
        assert!(cut_off(&ReadError::Ended(StreamEnd::ConsumerFault)));
        assert!(cut_off(&ReadError::PoolChanged { generation: 2 }));
        assert!(!cut_off(&ReadError::Ended(StreamEnd::Reconfigured)));
        assert!(!cut_off(&ReadError::Ended(StreamEnd::Closed)));
        assert!(!cut_off(&ReadError::Ended(StreamEnd::DeviceFailed)));
    }

    #[test]
    fn next_from_drains_queued_frames_to_the_newest() {
        use std::os::unix::net::UnixListener;
        use styx_format::{FourCc, MediaFormat, Resolution};
        use styx_frame::{FrameEntry, packed_layouts};
        use styx_socket::{Limits, Producer, ProducerConfig};

        let sock = std::env::temp_dir().join(format!(
            "photon-styx-latest-{}-{}.sock",
            std::process::id(),
            monotonic_ns()
        ));
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).expect("bind socket");

        let (w, h) = (32u32, 16u32);
        let format = MediaFormat::with_defaults(FourCc::GREY, Resolution::new(w, h).unwrap());
        let layouts = packed_layouts(FourCc::GREY, w, h, None, None).unwrap();
        let mut producer = Producer::new(ProducerConfig {
            payload: layouts.span().unwrap(),
            buffers: 6,
            history: 8,
        })
        .expect("producer");

        let connect_path = sock.clone();
        let connecting = std::thread::spawn(move || {
            Reader::connect(UnixStream::connect(connect_path).expect("connect")).expect("reader")
        });
        let (stream, _) = listener.accept().expect("accept");
        producer.accept(stream, Limits::default()).expect("producer accept");
        let mut reader = connecting.join().expect("reader join");

        let mut user = [0u8; styx_controls::WIRE_BYTES];
        let ulen = FrameMetadata::default().to_bytes(&mut user);
        MadeBy::Pisp.mark(&mut user[..ulen]);

        for id in 1..=3u64 {
            let mut lease = producer
                .begin(FrameEntry::new(id, id * 1_000_000, format, layouts))
                .expect("begin");
            lease.write().unwrap().bytes().fill(id as u8);
            producer.publish_with(lease, &user[..ulen]).expect("publish");
        }

        let got = next_from(&mut reader, Instant::now() + Duration::from_secs(1))
            .expect("next_from");
        match got {
            Got::Frame(frame) => assert_eq!(frame.lease().id(), 3, "must drain to newest frame"),
            _ => panic!("expected newest frame"),
        }
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn torn_frame_is_dropped_without_mutating_state_and_session_recovers_by_reconnecting() {
        use std::os::unix::net::UnixListener;
        use std::sync::mpsc;
        use styx_format::{FourCc, MediaFormat, Resolution};
        use styx_frame::{FrameEntry, packed_layouts};
        use styx_socket::{Limits, Producer, ProducerConfig};

        let sock = std::env::temp_dir().join(format!(
            "photon-styx-torn-{}-{}.sock",
            std::process::id(),
            monotonic_ns()
        ));
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).expect("bind socket");

        let (w, h) = (32u32, 16u32);
        let format = MediaFormat::with_defaults(FourCc::GREY, Resolution::new(w, h).unwrap());
        let layouts = packed_layouts(FourCc::GREY, w, h, None, None).unwrap();
        let mut producer = Producer::new(ProducerConfig {
            payload: layouts.span().unwrap(),
            buffers: 3,
            history: 8,
        })
        .expect("producer");
        // Reserve 1 buffer and limit hold time to 10 ms so holding frame 1 causes a real cut-off
        // and buffer reuse (`Torn`), reproducing the 162 FPS GC/detection overrun.
        producer.set_reserve(1);
        let limits = Limits {
            max_held: 2,
            max_hold: Some(Duration::from_millis(10)),
        };

        let mut user = [0u8; styx_controls::WIRE_BYTES];
        let ulen = FrameMetadata::default().to_bytes(&mut user);
        MadeBy::Pisp.mark(&mut user[..ulen]);

        let (tx_ctrl, rx_ctrl) = mpsc::channel::<&'static str>();
        let (tx_done, rx_done) = mpsc::channel::<()>();

        let server = std::thread::spawn(move || {
            let publish_id = |p: &mut Producer, id: u64| {
                let mut lease = p
                    .begin(FrameEntry::new(id, id * 1_000_000, format, layouts))
                    .expect("begin");
                lease.write().unwrap().bytes().fill(id as u8);
                p.publish_with(lease, &user[..ulen]).expect("publish");
            };

            // 1. Accept initial session reader and publish frame 1.
            let (s1, _) = listener.accept().expect("accept 1");
            producer.accept(s1, limits).expect("producer accept 1");
            publish_id(&mut producer, 1);
            tx_done.send(()).unwrap();

            // 2. Wait until test holds frame 1, then publish while sleeping past max_hold so the
            // producer observes the hold, cuts off the reader, and reuses frame 1's buffer (`Torn`).
            assert_eq!(rx_ctrl.recv().unwrap(), "tear");
            let mut next_id = 2u64;
            let deadline = Instant::now() + Duration::from_secs(1);
            while !producer.readers()[0].cut_off {
                assert!(Instant::now() < deadline, "producer never cut off reader");
                let _ = producer.begin(FrameEntry::new(
                    next_id,
                    next_id * 1_000_000,
                    format,
                    layouts,
                ));
                next_id += 1;
                std::thread::sleep(Duration::from_millis(5));
            }
            for _ in 0..5 {
                publish_id(&mut producer, next_id);
                next_id += 1;
            }
            tx_done.send(()).unwrap();

            // 3. Accept the session's reconnected reader and publish two fresh frames so the
            // unpaired first frame emits immediately without waiting for an ISP1 level.
            let (s2, _) = listener.accept().expect("accept 2");
            producer.accept(s2, Limits::default()).expect("producer accept 2");
            publish_id(&mut producer, next_id);
            std::thread::sleep(Duration::from_millis(20));
            publish_id(&mut producer, next_id + 1);
            tx_done.send(()).unwrap();

            // Keep producer alive until test finishes reading frame 7.
            let _ = rx_ctrl.recv();
        });

        let initial_reader =
            Reader::connect(UnixStream::connect(&sock).expect("connect 1")).expect("reader 1");
        rx_done.recv().unwrap();

        let missing_level = sock.with_extension("isp1.sock");
        let session = Session {
            capture: Mutex::new(Capture {
                frames: Some(initial_reader),
                levels: None,
                pairer: Pairer::default(),
                ready: VecDeque::new(),
                detector: None,
                processed_enabled: false,
                draw: false,
                sequence: 0,
                board_request: Some(
                    crate::calibrate::BoardConfig::parse(
                        r#"{"kind":"chessboard","squaresX":8,"squaresY":6,"squareM":0.025}"#,
                    )
                    .expect("board"),
                ),
                board_preview: None,
                preview_pass: PreviewPass::default(),
                made_by: None,
                crop_stale: false,
                reconfigures: 0,
            }),
            camera: "test-cam".into(),
            control: Mutex::new(ControlClient::new(PathBuf::from("/nonexistent/control.sock"))),
            crop: Mutex::new(None),
            isp0: sock.clone(),
            level_path: missing_level,
            rotation: AtomicU8::new(Rotation::Deg0 as u8),
            raw: Arc::new(RawPreview::new()),
            raw_thread: Mutex::new(None),
            processed: Arc::new(Processed::new()),
            processed_thread: Mutex::new(None),
            snapshot_jpeg: Mutex::new(None),
        };

        // Hold frame 1 from the initial reader while the producer cuts us off and reuses buffers.
        let held_frame = {
            let mut cap = lock(&session.capture);
            match next_from(
                cap.frames.as_mut().unwrap(),
                Instant::now() + Duration::from_secs(1),
            )
            .expect("read frame 1")
            {
                Got::Frame(f) => f,
                _ => panic!("expected frame 1"),
            }
        };
        tx_ctrl.send("tear").unwrap();
        rx_done.recv().unwrap();
        assert!(held_frame.check().is_err(), "frame 1 must be torn");

        // 1) `detect()` must return `FrameTorn` without advancing sequence or losing board_request.
        {
            let mut cap = lock(&session.capture);
            let outcome = session.detect(&mut cap, held_frame, None).expect("detect must not error on Torn");
            assert!(matches!(outcome, DetectOutcome::FrameTorn(_)));
            assert_eq!(cap.sequence, 0, "torn frame must not increment sequence");
            assert!(cap.board_request.is_some(), "torn frame must not consume board_request");
        }

        // 2) `Session::process()` sees `ConsumerFault` on the cut-off reader, reconnects cleanly
        // without throwing an error, and returns a valid packed record for fresh frame 7.
        let record = session
            .process(Duration::from_secs(2))
            .expect("process must recover from ConsumerFault")
            .expect("expected fresh frame after reconnect");
        assert!(!record.is_empty());
        {
            let cap = lock(&session.capture);
            assert_eq!(cap.sequence, 1, "recovered frame advances sequence to 1");
            assert_eq!(cap.reconfigures, 0, "cut-off recovery is not a mode reconfigure");
            assert!(cap.board_request.is_none(), "preserved board_request ran on recovered frame");
        }

        // 3) Calibration preview caches the BoardDetector and Session::configure clears it so
        // calibration overlays can never leak after leaving calibration mode.
        let board = crate::calibrate::BoardConfig::parse(
            r#"{"kind":"charuco","squaresX":8,"squaresY":8,"squareM":0.025,"markerM":0.018}"#,
        )
        .expect("charuco board");
        session.set_board_preview(Some(board.clone()));
        assert!(lock(&session.capture).board_preview.is_some());
        session.set_board_preview(Some(board));
        assert!(lock(&session.capture).board_preview.is_some());
        let cfg = PipelineConfig::parse(
            r#"{"family":"tag36h11","tagSizeM":0.1651,"processedStream":true}"#,
        )
        .expect("cfg");
        session.configure(&cfg).expect("configure");
        assert!(
            lock(&session.capture).board_preview.is_none(),
            "configure() must clear calibration board_preview"
        );
        assert!(
            lock(&session.capture).board_request.is_none(),
            "configure() must clear calibration board_request"
        );

        let _ = tx_ctrl.send("done");
        server.join().expect("server thread");
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn nv12_snapshot_and_processed_luma_follow_the_frame_range() {
        use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};
        use styx_frame::{BufferSize, FrameEntry, FramePool, packed_layouts};

        let layouts = packed_layouts(FourCc::NV12, 16, 16, None, None).unwrap();
        let pool: FramePool<()> = FramePool::host(1, BufferSize::new(layouts.span().unwrap(), 0)).unwrap();
        let y: Vec<u8> = [16, 64, 128, 235].into_iter().cycle().take(256).collect();
        let mut encoder = JpegEncoder::new(SNAPSHOT_QUALITY);
        let mut scratch = RawScratch::default();
        let mut actual = Vec::new();
        let mut previous: Option<Vec<u8>> = None;
        for (color, range, levels) in [
            (ColorSpace::Bt709, ColorRange::Limited, [0u8, 56, 130, 255]),
            (ColorSpace::Bt709, ColorRange::Full, [16, 64, 128, 235]),
            (ColorSpace::Bt601, ColorRange::Full, [16, 64, 128, 235]),
        ] {
            let format = MediaFormat::new(FourCc::NV12, Resolution::new(16, 16).unwrap(), color, range);
            let mut lease = pool.acquire(FrameEntry::new(1, 0, format, layouts)).unwrap();
            {
                let mut write = lease.write().unwrap();
                write.plane(0).unwrap().data.copy_from_slice(&y);
                write.plane(1).unwrap().data.copy_from_slice(&[160, 96].repeat(64));
            }
            let mut luma = Vec::new();
            assert_eq!(copy_luma(&lease, &mut luma), Some((16, 16)));
            assert_eq!(luma, levels.repeat(64));
            let planes = extract_raw_planes(&lease, usize::MAX, &mut scratch).unwrap();
            encode_extracted_raw(&mut encoder, planes, Rotation::Deg0, &mut scratch, &mut actual).unwrap();

            let mut reference = JpegEncoder::new(SNAPSHOT_QUALITY);
            reference.set_source(color, range);
            let mut expected = Vec::new();
            reference.encode(&PlanarInput::I420 {
                y: &y, u: &[160; 64], v: &[96; 64], width: 16, height: 16, y_stride: 16, c_stride: 8,
            }, &mut expected).unwrap();
            assert_eq!(actual, expected, "{color:?} {range:?}");
            assert_ne!(previous.as_ref(), Some(&actual));
            previous = Some(actual.clone());
        }
    }

    #[test]
    fn raw_preview_encodes_and_rotates_nv12_to_colour_jpeg() {
        use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};
        use styx_frame::{BufferSize, FrameEntry, FramePool, packed_layouts};

        let (w, h) = (1280u32, 800u32);
        let format = MediaFormat::new(
            FourCc::NV12,
            Resolution::new(w, h).unwrap(),
            ColorSpace::Srgb,
            ColorRange::Full,
        );
        let layouts = packed_layouts(format.code, w, h, None, None).unwrap();
        let pool: FramePool<()> = FramePool::host(2, BufferSize::new(layouts.span().unwrap(), 0)).unwrap();
        let mut lease = pool.acquire(FrameEntry::new(1, 1_000_000, format, layouts)).unwrap();
        {
            let mut planes = lease.write().unwrap();
            planes.plane(0).unwrap().data.fill(128);
            planes.plane(1).unwrap().data.fill(200);
        }

        let mut encoder = JpegEncoder::new(PREVIEW_QUALITY);
        let mut scratch = RawScratch::default();
        let mut jpeg = Vec::new();
        for (rot, expected_w, expected_h) in [
            (Rotation::Deg0, 640u16, 400u16),
            (Rotation::Deg90Ccw, 400u16, 640u16),
            (Rotation::Deg180, 640u16, 400u16),
            (Rotation::Deg270Ccw, 400u16, 640u16),
        ] {
            let planes = extract_raw_planes(&lease, PREVIEW_SCALE_WIDTH as usize, &mut scratch)
                .expect("extract NV12");
            encode_extracted_raw(&mut encoder, planes, rot, &mut scratch, &mut jpeg).expect("encode JPEG");
            assert!(jpeg.len() > 100 && jpeg[0] == 0xFF && jpeg[1] == 0xD8, "valid JPEG for {rot:?}");
            // Parse SOF0 marker (FF C0): [len_hi, len_lo, prec, height_hi, height_lo, width_hi, width_lo, components]
            let sof0 = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).expect("SOF0 marker");
            let jh = u16::from_be_bytes([jpeg[sof0 + 5], jpeg[sof0 + 6]]);
            let jw = u16::from_be_bytes([jpeg[sof0 + 7], jpeg[sof0 + 8]]);
            let comps = jpeg[sof0 + 9];
            assert_eq!((jw, jh), (expected_w, expected_h), "dimensions for {rot:?}");
            assert_eq!(comps, 3, "NV12 preview JPEG must be 3-component colour for {rot:?}");
        }
    }
}
