//! One camera: a Styx capture (`styx-select`, the chosen backend's grey frames), the Eidos
//! detector, the raw JPEG preview (`styx-preview`'s ring) and the processed JPEG. The reference
//! flow is Styx `next`'s own: frames are offered to the preview with `Preview::offer`, which takes
//! a share of the frame and releases it once the preview has encoded it.
//!
//! The vision thread only detects: both streams are encoded on threads of their own, at most
//! [`STREAM_FPS`] frames a second, only while someone watches, and from the newest frame only (a
//! slow viewer never holds up capture or detection).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use styx_controls::{Control, ControlValue, FrameMetadata, Hop, Update};
use styx_format::{FourCc, Interval, MediaFormat};
use styx_frame::{BufferSize, FrameEntry, FrameLease, FramePool, packed_layouts};
use styx_jpeg::{JpegEncoder, PlanarInput};
use styx_lemnos::Client;
use styx_native::Camera;
use styx_native_run::{Initial, Policy, Request, Session as NativeSession, SystemClock};
use styx_preview::{Preview, PreviewConfig};
use styx_select::adapters::{LibcameraCapture, NativeCapture, V4l2Capture};
use styx_select::real;
use styx_select::{
    Backend, Capture as CaptureSource, CaptureError, Config, ListError, Listed, LibcameraLister,
    NativeLister, Plan, Selected, V4l2Lister, select,
};
use styx_socket::Reader;

use crate::calibrate::{self, Board};
use crate::config::PipelineConfig;
use crate::detect::{Detections, Detector, Overlay};
use crate::overlay::{self, Canvas};
use crate::pack::{self, BoardRecord, FrameRecord, STAGES};

/// The raw preview: at most 640x400, 30 fps, JPEG quality 70 (encoded off the vision thread).
const PREVIEW_MAX_SIZE: (u32, u32) = (640, 400);
const PREVIEW_QUALITY: u8 = 70;
/// Most frames a second either stream sends (the link to the viewer is the limit, not the
/// camera: 120 fps of JPEGs swamps it).
pub const STREAM_FPS: f32 = 30.0;
const PROCESSED_QUALITY: u8 = 70;
/// The processed stream is at most this wide (the raw preview's size).
const PROCESSED_MAX_WIDTH: usize = 640;
/// A stream nobody asked for in this long stops being produced.
const WATCH_TIMEOUT_NS: u64 = 2_000_000_000;
/// The environment variable naming the Lemnos service's socket. Styx `next` has no default path
/// for it: without this, only libcamera and V4L2 cameras are listed.
const LEMNOS_SOCKET_ENV: &str = "PHOTON_LEMNOS_SOCKET";
/// Native cameras take their exposure and gain from these until a control says otherwise (the
/// values Styx's own C API starts a camera with).
const DEFAULT_EXPOSURE_US: u32 = 10_000;
const DEFAULT_GAIN_MILLI: u32 = 1_000;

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

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Latest {
    seq: u64,
    taken: u64,
    jpeg: Vec<u8>,
}

/// A frame for the processed stream: a share of the frame (released as soon as its luma is
/// copied) and what to draw on it.
struct Job {
    frame: FrameLease<FrameMetadata>,
    overlays: Vec<Overlay>,
    draw: bool,
    divisor: u32,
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

    /// Whether the vision thread should hand this frame over (watched, and due by the rate cap).
    fn due(&self, now: u64) -> bool {
        if now > self.watched_until.load(Ordering::Relaxed) {
            return false;
        }
        let interval = (1e9 / f64::from(STREAM_FPS)) as u64;
        let last = self.last_offer.load(Ordering::Relaxed);
        // A little slack, so a 60 fps camera is not halved to 20 fps by jitter.
        if now.saturating_sub(last) + interval / 8 < interval {
            return false;
        }
        self.last_offer.store(now, Ordering::Relaxed);
        true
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
        let (mut luma, mut u, mut v, mut jpeg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
            let Some((width, height, scale)) = copy_stream_luma(&job.frame, job.divisor, &mut luma) else {
                continue;
            };
            // The frame's buffer goes back to the camera before the drawing and encoding.
            drop(job.frame);
            let mut canvas = Canvas::grey(std::mem::take(&mut luma), width, height, std::mem::take(&mut u), std::mem::take(&mut v));
            if job.draw {
                overlay::draw(&mut canvas, &job.overlays, scale);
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

/// A board detection for the record: found or not. A failed detection is logged and reported as
/// not found, so one bad frame never stops the stream.
fn detect_board(board: &Board, frame: &FrameLease) -> BoardRecord {
    match calibrate::detect(board, frame) {
        Ok(Some(found)) => BoardRecord {
            found: true,
            ids: found.ids.iter().map(|&id| id as i32).collect(),
            corners: found.corners.iter().map(|c| [c.u, c.v]).collect(),
        },
        Ok(None) => BoardRecord::default(),
        Err(e) => {
            eprintln!("photonstyx: board detection failed: {e}");
            BoardRecord::default()
        }
    }
}

/// The luma of `frame` decimated for the processed stream: every `step`th pixel in each
/// direction, `step` the smallest that makes the frame at most [`PROCESSED_MAX_WIDTH`] wide at
/// `divisor` or more. Packed into `out`; returns the size and the scale from full-frame pixels.
///
/// SEAM B: Styx `next`'s capture has no hardware pyramid level (the ISP's half-size output), so
/// the decimation is always done here on the CPU, by sampling the full frame. The processed stream
/// used to take the ISP's level (a box-filtered half) when one was asked for. The size and scale
/// are the same as before, but the pixels are sampled, not filtered, so they differ from that level.
fn copy_stream_luma(frame: &FrameLease<FrameMetadata>, divisor: u32, out: &mut Vec<u8>) -> Option<(usize, usize, f64)> {
    let full_width = frame.format().resolution.width.get() as usize;
    let full_height = frame.format().resolution.height.get() as usize;
    let mut step = divisor.max(1) as usize;
    while full_width / step > PROCESSED_MAX_WIDTH {
        step *= 2;
    }
    let plane = *frame.layouts().first()?;
    let read = frame.read()?;
    let data = read.bytes();
    let (w, h) = (full_width / step, full_height / step);
    if w == 0 || h == 0 {
        return None;
    }
    out.clear();
    out.reserve(w * h);
    for y in 0..h {
        let row = plane.offset + y * step * plane.stride;
        for x in 0..w {
            out.push(*data.get(row + x * step)?);
        }
    }
    let scale = w as f64 / full_width as f64;
    Some((w, h, scale))
}

/// Where an opened frame's pixels come from when the detector runs on them.
///
/// SEAM C: Eidos `094b9cae` reads frames only as `FrameLease<()>` (its `FrameLeaseCompat` is
/// implemented for that instantiation alone), while Styx `next`'s capture delivers
/// `FrameLease<FrameMetadata>`. Styx's leases are not convertible without a copy, so the detector
/// gets a copy of the visible rows into a `FrameLease<()>` from this pool (Styx's counted
/// `copy_into`). One copy of the frame per detected frame; the copy goes away when Eidos reads the
/// lease directly (see the report).
struct DetectorCopy {
    pool: FramePool<()>,
    format: MediaFormat,
}

impl DetectorCopy {
    fn new(format: MediaFormat) -> Result<Self, String> {
        let layouts = packed_layouts(
            format.code,
            format.resolution.width.get(),
            format.resolution.height.get(),
            None,
            None,
        )
        .map_err(|e| format!("frame layout: {e:?}"))?;
        let span = layouts.span().ok_or("frame layout overflows")?;
        let pool = FramePool::host(2, BufferSize::new(span.max(1), 0)).map_err(|e| format!("detector pool: {e:?}"))?;
        Ok(Self { pool, format })
    }

    /// A copy of `lease` for the detector. The pool is made again if the format changes.
    fn copy(copier: &mut Option<DetectorCopy>, lease: &FrameLease<FrameMetadata>) -> Result<FrameLease<()>, String> {
        let format = *lease.format();
        if copier.as_ref().is_none_or(|c| c.format != format) {
            *copier = Some(DetectorCopy::new(format)?);
        }
        let copier = copier.as_mut().expect("set above");
        let layouts = packed_layouts(
            format.code,
            format.resolution.width.get(),
            format.resolution.height.get(),
            None,
            None,
        )
        .map_err(|e| format!("frame layout: {e:?}"))?;
        let mut dst = copier
            .pool
            .acquire(FrameEntry::new(lease.id(), lease.timestamp_ns(), format, layouts))
            .map_err(|e| format!("detector buffer: {e:?}"))?;
        lease
            .copy_into(&mut dst)
            .map_err(|e| format!("detector copy: {e:?}"))?;
        Ok(dst)
    }
}

/// The four stage hops the packed result carries before detection: the sensor, the dequeue, the
/// ISP's finish and the queue, each CLOCK_MONOTONIC ns, or `None` where the frame did not get
/// one. A frame from the in-process capture carries the sensor and the dequeue; a frame from the
/// Styx service's socket carries all four (Styx 48186131, `FrameMetadata::hops`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HopStamps {
    pub sensor: Option<u64>,
    pub dequeued: Option<u64>,
    pub isp_done: Option<u64>,
    pub queued: Option<u64>,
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

/// When the scene was imaged, CLOCK_MONOTONIC ns: the middle of the frame's exposure.
///
/// `sensor_timestamp_ns` is the receiver's start of frame, right after the exposure ends (the
/// same convention as dev's `FrameMeta::exposure_midpoint`, which subtracts half the exposure from
/// the timestamp). The midpoint is therefore `sensor_timestamp_ns - exposure_us * 1000 / 2`. With no
/// exposure reported, the sensor timestamp is used.
pub fn exposure_midpoint_ns(sensor_timestamp_ns: u64, exposure_us: u32) -> u64 {
    if exposure_us == 0 {
        return sensor_timestamp_ns;
    }
    sensor_timestamp_ns.saturating_sub(u64::from(exposure_us) * 1000 / 2)
}

/// Styx `next`'s crop of the sensor's pixel array, as `[x, y, width, height]`, when the frame has one.
fn crop_of(meta: &FrameMetadata) -> Option<[i32; 4]> {
    match meta.control(Control::Crop) {
        ControlValue::Crop(Some(rect)) => Some([rect.x as i32, rect.y as i32, rect.width as i32, rect.height as i32]),
        _ => None,
    }
}

/// The styx-controls updates a JNI control kind asks for. The Java side's units are kept (times,
/// frames a second, kelvin, microseconds); Styx's are thousandths and millihertz.
///
/// The 3A loop's controls (AE, EV, AWB, red and blue gains) need `aaa = true` on the Styx service
/// (see the guide's control names), which the in-process capture does not run, so those kinds are
/// refused with the reason.
pub fn updates_for(kind: i32, value: f64) -> Result<Vec<Update>, String> {
    let update = |control: Control, value: ControlValue| Update { control, value, frame: 0 };
    let milli = |v: f64| (v * 1000.0).round().max(0.0) as u32;
    Ok(match kind {
        CONTROL_EXPOSURE_US => vec![update(Control::Exposure, ControlValue::Manual(value.max(0.0) as u32))],
        CONTROL_GAIN => vec![update(Control::Gain, ControlValue::Manual(milli(value)))],
        CONTROL_AE if value != 0.0 => vec![
            update(Control::Exposure, ControlValue::Auto),
            update(Control::Gain, ControlValue::Auto),
        ],
        CONTROL_AE => {
            return Err("AE off holds the last values: that needs the 3A loop (aaa = true), which the in-process capture does not run".into());
        }
        CONTROL_EV => return Err("EV needs the 3A loop (aaa = true): the in-process capture has no EV control".into()),
        CONTROL_FPS => vec![update(Control::FrameRate, ControlValue::Manual(milli(value)))],
        CONTROL_AWB if value != 0.0 => vec![update(Control::WhiteBalance, ControlValue::Auto)],
        CONTROL_AWB => {
            return Err("AWB off needs a colour temperature: that is the 3A loop (aaa = true)".into());
        }
        CONTROL_COLOUR_TEMPERATURE => {
            vec![update(Control::WhiteBalance, ControlValue::Manual(value.max(0.0) as u32))]
        }
        CONTROL_RED_GAIN | CONTROL_BLUE_GAIN => {
            return Err("red and blue gains are 3A-loop controls (aaa = true): the in-process capture does not run that loop".into());
        }
        other => return Err(format!("unknown control {other}")),
    })
}

/// The Lemnos service's socket from the environment, if one is named.
fn lemnos_socket() -> Option<PathBuf> {
    std::env::var_os(LEMNOS_SOCKET_ENV).map(PathBuf::from)
}

/// Connects to the Lemnos service named by [`LEMNOS_SOCKET_ENV`], when one is named.
fn connect_lemnos() -> Result<Option<Client>, String> {
    match lemnos_socket() {
        None => Ok(None),
        Some(path) => styx_lemnos::connect(&path, "photonstyx")
            .map(Some)
            .map_err(|e| format!("lemnos {}: {e}", path.display())),
    }
}

/// A Lemnos client that lives as long as the process, for the native sessions that borrow it.
/// Connected once; a second open reuses it.
fn lemnos_for_open() -> Result<Option<&'static Client>, String> {
    static LEMNOS: Mutex<Option<&'static Client>> = Mutex::new(None);
    let mut slot = lock(&LEMNOS);
    if slot.is_none() {
        if let Some(client) = connect_lemnos()? {
            *slot = Some(Box::leak(Box::new(client)));
        }
    }
    Ok(*slot)
}

/// No native backend: the chooser's native lister with nothing in it.
struct NoNative;

impl NativeLister for NoNative {
    fn list_native(&self) -> Result<Vec<Listed>, ListError> {
        Ok(Vec::new())
    }
}

/// The chooser's plan over the cameras the backends list. Native cameras are listed only when a
/// Lemnos client is given.
fn plan_with(lemnos: Option<&Client>) -> Result<Plan, String> {
    let config = Config::default();
    let libcamera: &dyn LibcameraLister = &real::Libcamera;
    let v4l2: &dyn V4l2Lister = &real::Probe;
    let result = match lemnos {
        Some(client) => select(&real::Lemnos { client }, libcamera, v4l2, &config),
        None => select(&NoNative, libcamera, v4l2, &config),
    };
    result.map_err(|e| e.to_string())
}

/// Opens the camera the chooser gave one owner, grey, at `width` x `height` and `fps` (0: the
/// backend's own rate; the native path needs one).
fn open_owner(
    selected: &Selected,
    lemnos: Option<&'static Client>,
    width: u32,
    height: u32,
    fps: u32,
) -> Result<Box<dyn CaptureSource + Send>, String> {
    match selected.owner {
        Backend::Native => {
            let client = lemnos.ok_or_else(|| format!("native camera {} needs {LEMNOS_SOCKET_ENV}", selected.id))?;
            if fps == 0 {
                return Err("a native camera needs a frame rate (fps > 0)".into());
            }
            let devices = client.list().map_err(|e| format!("lemnos discovery: {e}"))?;
            let camera = styx_native::cameras(&devices)
                .cameras
                .into_iter()
                .find(|c| c.name() == selected.key)
                .ok_or_else(|| format!("native camera {} is not on the daemon", selected.id))?;
            // The session borrows its client and camera for as long as it runs, and the capture
            // outlives [`Session::open`]: both are kept for the process (one small camera record
            // per open of a native camera).
            let camera: &'static Camera = Box::leak(Box::new(camera));
            let request = Request {
                width,
                height,
                fps_milli: fps * 1000,
                format: Some(FourCc::GREY),
                bit_depth: None,
                bayer: None,
            };
            let initial = Initial {
                exposure_us: DEFAULT_EXPOSURE_US,
                gain_milli: DEFAULT_GAIN_MILLI,
                frame_rate_milli: fps * 1000,
            };
            let session = NativeSession::new(client, camera, request, Policy::default(), SystemClock::default())
                .with_controls(initial);
            let capture = NativeCapture::start(session).map_err(|e| format!("cannot start '{}': {e}", selected.id))?;
            Ok(Box::new(capture))
        }
        Backend::Libcamera => {
            let config = styx_libcamera::CaptureConfig {
                code: FourCc::GREY,
                width,
                height,
                buffers: 4,
            };
            let mut capture = LibcameraCapture::open(&selected.key, config)
                .map_err(|e| format!("cannot start '{}': {e}", selected.id))?;
            if fps > 0 {
                capture
                    .set_controls(&[Update {
                        control: Control::FrameRate,
                        value: ControlValue::Manual(fps * 1000),
                        frame: 0,
                    }])
                    .map_err(|e| format!("cannot set the frame rate of '{}': {e}", selected.id))?;
            }
            Ok(Box::new(capture))
        }
        Backend::V4l2 => {
            let mut config = styx_v4l2::StreamConfig::new(FourCc::GREY, width, height);
            if fps > 0 {
                config.interval = Interval::new(1, fps);
            }
            let capture = V4l2Capture::start(&selected.key, config)
                .map_err(|e| format!("cannot start '{}': {e}", selected.id))?;
            Ok(Box::new(capture))
        }
    }
}

struct Capture {
    frames: Option<Box<dyn CaptureSource + Send>>,
    detector: Option<Detector>,
    /// The detector's copies of the frames (see [`DetectorCopy`]).
    copier: Option<DetectorCopy>,
    processed_enabled: bool,
    draw: bool,
    divisor: u32,
    sequence: i64,
    /// A board detection asked for on the next frame (taken by `process`).
    board_request: Option<Board>,
}

pub struct Session {
    capture: Mutex<Capture>,
    /// Where the opened mode's frames sit in the sensor's full field (`x, y, width, height`),
    /// when the mode is a window of it (e.g. 1280x480 inside 1280x800); read from the first frame.
    crop: Option<[i32; 4]>,
    preview: Mutex<Option<Preview<FrameMetadata>>>,
    /// The raw stream's reader, while someone watches it (the preview encodes only then).
    raw: Mutex<Option<Reader>>,
    raw_watched_until: AtomicU64,
    processed: Arc<Processed>,
    processed_thread: Mutex<Option<JoinHandle<()>>>,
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

/// Names of the cameras Styx sees, as `open` takes them.
pub fn list_cameras() -> Vec<String> {
    let client = connect_lemnos().unwrap_or_else(|e| {
        eprintln!("photonstyx: {e}");
        None
    });
    match plan_with(client.as_ref()) {
        Ok(plan) => plan.cameras.into_iter().map(|c| c.id).collect(),
        Err(e) => {
            eprintln!("photonstyx: cannot list cameras: {e}");
            Vec::new()
        }
    }
}

impl Session {
    /// Open `camera` (a name from [`list_cameras`]; empty takes the first) at exactly `width` x
    /// `height`, at `fps` (0: the backend's natural rate), as grey frames. Detection runs on the
    /// full frame (see `detect.rs`, SEAM B).
    pub fn open(camera: &str, width: u32, height: u32, fps: u32) -> Result<Self, String> {
        let lemnos = lemnos_for_open()?;
        let plan = plan_with(lemnos)?;
        let selected = plan
            .cameras
            .iter()
            .find(|c| camera.is_empty() || c.id == camera)
            .ok_or_else(|| format!("no camera named '{camera}' (found {} cameras)", plan.cameras.len()))?;
        let mut frames = open_owner(selected, lemnos, width, height, fps)?;
        // A windowed mode reports its place in the full field on every frame; take it from the
        // first one so the caller can place a full-field calibration before detection starts.
        let crop = match frames.next_frame(Duration::from_millis(2000)) {
            Ok(Some(lease)) => crop_of(lease.meta()),
            _ => None,
        };
        let preview = Preview::new(
            PreviewConfig::new(PREVIEW_MAX_SIZE.0, PREVIEW_MAX_SIZE.1)
                .max_fps(f64::from(STREAM_FPS))
                .quality(PREVIEW_QUALITY),
        )
        .map_err(|e| format!("cannot start the preview: {e}"))?;
        let processed = Arc::new(Processed::new());
        let thread = {
            let processed = processed.clone();
            std::thread::Builder::new()
                .name("photonstyx-processed".into())
                .spawn(move || processed.run())
                .map_err(|e| format!("cannot start the processed stream: {e}"))?
        };
        Ok(Self {
            crop,
            capture: Mutex::new(Capture {
                frames: Some(frames),
                detector: None,
                copier: None,
                processed_enabled: false,
                draw: true,
                divisor: 1,
                sequence: 0,
                board_request: None,
            }),
            preview: Mutex::new(Some(preview)),
            raw: Mutex::new(None),
            raw_watched_until: AtomicU64::new(0),
            processed,
            processed_thread: Mutex::new(Some(thread)),
        })
    }

    /// The opened mode's window in the sensor's full field (`x, y, width, height`), or `None` for
    /// a full-field mode.
    pub fn crop(&self) -> Option<[i32; 4]> {
        self.crop
    }

    /// Stop the capture, then the streams (their readers end).
    pub fn stop(&self) {
        if let Some(mut frames) = lock(&self.capture).frames.take() {
            frames.stop();
        }
        lock(&self.raw).take();
        if let Some(preview) = lock(&self.preview).take() {
            drop(preview);
        }
        self.processed.stop.store(true, Ordering::Release);
        self.processed.job_ready.notify_all();
        lock(&self.processed.job).take();
        if let Some(thread) = lock(&self.processed_thread).take() {
            let _ = thread.join();
        }
    }

    /// Replace the detector and the stream settings.
    pub fn configure(&self, config: &PipelineConfig) -> Result<(), String> {
        let detector = Detector::new(config)?;
        let mut capture = lock(&self.capture);
        capture.detector = Some(detector);
        capture.processed_enabled = config.processed_stream;
        capture.draw = config.draw;
        capture.divisor = config.stream_divisor.max(1);
        Ok(())
    }

    /// Detect `board` on the next frame (calibration snapshots). The result rides in that frame's
    /// record (see `pack.rs`); a later request replaces an unanswered one.
    pub fn request_board(&self, board: Board) {
        lock(&self.capture).board_request = Some(board);
    }

    /// Apply a standard control (`CONTROL_*`). Returns the value asked for: Styx `next`'s
    /// `set_controls` does not report the value in force, and the frames' metadata carries that.
    ///
    /// The capture's lock is held while the vision thread waits for a frame, so a control waits
    /// for that wait (at most its timeout).
    pub fn set_control(&self, kind: i32, value: f64) -> Result<f64, String> {
        let updates = updates_for(kind, value)?;
        let mut capture = lock(&self.capture);
        let frames = capture.frames.as_mut().ok_or("the camera is stopped")?;
        frames
            .set_controls(&updates)
            .map_err(|e| format!("control {kind}: {e}"))?;
        Ok(value)
    }

    /// Wait up to `timeout` for the next frame and detect on it. `Ok(None)` on timeout.
    ///
    /// SEAM D: sliced delivery (dev's `lease.progress()` and `wait_complete`, which overlap the
    /// detection with the sensor's readout) is not on Styx `next` 48186131: the capture hands over
    /// whole frames only. The lease-progress API waits for Lemnos's FRAME-IN-PROGRESS (on Styx
    /// 48186131 that name appears only in the simulator, `crates/camera/sim/src/paced.rs`) and a
    /// later Styx item. Until then the whole frame is detected on, after its last row.
    pub fn process(&self, timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        let mut capture = lock(&self.capture);
        let next = {
            let frames = capture.frames.as_mut().ok_or("the camera is stopped")?;
            frames.next_frame(timeout)
        };
        let lease = match next {
            Ok(Some(lease)) => lease,
            Ok(None) => return Ok(None),
            Err(CaptureError::Stopped) => return Err("the camera stopped".into()),
            Err(e) => return Err(format!("the camera failed: {e}")),
        };
        let taken = monotonic_ns();
        // Hops and the exposure midpoint are CLOCK_MONOTONIC; the result is on CLOCK_BOOTTIME
        // (PhotonVision's latency).
        let boot_offset = boottime_ns() as i64 - monotonic_ns() as i64;
        let boot = |mono: Option<u64>| mono.map_or(0, |ns| ns as i64 + boot_offset);

        let meta = lease.meta();
        let (width, height) = (
            lease.format().resolution.width.get() as i32,
            lease.format().resolution.height.get() as i32,
        );
        // When the scene was imaged: the middle of the frame's exposure (see `exposure_midpoint_ns`).
        // Robot code aligns vision with odometry on it.
        let capture_nanos = (exposure_midpoint_ns(meta.sensor_timestamp_ns, meta.exposure_us) as i64) + boot_offset;
        let hops = frame_hops(meta);
        capture.sequence += 1;
        let sequence = capture.sequence;

        let Capture {
            detector,
            copier,
            board_request,
            processed_enabled,
            draw,
            divisor,
            ..
        } = &mut *capture;
        let detect_start = monotonic_ns();
        // SEAM C: the detector reads a copy of the frame (see `DetectorCopy`), made only when
        // something will read it.
        let input = if detector.is_some() || board_request.is_some() {
            Some(DetectorCopy::copy(copier, &lease)?)
        } else {
            None
        };
        // SEAM B: the whole frame is detected on (no pyramid level, see SEAM D and detect.rs).
        let detections = match (detector.as_mut(), input.as_ref()) {
            (Some(detector), Some(input)) => detector.process(input)?,
            _ => Detections::default(),
        };
        let board = match (board_request.take(), input.as_ref()) {
            (Some(board), Some(input)) => Some(detect_board(&board, input)),
            _ => None,
        };
        drop(input);
        let detect_end = monotonic_ns();

        // The streams: a share of the frame goes to the processed stream, and the raw preview
        // takes the frame by reference (it shares it itself). Neither waits on the other.
        if *processed_enabled && self.processed.due(detect_end) {
            self.processed.put(Job {
                frame: lease.share(),
                overlays: detections.overlays.clone(),
                draw: *draw,
                divisor: *divisor,
            });
        }
        let raw_watched = detect_end <= self.raw_watched_until.load(Ordering::Relaxed);
        if !raw_watched {
            // Nobody watches the raw stream: drop its reader (when the stream thread is not
            // waiting on it), so the preview stops encoding for it.
            if let Ok(mut raw) = self.raw.try_lock() {
                raw.take();
            }
        } else if let Some(preview) = lock(&self.preview).as_ref() {
            preview.offer(&lease);
        }

        let mut stages = [0i64; STAGES];
        stages[..4].copy_from_slice(&hop_stages(hops, boot_offset));
        stages[4] = boot(Some(taken));
        stages[5] = boot(Some(detect_start));
        stages[6] = boot(Some(detect_end));
        let mut record = FrameRecord {
            sequence,
            capture_nanos,
            processing_nanos: (detect_end - detect_start) as i64,
            stages,
            width,
            height,
            multi: detections.multi,
            targets: detections.targets,
            board,
        };
        record.stages[7] = boot(Some(monotonic_ns()));
        Ok(Some(pack::encode(&record)))
    }

    /// Attaches a reader to the raw preview's ring: the preview's worker runs the handshake
    /// between frames, so a camera that has stopped answers after its five-second bound.
    fn attach_reader(&self) -> Result<Reader, String> {
        let (server, client) = UnixStream::pair().map_err(|e| format!("cannot make the preview socket: {e}"))?;
        lock(&self.preview)
            .as_ref()
            .ok_or("the camera is stopped")?
            .attach(server);
        Reader::connect(client).map_err(|e| format!("the preview did not answer: {e:?}"))
    }

    /// The newest raw JPEG (grey, from the preview), waiting up to `timeout` for a new one.
    pub fn raw_jpeg(&self, timeout: Duration) -> Option<Vec<u8>> {
        self.raw_watched_until
            .store(monotonic_ns() + WATCH_TIMEOUT_NS, Ordering::Relaxed);
        let mut raw = lock(&self.raw);
        if raw.is_none() {
            *raw = self.attach_reader().ok();
        }
        let reader = raw.as_mut()?;
        reader.wait(Some(timeout)).ok()?;
        let frame = reader.latest().ok()??;
        frame.read(jpeg_bytes).ok().flatten()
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

/// The encoded JPEG of one ring frame: its one plane, `len` bytes at its offset.
fn jpeg_bytes(lease: &FrameLease<()>) -> Option<Vec<u8>> {
    let plane = *lease.layouts().first()?;
    let read = lease.read()?;
    read.bytes()
        .get(plane.offset..plane.offset.checked_add(plane.len)?)
        .map(<[u8]>::to_vec)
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
    fn an_in_process_frame_carries_sensor_and_dequeue_only() {
        // What the in-process capture stamps (libcamera, native, V4L2): no ISP and no queue.
        let mut meta = FrameMetadata::default();
        meta.hops.set(Hop::Sensor, 1_000);
        meta.hops.set(Hop::Dequeued, 2_000);
        let hops = frame_hops(&meta);
        assert_eq!(hops, HopStamps { sensor: Some(1_000), dequeued: Some(2_000), isp_done: None, queued: None });
        // The two absent stages are 0 on the record, so the Java side skips them.
        assert_eq!(hop_stages(hops, 42), [1_042, 2_042, 0, 0]);
    }

    #[test]
    fn a_service_socket_frame_carries_all_four_hops() {
        let mut meta = FrameMetadata::default();
        meta.hops.set(Hop::Sensor, 1_000);
        meta.hops.set(Hop::Dequeued, 2_000);
        meta.hops.set(Hop::IspDone, 3_000);
        meta.hops.set(Hop::Queued, 4_000);
        assert_eq!(hop_stages(frame_hops(&meta), 0), [1_000, 2_000, 3_000, 4_000]);
    }

    #[test]
    fn a_frame_with_no_hops_has_no_stages() {
        let meta = FrameMetadata { sensor_timestamp_ns: 123_456, ..FrameMetadata::default() };
        assert_eq!(frame_hops(&meta), HopStamps::default());
        assert_eq!(hop_stages(frame_hops(&meta), 42), [0, 0, 0, 0]);
    }

    #[test]
    fn exposure_midpoint_is_half_an_exposure_before_the_sensor_timestamp() {
        // 4 ms exposure ending at 10 ms: the frame was imaged from 6 ms to 10 ms, midpoint 8 ms.
        assert_eq!(exposure_midpoint_ns(10_000_000, 4_000), 8_000_000);
        // No exposure reported: the sensor timestamp.
        assert_eq!(exposure_midpoint_ns(10_000_000, 0), 10_000_000);
        // A short start never underflows.
        assert_eq!(exposure_midpoint_ns(1_000, 10_000), 0);
    }

    #[test]
    fn controls_use_styx_units_and_names() {
        let gain = updates_for(CONTROL_GAIN, 2.0).expect("gain");
        assert_eq!(gain[0].control, Control::Gain);
        assert_eq!(gain[0].value, ControlValue::Manual(2000));
        let fps = updates_for(CONTROL_FPS, 30.0).expect("fps");
        assert_eq!(fps[0].control, Control::FrameRate);
        assert_eq!(fps[0].value, ControlValue::Manual(30_000));
        let exposure = updates_for(CONTROL_EXPOSURE_US, 8_000.0).expect("exposure");
        assert_eq!(exposure[0].value, ControlValue::Manual(8_000));
        let kelvin = updates_for(CONTROL_COLOUR_TEMPERATURE, 4_500.0).expect("kelvin");
        assert_eq!(kelvin[0].control, Control::WhiteBalance);
        assert_eq!(kelvin[0].value, ControlValue::Manual(4_500));
        // The 3A-loop kinds are refused with the reason, not silently dropped.
        assert!(updates_for(CONTROL_EV, 0.5).unwrap_err().contains("3A loop"));
        assert!(updates_for(CONTROL_RED_GAIN, 1.5).unwrap_err().contains("3A-loop"));
        assert!(updates_for(99, 0.0).unwrap_err().contains("unknown control"));
    }

    #[test]
    fn stream_luma_decimates_the_full_frame_on_the_cpu() {
        // SEAM B: a 4x2 grey frame at divisor 2 samples every second pixel and row.
        use styx_format::{ColorRange, ColorSpace, Resolution};
        use styx_frame::{FramePool, packed_layouts};
        let format = MediaFormat::new(FourCc::GREY, Resolution::new(4, 2).unwrap(), ColorSpace::Unknown, ColorRange::Unknown);
        let layouts = packed_layouts(format.code, 4, 2, None, None).unwrap();
        let pool: FramePool<FrameMetadata> = FramePool::host(1, BufferSize::new(layouts.span().unwrap(), 0)).unwrap();
        let mut lease = pool.acquire(FrameEntry::new(1, 0, format, layouts)).unwrap();
        {
            let mut planes = lease.write().unwrap();
            planes.bytes().copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        let mut out = Vec::new();
        let (w, h, _) = copy_stream_luma(&lease, 2, &mut out).expect("luma");
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![1, 3]);
    }

    #[test]
    fn seam_c_detector_copy_keeps_the_frame_and_its_identity() {
        use styx_format::{ColorRange, ColorSpace, Resolution};
        use styx_frame::{FramePool, packed_layouts};
        let format = MediaFormat::new(FourCc::GREY, Resolution::new(4, 2).unwrap(), ColorSpace::Unknown, ColorRange::Unknown);
        let layouts = packed_layouts(format.code, 4, 2, None, None).unwrap();
        let pool: FramePool<FrameMetadata> = FramePool::host(1, BufferSize::new(layouts.span().unwrap(), 0)).unwrap();
        let mut lease = pool.acquire(FrameEntry::new(9, 777, format, layouts)).unwrap();
        lease.write().unwrap().bytes().copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        let mut copier = None;
        let copy = DetectorCopy::copy(&mut copier, &lease).expect("copy");
        assert_eq!(copy.id(), 9);
        assert_eq!(copy.timestamp_ns(), 777);
        assert_eq!(copy.read().unwrap().bytes()[..8], [10, 20, 30, 40, 50, 60, 70, 80]);
    }
}
