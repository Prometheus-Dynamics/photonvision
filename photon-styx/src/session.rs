//! One camera, read through the Styx service. Detection runs on ISP output 0 (the NV12 picture the
//! PiSP back end or the soft ISP made, at the camera's full size), paired with ISP output 1 (the
//! pyramid level, 640x400) by frame id: one ISP job publishes both, they share the raw frame's
//! sequence, carry the same metadata and the same made-by. The control socket sets controls and
//! lists cameras. PV never opens a camera itself.
//!
//! Each frame's metadata arrives as the socket frame's user bytes: all four hop stamps, the
//! controls in force, and the made-by byte.
//!
//! The vision thread only detects: both streams are encoded on threads of their own, at most
//! [`STREAM_FPS`] frames a second, only while someone watches, and from the newest frame only (a
//! slow viewer never holds up capture or detection).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use styx_control_client::ControlClient;
use styx_controls::{Control, ControlValue, FrameMetadata, Hop, MadeBy};
use styx_frame::FrameLease;
use styx_jpeg::{JpegEncoder, PlanarInput};
use styx_preview::{Preview, PreviewConfig};
use styx_socket::{Frame, Next, ReadError, Reader};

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

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The pairing of a camera's raw frames with its ISP level, by frame id. Pure: the readers feed
/// it, and the tests drive it with plain values.
///
/// - A level with no raw frame of its id is dropped when a newer raw frame arrives, and a raw
///   frame never waits for its level (a missing partner is `None`, counted as unmatched).
/// - An id that goes backwards means the camera restarted (its sequence restarts): both sides
///   reset. So does a stall or resume edge, reported by the caller through [`Pairer::reset`].
/// - A level pairs only with a raw frame of the same id, and only when its made-by agrees with
///   the made-by the pairs so far carry; a change of made-by (the ISP switched between PiSP and
///   the soft ISP) resets the pairing and that frame goes unpaired.
pub struct Pairer<L> {
    pending: Option<Pending<L>>,
    last_frame: Option<u64>,
    made_by: Option<MadeBy>,
    paired: u64,
    unmatched: u64,
}

struct Pending<L> {
    id: u64,
    made: MadeBy,
    level: L,
}

impl<L> Default for Pairer<L> {
    fn default() -> Self {
        Self { pending: None, last_frame: None, made_by: None, paired: 0, unmatched: 0 }
    }
}

impl<L> Pairer<L> {
    /// Forgets the pending level and the ids seen (the camera restarted, or the stream stalled
    /// and resumed). The counters stay.
    pub fn reset(&mut self) {
        self.pending = None;
        self.last_frame = None;
        self.made_by = None;
    }

    /// A level from ISP output 1 for frame `id`. A camera's own frame is no level and is ignored.
    pub fn offer_level(&mut self, id: u64, made: MadeBy, level: L) {
        if made == MadeBy::Camera {
            return;
        }
        if self.pending.as_ref().is_some_and(|p| p.id > id) {
            // The id went backwards: the camera restarted, so the old sequence is gone.
            self.reset();
        }
        if self.pending.replace(Pending { id, made, level }).is_some() {
            self.unmatched += 1;
        }
    }

    /// The level for raw frame `id`, if one with the same id is pending and its made-by agrees.
    /// Never waits: `None` when there is no partner (yet or at all).
    pub fn take(&mut self, id: u64) -> Option<L> {
        if self.last_frame.is_some_and(|last| id < last) {
            self.reset();
        }
        self.last_frame = Some(id);
        let pending = self.pending.take()?;
        if pending.id > id {
            // The level is for a later frame: keep it, this frame has no partner.
            self.pending = Some(pending);
            return None;
        }
        if pending.id < id {
            // Its raw frame went by before the level came: dropped, never waited for.
            self.unmatched += 1;
            return None;
        }
        if self.made_by.is_some_and(|made| made != pending.made) {
            // The made-by changed: this pair does not agree, so it is not paired.
            self.made_by = Some(pending.made);
            self.unmatched += 1;
            return None;
        }
        self.made_by = Some(pending.made);
        self.paired += 1;
        Some(pending.level)
    }

    /// The made-by the pairs carry, `None` before the first pair.
    pub fn made_by(&self) -> Option<MadeBy> {
        self.made_by
    }

    /// The pairs made and the levels dropped or never paired, as counters.
    #[allow(dead_code)]
    pub fn counts(&self) -> (u64, u64) {
        (self.paired, self.unmatched)
    }
}

/// A frame for the processed stream: a share of the level (or of the raw frame when no level
/// came) and what to draw on it.
struct Job {
    frame: FrameLease<()>,
    overlays: Vec<Overlay>,
    draw: bool,
    full_width: usize,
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
            let Some((width, height)) = copy_luma(&job.frame, &mut luma) else {
                continue;
            };
            let scale = width as f64 / job.full_width.max(1) as f64;
            // The frame's buffer goes back to the service before the drawing and encoding.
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
fn detect_board(board: &Board, frame: &FrameLease<()>) -> BoardRecord {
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

/// The luma plane of `frame` packed into `out`, every row and column: no decimation, the level
/// is already the size the processed stream shows. Returns the size.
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
    Some((width, height))
}

/// The four stage hops the packed result carries before detection: the sensor, the dequeue, the
/// ISP's finish and the queue, each CLOCK_MONOTONIC ns, or `None` where the frame did not get
/// one. The service's socket frames carry all four (`FrameMetadata::hops`).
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
/// The 3A controls are forwarded by name, so the service's 3A loop owns them:
/// - AE off (`ae off`), EV (`ev`), AWB off (`awb off`), red and blue gain (`red_gain`, `blue_gain`):
///   the service applies them when its loop is on (`aaa = true`) and refuses them with its
///   reason when it is off. AE on and AWB on are standard controls (auto exposure and gain, auto
///   white balance), which the service runs without its loop.
pub fn writes_for(kind: i32, value: f64) -> Result<Vec<Write>, String> {
    let milli = |v: f64| (v * 1000.0).round().max(0.0) as u32;
    let text = |v: f64| format!("{v}");
    Ok(match kind {
        CONTROL_EXPOSURE_US => vec![Write::Standard(Control::Exposure, ControlValue::Manual(value.max(0.0) as u32))],
        CONTROL_GAIN => vec![Write::Standard(Control::Gain, ControlValue::Manual(milli(value)))],
        CONTROL_AE if value != 0.0 => vec![
            Write::Standard(Control::Exposure, ControlValue::Auto),
            Write::Standard(Control::Gain, ControlValue::Auto),
        ],
        CONTROL_AE => vec![Write::Named("ae", "off".into())],
        CONTROL_EV => vec![Write::Named("ev", text(value))],
        CONTROL_FPS => vec![Write::Standard(Control::FrameRate, ControlValue::Manual(milli(value)))],
        CONTROL_AWB if value != 0.0 => vec![Write::Standard(Control::WhiteBalance, ControlValue::Auto)],
        CONTROL_AWB => vec![Write::Named("awb", "off".into())],
        CONTROL_COLOUR_TEMPERATURE => {
            vec![Write::Standard(Control::WhiteBalance, ControlValue::Manual(value.max(0.0) as u32))]
        }
        CONTROL_RED_GAIN => vec![Write::Named("red_gain", text(value))],
        CONTROL_BLUE_GAIN => vec![Write::Named("blue_gain", text(value))],
        other => return Err(format!("unknown control {other}")),
    })
}

/// The service's control socket: `PHOTON_STYX_CONTROL_SOCKET`, else the service's default.
fn control_socket() -> PathBuf {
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

/// Reads the next frame of `reader`, waiting up to `timeout`. A stall or resume edge resets the
/// pairing (the camera restarted or stopped). `Ok(None)` on timeout.
fn next_raw(reader: &mut Reader, pairer: &mut Pairer<Frame>, timeout: Duration) -> Result<Option<Frame>, String> {
    let deadline = Instant::now() + timeout;
    loop {
        match reader.next_event() {
            Ok(Next::Frame(frame)) => return Ok(Some(frame)),
            Ok(Next::Idle) => {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Ok(None);
                }
                reader.wait(Some(left)).map_err(|e| format!("the camera's socket: {e}"))?;
            }
            Ok(Next::Stalled(_)) | Ok(Next::Resumed { .. }) => pairer.reset(),
            Err(ReadError::Ended(_)) => return Err("the camera stopped".into()),
            Err(e) => return Err(format!("the camera failed: {e:?}")),
        }
    }
}

/// Takes every level the ISP output 1 reader has ready, without waiting, into `pairer`.
fn drain_levels(reader: &mut Reader, pairer: &mut Pairer<Frame>) -> Result<(), String> {
    loop {
        match reader.next_event() {
            Ok(Next::Frame(frame)) => {
                if let Some(made) = MadeBy::of(frame.user()) {
                    pairer.offer_level(frame.lease().id(), made, frame);
                }
            }
            Ok(Next::Idle) => return Ok(()),
            Ok(Next::Stalled(_)) | Ok(Next::Resumed { .. }) => pairer.reset(),
            Err(e) => return Err(format!("the level stream failed: {e:?}")),
        }
    }
}

struct Capture {
    /// ISP output 0 (NV12): the detection frames.
    frames: Option<Reader>,
    /// ISP output 1: the pyramid level. `None` when the service publishes none.
    levels: Option<Reader>,
    pairer: Pairer<Frame>,
    detector: Option<Detector>,
    processed_enabled: bool,
    draw: bool,
    sequence: i64,
    /// A board detection asked for on the next frame (taken by `process`).
    board_request: Option<Board>,
    /// The made-by of the last frame (diagnostics: PiSP or soft, per camera).
    made_by: Option<MadeBy>,
}

pub struct Session {
    capture: Mutex<Capture>,
    /// The camera's id on the service (what the control socket names it by).
    camera: String,
    control: Mutex<ControlClient>,
    /// Where the opened mode's frames sit in the sensor's full field (`x, y, width, height`),
    /// when the mode is a window of it; read from the first frame.
    crop: Option<[i32; 4]>,
    preview: Mutex<Option<Preview<()>>>,
    /// The raw preview's reader, while someone watches it (the preview encodes only then).
    watch: Mutex<Option<Reader>>,
    watch_until: AtomicU64,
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
        let mut frames = connect_within(isp0)?;
        let mut pairer = Pairer::default();
        // The first frame gives the mode's crop and checks the mode asked for (the ISP's size).
        let first = next_raw(&mut frames, &mut pairer, Duration::from_millis(2000))?
            .ok_or("the camera sent no frame")?;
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

        let preview = Preview::<()>::new(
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
            camera,
            control: Mutex::new(control),
            crop,
            capture: Mutex::new(Capture {
                frames: Some(frames),
                levels,
                pairer,
                detector: None,
                processed_enabled: false,
                draw: true,
                sequence: 0,
                board_request: None,
                made_by: None,
            }),
            preview: Mutex::new(Some(preview)),
            watch: Mutex::new(None),
            watch_until: AtomicU64::new(0),
            processed,
            processed_thread: Mutex::new(Some(thread)),
        })
    }

    /// The mode's window in the sensor's full field (`x, y, width, height`), or `None` for a
    /// full-field mode.
    pub fn crop(&self) -> Option<[i32; 4]> {
        self.crop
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
            capture.pairer.reset();
        }
        lock(&self.watch).take();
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
        Ok(())
    }

    /// Detect `board` on the next frame (calibration snapshots). The result rides in that frame's
    /// record (see `pack.rs`); a later request replaces an unanswered one.
    pub fn request_board(&self, board: Board) {
        lock(&self.capture).board_request = Some(board);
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

    /// Wait up to `timeout` for the next ISP output 0 frame, pair it with its level (ISP output 1,
    /// the same frame id), and detect on it. `Ok(None)` on timeout.
    ///
    /// SEAM D: sliced delivery (dev's `lease.progress()` and `wait_complete`, which overlap the
    /// detection with the sensor's readout) is not on Styx `next` 48186131: the socket hands over
    /// whole frames only. It waits for Lemnos's FRAME-IN-PROGRESS and a later Styx item.
    pub fn process(&self, timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        let mut capture = lock(&self.capture);
        let Capture { frames, levels, pairer, detector, processed_enabled, draw, sequence, board_request, made_by } = &mut *capture;
        let frames = frames.as_mut().ok_or("the camera is stopped")?;
        let Some(frame) = next_raw(frames, pairer, timeout)? else {
            return Ok(None);
        };
        // ISP output 1 of this frame's job is published before the next ISP output 0, so the
        // levels that are ready now are the ones this frame can pair with; nothing waits.
        if let Some(levels) = levels.as_mut() {
            drain_levels(levels, pairer)?;
        }
        let taken = monotonic_ns();
        // Hops and the exposure midpoint are CLOCK_MONOTONIC; the result is on CLOCK_BOOTTIME
        // (PhotonVision's latency).
        let boot_offset = boottime_ns() as i64 - monotonic_ns() as i64;
        let boot = |mono: Option<u64>| mono.map_or(0, |ns| ns as i64 + boot_offset);

        let meta = FrameMetadata::from_bytes(frame.user()).ok_or("the frame's metadata is not a version this build reads")?;
        *made_by = MadeBy::of(frame.user());
        let picture = frame.lease();
        let (width, height) = (picture.format().resolution.width.get() as i32, picture.format().resolution.height.get() as i32);
        // When the scene was imaged: the middle of the frame's exposure (see `exposure_midpoint_ns`).
        let capture_nanos = (exposure_midpoint_ns(meta.sensor_timestamp_ns, meta.exposure_us) as i64) + boot_offset;
        let hops = frame_hops(&meta);
        *sequence += 1;
        let record_sequence = *sequence;

        let level = pairer.take(picture.id());
        let detect_start = monotonic_ns();
        // The level is the pyramid level for the mask prep; with none, the picture is its own level.
        let level_lease = level.as_ref().map_or(picture, |l| l.lease());
        let detections = match detector.as_mut() {
            Some(detector) => detector.process(picture, level_lease)?,
            None => Detections::default(),
        };
        let board = match board_request.take() {
            Some(board) => Some(detect_board(&board, picture)),
            None => None,
        };
        frame.check().map_err(|e| format!("the frame was reused while detected on: {e:?}"))?;
        let detect_end = monotonic_ns();

        // The streams: the processed stream takes a share of the level (or the picture), the raw
        // preview takes the picture by reference. Neither waits on the other.
        if *processed_enabled && self.processed.due(detect_end) {
            let shown = level_lease.share();
            self.processed.put(Job {
                frame: shown,
                overlays: detections.overlays.clone(),
                draw: *draw,
                full_width: width as usize,
            });
        }
        let watched = detect_end <= self.watch_until.load(Ordering::Relaxed);
        if !watched {
            if let Ok(mut watch) = self.watch.try_lock() {
                watch.take();
            }
        } else if let Some(preview) = lock(&self.preview).as_ref() {
            preview.offer(picture);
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
            width,
            height,
            multi: detections.multi,
            targets: detections.targets,
            made_by: made_code(*made_by),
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
        self.watch_until.store(monotonic_ns() + WATCH_TIMEOUT_NS, Ordering::Relaxed);
        let mut watch = lock(&self.watch);
        if watch.is_none() {
            *watch = self.attach_reader().ok();
        }
        let reader = watch.as_mut()?;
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
    fn exposure_midpoint_is_half_an_exposure_before_the_sensor_timestamp() {
        // 4 ms exposure ending at 10 ms: the frame was imaged from 6 ms to 10 ms, midpoint 8 ms.
        assert_eq!(exposure_midpoint_ns(10_000_000, 4_000), 8_000_000);
        // No exposure reported: the sensor timestamp.
        assert_eq!(exposure_midpoint_ns(10_000_000, 0), 10_000_000);
        // A short start never underflows.
        assert_eq!(exposure_midpoint_ns(1_000, 10_000), 0);
    }

    #[test]
    fn controls_use_the_services_units_and_names() {
        assert_eq!(writes_for(CONTROL_GAIN, 2.0).unwrap(), vec![Write::Standard(Control::Gain, ControlValue::Manual(2000))]);
        assert_eq!(writes_for(CONTROL_FPS, 30.0).unwrap(), vec![Write::Standard(Control::FrameRate, ControlValue::Manual(30_000))]);
        assert_eq!(writes_for(CONTROL_EXPOSURE_US, 8_000.0).unwrap(), vec![Write::Standard(Control::Exposure, ControlValue::Manual(8_000))]);
        assert_eq!(writes_for(CONTROL_COLOUR_TEMPERATURE, 4_500.0).unwrap(), vec![Write::Standard(Control::WhiteBalance, ControlValue::Manual(4_500))]);
        assert!(writes_for(99, 0.0).unwrap_err().contains("unknown control"));
    }

    #[test]
    fn the_3a_controls_are_forwarded_by_name_to_the_services_loop() {
        assert_eq!(writes_for(CONTROL_AE, 0.0).unwrap(), vec![Write::Named("ae", "off".into())]);
        assert_eq!(writes_for(CONTROL_EV, 0.5).unwrap(), vec![Write::Named("ev", "0.5".into())]);
        assert_eq!(writes_for(CONTROL_AWB, 0.0).unwrap(), vec![Write::Named("awb", "off".into())]);
        assert_eq!(writes_for(CONTROL_RED_GAIN, 1.5).unwrap(), vec![Write::Named("red_gain", "1.5".into())]);
        assert_eq!(writes_for(CONTROL_BLUE_GAIN, 2.0).unwrap(), vec![Write::Named("blue_gain", "2".into())]);
        // AE on and AWB on are the standard auto controls.
        assert_eq!(writes_for(CONTROL_AE, 1.0).unwrap().len(), 2);
        assert_eq!(writes_for(CONTROL_AWB, 1.0).unwrap(), vec![Write::Standard(Control::WhiteBalance, ControlValue::Auto)]);
    }

    #[test]
    fn a_level_pairs_with_the_raw_frame_of_its_id() {
        let mut pairer = Pairer::default();
        pairer.offer_level(7, MadeBy::Pisp, "level7");
        assert_eq!(pairer.take(7), Some("level7"));
        assert_eq!(pairer.counts(), (1, 0));
    }

    #[test]
    fn a_missing_partner_is_dropped_and_never_waited_for() {
        let mut pairer = Pairer::default();
        // Raw 5 has no level: None at once.
        assert_eq!(pairer.take(5), None);
        // Level 6 arrives, but raw 6 never comes: the next raw frame (7) drops it.
        pairer.offer_level(6, MadeBy::Pisp, "level6");
        assert_eq!(pairer.take(7), None);
        assert_eq!(pairer.counts(), (0, 1));
        // And the next level pairs as usual.
        pairer.offer_level(8, MadeBy::Pisp, "level8");
        assert_eq!(pairer.take(8), Some("level8"));
    }

    #[test]
    fn a_level_for_a_later_frame_waits_for_it_and_is_not_dropped() {
        let mut pairer = Pairer::default();
        pairer.offer_level(9, MadeBy::Soft, "level9");
        assert_eq!(pairer.take(8), None);
        assert_eq!(pairer.take(9), Some("level9"));
        assert_eq!(pairer.counts(), (1, 0));
    }

    #[test]
    fn a_camera_frame_is_never_a_level() {
        let mut pairer = Pairer::default();
        pairer.offer_level(3, MadeBy::Camera, "raw");
        assert_eq!(pairer.take(3), None);
    }

    #[test]
    fn an_id_going_backwards_is_a_restart_and_resets_the_pairing() {
        let mut pairer = Pairer::default();
        assert_eq!(pairer.take(100), None);
        pairer.offer_level(101, MadeBy::Pisp, "old");
        // The camera restarted: its sequence begins again at 1.
        pairer.offer_level(1, MadeBy::Pisp, "new");
        assert_eq!(pairer.take(1), Some("new"));
        // The old pending level from before the restart is gone, not paired with 101 later.
        assert_eq!(pairer.take(101), None);
    }

    #[test]
    fn a_stall_or_resume_edge_resets_the_pairing() {
        let mut pairer = Pairer::default();
        pairer.offer_level(4, MadeBy::Pisp, "before");
        pairer.reset();
        assert_eq!(pairer.take(4), None);
        pairer.offer_level(5, MadeBy::Pisp, "after");
        assert_eq!(pairer.take(5), Some("after"));
    }

    #[test]
    fn a_change_of_made_by_does_not_pair_across_the_switch() {
        let mut pairer = Pairer::default();
        pairer.offer_level(1, MadeBy::Pisp, "pisp");
        assert_eq!(pairer.take(1), Some("pisp"));
        assert_eq!(pairer.made_by(), Some(MadeBy::Pisp));
        pairer.offer_level(2, MadeBy::Soft, "soft");
        // The ISP switched: the pair does not agree, so frame 2 is not paired.
        assert_eq!(pairer.take(2), None);
        assert_eq!(pairer.made_by(), Some(MadeBy::Soft));
        pairer.offer_level(3, MadeBy::Soft, "soft3");
        assert_eq!(pairer.take(3), Some("soft3"));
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
}
