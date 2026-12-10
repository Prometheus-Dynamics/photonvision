//! WPILib's `AprilTagJNI` over Eidos's tag detector and pose solver.
//!
//! Conversions into apriltag's conventions (9-native-line.md §0.4):
//! - Corners: apriltag's corner `i` is Eidos's corner `(5 - i) % 4` (Eidos `[1, 0, 3, 2]`), with
//!   apriltag's pixel-corner origin (+0.5 px). Eidos's marker order for the AprilTag families is a
//!   half turn from apriltag's: on the 2024 field images (step a's replay) apriltag's corner 0 is
//!   the tag's bottom-left in the image and Eidos's corner 1 is the same point.
//! - Poses: solved by Eidos on apriltag's corners, laid onto Eidos's object points so that each
//!   lands on apriltag's object point for it; the pose is then apriltag's, R and t unchanged.
//! - Homography and centre: apriltag's, from the ideal tag (±1) to the reported corners.
//! - Errors: apriltag's object-space error of each pose, so WPILib's own
//!   `getAmbiguity() = min/max` comes out on its scale (evaluated directly on Eidos's two poses).
//! - Decision margin: apriltag's (the lower of the mean white and mean black bit margins over the
//!   data bits), sampled on Eidos's quad; Eidos has no such number.
//!
//! Left as Eidos computes it: which tags are found, corner refinement, the poses themselves.
//! The quad-threshold knobs and thread count are accepted with no effect; `quadDecimate >= 2`
//! detects on a half-size level, as the board does with the ISP's second output.

use eidos_aruco::{ArucoDictionaryKind, BitGrid, dictionary};
use eidos_calibration::{
    CameraCalibration, CameraIntrinsics, DistortionCoefficients, LensModel, PixelCoordinate, PnpRefineConfig,
    Se3Transform, solve_square_pnp,
};
use eidos_core::catalog::OpParams;
use eidos_core::{FrameEntry, FrameRef, MemoryKind, layouts_from_slice, plane_layout_with_stride};
use eidos_detectors::aruco::{TrackedTagArgs, TrackedTagDetector, TrackedTagOutput};
use eidos_detectors::catalog::TrackedDetectorParams;
use jni::JNIEnv;
use jni::objects::{JDoubleArray, JObject, JString, JValue};
use jni::sys::{jboolean, jdouble, jint, jlong, jobject};
use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};

use super::linalg;
use super::{Error, Result};

const DETECTION: &str = "org/wpilib/vision/apriltag/AprilTagDetection";

struct Family {
    name: String,
    kind: ArucoDictionaryKind,
    detector: TrackedTagDetector,
    out: TrackedTagOutput,
}

#[derive(Clone, Copy)]
struct Config {
    quad_decimate: f32,
    decode_sharpening: f64,
}

pub struct Detector {
    config: Config,
    families: Vec<Family>,
    level: Vec<u8>,
}

fn kind(name: &str) -> Option<ArucoDictionaryKind> {
    match name {
        "tag36h11" => Some(ArucoDictionaryKind::AprilTag36h11),
        "tag16h5" => Some(ArucoDictionaryKind::AprilTag16h5),
        "tag25h9" => Some(ArucoDictionaryKind::AprilTag25h9),
        "tag36h10" => Some(ArucoDictionaryKind::AprilTag36h10),
        _ => None,
    }
}

fn detector(h: jlong) -> Result<&'static mut Detector> {
    if h == 0 {
        return Err(Error::Arg("null detector".into()));
    }
    // SAFETY: `h` is a handle from `create_detector`, freed only by `destroy_detector`.
    Ok(unsafe { &mut *(h as *mut Detector) })
}

pub fn create_detector(_: &mut JNIEnv) -> Result<jlong> {
    let d = Detector { config: Config { quad_decimate: 2.0, decode_sharpening: 0.25 }, families: Vec::new(), level: Vec::new() };
    Ok(Box::into_raw(Box::new(d)) as jlong)
}

pub fn destroy_detector(_: &mut JNIEnv, h: jlong) -> Result<()> {
    if h != 0 {
        // SAFETY: as in `detector`; Java calls this once, from close().
        drop(unsafe { Box::from_raw(h as *mut Detector) });
    }
    Ok(())
}

pub fn set_detector_config(env: &mut JNIEnv, h: jlong, config: jobject) -> Result<()> {
    // SAFETY: AprilTagJNI passes an AprilTagDetector.Config.
    let config = unsafe { JObject::from_raw(config) };
    let quad_decimate = env.get_field(&config, "quadDecimate", "F")?.f()?;
    let decode_sharpening = env.get_field(&config, "decodeSharpening", "D")?.d()?;
    let d = detector(h)?;
    d.config.quad_decimate = quad_decimate;
    d.config.decode_sharpening = decode_sharpening;
    Ok(())
}

/// The quad-threshold parameters have no Eidos counterpart: accepted, no effect.
pub fn set_detector_qtp(_: &mut JNIEnv, h: jlong, _qtp: jobject) -> Result<()> {
    detector(h)?;
    Ok(())
}

pub fn add_family(env: &mut JNIEnv, h: jlong, name: jobject, bits_corrected: jint) -> Result<jboolean> {
    // SAFETY: a java.lang.String.
    let name: String = env.get_string(&unsafe { JString::from_raw(name) })?.into();
    let Some(kind) = kind(&name) else { return Ok(0) };
    let mut params = TrackedDetectorParams::from_params(&[]);
    params.dictionary = kind;
    // A stateless detector, as apriltag's: a full search every frame.
    params.full_search_every = 1;
    params.max_correction_bits = bits_corrected.clamp(0, 64) as i16;
    let d = detector(h)?;
    d.families.retain(|f| f.name != name);
    d.families.push(Family { name, kind, detector: params.detector(), out: TrackedTagOutput::default() });
    Ok(1)
}

pub fn remove_family(env: &mut JNIEnv, h: jlong, name: jobject) -> Result<()> {
    // SAFETY: a java.lang.String.
    let name: String = env.get_string(&unsafe { JString::from_raw(name) })?.into();
    detector(h)?.families.retain(|f| f.name != name);
    Ok(())
}

pub fn clear_families(_: &mut JNIEnv, h: jlong) -> Result<()> {
    detector(h)?.families.clear();
    Ok(())
}

fn grey_entry(width: u32, height: u32, stride: usize) -> Result<FrameEntry> {
    let w = std::num::NonZeroU32::new(width).ok_or_else(|| Error::Arg("zero width".into()))?;
    let hgt = std::num::NonZeroU32::new(height).ok_or_else(|| Error::Arg("zero height".into()))?;
    let format = MediaFormat::new(
        FourCc::GREY,
        Resolution::new(width, height).ok_or_else(|| Error::Arg("bad size".into()))?,
        ColorSpace::Unknown,
        ColorRange::Unknown,
    );
    let layouts = layouts_from_slice(&[plane_layout_with_stride(w, hgt, stride)]).map_err(|e| Error::Cv(format!("{e:?}")))?;
    Ok(FrameEntry::new(0, 0, format, layouts))
}

/// One detection as apriltag reports it.
pub struct Found {
    pub family: String,
    pub id: i32,
    pub hamming: i32,
    pub decision_margin: f32,
    pub homography: [f64; 9],
    pub center: [f64; 2],
    /// apriltag's order and pixel convention.
    pub corners: [f64; 8],
}

/// Detect on a grey image (`stride` bytes per row) without copying it.
pub fn detect_grey(d: &mut Detector, pixels: &[u8], width: u32, height: u32, stride: usize) -> Result<Vec<Found>> {
    let entry = grey_entry(width, height, stride)?;
    let frame = FrameRef::new(&entry, pixels, MemoryKind::Host);
    let sharpening = d.config.decode_sharpening;
    let half = d.config.quad_decimate >= 2.0 && width >= 4 && height >= 4;
    let level_entry;
    if half {
        let (lw, lh) = ((width / 2) as usize, (height / 2) as usize);
        d.level.resize(lw * lh, 0);
        for y in 0..lh {
            let r0 = &pixels[2 * y * stride..2 * y * stride + 2 * lw];
            let r1 = &pixels[(2 * y + 1) * stride..(2 * y + 1) * stride + 2 * lw];
            eidos_frame::downscale_2x2_u8_row(r0, r1, &mut d.level[y * lw..(y + 1) * lw]);
        }
        level_entry = grey_entry(lw as u32, lh as u32, lw)?;
    } else {
        level_entry = grey_entry(width, height, stride)?;
    }
    let level = if half { FrameRef::new(&level_entry, &d.level, MemoryKind::Host) } else { frame };
    let mut found = Vec::new();
    for fam in &mut d.families {
        fam.detector
            .apply_into(TrackedTagArgs { frame, level }, &mut fam.out)
            .map_err(|e| Error::Cv(format!("tag detection failed: {e:?}")))?;
        let grid_dict = dictionary(fam.kind);
        for (i, det) in fam.out.validated.kept.items.iter().enumerate() {
            let Some(quad) = fam.out.refined.items.get(i).or_else(|| fam.out.corners.items.get(i)) else { continue };
            let e: [[f64; 2]; 4] = quad.corners.map(|p| [f64::from(p.x), f64::from(p.y)]);
            let mut corners = [0.0; 8];
            for i in 0..4 {
                let j = EIDOS_OF_APRILTAG[i];
                corners[2 * i] = e[j][0] + 0.5;
                corners[2 * i + 1] = e[j][1] + 0.5;
            }
            let at = |i: usize| [corners[2 * i], corners[2 * i + 1]];
            let ideal = [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]];
            let homography = linalg::homography_4pt(&ideal, &[at(0), at(1), at(2), at(3)]).unwrap_or([0.0; 9]);
            let center = linalg::apply_homography(&homography, 0.0, 0.0);
            let data = BitGrid::from_marker(grid_dict, det.id, 0).map_or(0, |g| g.size() as usize);
            let margin = if data == 0 { 0.0 } else { decision_margin(pixels, width, height, stride, &homography, data, sharpening) };
            found.push(Found {
                family: fam.name.clone(),
                id: det.id as i32,
                hamming: i32::from(det.hamming_distance),
                decision_margin: margin,
                homography,
                center,
                corners,
            });
        }
    }
    Ok(found)
}

/// apriltag's `value_for_pixel`: bilinear between the four pixel centres around `(px, py)`, in
/// apriltag's pixel-corner convention; `None` (its -1) off the image.
fn value_for_pixel(pixels: &[u8], width: u32, height: u32, stride: usize, px: f64, py: f64) -> Option<f64> {
    let (x1, x2) = ((px - 0.5).floor(), (px - 0.5).ceil());
    let (y1, y2) = ((py - 0.5).floor(), (py - 0.5).ceil());
    if x1 < 0.0 || y1 < 0.0 || x2 >= f64::from(width) || y2 >= f64::from(height) {
        return None;
    }
    let (x, y) = (px - 0.5 - x1, py - 0.5 - y1);
    let p = |xx: f64, yy: f64| f64::from(pixels[yy as usize * stride + xx as usize]);
    Some(p(x1, y1) * (1.0 - x) * (1.0 - y) + p(x2, y1) * x * (1.0 - y) + p(x1, y2) * (1.0 - x) * y + p(x2, y2) * x * y)
}

/// apriltag's grey model: a least-squares plane `v = c0 x + c1 y + c2` over tag coordinates.
#[derive(Default)]
struct GrayModel {
    a: [[f64; 3]; 3],
    b: [f64; 3],
}

impl GrayModel {
    fn add(&mut self, x: f64, y: f64, v: f64) {
        let r = [x, y, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                self.a[i][j] += r[i] * r[j];
            }
            self.b[i] += r[i] * v;
        }
    }

    fn solve(&self) -> [f64; 3] {
        linalg::solve(self.a, self.b).unwrap_or([0.0, 0.0, self.b[2] / self.a[2][2].max(1.0)])
    }
}

/// apriltag's decision margin (`quad_decode`), evaluated on the reported quad: `h` maps tag
/// coordinates (-1..1, apriltag's `det->H`) to pixels in apriltag's convention, `data` is the
/// family's data width (6 for 36h11: border width 8, total width 10). Grey models fitted on the
/// white ring and the black border; each data cell's bilinear sample minus the models' midpoint;
/// the cell grid sharpened by `sharpening` times a 4-neighbour Laplacian; then the lower of the mean
/// white and mean black margins, counts starting at 1. The margin does not depend on the code's
/// rotation (cells only permute), so the rotated `det->H` serves as well as the quad's own.
fn decision_margin(pixels: &[u8], width: u32, height: u32, stride: usize, h: &[f64; 9], data: usize, sharpening: f64) -> f32 {
    let wb = (data + 2) as f64; // width at border
    let tag = |bx: f64, by: f64| (2.0 * (bx / wb - 0.5), 2.0 * (by / wb - 0.5));
    let (mut white, mut black) = (GrayModel::default(), GrayModel::default());
    // { x0, y0, dx, dy, white } in bit coordinates, as apriltag's patterns.
    let patterns = [
        (-0.5, 0.5, 0.0, 1.0, true),
        (0.5, 0.5, 0.0, 1.0, false),
        (wb + 0.5, 0.5, 0.0, 1.0, true),
        (wb - 0.5, 0.5, 0.0, 1.0, false),
        (0.5, -0.5, 1.0, 0.0, true),
        (0.5, 0.5, 1.0, 0.0, false),
        (0.5, wb + 0.5, 1.0, 0.0, true),
        (0.5, wb - 0.5, 1.0, 0.0, false),
    ];
    for (x0, y0, dx, dy, is_white) in patterns {
        for i in 0..data + 2 {
            let (tx, ty) = tag(x0 + i as f64 * dx, y0 + i as f64 * dy);
            let [px, py] = linalg::apply_homography(h, tx, ty);
            // apriltag truncates here ("don't round").
            let (ix, iy) = (px as i64, py as i64);
            if ix < 0 || iy < 0 || ix >= i64::from(width) || iy >= i64::from(height) {
                continue;
            }
            let v = f64::from(pixels[iy as usize * stride + ix as usize]);
            if is_white { white.add(tx, ty, v) } else { black.add(tx, ty, v) }
        }
    }
    let (cw, cb) = (white.solve(), black.solve());
    let model = |c: [f64; 3], x: f64, y: f64| c[0] * x + c[1] * y + c[2];
    let total = data + 4;
    let mut values = vec![0.0; total * total];
    for by in 1..=data {
        for bx in 1..=data {
            let (tx, ty) = tag(bx as f64 + 0.5, by as f64 + 0.5);
            let [px, py] = linalg::apply_homography(h, tx, ty);
            let Some(v) = value_for_pixel(pixels, width, height, stride, px, py) else { continue };
            let thresh = (model(cb, tx, ty) + model(cw, tx, ty)) / 2.0;
            values[(by + 1) * total + bx + 1] = v - thresh;
        }
    }
    let at = |x: isize, y: isize| {
        if x < 0 || y < 0 || x >= total as isize || y >= total as isize { 0.0 } else { values[y as usize * total + x as usize] }
    };
    let (mut ws, mut wc, mut bs, mut bc) = (0.0, 1.0, 0.0, 1.0);
    for by in 1..=data {
        for bx in 1..=data {
            let (x, y) = ((bx + 1) as isize, (by + 1) as isize);
            let laplacian = 4.0 * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1);
            let v = at(x, y) + sharpening * laplacian;
            if v > 0.0 {
                ws += v;
                wc += 1.0;
            } else {
                bs -= v;
                bc += 1.0;
            }
        }
    }
    f64::min(ws / wc, bs / bc) as f32
}

pub fn detect(env: &mut JNIEnv, h: jlong, width: jint, height: jint, stride: jint, buf: jlong) -> Result<jobject> {
    let d = detector(h)?;
    if width <= 0 || height <= 0 || stride < width || buf == 0 {
        return Err(Error::Arg(format!("bad image {width}x{height} stride {stride}")));
    }
    // SAFETY: AprilTagDetector.detect passes the address of a CV_8UC1 Mat's pixels, valid for the
    // call, `stride * height` bytes.
    let pixels = unsafe { std::slice::from_raw_parts(buf as *const u8, stride as usize * height as usize) };
    let found = detect_grey(d, pixels, width as u32, height as u32, stride as usize)?;
    let class = env.find_class(DETECTION)?;
    let array = env.new_object_array(found.len() as i32, &class, JObject::null())?;
    for (i, f) in found.iter().enumerate() {
        let family = env.new_string(&f.family)?;
        let hom = env.new_double_array(9)?;
        env.set_double_array_region(&hom, 0, &f.homography)?;
        let corners = env.new_double_array(8)?;
        env.set_double_array_region(&corners, 0, &f.corners)?;
        let obj = env.new_object(
            &class,
            "(Ljava/lang/String;IIF[DDD[D)V",
            &[
                JValue::Object(&family),
                JValue::Int(f.id),
                JValue::Int(f.hamming),
                JValue::Float(f.decision_margin),
                JValue::Object(&hom),
                JValue::Double(f.center[0]),
                JValue::Double(f.center[1]),
                JValue::Object(&corners),
            ],
        )?;
        env.set_object_array_element(&array, i as i32, &obj)?;
        env.delete_local_ref(obj)?;
        env.delete_local_ref(family)?;
        env.delete_local_ref(hom)?;
        env.delete_local_ref(corners)?;
    }
    Ok(array.into_raw())
}

/// apriltag's corner `i` is Eidos's detected corner `EIDOS_OF_APRILTAG[i]` (see the module notes).
const EIDOS_OF_APRILTAG: [usize; 4] = [1, 0, 3, 2];

/// apriltag's object-space error of `pose` for corners `c` (apriltag order): Σ ‖(I − F)(R p + t)‖²,
/// F = v vᵀ / vᵀv, v = ((u − cx)/fx, (v − cy)/fy, 1), p the tag corners at ±s/2.
pub fn object_space_error(pose: &Se3Transform, c: &[f64; 8], side: f64, k: [f64; 4]) -> f64 {
    let h = side / 2.0;
    let p = [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]];
    let mut err = 0.0;
    for i in 0..4 {
        let v = [(c[2 * i] - k[2]) / k[0], (c[2 * i + 1] - k[3]) / k[1], 1.0];
        let q = linalg::mat_vec(&pose.rotation.m, p[i]);
        let q = [q[0] + pose.translation.x, q[1] + pose.translation.y, q[2] + pose.translation.z];
        let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let dot = (v[0] * q[0] + v[1] * q[1] + v[2] * q[2]) / vv;
        err += (0..3).map(|j| (q[j] - dot * v[j]).powi(2)).sum::<f64>();
    }
    err
}

/// The two poses and errors `estimatePoseOrthogonalIteration` reports, from undistorted corners in
/// apriltag's order and convention: `(pose1, pose2, err1, err2)`, pose2 `None` (and err2 infinite,
/// as apriltag's) when there is no second pose.
pub fn estimate(corners: &[f64; 8], side: f64, k: [f64; 4]) -> Option<(Se3Transform, Option<Se3Transform>, f64, f64)> {
    let calibration = CameraCalibration {
        intrinsics: CameraIntrinsics { fx: k[0], fy: k[1], cx: k[2], cy: k[3], skew: 0.0 },
        distortion: DistortionCoefficients::default(),
        undistort_iters: 5,
        lens_model: LensModel::Pinhole,
    };
    // Eidos's object points are (-h,-h), (h,-h), (h,h), (-h,h); apriltag's corners 3, 2, 1, 0 sit
    // at those points of apriltag's tag frame. Eidos's pixel convention (-0.5) for its solve.
    let eidos: [PixelCoordinate; 4] =
        std::array::from_fn(|j| PixelCoordinate { u: corners[2 * (3 - j)] - 0.5, v: corners[2 * (3 - j) + 1] - 0.5 });
    let solution = solve_square_pnp(&eidos, side, &calibration, PnpRefineConfig::default())?;
    let eidos_corners: [f64; 8] = std::array::from_fn(|i| corners[i] - 0.5);
    let best = solution.best.camera_from_object;
    let err1 = object_space_error(&best, &eidos_corners, side, k);
    let alt = solution.alternative.map(|a| a.camera_from_object);
    let err2 = alt.map_or(f64::INFINITY, |a| object_space_error(&a, &eidos_corners, side, k));
    Some((best, alt, err1, err2))
}

fn transform3d<'l>(env: &mut JNIEnv<'l>, pose: Option<&Se3Transform>) -> Result<JObject<'l>> {
    let Some(pose) = pose else {
        return Ok(env.new_object("org/wpilib/math/geometry/Transform3d", "()V", &[])?);
    };
    let q = linalg::matrix_to_quaternion(&pose.rotation.m);
    let quat = env.new_object("org/wpilib/math/geometry/Quaternion", "(DDDD)V", &[q[0].into(), q[1].into(), q[2].into(), q[3].into()])?;
    let rot = env.new_object("org/wpilib/math/geometry/Rotation3d", "(Lorg/wpilib/math/geometry/Quaternion;)V", &[JValue::Object(&quat)])?;
    let t = &pose.translation;
    let trl = env.new_object("org/wpilib/math/geometry/Translation3d", "(DDD)V", &[t.x.into(), t.y.into(), t.z.into()])?;
    Ok(env.new_object(
        "org/wpilib/math/geometry/Transform3d",
        "(Lorg/wpilib/math/geometry/Translation3d;Lorg/wpilib/math/geometry/Rotation3d;)V",
        &[JValue::Object(&trl), JValue::Object(&rot)],
    )?)
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_pose_orthogonal_iteration(
    env: &mut JNIEnv,
    _homography: jobject,
    corners: jobject,
    tag_size: jdouble,
    fx: jdouble,
    fy: jdouble,
    cx: jdouble,
    cy: jdouble,
    _n_iters: jint,
) -> Result<jobject> {
    // SAFETY: a double[8].
    let arr = unsafe { JDoubleArray::from_raw(corners) };
    let mut c = [0.0; 8];
    env.get_double_array_region(&arr, 0, &mut c)?;
    let (pose1, pose2, err1, err2) = match estimate(&c, tag_size, [fx, fy, cx, cy]) {
        Some((b, a, e1, e2)) => (Some(b), a, e1, e2),
        None => (None, None, 0.0, f64::INFINITY),
    };
    let p1 = transform3d(env, pose1.as_ref())?;
    let p2 = transform3d(env, pose2.as_ref())?;
    let out = env.new_object(
        "org/wpilib/vision/apriltag/AprilTagPoseEstimate",
        "(Lorg/wpilib/math/geometry/Transform3d;Lorg/wpilib/math/geometry/Transform3d;DD)V",
        &[JValue::Object(&p1), JValue::Object(&p2), err1.into(), err2.into()],
    )?;
    Ok(out.into_raw())
}
