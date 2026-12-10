//! OpenCV `Calib3d` over `eidos-calibration`: point undistortion, PnP and projection.
//!
//! Conversions (convention, not numerics): OpenCV's distortion vector order (k1 k2 p1 p2 k3 k4 k5
//! k6 for pinhole, k1..k4 for fisheye) into Eidos's fields; `rvec` axis-angle; `IPPE_SQUARE`'s
//! object-point order (Eidos's square corners are the same points, reversed); the per-coordinate
//! RMS OpenCV reports as `reprojectionError`; output Mats of the input's depth.

use eidos_calibration::{
    CameraCalibration, CameraIntrinsics, DistortionCoefficients, LensModel, PixelCoordinate, Point2, Point3,
    RotationMatrix3, Se3Transform, Translation3, ippe_square, project_camera_point, sqpnp, undistort_points,
    unproject_pixel,
};
use jni::JNIEnv;
use jni::sys::{jboolean, jdouble, jint, jlong};

use super::linalg::{self, M3};
use super::mat::{self, CV_32F, CV_32S, CV_64F, Mat, make_type, mat as m};
use super::{Error, Result, cv};

pub const SOLVEPNP_ITERATIVE: i32 = 0;
pub const SOLVEPNP_IPPE_SQUARE: i32 = 7;
pub const SOLVEPNP_SQPNP: i32 = 8;

/// The points of a vector-shaped Mat with `n` coordinates each (OpenCV's `checkVector`).
pub fn points(mat: &Mat, n: i32) -> Result<Vec<f64>> {
    if mat.empty() {
        return Ok(Vec::new());
    }
    if mat.check_vector(n, -1, false) < 0 {
        return cv(format!("expected a vector of {n}-element points, got {}x{} with {} channels", mat.rows, mat.cols, mat.channels()));
    }
    Ok(mat.to_f64())
}

fn points2(mat: &Mat) -> Result<Vec<PixelCoordinate>> {
    Ok(points(mat, 2)?.chunks_exact(2).map(|p| PixelCoordinate { u: p[0], v: p[1] }).collect())
}

fn points3(mat: &Mat) -> Result<Vec<Point3>> {
    Ok(points(mat, 3)?.chunks_exact(3).map(|p| Point3 { x: p[0], y: p[1], z: p[2] }).collect())
}

/// Write `values` (row-major, `cn` per point) into `dst` shaped like `like` (or `rows x 1` of
/// `cn` channels when `like` is empty), with `depth`.
fn write_points(dst: &mut Mat, like: &Mat, cn: i32, depth: i32, values: &[f64]) -> Result<()> {
    let n = (values.len() / cn as usize) as i32;
    let (rows, cols, typ) = if like.channels() == cn && (like.rows == 1 || like.cols == 1) && like.total() as i32 == n {
        (like.rows, like.cols, make_type(depth, cn))
    } else {
        (n, 1, make_type(depth, cn))
    };
    let out = Mat::from_f64(rows, cols, typ, values)?;
    if dst.rows == rows && dst.cols == cols && dst.typ == typ && dst.data.is_some() {
        mat::copy_to(&out, dst)
    } else {
        *dst = out;
        Ok(())
    }
}

fn intrinsics_of(k: &Mat) -> Result<CameraIntrinsics> {
    if k.rows != 3 || k.cols < 3 || k.channels() != 1 {
        return cv(format!("camera matrix must be 3x3, got {}x{}", k.rows, k.cols));
    }
    Ok(CameraIntrinsics { fx: k.get_f64(0, 0, 0), fy: k.get_f64(1, 1, 0), cx: k.get_f64(0, 2, 0), cy: k.get_f64(1, 2, 0), skew: k.get_f64(0, 1, 0) })
}

/// An Eidos camera from OpenCV's camera matrix and distortion vector.
pub fn camera(k: &Mat, d: &Mat, fisheye: bool) -> Result<CameraCalibration> {
    let intrinsics = intrinsics_of(k)?;
    let d = if d.empty() { Vec::new() } else { d.to_f64() };
    let at = |i: usize| d.get(i).copied().unwrap_or(0.0);
    let distortion = if fisheye {
        if d.len() > 4 {
            return cv(format!("fisheye distortion has 4 coefficients, got {}", d.len()));
        }
        DistortionCoefficients { k1: at(0), k2: at(1), k3: at(2), k4: at(3), ..Default::default() }
    } else {
        if d.iter().skip(8).any(|v| *v != 0.0) {
            return Err(Error::Unsupported("thin-prism and tilt distortion terms (s1..s4, tauX, tauY)".into()));
        }
        DistortionCoefficients { k1: at(0), k2: at(1), p1: at(2), p2: at(3), k3: at(4), k4: at(5), k5: at(6), k6: at(7) }
    };
    Ok(CameraCalibration {
        intrinsics,
        distortion,
        undistort_iters: 5,
        lens_model: if fisheye { LensModel::Fisheye } else { LensModel::Pinhole },
    })
}

fn undistort_into(src: &Mat, dst: &mut Mat, calibration: &CameraCalibration, out: CameraIntrinsics) -> Result<()> {
    let pts = points2(src)?;
    let undistorted = undistort_points(&pts, calibration, out);
    let values: Vec<f64> = undistorted
        .iter()
        .flat_map(|p| p.map_or([f64::NAN, f64::NAN], |p| [p.u, p.v]))
        .collect();
    let depth = if src.depth() == CV_64F { CV_64F } else { CV_32F };
    write_points(dst, src, 2, depth, &values)
}

/// `undistortImagePoints(src, dst, K, D)`: pixels of the undistorted image with the same K.
pub fn undistort_image_points(_: &mut JNIEnv, src: jlong, dst: jlong, k: jlong, d: jlong) -> Result<()> {
    let (src, k, d) = (m(src)?.clone(), m(k)?.clone(), m(d)?.clone());
    let cal = camera(&k, &d, false)?;
    undistort_into(&src, m(dst)?, &cal, cal.intrinsics)
}

pub fn undistort_image_points_criteria(
    env: &mut JNIEnv,
    src: jlong,
    dst: jlong,
    k: jlong,
    d: jlong,
    _ty: jint,
    _max: jint,
    _eps: jdouble,
) -> Result<()> {
    undistort_image_points(env, src, dst, k, d)
}

/// `fisheye::undistortPoints(distorted, undistorted, K, D, R, P)`: into camera `P`, or normalized
/// coordinates when `P` is empty. Only `R` = identity (or empty) is provided.
pub fn fisheye_undistort_points(_: &mut JNIEnv, src: jlong, dst: jlong, k: jlong, d: jlong, r: jlong, p: jlong) -> Result<()> {
    let (src, k, d) = (m(src)?.clone(), m(k)?.clone(), m(d)?.clone());
    let r = if r == 0 { Mat::default() } else { m(r)?.clone() };
    let p = if p == 0 { Mat::default() } else { m(p)?.clone() };
    if !r.empty() {
        let rv = r.to_f64();
        let ident = rv.len() == 9 && rv.iter().enumerate().all(|(i, v)| (v - if i % 4 == 0 { 1.0 } else { 0.0 }).abs() < 1e-12);
        if !ident {
            return Err(Error::Unsupported("fisheye_undistortPoints with a rectifying rotation R".into()));
        }
    }
    let out = if p.empty() {
        CameraIntrinsics { fx: 1.0, fy: 1.0, cx: 0.0, cy: 0.0, skew: 0.0 }
    } else {
        intrinsics_of(&p)?
    };
    let cal = camera(&k, &d, true)?;
    undistort_into(&src, m(dst)?, &cal, out)
}

pub fn fisheye_undistort_points_criteria(
    env: &mut JNIEnv,
    src: jlong,
    dst: jlong,
    k: jlong,
    d: jlong,
    r: jlong,
    p: jlong,
    _ty: jint,
    _max: jint,
    _eps: jdouble,
) -> Result<()> {
    fisheye_undistort_points(env, src, dst, k, d, r, p)
}

fn se3(r: &M3, t: [f64; 3]) -> Se3Transform {
    Se3Transform { rotation: RotationMatrix3 { m: *r }, translation: Translation3 { x: t[0], y: t[1], z: t[2] } }
}

fn transform(pose: &Se3Transform, p: Point3) -> Point3 {
    let v = linalg::mat_vec(&pose.rotation.m, [p.x, p.y, p.z]);
    Point3 { x: v[0] + pose.translation.x, y: v[1] + pose.translation.y, z: v[2] + pose.translation.z }
}

/// OpenCV's `reprojectionError`: `norm(projected - image, L2) / sqrt(2 n)`.
fn reprojection_rms(object: &[Point3], image: &[PixelCoordinate], pose: &Se3Transform, cal: &CameraCalibration) -> f64 {
    let mut sum = 0.0;
    for (o, i) in object.iter().zip(image) {
        match project_camera_point(transform(pose, *o), *cal) {
            Some(p) => sum += (p.u - i.u).powi(2) + (p.v - i.v).powi(2),
            None => return f64::INFINITY,
        }
    }
    (sum / (2.0 * object.len() as f64)).sqrt()
}

/// The poses `flags` solves for, best first, each with its reprojection RMS.
fn solve_generic(object: &[Point3], image: &[PixelCoordinate], cal: &CameraCalibration, flags: i32) -> Result<Vec<(Se3Transform, f64)>> {
    if object.len() != image.len() {
        return cv(format!("{} object points, {} image points", object.len(), image.len()));
    }
    let normalized: Vec<Point2> = image
        .iter()
        .map(|p| unproject_pixel(*p, cal).ok_or_else(|| Error::Cv("an image point has no ray through the lens".into())))
        .collect::<Result<_>>()?;
    let mut out: Vec<(Se3Transform, f64)> = match flags {
        SOLVEPNP_SQPNP => sqpnp(object, &normalized).into_iter().map(|p| (p, 0.0)).collect(),
        SOLVEPNP_IPPE_SQUARE => {
            if object.len() != 4 {
                return cv("IPPE_SQUARE needs 4 points");
            }
            // OpenCV's required layout: (-h, h), (h, h), (h, -h), (-h, -h) at z = 0, which are
            // Eidos's square corners 3, 2, 1, 0.
            let h = (object[1].x - object[0].x) / 2.0;
            let want = [(-h, h), (h, h), (h, -h), (-h, -h)];
            let tol = 1e-6 * h.abs().max(1.0);
            if !(h > 0.0) || object.iter().zip(want).any(|(o, (x, y))| (o.x - x).abs() > tol || (o.y - y).abs() > tol || o.z.abs() > tol) {
                return cv("IPPE_SQUARE object points must be (-L/2, L/2, 0), (L/2, L/2, 0), (L/2, -L/2, 0), (-L/2, -L/2, 0)");
            }
            let eidos = [normalized[3], normalized[2], normalized[1], normalized[0]];
            ippe_square(&eidos, 2.0 * h).map(|p| p.to_vec()).unwrap_or_default().into_iter().map(|p| (p, 0.0)).collect()
        }
        other => return Err(Error::Unsupported(format!("solvePnP method {other} (SQPNP and IPPE_SQUARE are provided)"))),
    };
    for (pose, rms) in &mut out {
        *rms = reprojection_rms(object, image, pose, cal);
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(out)
}

/// A 3x1 CV_64F column.
fn column(v: [f64; 3]) -> Mat {
    Mat::from_f64(3, 1, CV_64F, &v).expect("3x1")
}

/// OpenCV Java's `vector<Mat>` return: a `n x 1` CV_32SC2 Mat of new Mat handles, each as
/// (high 32 bits, low 32 bits); `Converters.Mat_to_vector_Mat` wraps and owns them.
fn vector_mat(dst: &mut Mat, mats: Vec<Mat>) -> Result<()> {
    let mut words = Vec::with_capacity(mats.len() * 2);
    for mat in mats {
        let handle = mat::into_handle(mat);
        words.push(f64::from((handle >> 32) as i32));
        words.push(f64::from((handle & 0xFFFF_FFFF) as u32 as i32));
    }
    let n = (words.len() / 2) as i32;
    *dst = Mat::from_f64(n, 1, make_type(CV_32S, 2), &words)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn solve_pnp_generic(
    _: &mut JNIEnv,
    obj: jlong,
    img: jlong,
    k: jlong,
    d: jlong,
    rvecs: jlong,
    tvecs: jlong,
    use_guess: jboolean,
    flags: jint,
    _rvec: jlong,
    _tvec: jlong,
    reproj: jlong,
) -> Result<jint> {
    if use_guess != 0 {
        return Err(Error::Unsupported("solvePnPGeneric with useExtrinsicGuess".into()));
    }
    let (objm, imgm) = (m(obj)?.clone(), m(img)?.clone());
    let cal = camera(m(k)?, m(d)?, false)?;
    let object = points3(&objm)?;
    let image = points2(&imgm)?;
    let solutions = solve_generic(&object, &image, &cal, flags)?;
    let mut rs = Vec::new();
    let mut ts = Vec::new();
    for (pose, _) in &solutions {
        rs.push(column(linalg::matrix_to_rvec(&pose.rotation.m)));
        ts.push(column([pose.translation.x, pose.translation.y, pose.translation.z]));
    }
    vector_mat(m(rvecs)?, rs)?;
    vector_mat(m(tvecs)?, ts)?;
    if reproj != 0 {
        let e = m(reproj)?;
        let depth = if !e.empty() {
            e.depth()
        } else if objm.depth() == CV_64F || imgm.depth() == CV_64F {
            CV_64F
        } else {
            CV_32F
        };
        let errs: Vec<f64> = solutions.iter().map(|s| s.1).collect();
        *e = Mat::from_f64(errs.len() as i32, 1, depth, &errs)?;
    }
    Ok(solutions.len() as jint)
}

/// `projectPoints(objectPoints, rvec, tvec, K, D, imagePoints)`.
pub fn project_points(_: &mut JNIEnv, obj: jlong, rvec: jlong, tvec: jlong, k: jlong, d: jlong, out: jlong) -> Result<()> {
    let objm = m(obj)?.clone();
    let r = m(rvec)?.to_f64();
    let t = m(tvec)?.to_f64();
    if r.len() != 3 || t.len() != 3 {
        return Err(Error::Unsupported("projectPoints with a rotation matrix (rvec must be 3 values)".into()));
    }
    let cal = camera(m(k)?, m(d)?, false)?;
    let pose = se3(&linalg::rvec_to_matrix([r[0], r[1], r[2]]), [t[0], t[1], t[2]]);
    let values: Vec<f64> = points3(&objm)?
        .iter()
        .flat_map(|p| project_camera_point(transform(&pose, *p), cal).map_or([f64::NAN; 2], |q| [q.u, q.v]))
        .collect();
    let depth = if objm.depth() == CV_64F { CV_64F } else { CV_32F };
    let n = (values.len() / 2) as i32;
    *m(out)? = Mat::from_f64(n, 1, make_type(depth, 2), &values)?;
    Ok(())
}

/// `Rodrigues(src, dst)`: a 3-vector to a 3x3 matrix or back, in the source's depth.
pub fn rodrigues(_: &mut JNIEnv, src: jlong, dst: jlong) -> Result<()> {
    let s = m(src)?.clone();
    let v = s.to_f64();
    let depth = if s.depth() == CV_32F { CV_32F } else { CV_64F };
    let out = match v.len() {
        3 => {
            let r = linalg::rvec_to_matrix([v[0], v[1], v[2]]);
            Mat::from_f64(3, 3, depth, &r.concat())?
        }
        9 => {
            let r = [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]];
            Mat::from_f64(3, 1, depth, &linalg::matrix_to_rvec(&r))?
        }
        n => return cv(format!("Rodrigues of {n} values")),
    };
    *m(dst)? = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cal() -> CameraCalibration {
        let k = Mat::from_f64(3, 3, CV_64F, &[900.0, 0.0, 640.0, 0.0, 905.0, 400.0, 0.0, 0.0, 1.0]).unwrap();
        let d = Mat::from_f64(1, 8, CV_64F, &[0.05, -0.1, 0.001, -0.002, 0.02, 0.0, 0.0, 0.0]).unwrap();
        camera(&k, &d, false).unwrap()
    }

    fn view(object: &[Point3], pose: &Se3Transform, cal: &CameraCalibration) -> Vec<PixelCoordinate> {
        object.iter().map(|p| project_camera_point(transform(pose, *p), *cal).unwrap()).collect()
    }

    #[test]
    fn ippe_square_recovers_the_pose_in_opencvs_point_order() {
        let cal = cal();
        let h = 0.0825;
        let object = [Point3 { x: -h, y: h, z: 0.0 }, Point3 { x: h, y: h, z: 0.0 }, Point3 { x: h, y: -h, z: 0.0 }, Point3 { x: -h, y: -h, z: 0.0 }];
        let truth = se3(&linalg::rvec_to_matrix([0.3, -0.4, 0.1]), [0.2, -0.1, 2.0]);
        let image = view(&object, &truth, &cal);
        let s = solve_generic(&object, &image, &cal, SOLVEPNP_IPPE_SQUARE).unwrap();
        assert_eq!(s.len(), 2);
        let best = &s[0].0;
        assert!((best.translation.z - 2.0).abs() < 1e-3, "{best:?}");
        assert!(s[0].1 < 0.05, "rms {}", s[0].1);
    }

    #[test]
    fn sqpnp_recovers_a_multi_tag_pose() {
        let cal = cal();
        let object: Vec<Point3> = (0..8).map(|i| Point3 { x: (i % 4) as f64 * 0.3 - 0.4, y: (i / 4) as f64 * 0.5 - 0.2, z: (i % 3) as f64 * 0.1 }).collect();
        let truth = se3(&linalg::rvec_to_matrix([0.1, 0.2, -0.05]), [0.1, 0.05, 3.0]);
        let image = view(&object, &truth, &cal);
        let s = solve_generic(&object, &image, &cal, SOLVEPNP_SQPNP).unwrap();
        assert!((s[0].0.translation.z - 3.0).abs() < 1e-3);
    }
}
