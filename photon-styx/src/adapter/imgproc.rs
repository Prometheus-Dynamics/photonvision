//! OpenCV `Imgproc` point-set functions PhotonVision's targets use. Polygon area and the bounding
//! box are conventions on the contour's own points, computed here as OpenCV defines them.

use jni::JNIEnv;
use jni::sys::{jboolean, jdouble, jdoubleArray, jlong};

use super::calib3d::points;
use super::mat::{CV_32S, mat as m};
use super::Result;

/// `contourArea(contour, oriented)`: the shoelace sum over the closed polygon, halved; signed
/// (OpenCV's orientation) when `oriented`.
pub fn contour_area_of(pts: &[f64], oriented: bool) -> f64 {
    let n = pts.len() / 2;
    if n < 3 {
        return 0.0;
    }
    let (mut px, mut py) = (pts[2 * (n - 1)], pts[2 * (n - 1) + 1]);
    let mut a = 0.0;
    for i in 0..n {
        let (x, y) = (pts[2 * i], pts[2 * i + 1]);
        a += px * y - py * x;
        (px, py) = (x, y);
    }
    a *= 0.5;
    if oriented { a } else { a.abs() }
}

pub fn contour_area(_: &mut JNIEnv, contour: jlong, oriented: jboolean) -> Result<jdouble> {
    Ok(contour_area_of(&points(m(contour)?, 2)?, oriented != 0))
}

pub fn contour_area_unoriented(env: &mut JNIEnv, contour: jlong) -> Result<jdouble> {
    contour_area(env, contour, 0)
}

/// `boundingRect(points)` as `{x, y, width, height}`: integer points span min..=max; float points
/// are floored first, as OpenCV does.
pub fn bounding_rect(env: &mut JNIEnv, array: jlong) -> Result<jdoubleArray> {
    let mat = m(array)?;
    let pts = points(mat, 2)?;
    let mut r = [0.0; 4];
    if !pts.is_empty() {
        let floor = |v: f64| if mat.depth() == CV_32S { v } else { v.floor() };
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for p in pts.chunks_exact(2) {
            let (x, y) = (floor(p[0]), floor(p[1]));
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        r = [x0, y0, x1 - x0 + 1.0, y1 - y0 + 1.0];
    }
    let out = env.new_double_array(4)?;
    env.set_double_array_region(&out, 0, &r)?;
    Ok(out.into_raw())
}

/// OpenCV's `RotatedRect` from a rectangle's four corners (in order around it), in OpenCV's
/// convention since 4.5.1: `angle` in (0, 90] degrees is the direction of the `width` side in
/// image coordinates (y down), `height` the other side, the centre the corners' mean.
pub fn rotated_rect_of(corners: [(f64, f64); 4]) -> [f64; 5] {
    let cx = corners.iter().map(|c| c.0).sum::<f64>() / 4.0;
    let cy = corners.iter().map(|c| c.1).sum::<f64>() / 4.0;
    let e1 = (corners[1].0 - corners[0].0, corners[1].1 - corners[0].1);
    let e2 = (corners[2].0 - corners[1].0, corners[2].1 - corners[1].1);
    let len = |e: (f64, f64)| e.0.hypot(e.1);
    // Of the four side directions (+-e1, +-e2) exactly one points into (0, 90] degrees.
    for (w, h) in [(e1, e2), (e2, e1)] {
        for s in [1.0, -1.0] {
            let a = (s * w.1).atan2(s * w.0).to_degrees();
            if a > 0.0 && a <= 90.0 {
                return [cx, cy, len(w), len(h), a];
            }
        }
    }
    // Degenerate (a point or a zero-length side): OpenCV reports angle 0 there.
    [cx, cy, len(e1), len(e2), 0.0]
}

/// `minAreaRect(points)` as `{cx, cy, width, height, angle}`: Eidos's minimum-area rectangle over
/// the points' convex hull, in OpenCV's `RotatedRect` convention ([`rotated_rect_of`]).
pub fn min_area_rect(env: &mut JNIEnv, points_mat: jlong) -> Result<jdoubleArray> {
    let pts = points(m(points_mat)?, 2)?;
    let f: Vec<(f32, f32)> = pts.chunks_exact(2).map(|p| (p[0] as f32, p[1] as f32)).collect();
    let r = match f.len() {
        0 => [0.0; 5],
        1 => [pts[0], pts[1], 0.0, 0.0, 0.0],
        _ => match eidos_geometry::min_area_rect_for_points_f32(&f) {
            Some(c) => rotated_rect_of(c.map(|(x, y)| (f64::from(x), f64::from(y)))),
            // All points within 1e-3 px of each other: a point.
            None => [pts[0], pts[1], 0.0, 0.0, 0.0],
        },
    };
    let out = env.new_double_array(5)?;
    env.set_double_array_region(&out, 0, &r)?;
    Ok(out.into_raw())
}

#[cfg(test)]
mod tests {
    #[test]
    fn area_of_a_square_either_way_round() {
        let cw = [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0];
        let ccw = [0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0];
        assert_eq!(super::contour_area_of(&cw, false), 4.0);
        assert_eq!(super::contour_area_of(&cw, true), -super::contour_area_of(&ccw, true));
    }

    #[test]
    fn rotated_rect_follows_opencv_4_5_1() {
        // An upright 10 x 5 box: OpenCV >= 4.5.1 reports width 5 along +y, angle 90.
        let r = super::rotated_rect_of([(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)]);
        assert_eq!(r, [5.0, 2.5, 5.0, 10.0, 90.0]);
        // Rotated 30 degrees (y down): the width side is the one at +30.
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let rot = |x: f64, y: f64| (x * c - y * s, x * s + y * c);
        let r = super::rotated_rect_of([rot(0.0, 0.0), rot(4.0, 0.0), rot(4.0, 2.0), rot(0.0, 2.0)]);
        assert!((r[2] - 4.0).abs() < 1e-9 && (r[3] - 2.0).abs() < 1e-9 && (r[4] - 30.0).abs() < 1e-9, "{r:?}");
    }
}
