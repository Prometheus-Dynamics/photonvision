//! Pose conventions between Eidos, PhotonVision (WPILib) and OpenCV-style camera frames.
//!
//! - Eidos camera frames are optical: `x` right, `y` down, `z` forward (what OpenCV's `tvec` and
//!   `rvec` use). PhotonVision's per-tag poses are OpenCV-style too, converted in Java the same
//!   way as today, so single-tag results leave this crate in the optical frame.
//! - Field and robot poses are WPILib: field frame NWU, the camera's forward-left-up (FLU) frame.
//! - A WPILib AprilTag frame has `x` out of the tag's face, `y` to the viewer's right (the tag's
//!   own left-right reading), `z` up. An Eidos tag frame (`eidos_calibration::square_object_corners`)
//!   has `x` right, `y` down and `z` into the marker.

use eidos_calibration::{
    RotationMatrix3, Se3Transform, Translation3, flu_from_optical, quaternion_from_rotation_matrix,
    se3_compose, se3_identity, se3_inverse,
};

/// `eidos_tag_from_wpilib_tag`: a point in WPILib tag coordinates, times this matrix, is the same
/// point in Eidos tag coordinates. Columns are the WPILib axes in Eidos coordinates:
/// `x_w = -z_e`, `y_w = x_e`, `z_w = -y_e`.
const EIDOS_FROM_WPILIB_TAG: [[f64; 3]; 3] = [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]];

/// Rotation matrix product `a * b`.
pub fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub fn transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[j][i];
        }
    }
    out
}

/// A WPILib pose (`x, y, z` metres, unit quaternion `w, x, y, z`) as a rigid transform.
pub fn se3_from_wpilib(x: f64, y: f64, z: f64, qw: f64, qx: f64, qy: f64, qz: f64) -> Se3Transform {
    let n = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    let (w, x_, y_, z_) = (qw / n, qx / n, qy / n, qz / n);
    let m = [
        [
            1.0 - 2.0 * (y_ * y_ + z_ * z_),
            2.0 * (x_ * y_ - z_ * w),
            2.0 * (x_ * z_ + y_ * w),
        ],
        [
            2.0 * (x_ * y_ + z_ * w),
            1.0 - 2.0 * (x_ * x_ + z_ * z_),
            2.0 * (y_ * z_ - x_ * w),
        ],
        [
            2.0 * (x_ * z_ - y_ * w),
            2.0 * (y_ * z_ + x_ * w),
            1.0 - 2.0 * (x_ * x_ + y_ * y_),
        ],
    ];
    Se3Transform {
        rotation: RotationMatrix3 { m },
        translation: Translation3 { x, y, z },
    }
}

/// The Eidos reference-from-tag transform of a tag whose WPILib field pose is `field_from_tag`.
/// The reference frame is the field frame; tag corners come from `square_object_corners`.
pub fn eidos_reference_from_tag(field_from_tag_wpilib: Se3Transform) -> Se3Transform {
    // A point p_e in Eidos tag coordinates is p_w = M^T p_e in WPILib tag coordinates.
    let wpilib_from_eidos = transpose(EIDOS_FROM_WPILIB_TAG);
    Se3Transform {
        rotation: RotationMatrix3 {
            m: mat_mul(field_from_tag_wpilib.rotation.m, wpilib_from_eidos),
        },
        translation: field_from_tag_wpilib.translation,
    }
}

/// `reference_from_camera` in the optical frame, re-expressed in the camera's forward-left-up
/// frame (what WPILib calls the robot-to-camera convention).
pub fn wpilib_camera_from_optical(reference_from_optical: Se3Transform) -> Se3Transform {
    se3_compose(reference_from_optical, se3_inverse(flu_from_optical()))
}

/// Pose as `[x, y, z, qw, qx, qy, qz]`.
pub fn pose_array(pose: &Se3Transform) -> [f64; 7] {
    let q = quaternion_from_rotation_matrix(pose.rotation);
    [
        pose.translation.x,
        pose.translation.y,
        pose.translation.z,
        q.w,
        q.x,
        q.y,
        q.z,
    ]
}

pub fn identity() -> Se3Transform {
    se3_identity()
}

/// Image rotation matching PhotonVision's `ImageRotationMode`:
/// - `Deg0` (`0`): unrotated (`W x H`)
/// - `Deg90Ccw` (`90`): OpenCV `ROTATE_90_COUNTERCLOCKWISE` (`H x W`, `(u, v) -> (v, W - u)`)
/// - `Deg180` (`180`): OpenCV `ROTATE_180` (`W x H`, `(u, v) -> (W - u, H - v)`)
/// - `Deg270Ccw` (`270`): OpenCV `ROTATE_90_CLOCKWISE` (`H x W`, `(u, v) -> (H - v, u)`)
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Rotation {
    #[default]
    Deg0 = 0,
    Deg90Ccw = 1,
    Deg180 = 2,
    Deg270Ccw = 3,
}

impl Rotation {
    pub fn from_u8(code: u8) -> Self {
        match code {
            1 => Self::Deg90Ccw,
            2 => Self::Deg180,
            3 => Self::Deg270Ccw,
            _ => Self::Deg0,
        }
    }

    pub fn from_degrees(degrees: i32) -> Result<Self, String> {
        match degrees.rem_euclid(360) {
            0 => Ok(Self::Deg0),
            90 => Ok(Self::Deg90Ccw),
            180 => Ok(Self::Deg180),
            270 => Ok(Self::Deg270Ccw),
            _ => Err(format!("unsupported rotation {degrees} (expected 0, 90, 180 or 270)")),
        }
    }

    /// Output dimensions `(width, height)` after rotating a `(w, h)` image.
    pub fn size(self, w: usize, h: usize) -> (usize, usize) {
        match self {
            Self::Deg0 | Self::Deg180 => (w, h),
            Self::Deg90Ccw | Self::Deg270Ccw => (h, w),
        }
    }

    /// Rotate a continuous pixel coordinate `(u, v)` from an unrotated `(w, h)` image into the
    /// rotated image frame, matching `ImageRotationMode.rotatePoint` and
    /// `CameraCalibrationCoefficients.rotateCoefficients`.
    pub fn rotate_point(self, u: f64, v: f64, w: f64, h: f64) -> (f64, f64) {
        match self {
            Self::Deg0 => (u, v),
            Self::Deg90Ccw => (v, w - u),
            Self::Deg180 => (w - u, h - v),
            Self::Deg270Ccw => (h - v, u),
        }
    }
}

/// Rotates a packed single-channel `w x h` plane into `dst`, returning `(out_w, out_h)`.
pub fn rotate_plane(src: &[u8], w: usize, h: usize, rot: Rotation, dst: &mut Vec<u8>) -> (usize, usize) {
    let (ow, oh) = rot.size(w, h);
    dst.clear();
    match rot {
        Rotation::Deg0 => {
            dst.extend_from_slice(&src[..w * h]);
        }
        Rotation::Deg180 => {
            dst.reserve(w * h);
            dst.extend(src[..w * h].iter().rev().copied());
        }
        Rotation::Deg90Ccw => {
            // (x, y) -> (dx = y, dy = w - 1 - x) in ow = h, oh = w
            dst.resize(ow * oh, 0);
            for y in 0..h {
                let row = &src[y * w..(y + 1) * w];
                for x in 0..w {
                    dst[(w - 1 - x) * ow + y] = row[x];
                }
            }
        }
        Rotation::Deg270Ccw => {
            // (x, y) -> (dx = h - 1 - y, dy = x) in ow = h, oh = w
            dst.resize(ow * oh, 0);
            for y in 0..h {
                let row = &src[y * w..(y + 1) * w];
                let dx = h - 1 - y;
                for x in 0..w {
                    dst[x * ow + dx] = row[x];
                }
            }
        }
    }
    (ow, oh)
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    #[test]
    fn rotate_plane_matches_opencv_conventions() {
        // 3x2 image:
        // [1, 2, 3]
        // [4, 5, 6]
        let src = [1u8, 2, 3, 4, 5, 6];
        let mut dst = Vec::new();

        assert_eq!(rotate_plane(&src, 3, 2, Rotation::Deg0, &mut dst), (3, 2));
        assert_eq!(dst, [1, 2, 3, 4, 5, 6]);

        // 90 CCW: top edge [1,2,3] becomes left column [3,2,1]
        // [3, 6]
        // [2, 5]
        // [1, 4]
        assert_eq!(rotate_plane(&src, 3, 2, Rotation::Deg90Ccw, &mut dst), (2, 3));
        assert_eq!(dst, [3, 6, 2, 5, 1, 4]);

        // 180:
        // [6, 5, 4]
        // [3, 2, 1]
        assert_eq!(rotate_plane(&src, 3, 2, Rotation::Deg180, &mut dst), (3, 2));
        assert_eq!(dst, [6, 5, 4, 3, 2, 1]);

        // 270 CCW (= 90 CW): top edge [1,2,3] becomes right column [1,2,3]
        // [4, 1]
        // [5, 2]
        // [6, 3]
        assert_eq!(rotate_plane(&src, 3, 2, Rotation::Deg270Ccw, &mut dst), (2, 3));
        assert_eq!(dst, [4, 1, 5, 2, 6, 3]);
    }

    #[test]
    fn rotate_point_matches_photonvision_formulas() {
        let (w, h) = (1280.0, 800.0);
        let (u, v) = (100.0, 250.0);
        assert_eq!(Rotation::Deg0.rotate_point(u, v, w, h), (100.0, 250.0));
        assert_eq!(Rotation::Deg90Ccw.rotate_point(u, v, w, h), (250.0, 1180.0));
        assert_eq!(Rotation::Deg180.rotate_point(u, v, w, h), (1180.0, 550.0));
        assert_eq!(Rotation::Deg270Ccw.rotate_point(u, v, w, h), (550.0, 100.0));
    }
}
