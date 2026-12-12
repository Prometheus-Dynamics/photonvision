//! The one place that knows how Eidos's AprilTag-family corners and tag frame sit against the
//! AprilTag library's (and so WPILib's and PhotonVision's).
//!
//! Eidos reports the AprilTag families in OpenCV's marker orientation, which is a half turn from
//! the AprilTag library's printed orientation (Eidos, 2026-12-09, rev 13bd9366): on a tag printed
//! upright, Eidos's corner 0 is the printed bottom-right, and the AprilTag library's corner 0
//! (`p[0]`, tag coordinates (-1, +1)) is the printed bottom-left, Eidos's corner 1. Eidos's tag
//! frame (`square_object_corners`: corner 0 at (-h, -h), x along corner 0 to 1, z into the tag) is
//! the AprilTag library's (`estimate_tag_pose`: x right, y down on the print, z into the tag)
//! turned a half turn about z.
//!
//! The truth replay uses tags printed by the AprilTag library at known field poses.
//! Recheck it whenever the Eidos pin changes its marker orientation.

use eidos_calibration::{RotationMatrix3, Se3Transform};

/// Whether Eidos's AprilTag-family orientation is a half turn from the AprilTag library's.
pub const EIDOS_HALF_TURN: bool = true;

/// The AprilTag library's corner `i` is Eidos's detected corner `EIDOS_CORNER_OF_APRILTAG[i]`.
pub const EIDOS_CORNER_OF_APRILTAG: [usize; 4] = if EIDOS_HALF_TURN { [1, 0, 3, 2] } else { [3, 2, 1, 0] };

/// Eidos's detected corners (marker order) in the AprilTag library's order.
pub fn apriltag_corners<T: Copy>(eidos: [T; 4]) -> [T; 4] {
    EIDOS_CORNER_OF_APRILTAG.map(|j| eidos[j])
}

/// The Styx result carries printed marker order (top left first). Java's
/// StyxTargetMath reverses those four points into AprilTag order.
pub fn printed_marker_corners_flat(eidos: [f64; 8]) -> [f64; 8] {
    let mut out = [0.0; 8];
    for (i, j) in EIDOS_CORNER_OF_APRILTAG.into_iter().rev().enumerate() {
        out[2 * i] = eidos[2 * j];
        out[2 * i + 1] = eidos[2 * j + 1];
    }
    out
}

/// `eidos_tag_from_apriltag_tag`: a point in the AprilTag library's tag coordinates, times this,
/// is the same point in Eidos's (its own inverse).
pub const EIDOS_FROM_APRILTAG_TAG: [[f64; 3]; 3] = if EIDOS_HALF_TURN {
    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
} else {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
};

/// `apriltag_tag_from_wpilib_tag`: a WPILib AprilTag frame (x out of the face, y to the viewer's
/// right, z up) in the AprilTag library's (x right, y down, z into the tag): `x_w = -z_a`,
/// `y_w = x_a`, `z_w = -y_a`. Columns are the WPILib axes in AprilTag-library coordinates.
pub const APRILTAG_FROM_WPILIB_TAG: [[f64; 3]; 3] = [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]];

/// `eidos_tag_from_wpilib_tag`, through the AprilTag library's frame.
pub fn eidos_from_wpilib_tag() -> [[f64; 3]; 3] {
    crate::geometry::mat_mul(EIDOS_FROM_APRILTAG_TAG, APRILTAG_FROM_WPILIB_TAG)
}

/// An Eidos `camera_from_tag` (Eidos tag frame) as the AprilTag library's `camera_from_tag`, the
/// pose WPILib's AprilTagPoseEstimator returns and PhotonVision's AprilTag pipeline starts from.
pub fn camera_from_apriltag_tag(camera_from_eidos_tag: &Se3Transform) -> Se3Transform {
    Se3Transform {
        rotation: RotationMatrix3 {
            m: crate::geometry::mat_mul(camera_from_eidos_tag.rotation.m, EIDOS_FROM_APRILTAG_TAG),
        },
        translation: camera_from_eidos_tag.translation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_and_java_paths_report_the_same_printed_corners() {
        // Eidos 13bd9366 numbers an upright tag starting at its printed bottom right.
        let eidos = [[20., 20.], [10., 20.], [10., 10.], [20., 10.]];
        let expected = [[10., 20.], [20., 20.], [20., 10.], [10., 10.]];
        assert_eq!(apriltag_corners(eidos), expected);
        let packed = printed_marker_corners_flat(std::array::from_fn(|i| eidos[i / 2][i % 2]));
        for (got, want) in packed.chunks_exact(2).rev().zip(expected) {
            assert_eq!(got, want);
        }
    }

    #[test]
    fn the_corner_permutation_and_the_frame_turn_agree() {
        // Eidos's object corner j, turned into the AprilTag library's frame, is the AprilTag
        // library's object corner i with EIDOS_CORNER_OF_APRILTAG[i] = j.
        let h = 1.0;
        let eidos = [[-h, -h], [h, -h], [h, h], [-h, h]];
        let apriltag = [[-h, h], [h, h], [h, -h], [-h, -h]];
        for (i, j) in EIDOS_CORNER_OF_APRILTAG.into_iter().enumerate() {
            let m = EIDOS_FROM_APRILTAG_TAG; // its own inverse
            let p = [m[0][0] * eidos[j][0] + m[0][1] * eidos[j][1], m[1][0] * eidos[j][0] + m[1][1] * eidos[j][1]];
            assert_eq!(p, apriltag[i], "AprilTag corner {i} is Eidos corner {j}");
        }
    }
}
