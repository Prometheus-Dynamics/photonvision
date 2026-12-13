//! Eidos (since 5a8c06e2) and the AprilTag library share the printed tag axes:
//! x right, y down, z into the tag. Eidos reports TL, TR, BR, BL. The Styx
//! record keeps that order for Java's StyxTargetMath. Only AprilTag JNI needs
//! the library's BL, BR, TR, TL order here. The conversion is its own inverse.

#[cfg(any(feature = "adapter", test))]
pub use eidos_aruco::apriltag_library_order as apriltag_corners;

/// `apriltag_tag_from_wpilib_tag`: a WPILib AprilTag frame (x out of the face, y to the viewer's
/// right, z up) in the AprilTag library's (x right, y down, z into the tag): `x_w = -z_a`,
/// `y_w = x_a`, `z_w = -y_a`. Columns are the WPILib axes in AprilTag-library coordinates.
pub const APRILTAG_FROM_WPILIB_TAG: [[f64; 3]; 3] = [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]];

#[cfg(test)]
mod tests {
    use super::*;
    use eidos_aruco::{ArucoDictionaryKind, BitGrid, dictionary};

    #[test]
    fn tag_7_matches_the_official_upright_print() {
        // AprilTag 3.4.5 apriltag_to_image, tag36h11 id 7, inner cells only.
        // Fixed independently of the renderer in e2e_tests. A dot is white.
        let rows = ["###.##", "###..#", "#.#.##", ".#...#", "###...", "#.#.##"];
        let grid = BitGrid::from_marker(dictionary(ArucoDictionaryKind::AprilTag36h11), 7, 0).unwrap();
        for (y, row) in rows.iter().enumerate() {
            for (x, cell) in row.bytes().enumerate() {
                assert_eq!(grid.bit(x, y), cell == b'.', "printed cell ({x}, {y})");
            }
        }
    }

    #[test]
    fn native_and_java_paths_report_the_same_printed_corners() {
        let printed = [[10., 10.], [20., 10.], [20., 20.], [10., 20.]];
        let expected = [[10., 20.], [20., 20.], [20., 10.], [10., 10.]];
        assert_eq!(apriltag_corners(printed), expected);
        assert_eq!(apriltag_corners(expected), printed);
        let mut java = printed;
        java.reverse();
        assert_eq!(java, expected);
    }
}
