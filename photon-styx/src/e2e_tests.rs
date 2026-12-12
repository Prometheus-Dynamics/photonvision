//! End to end on a synthetic frame: a tag36h11 rendered at a known pose through the Raze's
//! fisheye calibration (the one PhotonVision stored for 1280x800), detected by the same
//! `Detector` the camera session runs, its pose and 3D box checked against the truth.

use eidos_aruco::{ArucoDictionaryKind, BitGrid, dictionary};
use eidos_calibration::{
    CameraCalibration, PixelCoordinate, RotationMatrix3, Se3Transform, Translation3, unproject_pixel,
};
use eidos_core::{FrameLease, frame_from_visible_bytes};
use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};

use crate::config::{CalibrationConfig, PipelineConfig};
use crate::detect::{Detector, box_top, calibration_from};
use crate::geometry::Rotation;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 800;
const SIDE: f64 = 0.1651;

/// The Raze's calibration at 1280x800 (OpenCV fisheye, from PhotonVision's database).
fn raze_calibration() -> CalibrationConfig {
    CalibrationConfig {
        fx: 568.979_855_850_873_5,
        fy: 570.845_616_585_421_8,
        cx: 612.743_629_259_751_2,
        cy: 332.741_894_738_398_23,
        skew: -0.944_043_752_408_552_4,
        k1: -0.038_266_971_912_260_22,
        k2: 0.131_653_727_406_827_82,
        k3: -0.179_826_912_161_370_62,
        k4: 0.085_773_209_352_616_9,
        k5: 0.0,
        k6: 0.0,
        p1: 0.0,
        p2: 0.0,
        fisheye: true,
    }
}

fn rot_x(a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

fn rot_y(a: f64) -> [[f64; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

/// A tag 1.4 m ahead, right of and above the axis, turned 25 degrees about the camera's y and
/// tilted 10 degrees about its x (Eidos tag frame: x right, y down, z into the tag).
fn truth() -> Se3Transform {
    Se3Transform {
        rotation: RotationMatrix3 {
            m: crate::geometry::mat_mul(rot_y(25f64.to_radians()), rot_x(-10f64.to_radians())),
        },
        translation: Translation3 { x: 0.35, y: -0.12, z: 1.4 },
    }
}

/// Grey value of the scene at tag-plane point (`x`, `y`): the tag (black border, 6x6 bits) in a
/// one-cell white quiet zone, on a mid-grey wall.
fn scene_value(grid: &BitGrid, x: f64, y: f64) -> f64 {
    let cell = SIDE / 8.0;
    let (cx, cy) = (((x + SIDE / 2.0) / cell).floor(), ((y + SIDE / 2.0) / cell).floor());
    if !(-1.0..9.0).contains(&cx) || !(-1.0..9.0).contains(&cy) {
        return 120.0;
    }
    let (cx, cy) = (cx as i64, cy as i64);
    if cx == -1 || cy == -1 || cx == 8 || cy == 8 {
        return 230.0;
    }
    if cx == 0 || cy == 0 || cx == 7 || cy == 7 {
        return 20.0;
    }
    if grid.bit(cx as usize - 1, cy as usize - 1) { 230.0 } else { 20.0 }
}

/// The frame a camera with `calibration` sees of tag `id` at `camera_from_tag` (2x2 supersampled),
/// as a whole frame. The tests pass the frame as its own pyramid level (no level from a service).
fn render(id: u32, camera_from_tag: &Se3Transform, calibration: &CameraCalibration) -> FrameLease {
    let grid = BitGrid::from_marker(dictionary(ArucoDictionaryKind::AprilTag36h11), id, 0).expect("tag grid");
    let r = camera_from_tag.rotation.m;
    let t = camera_from_tag.translation;
    // The tag plane's normal (tag z) and a point on it, in the camera frame.
    let n = [r[0][2], r[1][2], r[2][2]];
    let n_dot_t = n[0] * t.x + n[1] * t.y + n[2] * t.z;
    let mut pixels = vec![120u8; (WIDTH * HEIGHT) as usize];
    for (v, row) in pixels.chunks_mut(WIDTH as usize).enumerate() {
            for (u, value) in row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (du, dv) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let px = PixelCoordinate { u: u as f64 + du - 0.5, v: v as f64 + dv - 0.5 };
                    let Some(ray) = unproject_pixel(px, calibration) else {
                        sum += 120.0;
                        continue;
                    };
                    let d = [ray.x, ray.y, 1.0];
                    let denom = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
                    let s = n_dot_t / denom;
                    if !(s.is_finite() && s > 0.0) {
                        sum += 120.0;
                        continue;
                    }
                    // The hit point in tag coordinates: R^T (s d - t).
                    let p = [s * d[0] - t.x, s * d[1] - t.y, s * d[2] - t.z];
                    let x = r[0][0] * p[0] + r[1][0] * p[1] + r[2][0] * p[2];
                    let y = r[0][1] * p[0] + r[1][1] * p[1] + r[2][1] * p[2];
                    sum += scene_value(&grid, x, y);
                }
                *value = (sum / 4.0).round() as u8;
            }
    }
    let format = MediaFormat::new(
        FourCc::GREY,
        Resolution::new(WIDTH, HEIGHT).expect("size"),
        ColorSpace::Unknown,
        ColorRange::Unknown,
    );
    frame_from_visible_bytes(format, 0, &pixels).expect("frame")
}

fn quaternion_angle(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    let dot = (a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6]).abs().min(1.0);
    2.0 * dot.acos()
}

#[test]
fn detects_and_solves_a_tag_through_the_raze_fisheye_calibration() {
    let cal_config = raze_calibration();
    let calibration = calibration_from(&cal_config);
    let truth = truth();
    let frame = render(7, &truth, &calibration);

    let config = PipelineConfig {
        family: "tag36h11".into(),
        tag_size_m: SIDE,
        calibration: Some(cal_config),
        multi_tag: false,
        field_tags: Vec::new(),
        full_search_every: 8,
        processed_stream: true,
        draw: true,
        solve_pnp: true,
        stream_divisor: 1,
    };
    let mut detector = Detector::new(&config).expect("detector");
    let found = detector.process(&frame, &frame, Rotation::Deg0).expect("detection");
    assert_eq!(found.targets.len(), 1, "one tag");
    let target = &found.targets[0];
    assert_eq!(target.id, 7);

    // The synthetic renderer uses Eidos's dictionary and marker axes. The
    // published pose follows the print while the overlay uses the rendered axes.
    let expected = crate::geometry::pose_array(&crate::tagframe::camera_from_apriltag_tag(&truth));
    let (dx, dy, dz) = (
        target.best[0] - expected[0],
        target.best[1] - expected[1],
        target.best[2] - expected[2],
    );
    let position_error = (dx * dx + dy * dy + dz * dz).sqrt();
    let angle_error = quaternion_angle(&target.best, &expected).to_degrees();
    eprintln!("pose error: {:.2} mm, {:.3} deg, rms {:.3} px", position_error * 1e3, angle_error, target.rms_best_px);
    assert!(position_error < 0.01, "position off by {position_error} m: {:?} vs {expected:?}", target.best);
    assert!(angle_error < 2.0, "rotation off by {angle_error} deg");
    assert!(target.rms_best_px < 1.0, "reprojection rms {}", target.rms_best_px);

    // The 3D box's far face, from the truth, where the overlay draws it (within a pixel or two).
    let overlay = &found.overlays[0];
    // The raw dictionary at this pin starts at the printed bottom right.
    assert_eq!(target.corners[..4], overlay.corners[4..]);
    assert_eq!(target.corners[4..], overlay.corners[..4]);
    let top = overlay.top.expect("3D box in 3D mode");
    let true_top = box_top(&truth, SIDE, &calibration).expect("box");
    for i in 0..8 {
        assert!((top[i] - true_top[i]).abs() < 3.0, "box corner {i}: {} vs {}", top[i], true_top[i]);
    }

    // In 2D mode: no pose and no box.
    let mut flat = Detector::new(&PipelineConfig { solve_pnp: false, ..config.clone() }).expect("detector");
    let found = flat.process(&frame, &frame, Rotation::Deg0).expect("detection");
    assert!(found.targets[0].best[0].is_nan());
    assert!(found.overlays[0].top.is_none());
}

/// The same picture as ISP output 0: NV12, its Y plane the grey frame and its chroma neutral.
fn nv12_of(grey: &FrameLease) -> FrameLease {
    let mut bytes = grey.read().expect("grey frame readable").bytes().to_vec();
    bytes.extend(std::iter::repeat_n(128u8, (WIDTH * HEIGHT / 2) as usize));
    let format = MediaFormat::new(
        FourCc::NV12,
        Resolution::new(WIDTH, HEIGHT).expect("size"),
        ColorSpace::Unknown,
        ColorRange::Unknown,
    );
    frame_from_visible_bytes(format, 0, &bytes).expect("nv12 frame")
}

fn tag_config(calibration: CalibrationConfig) -> PipelineConfig {
    PipelineConfig {
        family: "tag36h11".into(),
        tag_size_m: SIDE,
        calibration: Some(calibration),
        multi_tag: false,
        field_tags: Vec::new(),
        full_search_every: 8,
        processed_stream: true,
        draw: true,
        solve_pnp: true,
        stream_divisor: 1,
    }
}

/// Eidos reads the luma plane of an NV12 picture (ISP output 0) as grey: the same tag is found,
/// with the same corners, as in the grey frame it was made from.
#[test]
fn eidos_reads_the_luma_plane_of_an_nv12_picture_as_grey() {
    let cal_config = raze_calibration();
    let calibration = calibration_from(&cal_config);
    let truth = truth();
    let grey = render(7, &truth, &calibration);
    let nv12 = nv12_of(&grey);

    let mut on_grey = Detector::new(&tag_config(cal_config.clone())).expect("detector");
    let grey_found = on_grey.process(&grey, &grey, Rotation::Deg0).expect("grey detection");
    let mut on_nv12 = Detector::new(&tag_config(cal_config)).expect("detector");
    let nv12_found = on_nv12.process(&nv12, &nv12, Rotation::Deg0).expect("nv12 detection");

    assert_eq!(grey_found.targets.len(), 1, "the grey frame has the tag");
    assert_eq!(nv12_found.targets.len(), grey_found.targets.len(), "same number of tags");
    for (g, n) in grey_found.targets.iter().zip(&nv12_found.targets) {
        assert_eq!(g.id, n.id);
        assert_eq!(g.corners, n.corners, "same corners from the same luma");
    }
}

fn rotate_cal(c: CalibrationConfig, rot: Rotation) -> CalibrationConfig {
    let (w, h) = (f64::from(WIDTH), f64::from(HEIGHT));
    match rot {
        Rotation::Deg0 => c,
        Rotation::Deg90Ccw => CalibrationConfig {
            fx: c.fy,
            fy: c.fx,
            cx: c.cy,
            cy: w - c.cx,
            skew: 0.0,
            p1: -c.p2,
            p2: c.p1,
            ..c
        },
        Rotation::Deg180 => CalibrationConfig {
            cx: w - c.cx,
            cy: h - c.cy,
            skew: 0.0,
            p1: -c.p1,
            p2: -c.p2,
            ..c
        },
        Rotation::Deg270Ccw => CalibrationConfig {
            fx: c.fy,
            fy: c.fx,
            cx: h - c.cy,
            cy: c.cx,
            skew: 0.0,
            p1: c.p2,
            p2: -c.p1,
            ..c
        },
    }
}

#[test]
fn detects_and_maps_corners_and_pose_for_all_four_rotations() {
    let base_cal = CalibrationConfig { skew: 0.0, ..raze_calibration() };
    let calibration = calibration_from(&base_cal);
    let truth = truth();
    let frame = render(7, &truth, &calibration);

    let mut base_det = Detector::new(&tag_config(base_cal)).expect("base detector");
    let base_found = base_det.process(&frame, &frame, Rotation::Deg0).expect("base detection");
    let base_target = &base_found.targets[0];

    for (rot, rz_deg) in [
        (Rotation::Deg90Ccw, -90.0f64),
        (Rotation::Deg180, 180.0f64),
        (Rotation::Deg270Ccw, 90.0f64),
    ] {
        let rcal = rotate_cal(base_cal, rot);
        let mut det = Detector::new(&tag_config(rcal)).expect("rotated detector");
        let found = det.process(&frame, &frame, rot).expect("rotated detection");
        assert_eq!(found.targets.len(), 1, "one tag for {rot:?}");
        let target = &found.targets[0];
        assert_eq!(target.id, 7);

        // Corners match exact rotation of the 0-degree corners.
        for i in 0..4 {
            let (eu, ev) = rot.rotate_point(
                base_target.corners[2 * i],
                base_target.corners[2 * i + 1],
                f64::from(WIDTH),
                f64::from(HEIGHT),
            );
            assert!((target.corners[2 * i] - eu).abs() < 1e-6, "u{i} for {rot:?}");
            assert!((target.corners[2 * i + 1] - ev).abs() < 1e-6, "v{i} for {rot:?}");
        }

        // Optical pose rotates about optical +Z: Rz(rz_deg) * truth.
        let (s, c) = rz_deg.to_radians().sin_cos();
        let rz = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let expected_se3 = Se3Transform {
            rotation: RotationMatrix3 { m: crate::geometry::mat_mul(rz, truth.rotation.m) },
            translation: Translation3 {
                x: rz[0][0] * truth.translation.x + rz[0][1] * truth.translation.y,
                y: rz[1][0] * truth.translation.x + rz[1][1] * truth.translation.y,
                z: truth.translation.z,
            },
        };
        let printed = crate::tagframe::camera_from_apriltag_tag(&expected_se3);
        let expected = crate::geometry::pose_array(&printed);
        let pos_err = (
            (target.best[0] - expected[0]).powi(2)
                + (target.best[1] - expected[1]).powi(2)
                + (target.best[2] - expected[2]).powi(2)
        )
        .sqrt();
        let ang_err = quaternion_angle(&target.best, &expected).to_degrees();
        assert!(pos_err < 0.01, "{rot:?}: pos error {pos_err} m ({:?} vs {expected:?})", target.best);
        assert!(ang_err < 2.0, "{rot:?}: angle error {ang_err} deg");
        assert!(target.rms_best_px < 1.0, "{rot:?}: rms {}", target.rms_best_px);
    }
}
