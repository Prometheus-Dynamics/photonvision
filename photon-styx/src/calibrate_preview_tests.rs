//! The live calibration preview must find the board wherever a snapshot would. PhotonVision's
//! default ChArUco board is rendered through Raze #1's shipped 1280x800 fisheye calibration
//! (OV9782) and detected on the full frame, which the preview and snapshots both use, and on the
//! 640x400 ISP level, which the preview used before and which lost the board from ~0.6 m.

use super::*;
use crate::calibrate::{PREVIEW_FULL_PROBE_EVERY, PreviewPass};
use eidos_aruco::{BitGrid, dictionary as aruco_dictionary};
use eidos_calibration::{
    CameraCalibration, CameraIntrinsics, DistortionCoefficients, RodriguesVector,
    rodrigues_to_matrix, undistort_iter,
};
use eidos_core::frame_from_visible_bytes;
use eidos_detectors::calibration_target::CharucoBoard as Charuco;
use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};

fn raze(scale: f64) -> CameraCalibration {
    CameraCalibration {
        intrinsics: CameraIntrinsics {
            fx: 589.64 * scale,
            fy: 590.13 * scale,
            cx: 619.95 * scale,
            cy: 330.68 * scale,
            skew: 0.0,
        },
        distortion: DistortionCoefficients {
            k1: -0.0163,
            k2: 0.0752,
            k3: -0.1064,
            k4: 0.0587,
            ..DistortionCoefficients::default()
        },
        undistort_iters: 5,
        lens_model: LensModel::Fisheye,
    }
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn solve3(cols: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let a = [
        [cols[0][0], cols[1][0], cols[2][0]],
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
    ];
    let det = det3(a);
    if det.abs() < 1e-12 {
        return None;
    }
    let mut x = [0.0; 3];
    for (i, value) in x.iter_mut().enumerate() {
        let mut m = a;
        for (row, r) in m.iter_mut().enumerate() {
            r[i] = rhs[row];
        }
        *value = det3(m) / det;
    }
    Some(x)
}

fn charuco_shade(board: &Charuco) -> impl Fn(f64, f64) -> u8 + use<> {
    let s = board.square_size();
    let m = board.marker_size();
    let dict = aruco_dictionary(board.dictionary());
    let grid_size = usize::from(dict.marker_size);
    let bits: Vec<Option<BitGrid>> = (0..board.marker_count())
        .map(|index| BitGrid::from_marker(dict, board.marker_id(index)?, 0))
        .collect();
    let (sx, sy) = (i64::from(board.squares_x()), i64::from(board.squares_y()));
    let mut index_of: Vec<Option<usize>> = vec![None; (sx * sy) as usize];
    let mut next = 0usize;
    for r in 0..sy {
        for c in 0..sx {
            if board.is_marker_square(r as u32, c as u32) {
                index_of[(r * sx + c) as usize] = Some(next);
                next += 1;
            }
        }
    }
    move |x: f64, y: f64| {
        let c = (x / s).floor() as i64 + 1;
        let r = (y / s).floor() as i64 + 1;
        if c < 0 || r < 0 || c >= sx || r >= sy {
            return 200;
        }
        let Some(index) = index_of[(r * sx + c) as usize] else {
            return 35;
        };
        let cx = (c as f64 - 0.5) * s;
        let cy = (r as f64 - 0.5) * s;
        let u = (x - (cx - m * 0.5)) / m;
        let v = (y - (cy - m * 0.5)) / m;
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return 225;
        }
        let cells = grid_size + 2;
        let (ci, cj) = ((u * cells as f64) as usize, (v * cells as f64) as usize);
        if ci == 0 || cj == 0 || ci == cells - 1 || cj == cells - 1 {
            return 35;
        }
        match bits.get(index).and_then(|g| g.as_ref()) {
            Some(grid) if grid.bit(ci - 1, cj - 1) => 240,
            Some(_) => 25,
            None => 225,
        }
    }
}

fn render(
    cam: &CameraCalibration,
    w: usize,
    h: usize,
    r: [[f64; 3]; 3],
    t: [f64; 3],
    shade: &dyn Fn(f64, f64) -> u8,
) -> Vec<u8> {
    const OFFSETS: [f64; 2] = [-0.25, 0.25];
    let k = cam.intrinsics;
    let mut out = vec![200u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0u32;
            for dy in OFFSETS {
                for dx in OFFSETS {
                    let d = Point2 {
                        x: (x as f64 + dx - k.cx) / k.fx,
                        y: (y as f64 + dy - k.cy) / k.fy,
                    };
                    let ray = undistort_iter(d, cam.distortion, cam.lens_model, 20);
                    let cols = [
                        [r[0][0], r[1][0], r[2][0]],
                        [r[0][1], r[1][1], r[2][1]],
                        [-ray.x, -ray.y, -1.0],
                    ];
                    acc += u32::from(match solve3(cols, [-t[0], -t[1], -t[2]]) {
                        Some([bx, by, l]) if l > 0.0 => shade(bx, by),
                        _ => 200,
                    });
                }
            }
            out[y * w + x] = (acc / 4) as u8;
        }
    }
    out
}

fn frame(luma: &[u8], w: usize, h: usize) -> FrameLease {
    let format = MediaFormat::new(
        FourCc::GREY,
        Resolution::new(w as u32, h as u32).unwrap(),
        ColorSpace::Unknown,
        ColorRange::Unknown,
    );
    frame_from_visible_bytes(format, 0, luma).unwrap()
}

#[test]
fn preview_full_frame_finds_the_board_beyond_the_level() {
    let board = BoardConfig {
        kind: "charuco".into(),
        squares_x: 8,
        squares_y: 8,
        square_m: 0.025,
        marker_m: 0.018,
        dictionary: "4x4_1000".into(),
        legacy: false,
    }
    .board()
    .unwrap();
    let Board::Charuco(ref cb) = board else {
        unreachable!()
    };
    let shade = charuco_shade(cb);
    let mut detector = BoardDetector::new(board.clone());
    let r = rodrigues_to_matrix(RodriguesVector {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    })
    .m;
    // Square-on, centred on the optical axis; the board origin is its first inner corner.
    let centre = 0.1 - 0.025;
    for dist in [0.6, 0.8] {
        let t = [-centre, -centre, dist];
        let detect = |detector: &mut BoardDetector, w: usize, h: usize, scale: f64| {
            let luma = render(&raze(scale), w, h, r, t, &shade);
            detector
                .detect_preview(&frame(&luma, w, h))
                .unwrap()
                .map_or((0, false), |d| (d.corners.len(), d.valid))
        };
        let (full_corners, full_valid) = detect(&mut detector, 1280, 800, 1.0);
        let (level_corners, level_valid) = detect(&mut detector, 640, 400, 0.5);
        println!(
            "{dist} m: full frame {full_corners} corners valid={full_valid}; 640x400 level {level_corners} corners valid={level_valid}"
        );
        assert!(
            full_valid,
            "the full frame must find the board at {dist} m (found {full_corners} corners)"
        );
    }
}

fn default_board() -> Board {
    BoardConfig {
        kind: "charuco".into(),
        squares_x: 8,
        squares_y: 8,
        square_m: 0.025,
        marker_m: 0.018,
        dictionary: "4x4_1000".into(),
        legacy: false,
    }
    .board()
    .unwrap()
}

/// The board centred on the optical axis at `dist`, turned `tilt_rad` about the vertical axis; the
/// board origin is its first inner corner.
fn pose(dist: f64, tilt_rad: f64) -> ([[f64; 3]; 3], [f64; 3]) {
    let r = rodrigues_to_matrix(RodriguesVector {
        x: 0.0,
        y: tilt_rad,
        z: 0.0,
    })
    .m;
    let c = 0.1 - 0.025;
    // t = -(R * centre) + (0, 0, dist): the board's centre on the axis.
    let t = [
        -(r[0][0] * c + r[0][1] * c),
        -(r[1][0] * c + r[1][1] * c),
        dist - (r[2][0] * c + r[2][1] * c),
    ];
    (r, t)
}

/// The scene at both sizes: the 640x400 level and the 1280x800 full frame.
fn scene(shade: &dyn Fn(f64, f64) -> u8, dist: f64, tilt_rad: f64) -> (FrameLease, FrameLease) {
    let (r, t) = pose(dist, tilt_rad);
    let level = render(&raze(0.5), 640, 400, r, t, shade);
    let full = render(&raze(1.0), 1280, 800, r, t, shade);
    (frame(&level, 640, 400), frame(&full, 1280, 800))
}

/// 0dfd1526's far board, through the level-first preview: wherever the full frame finds the board
/// (what a snapshot takes), the preview finds it within [`PREVIEW_FULL_PROBE_EVERY`] frames and then
/// on every frame, from the full frame where the level loses it. With no board in view it searches
/// the full frame only one frame in [`PREVIEW_FULL_PROBE_EVERY`].
#[test]
fn preview_level_first_finds_the_far_board() {
    let board = default_board();
    let Board::Charuco(ref cb) = board else {
        unreachable!()
    };
    let shade = charuco_shade(cb);
    let mut detector = BoardDetector::new(board.clone());
    let frames = PREVIEW_FULL_PROBE_EVERY as usize;
    let mut far_from_full = 0;
    for (dist, tilt_deg) in [
        (0.4, 0.0),
        (0.6, 0.0),
        (0.8, 0.0),
        (1.0, 0.0),
        (0.6, 35.0),
        (0.8, 35.0),
    ] {
        let (level, full) = scene(&shade, dist, f64::to_radians(tilt_deg));
        let full_found = detector.detect_preview(&full).unwrap();
        let full_valid = full_found.as_ref().is_some_and(|d| d.valid);
        // A fresh preview (as when calibration starts) with the board already there.
        let mut pass = PreviewPass::default();
        let runs: Vec<(bool, bool)> = (0..frames * 2)
            .map(|_| {
                let (found, from_full) = pass.detect(&mut detector, &level, &full).unwrap();
                (found.is_some_and(|d| d.valid), from_full)
            })
            .collect();
        let first = runs.iter().position(|&(valid, _)| valid);
        println!(
            "{dist} m, {tilt_deg} deg: full frame valid={full_valid} ({} corners); preview first valid at frame {first:?}, from the full frame on {} of {} frames",
            full_found.as_ref().map_or(0, |d| d.corners.len()),
            runs.iter().filter(|r| r.1).count(),
            runs.len()
        );
        if full_valid {
            let first = first.unwrap_or_else(|| {
                panic!("the preview must find the board the full frame finds ({dist} m, {tilt_deg} deg)")
            });
            assert!(
                first < frames,
                "found within {frames} frames ({dist} m, {tilt_deg} deg)"
            );
            assert!(
                runs[first..].iter().all(|r| r.0),
                "then on every frame ({dist} m, {tilt_deg} deg)"
            );
            if dist >= 0.6 && runs[first].1 {
                far_from_full += 1;
            }
        }
    }
    assert!(
        far_from_full > 0,
        "a far board must come from the full frame"
    );
    let blank = |_: f64, _: f64| 200u8;
    let (level, full) = scene(&blank, 0.6, 0.0);
    let mut pass = PreviewPass::default();
    let full_searches = (0..frames * 4)
        .filter(|_| {
            let (found, from_full) = pass.detect(&mut detector, &level, &full).unwrap();
            assert!(found.is_none(), "no board: nothing found");
            from_full
        })
        .count();
    assert_eq!(
        full_searches, 4,
        "no board: one full-frame search in {frames} frames"
    );
}

/// What each preview costs (the speed rule's before/after), per frame over 64 frames in a row:
/// the level only (before 0dfd1526), the full frame only (0dfd1526) and level-first (now), with the
/// board at 0.6 m and 0.8 m and with no board.
/// `cargo test --release --lib preview_detection_cost -- --ignored --nocapture`
#[test]
#[ignore = "timing, run by hand"]
fn preview_detection_cost() {
    use std::time::Instant;
    let board = default_board();
    let Board::Charuco(ref cb) = board else {
        unreachable!()
    };
    let shade = charuco_shade(cb);
    let blank = |_: f64, _: f64| 200u8;
    let mut detector = BoardDetector::new(board.clone());
    for (name, shade, dist) in [
        ("board at 0.6 m", &shade as &dyn Fn(f64, f64) -> u8, 0.6),
        ("board at 0.8 m", &shade, 0.8),
        ("no board", &blank, 0.6),
    ] {
        let (level, full) = scene(shade, dist, 0.0);
        for way in ["level only", "full frame only", "level-first"] {
            let mut pass = PreviewPass::default();
            let mut run = |d: &mut BoardDetector| match way {
                "level only" => {
                    let _ = d.detect_preview(&level).unwrap();
                }
                "full frame only" => {
                    let _ = d.detect_preview(&full).unwrap();
                }
                _ => {
                    let _ = pass.detect(d, &level, &full).unwrap();
                }
            };
            for _ in 0..5 {
                run(&mut detector);
            }
            let mut us: Vec<u128> = (0..64)
                .map(|_| {
                    let start = Instant::now();
                    run(&mut detector);
                    start.elapsed().as_micros()
                })
                .collect();
            let mean = us.iter().sum::<u128>() / us.len() as u128;
            us.sort_unstable();
            println!(
                "{name}, {way}: median {} us, mean {mean} us, p90 {} us, max {} us",
                us[32], us[57], us[63]
            );
        }
    }
}
