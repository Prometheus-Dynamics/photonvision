//! Calibration boards on the Styx backend: chessboard and ChArUco detection in a Styx frame, and
//! the camera solve over the accumulated views. PhotonVision's calibration flow keeps its UI, its
//! snapshot flow and its saved coefficients; these functions replace OpenCV's
//! `findChessboardCorners`, `CharucoDetector` and `calibrateCameraExtended` with Eidos's
//! `calibration_target` detectors and `calibrate_camera` (Zhang's initialisation and bundle
//! adjustment, pinhole or fisheye).

use eidos_aruco::ArucoDictionaryKind;
use eidos_calibration::{
    CalibrationPointPair, CalibrationView, CameraCalibrationConfig, LensModel, PixelCoordinate,
    Point2, Point3, RodriguesVector, Se3Transform, Translation3, calibrate_camera,
    project_camera_point, rodrigues_to_matrix, transform_point,
};
use eidos_core::FrameLease;
use eidos_detectors::calibration_target::{
    CharucoBoard, CharucoDetector, CharucoLayout, ChessboardBoard, ChessboardDetector,
};
use serde::Deserialize;

/// PhotonVision refuses a ChArUco snapshot with fewer corners (its `hasValidCharucoDetections`).
pub const MIN_CHARUCO_CORNERS: usize = 10;

/// A board as PhotonVision's calibration UI describes it (`photon-core` `Calibrate3dPipeline`).
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoardConfig {
    /// `"chessboard"` or `"charuco"`.
    pub kind: String,
    /// The board's squares across and down (PhotonVision's board width and height).
    pub squares_x: u32,
    pub squares_y: u32,
    /// Square edge, metres.
    pub square_m: f64,
    /// Marker edge, metres (ChArUco only).
    #[serde(default)]
    pub marker_m: f64,
    /// PhotonVision's dictionary name, e.g. `"4x4_1000"` (ChArUco only).
    #[serde(default = "default_dictionary")]
    pub dictionary: String,
    /// OpenCV's legacy ChArUco pattern (ChArUco only).
    #[serde(default)]
    pub legacy: bool,
}

fn default_dictionary() -> String {
    "4x4_1000".into()
}

/// A validated board. Corner ids are the detector's: row-major over the inner corners of a
/// chessboard, and the ChArUco chessboard corners of a ChArUco board.
#[derive(Debug, Clone)]
pub enum Board {
    Chessboard(ChessboardBoard),
    Charuco(CharucoBoard),
}

impl Board {
    /// Whether `self` and `other` describe the same calibration board pattern (so a cached
    /// [`BoardDetector`] can be reused without rebuilding its dictionary).
    pub fn same_pattern(&self, other: &Self) -> bool {
        match (self, other) {
            (Board::Chessboard(a), Board::Chessboard(b)) => {
                a.inner_cols() == b.inner_cols()
                    && a.inner_rows() == b.inner_rows()
                    && (a.square_size() - b.square_size()).abs() < 1e-12
            }
            (Board::Charuco(a), Board::Charuco(b)) => {
                a.squares_x() == b.squares_x()
                    && a.squares_y() == b.squares_y()
                    && a.dictionary() == b.dictionary()
                    && a.layout() == b.layout()
                    && (a.square_size() - b.square_size()).abs() < 1e-12
                    && (a.marker_size() - b.marker_size()).abs() < 1e-12
            }
            _ => false,
        }
    }
}

/// Reusable calibration-board detector that caches the underlying `ChessboardDetector` or
/// `CharucoDetector` (avoiding per-frame 1000-tag ArUco dictionary construction).
pub enum BoardDetector {
    Chessboard {
        board: ChessboardBoard,
        detector: ChessboardDetector,
    },
    Charuco {
        board: CharucoBoard,
        detector: CharucoDetector,
    },
}

impl BoardDetector {
    pub fn new(board: Board) -> Self {
        match board {
            Board::Chessboard(b) => Self::Chessboard {
                detector: ChessboardDetector::new(b),
                board: b,
            },
            Board::Charuco(b) => Self::Charuco {
                detector: CharucoDetector::new(b.clone()),
                board: b,
            },
        }
    }

    pub fn matches(&self, other: &Board) -> bool {
        match (self, other) {
            (Self::Chessboard { board, .. }, Board::Chessboard(b)) => {
                Board::Chessboard(*board).same_pattern(&Board::Chessboard(*b))
            }
            (Self::Charuco { board, .. }, Board::Charuco(b)) => {
                Board::Charuco(board.clone()).same_pattern(&Board::Charuco(b.clone()))
            }
            _ => false,
        }
    }

    pub fn inner_size(&self) -> (usize, usize) {
        match self {
            Self::Chessboard { board, .. } => {
                (board.inner_cols() as usize, board.inner_rows() as usize)
            }
            Self::Charuco { board, .. } => (
                board.squares_x().saturating_sub(1) as usize,
                board.squares_y().saturating_sub(1) as usize,
            ),
        }
    }

    /// Finds the board (including partial ChArUco marker/corner overlays for live preview).
    pub fn detect_preview(&mut self, frame: &FrameLease) -> Result<Option<BoardDetection>, String> {
        match self {
            Self::Chessboard { board, detector } => {
                let found = detector
                    .detect_frame(frame)
                    .map_err(|e| format!("chessboard detection failed: {e:?}"))?;
                Ok(found
                    .filter(|d| d.corners.len() == board.corner_count())
                    .map(|d| BoardDetection {
                        valid: true,
                        ids: (0..d.corners.len() as u32).collect(),
                        corners: d.corners,
                        marker_quads: Vec::new(),
                    }))
            }
            Self::Charuco { detector, .. } => {
                let found = detector
                    .detect(frame)
                    .map_err(|e| format!("ChArUco detection failed: {e:?}"))?;
                Ok(found
                    .filter(|d| !d.corners.is_empty() || !d.markers.is_empty())
                    .map(|d| BoardDetection {
                        valid: d.corners.len() >= MIN_CHARUCO_CORNERS,
                        ids: d.corners.iter().map(|c| c.id).collect(),
                        corners: d.corners.iter().map(|c| c.position).collect(),
                        marker_quads: d
                            .markers
                            .iter()
                            .map(|m| {
                                [
                                    m.corners[0].u,
                                    m.corners[0].v,
                                    m.corners[1].u,
                                    m.corners[1].v,
                                    m.corners[2].u,
                                    m.corners[2].v,
                                    m.corners[3].u,
                                    m.corners[3].v,
                                ]
                            })
                            .collect(),
                    }))
            }
        }
    }
}

/// How often the live preview searches the full frame while the level shows nothing. A board too
/// far for the level (from ~0.8 m through the OV9782's wide lens) has no marker the level decodes,
/// so only a full-frame search can find it; one search in this many frames finds it within that many
/// frames, at 1/this of the full search's cost (~6x the level's, `preview_detection_cost`).
pub const PREVIEW_FULL_PROBE_EVERY: u32 = 16;

/// Which image the live calibration preview detects on, frame to frame: the 640x400 ISP level
/// first, and the full frame (what a snapshot detects on) when the level cannot show the board.
/// - The level finds the board: the level.
/// - The level finds markers but no board (a board from ~0.6 m, its corners lost on the level):
///   the full frame, this frame.
/// - The level finds nothing: the full frame every [`PREVIEW_FULL_PROBE_EVERY`]th frame.
/// - Once the full frame has found the board it stays on the full frame until it loses it.
#[derive(Debug, Default)]
pub struct PreviewPass {
    on_full: bool,
    since_probe: u32,
}

impl PreviewPass {
    /// The preview's detection for this frame, and whether it came from `full` (else its pixels
    /// are `level`'s).
    pub fn detect(
        &mut self,
        detector: &mut BoardDetector,
        level: &FrameLease,
        full: &FrameLease,
    ) -> Result<(Option<BoardDetection>, bool), String> {
        if !self.on_full {
            let on_level = detector.detect_preview(level)?;
            let search_full = match &on_level {
                Some(found) => !found.valid,
                None => {
                    self.since_probe += 1;
                    self.since_probe >= PREVIEW_FULL_PROBE_EVERY
                }
            };
            if !search_full {
                return Ok((on_level, false));
            }
        }
        self.since_probe = 0;
        let found = detector.detect_preview(full)?;
        self.on_full = found.as_ref().is_some_and(|f| f.valid);
        Ok((found, true))
    }
}

impl BoardConfig {
    /// Parse and validate a board description (JSON).
    pub fn parse(json: &str) -> Result<Board, String> {
        let config: Self = serde_json::from_str(json).map_err(|e| format!("bad board: {e}"))?;
        config.board()
    }

    pub fn board(&self) -> Result<Board, String> {
        match self.kind.as_str() {
            "chessboard" => {
                if self.squares_x < 3 || self.squares_y < 3 {
                    return Err(format!(
                        "a chessboard needs at least 3 squares per side, got {} x {}",
                        self.squares_x, self.squares_y
                    ));
                }
                // PhotonVision counts squares; the detector counts the inner corners between them.
                ChessboardBoard::new(self.squares_y - 1, self.squares_x - 1, self.square_m)
                    .map(Board::Chessboard)
                    .map_err(|e| e.to_string())
            }
            "charuco" => {
                let dictionary = dictionary(&self.dictionary)?;
                let layout = if self.legacy {
                    CharucoLayout::Legacy
                } else {
                    CharucoLayout::Standard
                };
                CharucoBoard::new(
                    self.squares_x,
                    self.squares_y,
                    self.square_m,
                    self.marker_m,
                    dictionary,
                )
                .map(|board| board.with_layout(layout))
                .map(Board::Charuco)
                .map_err(|e| e.to_string())
            }
            other => Err(format!(
                "unknown board kind '{other}' (chessboard or charuco)"
            )),
        }
    }
}

/// PhotonVision's dictionary names (`UICalibrationData.TagFamily`) that Eidos has.
pub fn dictionary(name: &str) -> Result<ArucoDictionaryKind, String> {
    use ArucoDictionaryKind as K;
    Ok(match name {
        "4x4_1000" => K::Aruco4x4_1000,
        "5x5_1000" => K::Aruco5x5_1000,
        "6x6_1000" => K::Aruco6x6_1000,
        "7x7_1000" => K::Aruco7x7_1000,
        other => {
            return Err(format!(
                "dictionary '{other}' is not supported on the Styx backend (4x4_1000, 5x5_1000, 6x6_1000, 7x7_1000)"
            ));
        }
    })
}

/// PhotonVision's lens models that the Styx backend solves: the OpenCV pinhole model and the
/// OpenCV fisheye model. The mrcal models have no Eidos solver.
pub fn lens_model(name: &str) -> Result<LensModel, String> {
    match name {
        "pinhole" => Ok(LensModel::Pinhole),
        "fisheye" => Ok(LensModel::Fisheye),
        other => Err(format!(
            "lens model '{other}' is not supported on the Styx backend (pinhole or fisheye)"
        )),
    }
}

impl Board {
    /// Board-plane point (metres, z = 0) of corner `id`.
    pub fn object_point(&self, id: u32) -> Option<Point2> {
        match self {
            Board::Chessboard(board) => board.object_point(id).map(|p| Point2 { x: p.x, y: p.y }),
            Board::Charuco(board) => board.object_point(id),
        }
    }

    /// Number of interior intersections `(inner_cols, inner_rows)` on the board.
    pub fn inner_size(&self) -> (usize, usize) {
        match self {
            Board::Chessboard(board) => (board.inner_cols() as usize, board.inner_rows() as usize),
            Board::Charuco(board) => (
                board.squares_x().saturating_sub(1) as usize,
                board.squares_y().saturating_sub(1) as usize,
            ),
        }
    }
}

/// The corners (and ChArUco marker quads, if any) of one board in one frame.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BoardDetection {
    /// Whether this detection meets snapshot acceptance criteria.
    pub valid: bool,
    pub ids: Vec<u32>,
    pub corners: Vec<PixelCoordinate>,
    /// Decoded ChArUco ArUco marker quads (`[u0, v0, u1, v1, u2, v2, u3, v3]`), empty for chessboards.
    pub marker_quads: Vec<[f64; 8]>,
}

/// Finds the board in a frame, at the frame's full resolution.
///
/// For snapshots (`detect`), returns `Ok(None)` unless the board meets acceptance criteria (every
/// inner corner for a chessboard; at least [`MIN_CHARUCO_CORNERS`] for ChArUco). Use
/// [`detect_preview`] to also receive partial ChArUco marker/corner detections for live overlay.
pub fn detect(board: &Board, frame: &FrameLease) -> Result<Option<BoardDetection>, String> {
    Ok(detect_preview(board, frame)?.filter(|d| d.valid))
}

/// Finds the board (including partial ChArUco marker/corner overlays for live calibration preview).
pub fn detect_preview(board: &Board, frame: &FrameLease) -> Result<Option<BoardDetection>, String> {
    BoardDetector::new(board.clone()).detect_preview(frame)
}

/// One accepted snapshot: corner ids and the pixels of those corners.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct View {
    pub ids: Vec<u32>,
    pub corners: Vec<PixelCoordinate>,
}

/// The solved camera. `distortion` is in OpenCV's order: `k1 k2 p1 p2 k3` for the pinhole model,
/// `k1 k2 k3 k4` for the fisheye model (what PhotonVision stores).
#[derive(Debug, Clone, PartialEq)]
pub struct Solve {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub skew: f64,
    pub distortion: Vec<f64>,
    /// Per-view RMS reprojection error, pixels (input order).
    pub view_rms: Vec<f64>,
    /// RMS over every corner of every view, pixels.
    pub rms: f64,
    pub converged: bool,
    /// Per-view camera-from-board pose `[rx, ry, rz, tx, ty, tz]` (OpenCV Rodrigues + translation in metres).
    pub poses: Vec<[f64; 6]>,
    /// Per-view per-corner 3D object points `[x, y, 0.0]` in metres (same corner order as input).
    pub object_points: Vec<Vec<[f64; 3]>>,
    /// Per-view per-corner reprojection errors `[measured_u - projected_u, measured_v - projected_v]` in pixels.
    pub reprojection_errors: Vec<Vec<[f64; 2]>>,
}

/// Iterative outlier-corner reprojection thresholds (pixels) used when an initial solve has high
/// RMS error (e.g., from occasional false-positive ChArUco corners or motion-blurred frames).
const OUTLIER_TRIM_TRIGGER_RMS_PX: f64 = 2.0;
const OUTLIER_TRIM_THRESHOLDS_PX: [f64; 3] = [15.0, 6.0, 3.5];
const OUTLIER_TRIM_MIN_INPUT_VIEWS: usize = 5;
const OUTLIER_TRIM_MIN_SURVIVING_VIEWS: usize = 4;

fn pose_to_se3(rotation: RodriguesVector, translation: Translation3) -> Se3Transform {
    Se3Transform {
        rotation: rodrigues_to_matrix(rotation),
        translation,
    }
}

fn is_valid_fit(fit: &eidos_calibration::CameraCalibrationFit) -> bool {
    fit.rms.is_finite()
        && fit.calibration.intrinsics.fx.is_finite()
        && fit.calibration.intrinsics.fy.is_finite()
        && fit.calibration.intrinsics.cx.is_finite()
        && fit.calibration.intrinsics.cy.is_finite()
        && fit.calibration.intrinsics.fx > 0.0
        && fit.calibration.intrinsics.fy > 0.0
}

/// Computes `(min_u, max_u, min_v, max_v)` across all observed corners.
fn observed_bounds(views: &[View]) -> (f64, f64, f64, f64) {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for v in views {
        for c in &v.corners {
            if c.u.is_finite() && c.v.is_finite() {
                min_u = min_u.min(c.u);
                max_u = max_u.max(c.u);
                min_v = min_v.min(c.v);
                max_v = max_v.max(c.v);
            }
        }
    }
    (min_u, max_u, min_v, max_v)
}

/// Physical sanity check on solved intrinsics: near-square pixels (`0.75 <= fx/fy <= 1.33`) and
/// principal point inside the observed image span (with generous 25% margin). Prevents accepting a
/// degenerate fisheye local minimum (e.g. `fx/fy = 1.7, cy = -548`) over a clean physical fit.
fn is_sane_fit(
    fit: &eidos_calibration::CameraCalibrationFit,
    bounds: (f64, f64, f64, f64),
) -> bool {
    if !is_valid_fit(fit) {
        return false;
    }
    let i = fit.calibration.intrinsics;
    let aspect = i.fx / i.fy;
    if !(0.75..=1.33).contains(&aspect) {
        return false;
    }
    let (min_u, max_u, min_v, max_v) = bounds;
    if min_u.is_finite() && max_u > min_u && min_v.is_finite() && max_v > min_v {
        let span_u = (max_u - min_u).max(100.0);
        let span_v = (max_v - min_v).max(100.0);
        if i.cx < min_u - 0.25 * span_u || i.cx > max_u + 0.25 * span_u {
            return false;
        }
        if i.cy < min_v - 0.25 * span_v || i.cy > max_v + 0.25 * span_v {
            return false;
        }
    }
    true
}

fn is_better_fit(
    candidate: &eidos_calibration::CameraCalibrationFit,
    current: &eidos_calibration::CameraCalibrationFit,
    bounds: (f64, f64, f64, f64),
) -> bool {
    if !is_valid_fit(candidate) {
        return false;
    }
    let cand_sane = is_sane_fit(candidate, bounds);
    let curr_sane = is_sane_fit(current, bounds);
    if cand_sane != curr_sane {
        if cand_sane {
            return true;
        }
        return current.rms > 25.0 && candidate.rms < current.rms;
    }
    if candidate.converged && !current.converged && candidate.rms < current.rms + 1.5 {
        return true;
    }
    if !candidate.converged && current.converged && candidate.rms >= current.rms * 0.5 {
        return false;
    }
    candidate.rms < current.rms
}

fn corner_errors_for_active(
    views: &[View],
    object_points: &[Vec<[f64; 3]>],
    active: &[usize],
    fit: &eidos_calibration::CameraCalibrationFit,
) -> Vec<Vec<Option<f64>>> {
    let mut out = Vec::with_capacity(active.len());
    for (pos, &orig_idx) in active.iter().enumerate() {
        let orig_view = &views[orig_idx];
        let orig_obj = &object_points[orig_idx];
        let Some(&pose) = fit.poses.get(pos) else {
            out.push(vec![None; orig_view.corners.len()]);
            continue;
        };
        let se3 = pose_to_se3(pose.rotation, pose.translation);
        let mut errs = Vec::with_capacity(orig_view.corners.len());
        for (&obj, &pixel) in orig_obj.iter().zip(&orig_view.corners) {
            let cam_pt = transform_point(
                &se3,
                Point3 {
                    x: obj[0],
                    y: obj[1],
                    z: obj[2],
                },
            );
            let err = project_camera_point(cam_pt, fit.calibration).and_then(|proj| {
                let d = ((pixel.u - proj.u).powi(2) + (pixel.v - proj.v).powi(2)).sqrt();
                d.is_finite().then_some(d)
            });
            errs.push(err);
        }
        out.push(errs);
    }
    out
}

fn build_filtered_subset(
    views: &[View],
    object_points: &[Vec<[f64; 3]>],
    active: &[usize],
    active_errors: &[Vec<Option<f64>>],
    thresh_px: f64,
) -> (Vec<usize>, Vec<(usize, Vec<bool>)>, Vec<CalibrationView>) {
    let mut next_active = Vec::with_capacity(active.len());
    let mut next_selection = Vec::with_capacity(active.len());
    let mut sub_views = Vec::with_capacity(active.len());

    for (pos, &orig_idx) in active.iter().enumerate() {
        let orig_view = &views[orig_idx];
        let orig_obj = &object_points[orig_idx];
        let errs = &active_errors[pos];
        let mut mask = vec![false; orig_view.corners.len()];
        let mut kept_pairs = Vec::with_capacity(orig_view.corners.len());

        for (c_idx, ((&obj, &pixel), &err)) in orig_obj
            .iter()
            .zip(&orig_view.corners)
            .zip(errs)
            .enumerate()
        {
            if let Some(d) = err
                && d <= thresh_px
            {
                mask[c_idx] = true;
                kept_pairs.push(CalibrationPointPair {
                    object: Point2 {
                        x: obj[0],
                        y: obj[1],
                    },
                    image: Point2 {
                        x: pixel.u,
                        y: pixel.v,
                    },
                });
            }
        }

        let min_view_corners = MIN_CHARUCO_CORNERS.min(orig_view.corners.len()).max(4);
        if kept_pairs.len() >= min_view_corners {
            next_active.push(orig_idx);
            next_selection.push((orig_idx, mask));
            sub_views.push(CalibrationView::new(kept_pairs));
        }
    }

    (next_active, next_selection, sub_views)
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    })
}

/// Solve the camera from the views of `board` (corner ids map to board points).
///
/// If the initial fit has high reprojection error (`> 2.0 px`) and enough views are present, runs
/// iterative outlier-corner trimming (`15 -> 6 -> 3.5 px`, dropping views with too few remaining
/// inliers) so stray corners cannot drag fisheye/pinhole intrinsics into a bogus local minimum.
/// Returned per-view arrays (`view_rms`, `poses`, `object_points`, `reprojection_errors`) always
/// stay 1:1 with the input `views`.
pub fn solve(board: &Board, lens: LensModel, views: &[View]) -> Result<Solve, String> {
    let mut calibration_views = Vec::with_capacity(views.len());
    let mut object_points = Vec::with_capacity(views.len());
    for (index, view) in views.iter().enumerate() {
        if view.ids.len() != view.corners.len() {
            return Err(format!(
                "view {index}: {} ids for {} corners",
                view.ids.len(),
                view.corners.len()
            ));
        }
        let mut points = Vec::with_capacity(view.ids.len());
        let mut view_obj = Vec::with_capacity(view.ids.len());
        for (&id, &pixel) in view.ids.iter().zip(&view.corners) {
            let object = board
                .object_point(id)
                .ok_or_else(|| format!("view {index}: corner id {id} is not on the board"))?;
            view_obj.push([object.x, object.y, 0.0]);
            points.push(CalibrationPointPair {
                object,
                image: Point2 {
                    x: pixel.u,
                    y: pixel.v,
                },
            });
        }
        object_points.push(view_obj);
        calibration_views.push(CalibrationView::new(points));
    }
    let cfg = CameraCalibrationConfig {
        lens_model: lens,
        ..CameraCalibrationConfig::default()
    };
    let mut best_fit = calibrate_camera(&calibration_views, cfg)
        .map_err(|e| format!("calibration failed: {e:?}"))?;
    let mut best_active: Vec<usize> = (0..views.len()).collect();
    let mut latest_poses = best_fit.poses.clone();

    let bounds = observed_bounds(views);
    let needs_trim = views.len() >= OUTLIER_TRIM_MIN_INPUT_VIEWS
        && (!best_fit.rms.is_finite()
            || best_fit.rms > OUTLIER_TRIM_TRIGGER_RMS_PX
            || !best_fit.converged
            || !is_sane_fit(&best_fit, bounds));

    if needs_trim {
        let mut prev_selection: Vec<(usize, Vec<bool>)> = (0..views.len())
            .map(|v| (v, vec![true; views[v].corners.len()]))
            .collect();

        // Stage 1: If gross outliers dragged the initial solve off-track (high RMS, non-converged,
        // or unphysical intrinsics), peel off the worst-RMS views and tail corners adaptively so
        // the solver snaps into the true physical basin before fixed-threshold trimming.
        for _ in 0..4 {
            if is_sane_fit(&best_fit, bounds)
                && best_fit.converged
                && best_fit.rms <= OUTLIER_TRIM_TRIGGER_RMS_PX
            {
                break;
            }
            let needs_view_rescue = !is_sane_fit(&best_fit, bounds)
                || !best_fit.converged
                || best_fit.rms > 5.0;
            if !needs_view_rescue {
                break;
            }
            let active_errors =
                corner_errors_for_active(views, &object_points, &best_active, &best_fit);
            let mut all_errs: Vec<f64> = active_errors
                .iter()
                .flat_map(|v| v.iter().copied().flatten())
                .collect();
            let Some(med_err) = median_f64(&mut all_errs) else {
                break;
            };
            let mut order: Vec<usize> = (0..best_active.len()).collect();
            order.sort_by(|&a, &b| {
                let ra = best_fit.view_rms.get(a).copied().unwrap_or(f64::INFINITY);
                let rb = best_fit.view_rms.get(b).copied().unwrap_or(f64::INFINITY);
                ra.total_cmp(&rb)
            });
            let target_views = ((best_active.len() * 3) / 4)
                .max(OUTLIER_TRIM_MIN_SURVIVING_VIEWS)
                .min(
                    best_active
                        .len()
                        .saturating_sub(1)
                        .max(OUTLIER_TRIM_MIN_SURVIVING_VIEWS),
                );
            let kept_positions: Vec<usize> = order.into_iter().take(target_views).collect();
            let subset_active: Vec<usize> = kept_positions.iter().map(|&p| best_active[p]).collect();
            let subset_errors: Vec<Vec<Option<f64>>> =
                kept_positions.iter().map(|&p| active_errors[p].clone()).collect();
            let adaptive_thresh = (2.5 * med_err).max(OUTLIER_TRIM_THRESHOLDS_PX[0]);
            let (next_active, next_selection, sub_views) = build_filtered_subset(
                views,
                &object_points,
                &subset_active,
                &subset_errors,
                adaptive_thresh,
            );
            if next_active.len() < OUTLIER_TRIM_MIN_SURVIVING_VIEWS
                || next_selection == prev_selection
            {
                break;
            }
            match calibrate_camera(&sub_views, cfg) {
                Ok(next_fit) if is_better_fit(&next_fit, &best_fit, bounds) => {
                    for (pos, &orig_idx) in next_active.iter().enumerate() {
                        if let Some(&pose) = next_fit.poses.get(pos) {
                            latest_poses[orig_idx] = pose;
                        }
                    }
                    best_fit = next_fit;
                    best_active = next_active;
                    prev_selection = next_selection;
                }
                _ => break,
            }
        }

        // Stage 2: Tightening fixed-pixel outlier trimming (15 -> 6 -> 3.5 px).
        for &thresh_px in &OUTLIER_TRIM_THRESHOLDS_PX {
            let active_errors =
                corner_errors_for_active(views, &object_points, &best_active, &best_fit);
            let (mut next_active, mut next_selection, mut sub_views) = build_filtered_subset(
                views,
                &object_points,
                &best_active,
                &active_errors,
                thresh_px,
            );
            if next_active.len() < OUTLIER_TRIM_MIN_SURVIVING_VIEWS {
                let mut all_errs: Vec<f64> = active_errors
                    .iter()
                    .flat_map(|v| v.iter().copied().flatten())
                    .collect();
                if let Some(med_err) = median_f64(&mut all_errs) {
                    let adaptive_thresh = (2.0 * med_err).max(thresh_px);
                    if adaptive_thresh > thresh_px {
                        (next_active, next_selection, sub_views) = build_filtered_subset(
                            views,
                            &object_points,
                            &best_active,
                            &active_errors,
                            adaptive_thresh,
                        );
                    }
                }
            }

            if next_active.len() < OUTLIER_TRIM_MIN_SURVIVING_VIEWS {
                break;
            }
            if next_selection == prev_selection {
                continue;
            }

            match calibrate_camera(&sub_views, cfg) {
                Ok(next_fit)
                    if is_valid_fit(&next_fit)
                        && (!is_sane_fit(&best_fit, bounds) || is_sane_fit(&next_fit, bounds)) =>
                {
                    for (pos, &orig_idx) in next_active.iter().enumerate() {
                        if let Some(&pose) = next_fit.poses.get(pos) {
                            latest_poses[orig_idx] = pose;
                        }
                    }
                    best_fit = next_fit;
                    best_active = next_active;
                    prev_selection = next_selection;
                }
                _ => break,
            }
        }
    }

    let mut active_pos = vec![None; views.len()];
    for (pos, &orig_idx) in best_active.iter().enumerate() {
        active_pos[orig_idx] = Some(pos);
    }

    let mut poses = Vec::with_capacity(views.len());
    let mut reprojection_errors = Vec::with_capacity(views.len());
    let mut view_rms = Vec::with_capacity(views.len());
    for (view_idx, (view, obj_pts)) in views.iter().zip(&object_points).enumerate() {
        let pose = latest_poses
            .get(view_idx)
            .copied()
            .ok_or_else(|| format!("calibration returned no pose for view {view_idx}"))?;
        poses.push([
            pose.rotation.x,
            pose.rotation.y,
            pose.rotation.z,
            pose.translation.x,
            pose.translation.y,
            pose.translation.z,
        ]);
        let se3 = pose_to_se3(pose.rotation, pose.translation);
        let mut view_errs = Vec::with_capacity(view.corners.len());
        let mut sum_sq = 0.0;
        for (&obj, &pixel) in obj_pts.iter().zip(&view.corners) {
            let cam_pt = transform_point(
                &se3,
                Point3 {
                    x: obj[0],
                    y: obj[1],
                    z: obj[2],
                },
            );
            let err = match project_camera_point(cam_pt, best_fit.calibration) {
                Some(proj) if proj.u.is_finite() && proj.v.is_finite() => {
                    [pixel.u - proj.u, pixel.v - proj.v]
                }
                _ => [0.0, 0.0],
            };
            sum_sq += err[0] * err[0] + err[1] * err[1];
            view_errs.push(err);
        }
        let v_rms = match active_pos[view_idx].and_then(|pos| best_fit.view_rms.get(pos).copied()) {
            Some(rms) => rms,
            None if !view_errs.is_empty() => (sum_sq / view_errs.len() as f64).sqrt(),
            None => 0.0,
        };
        view_rms.push(v_rms);
        reprojection_errors.push(view_errs);
    }

    let d = best_fit.calibration.distortion;
    let distortion = match lens {
        LensModel::Pinhole => vec![d.k1, d.k2, d.p1, d.p2, d.k3],
        LensModel::Fisheye => vec![d.k1, d.k2, d.k3, d.k4],
    };
    let i = best_fit.calibration.intrinsics;
    Ok(Solve {
        fx: i.fx,
        fy: i.fy,
        cx: i.cx,
        cy: i.cy,
        skew: i.skew,
        distortion,
        view_rms,
        rms: best_fit.rms,
        converged: best_fit.converged,
        poses,
        object_points,
        reprojection_errors,
    })
}

#[cfg(test)]
#[path = "calibrate_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "calibrate_preview_tests.rs"]
mod preview_tests;
