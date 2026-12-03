//! Calibration boards on the Styx backend: chessboard and ChArUco detection in a Styx frame, and
//! the camera solve over the accumulated views. PhotonVision's calibration flow keeps its UI, its
//! snapshot flow and its saved coefficients; these functions replace OpenCV's
//! `findChessboardCorners`, `CharucoDetector` and `calibrateCameraExtended` with Eidos's
//! `calibration_target` detectors and `calibrate_camera` (Zhang's initialisation and bundle
//! adjustment, pinhole or fisheye).

use eidos_aruco::ArucoDictionaryKind;
use eidos_calibration::{
    CalibrationPointPair, CalibrationView, CameraCalibrationConfig, LensModel, PixelCoordinate,
    Point2, Point3, Se3Transform, calibrate_camera, project_camera_point, rodrigues_to_matrix,
    transform_point,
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

/// Solve the camera from the views of `board` (corner ids map to board points).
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
    let fit = calibrate_camera(
        &calibration_views,
        CameraCalibrationConfig {
            lens_model: lens,
            ..CameraCalibrationConfig::default()
        },
    )
    .map_err(|e| format!("calibration failed: {e:?}"))?;

    let mut poses = Vec::with_capacity(fit.poses.len());
    let mut reprojection_errors = Vec::with_capacity(views.len());
    for (view_idx, (view, obj_pts)) in views.iter().zip(&object_points).enumerate() {
        let pose = fit
            .poses
            .get(view_idx)
            .ok_or_else(|| format!("calibration returned no pose for view {view_idx}"))?;
        poses.push([
            pose.rotation.x,
            pose.rotation.y,
            pose.rotation.z,
            pose.translation.x,
            pose.translation.y,
            pose.translation.z,
        ]);
        let se3 = Se3Transform {
            rotation: rodrigues_to_matrix(pose.rotation),
            translation: pose.translation,
        };
        let mut view_errs = Vec::with_capacity(view.corners.len());
        for (&obj, &pixel) in obj_pts.iter().zip(&view.corners) {
            let cam_pt = transform_point(
                &se3,
                Point3 {
                    x: obj[0],
                    y: obj[1],
                    z: obj[2],
                },
            );
            let err = match project_camera_point(cam_pt, fit.calibration) {
                Some(proj) if proj.u.is_finite() && proj.v.is_finite() => {
                    [pixel.u - proj.u, pixel.v - proj.v]
                }
                _ => [0.0, 0.0],
            };
            view_errs.push(err);
        }
        reprojection_errors.push(view_errs);
    }

    let d = fit.calibration.distortion;
    let distortion = match lens {
        LensModel::Pinhole => vec![d.k1, d.k2, d.p1, d.p2, d.k3],
        LensModel::Fisheye => vec![d.k1, d.k2, d.k3, d.k4],
    };
    let i = fit.calibration.intrinsics;
    Ok(Solve {
        fx: i.fx,
        fy: i.fy,
        cx: i.cx,
        cy: i.cy,
        skew: i.skew,
        distortion,
        view_rms: fit.view_rms,
        rms: fit.rms,
        converged: fit.converged,
        poses,
        object_points,
        reprojection_errors,
    })
}

#[cfg(test)]
#[path = "calibrate_tests.rs"]
mod tests;
