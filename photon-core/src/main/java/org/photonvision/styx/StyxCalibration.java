/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
package org.photonvision.styx;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import org.apache.commons.io.FileUtils;
import org.opencv.core.Point;
import org.opencv.core.Point3;
import org.opencv.core.Size;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.calibration.BoardObservation;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.calibration.CameraLensModel;
import org.photonvision.vision.calibration.JsonMatOfDouble;
import org.photonvision.vision.pipeline.UICalibrationData;
import org.wpilib.math.geometry.Pose3d;
import org.wpilib.math.geometry.Rotation3d;
import org.wpilib.math.geometry.Translation3d;
import org.wpilib.math.linalg.VecBuilder;

/**
 * Board calibration on the Styx backend, without OpenCV Mats. The board is found in the camera
 * session ({@link StyxJNI#setBoardPreview}, {@link StyxJNI#requestBoard}, the result rides in
 * {@link StyxResult#board()}) and the camera is solved by Eidos ({@link StyxJNI#calibrate},
 * photon-styx/src/calibrate.rs). PhotonVision's calibration UI, its snapshot flow and the saved
 * coefficients are unchanged.
 */
public final class StyxCalibration {
    private static final Logger logger = new Logger(StyxCalibration.class, LogGroup.General);

    private StyxCalibration() {}

    /**
     * One snapshot: corner ids (chessboard or ChArUco), their pixels (u and v per corner), and an
     * optional full-resolution JPEG captured on the same frame.
     */
    public record View(int[] ids, double[] corners, byte[] snapshotJpeg) {
        public View(int[] ids, double[] corners) {
            this(ids, corners, null);
        }

        public static View of(StyxResult.Board board) {
            return new View(board.ids(), board.corners(), null);
        }

        public static View of(StyxResult.Board board, byte[] snapshotJpeg) {
            return new View(
                    board.ids(),
                    board.corners(),
                    snapshotJpeg != null && snapshotJpeg.length > 0 ? snapshotJpeg : null);
        }
    }

    /**
     * The solved camera. {@code distortion} is in OpenCV's order: k1 k2 p1 p2 k3 (pinhole) or k1 k2
     * k3 k4 (fisheye). {@code viewRms} and {@code poses} ({@code [rx, ry, rz, tx, ty, tz]}) are per
     * snapshot in input order; {@code objectPoints} ({@code [x, y, z]} m) and {@code
     * reprojectionErrors} ({@code [du, dv]} px) are per snapshot and corner in input order.
     */
    public record Solved(
            double fx,
            double fy,
            double cx,
            double cy,
            double skew,
            double rms,
            double[] distortion,
            double[] viewRms,
            boolean converged,
            double[][] poses,
            double[][][] objectPoints,
            double[][][] reprojectionErrors) {}

    /**
     * The board description photon-styx/src/calibrate.rs reads. {@code squaresX} and {@code squaresY}
     * are PhotonVision's board width and height in squares; the lengths are metres.
     */
    public static String boardJson(
            UICalibrationData.BoardType type,
            int squaresX,
            int squaresY,
            double squareMeters,
            double markerMeters,
            UICalibrationData.TagFamily dictionary,
            boolean legacy) {
        requireFinite("square size", squareMeters);
        StringBuilder sb = new StringBuilder(128);
        sb.append("{\"kind\":\"")
                .append(type == UICalibrationData.BoardType.CHARUCOBOARD ? "charuco" : "chessboard")
                .append("\",\"squaresX\":")
                .append(squaresX)
                .append(",\"squaresY\":")
                .append(squaresY)
                .append(",\"squareM\":")
                .append(squareMeters);
        if (type == UICalibrationData.BoardType.CHARUCOBOARD) {
            requireFinite("marker size", markerMeters);
            sb.append(",\"markerM\":").append(markerMeters);
            sb.append(",\"dictionary\":\"").append(dictionaryName(dictionary)).append('"');
            sb.append(",\"legacy\":").append(legacy);
        }
        return sb.append('}').toString();
    }

    /** PhotonVision's dictionary name, as photon-styx/src/calibrate.rs maps it: {@code 4x4_1000}. */
    static String dictionaryName(UICalibrationData.TagFamily dictionary) {
        return dictionary.name().substring("Dict_".length()).toLowerCase(Locale.ROOT);
    }

    /** The lens model name photon-styx/src/calibrate.rs solves: pinhole or fisheye only. */
    public static String lensName(CameraLensModel lens) {
        if (lens == null) return "pinhole";
        return switch (lens) {
            case LENSMODEL_OPENCV -> "pinhole";
            case LENSMODEL_OPENCV_FISHEYE -> "fisheye";
            default ->
                    throw new IllegalArgumentException(
                            "Lens model "
                                    + lens
                                    + " is not supported on the Styx backend (use the OpenCV or the"
                                    + " OpenCV fisheye model)");
        };
    }

    /** Solves the camera over {@code views} (at least three, with at least four corners each). */
    public static Solved solve(String boardJson, CameraLensModel lens, List<View> views) {
        int[] sizes = new int[views.size()];
        int total = 0;
        for (int i = 0; i < sizes.length; i++) {
            sizes[i] = views.get(i).ids().length;
            total += sizes[i];
        }
        int[] ids = new int[total];
        double[] corners = new double[2 * total];
        int at = 0;
        for (View view : views) {
            System.arraycopy(view.ids(), 0, ids, at, view.ids().length);
            System.arraycopy(view.corners(), 0, corners, 2 * at, view.corners().length);
            at += view.ids().length;
        }
        double[] out = StyxJNI.calibrate(boardJson, lensName(lens), sizes, ids, corners);
        int distortionCount = (int) out[6];
        int viewCount = views.size();
        int cursor = 8;
        double[] distortion = Arrays.copyOfRange(out, cursor, cursor + distortionCount);
        cursor += distortionCount;
        double[] viewRms = Arrays.copyOfRange(out, cursor, cursor + viewCount);
        cursor += viewCount;

        double[][] poses = new double[viewCount][6];
        for (int v = 0; v < viewCount; v++) {
            System.arraycopy(out, cursor, poses[v], 0, 6);
            cursor += 6;
        }

        double[][][] objectPoints = new double[viewCount][][];
        for (int v = 0; v < viewCount; v++) {
            int n = sizes[v];
            objectPoints[v] = new double[n][3];
            for (int c = 0; c < n; c++) {
                objectPoints[v][c][0] = out[cursor++];
                objectPoints[v][c][1] = out[cursor++];
                objectPoints[v][c][2] = out[cursor++];
            }
        }

        double[][][] reprojectionErrors = new double[viewCount][][];
        for (int v = 0; v < viewCount; v++) {
            int n = sizes[v];
            reprojectionErrors[v] = new double[n][2];
            for (int c = 0; c < n; c++) {
                reprojectionErrors[v][c][0] = out[cursor++];
                reprojectionErrors[v][c][1] = out[cursor++];
            }
        }

        return new Solved(
                out[0],
                out[1],
                out[2],
                out[3],
                out[4],
                out[5],
                distortion,
                viewRms,
                out[7] != 0,
                poses,
                objectPoints,
                reprojectionErrors);
    }

    /**
     * Converts an OpenCV Rodrigues rotation + translation vector {@code [rx, ry, rz, tx, ty, tz]}
     * into a WPILib {@link Pose3d}, matching {@link
     * org.photonvision.common.util.math.MathUtils#opencvRTtoPose3d}.
     */
    static Pose3d poseFromOpenCvRt(double[] rt) {
        double rx = rt[0];
        double ry = rt[1];
        double rz = rt[2];
        double angle = Math.sqrt(rx * rx + ry * ry + rz * rz);
        Rotation3d rotation =
                angle < 1e-12 ? new Rotation3d() : new Rotation3d(VecBuilder.fill(rx, ry, rz), angle);
        Translation3d translation = new Translation3d(rt[3], rt[4], rt[5]);
        return new Pose3d(translation, rotation);
    }

    /**
     * PhotonVision's coefficients for a solve, without saving snapshot images to disk. See {@link
     * #toCoefficients(Solved, List, Size, CameraLensModel, int, int, double, Path)}.
     */
    public static CameraCalibrationCoefficients toCoefficients(
            Solved solved,
            List<View> views,
            Size resolution,
            CameraLensModel lens,
            int squaresX,
            int squaresY,
            double squareMeters) {
        return toCoefficients(solved, views, resolution, lens, squaresX, squaresY, squareMeters, null);
    }

    /**
     * PhotonVision's coefficients for a solve, as the OpenCV/mrcal path builds them: populates
     * per-view 3D object points, per-corner reprojection errors, solved camera-to-board poses,
     * optional snapshot JPEGs under {@code imageSavePath}, interior-corner {@code calobjectSize}
     * ({@code (squaresX - 1, squaresY - 1)}), and {@code optimizationInputs} for uncertainty plots.
     */
    public static CameraCalibrationCoefficients toCoefficients(
            Solved solved,
            List<View> views,
            Size resolution,
            CameraLensModel lens,
            int squaresX,
            int squaresY,
            double squareMeters,
            Path imageSavePath) {
        JsonMatOfDouble intrinsics =
                new JsonMatOfDouble(
                        3,
                        3,
                        new double[] {
                            solved.fx(), solved.skew(), solved.cx(), 0, solved.fy(), solved.cy(), 0, 0, 1
                        });
        JsonMatOfDouble distortion =
                new JsonMatOfDouble(1, solved.distortion().length, solved.distortion());

        if (imageSavePath != null) {
            try {
                Files.createDirectories(imageSavePath);
                FileUtils.cleanDirectory(imageSavePath.toFile());
            } catch (Exception e) {
                logger.error("Failed to prepare calibration image directory " + imageSavePath, e);
            }
        }

        List<BoardObservation> observations = new ArrayList<>(views.size());
        List<Pose3d> rtCamRef = new ArrayList<>(views.size());
        for (int v = 0; v < views.size(); v++) {
            View view = views.get(v);
            int n = view.ids().length;

            List<Point> image = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                image.add(new Point(view.corners()[2 * i], view.corners()[2 * i + 1]));
            }

            List<Point3> objectPts = new ArrayList<>(n);
            if (solved.objectPoints() != null && v < solved.objectPoints().length) {
                for (double[] pt : solved.objectPoints()[v]) {
                    objectPts.add(new Point3(pt[0], pt[1], pt[2]));
                }
            }

            List<Point> reprojErrs = new ArrayList<>(n);
            if (solved.reprojectionErrors() != null && v < solved.reprojectionErrors().length) {
                for (double[] err : solved.reprojectionErrors()[v]) {
                    reprojErrs.add(new Point(err[0], err[1]));
                }
            }

            Pose3d camToBoard =
                    solved.poses() != null && v < solved.poses().length
                            ? poseFromOpenCvRt(solved.poses()[v])
                            : null;
            if (camToBoard != null) {
                rtCamRef.add(camToBoard);
            }

            boolean[] used = new boolean[n];
            // Mark gross outlier corners rejected by iterative trimming as unused so UI mean error,
            // outlier counts, annotated previews, and mrcal uncertainty plots exclude them.
            boolean markOutliers = solved.rms() < 2.0 && reprojErrs.size() == n;
            for (int i = 0; i < n; i++) {
                if (markOutliers) {
                    Point err = reprojErrs.get(i);
                    used[i] = Math.hypot(err.x, err.y) <= 5.0;
                } else {
                    used[i] = true;
                }
            }

            String snapshotName = "img" + v + ".jpg";
            Path imagePath = null;
            if (imageSavePath != null && view.snapshotJpeg() != null && view.snapshotJpeg().length > 0) {
                Path target = imageSavePath.resolve(snapshotName);
                try {
                    Files.write(target, view.snapshotJpeg());
                    imagePath = target;
                } catch (IOException e) {
                    logger.error("Failed to write calibration snapshot " + target, e);
                }
            }

            observations.add(
                    new BoardObservation(
                            objectPts,
                            image,
                            reprojErrs,
                            camToBoard,
                            view.ids(),
                            used,
                            snapshotName,
                            imagePath));
        }

        CameraCalibrationCoefficients.OptimizationInputs optInputs =
                rtCamRef.size() == views.size() && !rtCamRef.isEmpty()
                        ? new CameraCalibrationCoefficients.OptimizationInputs(rtCamRef)
                        : null;

        // PhotonVision stores interior corner counts in calobjectSize (matching Calibrate3dPipe and
        // CameraCalibrationCoefficients.estimateUncertainty()).
        Size calobjectSize = new Size(Math.max(1, squaresX - 1), Math.max(1, squaresY - 1));

        return new CameraCalibrationCoefficients(
                resolution,
                intrinsics,
                distortion,
                new double[0],
                observations,
                calobjectSize,
                squareMeters,
                lens == null ? CameraLensModel.LENSMODEL_OPENCV : lens,
                optInputs);
    }

    private static void requireFinite(String name, double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("The " + name + " must be a finite length, got " + value);
        }
    }
}
