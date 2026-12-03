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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.opencv.core.Point3;
import org.opencv.core.Size;
import org.photonvision.common.LoadJNI;
import org.photonvision.jni.CombinedRuntimeLoader;
import org.photonvision.jni.LibraryLoader;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.calibration.CameraLensModel;
import org.photonvision.vision.pipeline.UICalibrationData;

class StyxCalibrationTest {
    private static void loadWpiAndMrCal() throws IOException {
        assertTrue(LibraryLoader.loadWpiLibraries());
        CombinedRuntimeLoader.loadLibraries(LoadJNI.class, "mrcal_jni");
    }

    private static String resolveStyxLibPath() {
        String prop = System.getProperty("photonvision.styx.library");
        if (prop != null && !prop.isBlank()) {
            return prop;
        }
        String env = System.getenv("PHOTONVISION_STYX_LIBRARY");
        if (env != null && !env.isBlank()) {
            System.setProperty("photonvision.styx.library", env);
            return env;
        }
        return null;
    }
    @Test
    void chessboardJsonCarriesSquaresAndSquareSize() {
        assertEquals(
                "{\"kind\":\"chessboard\",\"squaresX\":9,\"squaresY\":7,\"squareM\":0.0254}",
                StyxCalibration.boardJson(
                        UICalibrationData.BoardType.CHESSBOARD,
                        9,
                        7,
                        0.0254,
                        0.0,
                        UICalibrationData.TagFamily.Dict_4X4_1000,
                        false));
    }

    @Test
    void charucoJsonCarriesMarkersDictionaryAndPattern() {
        assertEquals(
                "{\"kind\":\"charuco\",\"squaresX\":6,\"squaresY\":5,\"squareM\":0.04,"
                        + "\"markerM\":0.03,\"dictionary\":\"5x5_1000\",\"legacy\":true}",
                StyxCalibration.boardJson(
                        UICalibrationData.BoardType.CHARUCOBOARD,
                        6,
                        5,
                        0.04,
                        0.03,
                        UICalibrationData.TagFamily.Dict_5X5_1000,
                        true));
    }

    @Test
    void lensModelsMapToTheSolvedModelsOnly() {
        assertEquals("pinhole", StyxCalibration.lensName(CameraLensModel.LENSMODEL_OPENCV));
        assertEquals("fisheye", StyxCalibration.lensName(CameraLensModel.LENSMODEL_OPENCV_FISHEYE));
        assertThrows(
                IllegalArgumentException.class,
                () -> StyxCalibration.lensName(CameraLensModel.LENSMODEL_SPLINED_STERIOGRAPHIC));
    }

    @Test
    void nonFiniteLengthsAreRefused() {
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        StyxCalibration.boardJson(
                                UICalibrationData.BoardType.CHESSBOARD,
                                9,
                                7,
                                Double.NaN,
                                0.0,
                                UICalibrationData.TagFamily.Dict_4X4_1000,
                                false));
    }

    @Test
    void toCoefficientsPopulatesObservationsMeanErrorsSnapshotsAndOptimizationInputs(
            @TempDir Path tempDir) throws IOException {
        loadWpiAndMrCal();

        int squaresX = 8;
        int squaresY = 8;
        int innerCols = squaresX - 1;
        int innerRows = squaresY - 1;
        double sq = 0.025;
        int n = innerCols * innerRows;

        // Build 6 synthetic views with small deterministic reprojection residuals.
        double[][] poses =
                new double[][] {
                    {0.10, -0.15, 0.02, -0.08, -0.07, 0.55},
                    {-0.18, 0.12, -0.05, -0.05, -0.09, 0.62},
                    {0.22, 0.20, 0.12, -0.10, -0.06, 0.50},
                    {-0.20, -0.18, -0.10, -0.06, -0.08, 0.58},
                    {0.05, 0.25, -0.08, -0.11, -0.07, 0.65},
                    {-0.12, -0.22, 0.15, -0.07, -0.05, 0.52},
                };

        double fx = 600.0;
        double fy = 600.0;
        double cx = 640.0;
        double cy = 400.0;

        List<StyxCalibration.View> views = new ArrayList<>();
        double[][][] objectPoints = new double[poses.length][n][3];
        double[][][] reprojectionErrors = new double[poses.length][n][2];
        double[] viewRms = new double[poses.length];
        byte[] fakeJpeg = new byte[] {(byte) 0xFF, (byte) 0xD8, 0x00, 0x01, (byte) 0xFF, (byte) 0xD9};

        for (int v = 0; v < poses.length; v++) {
            int[] ids = new int[n];
            double[] corners = new double[2 * n];
            var pose3d = StyxCalibration.poseFromOpenCvRt(poses[v]);
            double sumSq = 0.0;
            for (int r = 0; r < innerRows; r++) {
                for (int c = 0; c < innerCols; c++) {
                    int idx = r * innerCols + c;
                    ids[idx] = idx;
                    double ox = c * sq;
                    double oy = r * sq;
                    objectPoints[v][idx] = new double[] {ox, oy, 0.0};
                    var camPt =
                            new org.wpilib.math.geometry.Translation3d(ox, oy, 0.0)
                                    .rotateBy(pose3d.getRotation())
                                    .plus(pose3d.getTranslation());
                    double u = fx * (camPt.getX() / camPt.getZ()) + cx;
                    double vPx = fy * (camPt.getY() / camPt.getZ()) + cy;
                    double du = ((v * 13 + idx * 7) % 5 - 2) * 0.12;
                    double dv = ((v * 11 + idx * 5) % 5 - 2) * 0.10;
                    corners[2 * idx] = u + du;
                    corners[2 * idx + 1] = vPx + dv;
                    reprojectionErrors[v][idx] = new double[] {du, dv};
                    sumSq += du * du + dv * dv;
                }
            }
            viewRms[v] = Math.sqrt(sumSq / n);
            views.add(new StyxCalibration.View(ids, corners, fakeJpeg));
        }

        var solved =
                new StyxCalibration.Solved(
                        fx,
                        fy,
                        cx,
                        cy,
                        0.0,
                        0.2,
                        new double[] {0.0, 0.0, 0.0, 0.0, 0.0},
                        viewRms,
                        true,
                        poses,
                        objectPoints,
                        reprojectionErrors);

        CameraCalibrationCoefficients coeffs =
                StyxCalibration.toCoefficients(
                        solved,
                        views,
                        new Size(1280, 800),
                        CameraLensModel.LENSMODEL_OPENCV,
                        squaresX,
                        squaresY,
                        sq,
                        tempDir);

        // calobjectSize stores interior intersections (7x7 for an 8x8 square board).
        assertEquals(new Size(7, 7), coeffs.calobjectSize);
        assertEquals(poses.length, coeffs.observations.size());
        assertNotNull(coeffs.optimizationInputs);
        assertEquals(poses.length, coeffs.optimizationInputs.rt_cam_ref().size());

        var ui = coeffs.cloneWithoutObservations();
        assertEquals(poses.length, ui.meanErrors.size());
        for (int v = 0; v < poses.length; v++) {
            var obs = coeffs.observations.get(v);
            assertEquals(n, obs.locationInObjectSpace.size());
            assertEquals(n, obs.locationInImageSpace.size());
            assertEquals(n, obs.reprojectionErrors.size());
            assertNotNull(obs.optimisedCameraToObject);
            assertEquals("img" + v + ".jpg", obs.snapshotName);
            assertNotNull(obs.snapshotDataLocation);
            assertTrue(Files.isRegularFile(obs.snapshotDataLocation));
            assertTrue(ui.meanErrors.get(v) > 0.05, "expected non-zero meanError for view " + v);
        }

        List<Point3> uncertainty = coeffs.estimateUncertainty();
        assertNotNull(uncertainty);
        assertFalse(uncertainty.isEmpty(), "estimateUncertainty() should return grid points");
        assertTrue(
                uncertainty.stream().allMatch(p -> Double.isFinite(p.z) && p.z >= 0.0),
                "all uncertainty values should be finite and non-negative");
    }

    @Test
    void nativeSolvePopulatesObservationsAndUncertaintyWhenStyxLibraryPresent() throws IOException {
        String styxLib = resolveStyxLibPath();
        Assumptions.assumeTrue(
                styxLib != null && !styxLib.isBlank() && Files.isRegularFile(Path.of(styxLib)),
                "Set PHOTONVISION_STYX_LIBRARY=/path/to/libphotonstyx.so to run native Styx solve test");

        loadWpiAndMrCal();
        StyxJNI.load();

        int squaresX = 8;
        int squaresY = 8;
        int innerCols = squaresX - 1;
        int innerRows = squaresY - 1;
        double sq = 0.025;
        int n = innerCols * innerRows;

        double[][] poses =
                new double[][] {
                    {0.15, -0.20, 0.04, -0.08, -0.07, 0.50},
                    {-0.22, 0.16, -0.06, -0.06, -0.09, 0.58},
                    {0.28, 0.22, 0.14, -0.10, -0.06, 0.46},
                    {-0.24, -0.20, -0.12, -0.05, -0.08, 0.54},
                    {0.08, 0.30, -0.10, -0.11, -0.07, 0.62},
                    {-0.14, -0.28, 0.18, -0.07, -0.05, 0.48},
                    {0.32, -0.12, -0.16, -0.04, -0.10, 0.56},
                };

        double fx = 580.0;
        double fy = 582.0;
        double cx = 635.0;
        double cy = 395.0;

        List<StyxCalibration.View> views = new ArrayList<>();
        for (int v = 0; v < poses.length; v++) {
            int[] ids = new int[n];
            double[] corners = new double[2 * n];
            var pose3d = StyxCalibration.poseFromOpenCvRt(poses[v]);
            for (int r = 0; r < innerRows; r++) {
                for (int c = 0; c < innerCols; c++) {
                    int idx = r * innerCols + c;
                    ids[idx] = idx;
                    var camPt =
                            new org.wpilib.math.geometry.Translation3d(c * sq, r * sq, 0.0)
                                    .rotateBy(pose3d.getRotation())
                                    .plus(pose3d.getTranslation());
                    double u = fx * (camPt.getX() / camPt.getZ()) + cx;
                    double vPx = fy * (camPt.getY() / camPt.getZ()) + cy;
                    double du = ((v * 17 + idx * 13) % 7 - 3) * 0.08;
                    double dv = ((v * 19 + idx * 11) % 7 - 3) * 0.07;
                    corners[2 * idx] = u + du;
                    corners[2 * idx + 1] = vPx + dv;
                }
            }
            views.add(new StyxCalibration.View(ids, corners));
        }

        String boardJson =
                StyxCalibration.boardJson(
                        UICalibrationData.BoardType.CHARUCOBOARD,
                        squaresX,
                        squaresY,
                        sq,
                        0.01875,
                        UICalibrationData.TagFamily.Dict_4X4_1000,
                        false);
        var solved = StyxCalibration.solve(boardJson, CameraLensModel.LENSMODEL_OPENCV_FISHEYE, views);
        assertTrue(solved.converged());
        assertEquals(poses.length, solved.poses().length);
        assertEquals(poses.length, solved.objectPoints().length);
        assertEquals(poses.length, solved.reprojectionErrors().length);

        var coeffs =
                StyxCalibration.toCoefficients(
                        solved,
                        views,
                        new Size(1280, 800),
                        CameraLensModel.LENSMODEL_OPENCV_FISHEYE,
                        squaresX,
                        squaresY,
                        sq);
        var ui = coeffs.cloneWithoutObservations();
        assertTrue(
                ui.meanErrors.stream().allMatch(e -> Double.isFinite(e) && e > 0.01),
                "meanErrors should be non-zero: " + ui.meanErrors);
        List<Point3> uncertainty = coeffs.estimateUncertainty();
        assertNotNull(uncertainty);
        assertEquals(60 * 40, uncertainty.size());
        long nanCount = uncertainty.stream().filter(p -> !Double.isFinite(p.z) || p.z <= 0.0).count();
        assertEquals(
                0L,
                nanCount,
                "fisheye estimateUncertainty() must not produce NaN/non-positive values");
    }

    @Test
    void fisheyeUncertaintyHasZeroNaNsWithHighOrderTailDistortion() throws IOException {
        loadWpiAndMrCal();
        // Exact 1280x720 fisheye calibration coefficients where k4 < 0 causes theta_d to bend back
        // past 70 deg (and previously produced 743/2400 NaNs when k3,k4 were stuffed into p1,p2).
        double fx = 556.9746132416975, fy = 557.5362527391204;
        double cx = 620.3726879195385, cy = 343.8417994872088;
        double[] dist = {
            0.033073365382703, -0.061762076388657605, 0.1404339616136815, -0.0822238858817241
        };

        int squaresX = 8, squaresY = 8;
        int innerCols = squaresX - 1, innerRows = squaresY - 1;
        double sq = 0.025;
        double[][] poses = {
            {0.0, 0.0, 0.0, -0.09, -0.08, 0.35},
            {0.25, -0.15, 0.05, -0.10, -0.06, 0.38},
            {-0.22, 0.20, -0.08, -0.06, -0.10, 0.36},
            {0.18, 0.25, 0.15, -0.12, -0.08, 0.42},
            {-0.15, -0.22, -0.12, -0.05, -0.05, 0.40},
            {0.30, 0.05, -0.20, -0.08, -0.09, 0.44},
            {-0.28, -0.05, 0.22, -0.09, -0.07, 0.39},
            {0.10, -0.30, 0.10, -0.07, -0.06, 0.46},
        };

        List<StyxCalibration.View> views = new ArrayList<>();
        double[][][] objPts = new double[poses.length][][];
        double[][][] reproj = new double[poses.length][][];
        double[] viewRms = new double[poses.length];
        for (int v = 0; v < poses.length; v++) {
            var pose3d = StyxCalibration.poseFromOpenCvRt(poses[v]);
            int n = innerCols * innerRows;
            int[] ids = new int[n];
            double[] corners = new double[n * 2];
            objPts[v] = new double[n][3];
            reproj[v] = new double[n][2];
            viewRms[v] = 0.25;
            for (int r = 0; r < innerRows; r++) {
                for (int c = 0; c < innerCols; c++) {
                    int idx = r * innerCols + c;
                    ids[idx] = idx;
                    double ox = c * sq, oy = r * sq;
                    objPts[v][idx] = new double[] {ox, oy, 0.0};
                    var camPt =
                            new org.wpilib.math.geometry.Translation3d(ox, oy, 0.0)
                                    .rotateBy(pose3d.getRotation())
                                    .plus(pose3d.getTranslation());
                    double xn = camPt.getX() / camPt.getZ();
                    double yn = camPt.getY() / camPt.getZ();
                    double rad = Math.hypot(xn, yn);
                    double theta = Math.atan(rad);
                    double t2 = theta * theta;
                    double td =
                            theta
                                    * (1.0
                                            + dist[0] * t2
                                            + dist[1] * t2 * t2
                                            + dist[2] * t2 * t2 * t2
                                            + dist[3] * t2 * t2 * t2 * t2);
                    double scale = rad > 1e-12 ? td / rad : 1.0;
                    double du = ((v * 7 + idx * 3) % 5 - 2) * 0.05;
                    double dv = ((v * 11 + idx * 5) % 5 - 2) * 0.05;
                    corners[2 * idx] = fx * (xn * scale) + cx + du;
                    corners[2 * idx + 1] = fy * (yn * scale) + cy + dv;
                    reproj[v][idx] = new double[] {du, dv};
                }
            }
            views.add(new StyxCalibration.View(ids, corners));
        }

        var solved =
                new StyxCalibration.Solved(
                        fx, fy, cx, cy, 0.0, 0.25, dist, viewRms, true, poses, objPts, reproj);
        var coeffs =
                StyxCalibration.toCoefficients(
                        solved,
                        views,
                        new Size(1280, 720),
                        CameraLensModel.LENSMODEL_OPENCV_FISHEYE,
                        squaresX,
                        squaresY,
                        sq);
        List<Point3> uncertainty = coeffs.estimateUncertainty();
        assertEquals(60 * 40, uncertainty.size());
        long nanCount = uncertainty.stream().filter(pt -> !Double.isFinite(pt.z) || pt.z <= 0.0).count();
        assertEquals(
                0L,
                nanCount,
                "1280x720 high-order fisheye estimateUncertainty() must produce zero NaNs");
    }
}
