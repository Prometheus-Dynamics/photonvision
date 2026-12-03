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

package org.photonvision.vision.calibration;

import io.avaje.jsonb.Json;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.Point;
import org.opencv.core.Point3;
import org.opencv.core.Size;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.mrcal.MrCalJNI;
import org.photonvision.mrcal.MrCalJNI.MrCalObservation;
import org.photonvision.vision.opencv.ImageRotationMode;
import org.photonvision.vision.opencv.Releasable;
import org.wpilib.math.geometry.Pose3d;

@Json
public class CameraCalibrationCoefficients implements Releasable {
    private static final Logger logger =
            new Logger(CameraCalibrationCoefficients.class, LogGroup.Data);

    // Mirror of
    // https://github.com/dkogan/mrcal/blob/c311b0acdb29d3f6c1a5abeaf17dc6a7e2ab10d9/mrcal/cameramodel.py#L377
    // We must pass the exact optimization state vector back to mrcal when computing uncertainty, but
    // we re-estimate the camera to object pose using SolvePNP
    // So we need to keep this + the observation camera to object around. This input shall not change
    // with "calibration rotation"
    public static record OptimizationInputs(List<Pose3d> rt_cam_ref) {}

    /** The unrotated resolution of the calibration */
    public final Size resolution;

    public final JsonMatOfDouble cameraIntrinsics;

    public final JsonMatOfDouble distCoeffs;

    public final List<BoardObservation> observations;

    public final double[] calobjectWarp;

    public final Size calobjectSize;

    public final double calobjectSpacing;

    public final CameraLensModel lensmodel;

    // Solver optimization inputs, or null if not available (e.g. legacy calibrations)
    public final OptimizationInputs optimizationInputs;

    /**
     * Contains all camera calibration data for a particular resolution of a camera. Designed for use
     * with standard opencv camera calibration matrices. For details on the layout of camera
     * intrinsics/distortion matrices, see:
     * https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#ga3207604e4b1a1758aa66acb6ed5aa65d
     *
     * @param resolution The resolution this applies to. We don't assume camera binning or try
     *     rescaling calibration
     * @param cameraIntrinsics Camera intrinsics parameters matrix, in the standard opencv form.
     * @param distCoeffs Camera distortion coefficients array. Variable length depending on order of
     *     distortion model
     * @param calobjectWarp Board deformation parameters, for calibrators that can estimate that. See:
     *     https://mrcal.secretsauce.net/formulation.html#board-deformation
     * @param observations List of snapshots used to construct this calibration
     * @param calobjectSize Dimensions of the object used to calibrate, in # of squares in
     *     width/height
     * @param calobjectSpacing Spacing between adjacent squares, in meters
     */
    public CameraCalibrationCoefficients(
            Size resolution,
            JsonMatOfDouble cameraIntrinsics,
            JsonMatOfDouble distCoeffs,
            double[] calobjectWarp,
            List<BoardObservation> observations,
            Size calobjectSize,
            double calobjectSpacing,
            CameraLensModel lensmodel,
            OptimizationInputs optimizationInputs) {
        this.resolution = resolution;
        this.cameraIntrinsics = cameraIntrinsics;
        this.distCoeffs = distCoeffs;
        this.calobjectWarp = calobjectWarp;
        this.calobjectSize = calobjectSize;
        this.calobjectSpacing = calobjectSpacing;
        this.lensmodel = lensmodel;
        this.optimizationInputs = optimizationInputs;

        // Legacy migration just to make sure that observations is at worst empty and never null
        if (observations == null) {
            observations = List.of();
        }
        this.observations = observations;
    }

    public CameraCalibrationCoefficients rotateCoefficients(ImageRotationMode rotation) {
        if (rotation == ImageRotationMode.DEG_0) {
            return this;
        }
        double[] rotatedIntrinsics = cameraIntrinsics.data.clone();
        double[] rotatedDistCoeffs = distCoeffs.data.clone();
        double fx = rotatedIntrinsics[0];
        double cx = rotatedIntrinsics[2];
        double fy = rotatedIntrinsics[4];
        double cy = rotatedIntrinsics[5];

        boolean hasTangential = lensmodel == null || lensmodel == CameraLensModel.LENSMODEL_OPENCV;
        double p1 = 0;
        double p2 = 0;
        if (hasTangential && rotatedDistCoeffs.length > 3) {
            // only adjust p1 and p2 the rest are radial distortion coefficients
            p1 = rotatedDistCoeffs[2];
            p2 = rotatedDistCoeffs[3];
        }

        Size rotatedImageSize = null;

        // A bunch of horrifying opaque rotation black magic. See image-rotation.md for more details.
        switch (rotation) {
            case DEG_0:
                break;
            case DEG_270_CCW:
                // FX / FY
                rotatedIntrinsics[0] = fy;
                rotatedIntrinsics[4] = fx;
                // CX / CY
                rotatedIntrinsics[2] = resolution.height - cy;
                rotatedIntrinsics[5] = cx;

                if (hasTangential && rotatedDistCoeffs.length > 3) {
                    rotatedDistCoeffs[2] = p2;
                    rotatedDistCoeffs[3] = -p1;
                }

                // The rotated image size is the same as the unrotated image size, but the width and height
                // are swapped
                rotatedImageSize = new Size(resolution.height, resolution.width);
                break;
            case DEG_180_CCW:
                // CX / CY
                rotatedIntrinsics[2] = resolution.width - cx;
                rotatedIntrinsics[5] = resolution.height - cy;

                if (hasTangential && rotatedDistCoeffs.length > 3) {
                    rotatedDistCoeffs[2] = -p1;
                    rotatedDistCoeffs[3] = -p2;
                }

                // The rotated image size is the same as the unrotated image size
                rotatedImageSize = resolution;
                break;
            case DEG_90_CCW:
                // FX / FY
                rotatedIntrinsics[0] = fy;
                rotatedIntrinsics[4] = fx;
                // CX / CY
                rotatedIntrinsics[2] = cy;
                rotatedIntrinsics[5] = resolution.width - cx;

                if (hasTangential && rotatedDistCoeffs.length > 3) {
                    rotatedDistCoeffs[2] = -p2;
                    rotatedDistCoeffs[3] = p1;
                }

                // The rotated image size is the same as the unrotated image size, but the width and height
                // are swapped
                rotatedImageSize = new Size(resolution.height, resolution.width);
                break;
        }

        JsonMatOfDouble newIntrinsics =
                new JsonMatOfDouble(
                        cameraIntrinsics.rows, cameraIntrinsics.cols, cameraIntrinsics.type, rotatedIntrinsics);

        JsonMatOfDouble newDistCoeffs =
                new JsonMatOfDouble(
                        distCoeffs.rows, distCoeffs.cols, distCoeffs.type, rotatedDistCoeffs);

        return new CameraCalibrationCoefficients(
                rotatedImageSize,
                newIntrinsics,
                newDistCoeffs,
                calobjectWarp,
                observations,
                calobjectSize,
                calobjectSpacing,
                lensmodel,
                optimizationInputs);
    }

    public Mat getCameraIntrinsicsMat() {
        return cameraIntrinsics.getAsMatOfDouble();
    }

    public MatOfDouble getDistCoeffsMat() {
        return distCoeffs.getAsMatOfDouble();
    }

    public double[] getIntrinsicsArr() {
        return cameraIntrinsics.data;
    }

    public double[] getDistCoeffsArr() {
        return distCoeffs.data;
    }

    public List<BoardObservation> getObservations() {
        return observations;
    }

    @Override
    public void release() {
        cameraIntrinsics.release();
        distCoeffs.release();
    }

    @Override
    public String toString() {
        return "CameraCalibrationCoefficients [resolution="
                + resolution
                + ", cameraIntrinsics="
                + cameraIntrinsics
                + ", distCoeffs="
                + distCoeffs
                + ", observationslen="
                + observations.size()
                + ", calobjectWarp="
                + Arrays.toString(calobjectWarp)
                + "]";
    }

    public UICameraCalibrationCoefficients cloneWithoutObservations() {
        return new UICameraCalibrationCoefficients(
                resolution,
                cameraIntrinsics,
                distCoeffs,
                calobjectWarp,
                observations,
                calobjectSize,
                calobjectSpacing,
                lensmodel,
                null);
    }

    /**
     * Convert from WPILib geometry types to a raw RT array
     *
     * @return array of size [numObservations * 6] where each group of 6 is (rvec[0], rvec[1],
     *     rvec[2], tvec[0], tvec[1], tvec[2]) for the
     */
    private double[] optimizationInputsRtToRef() {
        int numObs = optimizationInputs.rt_cam_ref.size();
        double[] ret = new double[numObs * 6];

        for (int i = 0; i < numObs; i++) {
            var pose = optimizationInputs.rt_cam_ref.get(i);
            var r = pose.getRotation().toVector();
            var t = pose.getTranslation().toVector();
            ret[i * 6 + 0] = r.get(0);
            ret[i * 6 + 1] = r.get(1);
            ret[i * 6 + 2] = r.get(2);
            ret[i * 6 + 3] = t.get(0);
            ret[i * 6 + 4] = t.get(1);
            ret[i * 6 + 5] = t.get(2);
        }

        return ret;
    }

    /**
     * Estimate uncertainty across a grid of points. Returned list is (u, v, uncertainty) in pixels.
     * Please find a better home for this code
     */
    public List<Point3> estimateUncertainty() {
        if (this.optimizationInputs == null) {
            logger.error("Cannot compute uncertainty without optimization inputs");
            throw new RuntimeException("Cannot compute uncertainty without optimization inputs");
        }

        // number of intersections
        int boardWidth = (int) calobjectSize.width;
        int boardHeight = (int) calobjectSize.height;

        List<MrCalObservation> observationData = new ArrayList<>(observations.size());
        List<Pose3d> filteredRtCamRef = new ArrayList<>(observations.size());
        int frameCount = Math.min(observations.size(), optimizationInputs.rt_cam_ref.size());
        for (int i = 0; i < frameCount; i++) {
            var observation = observations.get(i);
            if (observation.locationInImageSpace.size() != observation.cornersUsed.length) {
                throw new RuntimeException(
                        "Length mismatch! Got "
                                + observation.locationInImageSpace.size()
                                + " corners but "
                                + observation.cornersUsed.length
                                + " used flags");
            }

            var corners = observation.locationInImageSpace.toArray(new Point[0]);
            var levels = new float[observation.cornersUsed.length];
            int usedCount = 0;

            for (int corner = 0; corner < observation.cornersUsed.length; corner++) {
                if (observation.cornersUsed[corner]) {
                    levels[corner] = 0.0f;
                    usedCount++;
                } else {
                    levels[corner] = -1.0f;
                }
            }

            // Skip dropped/under-constrained views (< 4 inlier corners) so mrcal's Hessian J^T J
            // never gets rank-deficient 6-DOF pose columns and fails Eigen factorization.
            if (usedCount < 4) {
                continue;
            }

            observationData.add(new MrCalObservation(corners, levels, observation.cornerIds));
            filteredRtCamRef.add(optimizationInputs.rt_cam_ref.get(i));
        }
        if (observationData.isEmpty()) {
            logger.error("Cannot compute uncertainty without any valid board observations");
            throw new RuntimeException("Cannot compute uncertainty without any valid board observations");
        }

        double warpX, warpY;
        if (calobjectWarp == null || calobjectWarp.length != 2) {
            warpX = 0;
            warpY = 0;
        } else {
            warpX = calobjectWarp[0];
            warpY = calobjectWarp[1];
        }

        var mrcalIntrinsics = new double[12];
        Arrays.fill(mrcalIntrinsics, 0);
        // core is fx fy cx cy
        var core = this.cameraIntrinsics.getAsWpilibMat();
        mrcalIntrinsics[0] = core.get(0, 0);
        mrcalIntrinsics[1] = core.get(1, 1);
        mrcalIntrinsics[2] = core.get(0, 2);
        mrcalIntrinsics[3] = core.get(1, 2);
        // distortion: MrCalJNI.computeUncertainty() only implements LENSMODEL_OPENCV8
        // ([k1, k2, p1, p2, k3, k4, k5, k6]). Copying OpenCV fisheye [k1, k2, k3, k4] directly
        // stuffs k3, k4 into tangential slots p1, p2 and breaks unprojection with NaNs. For
        // fisheye models, fit an equivalent pole-free, monotonic radial-only OpenCV8 rational
        // model (p1 = p2 = 0).
        if (this.lensmodel == CameraLensModel.LENSMODEL_OPENCV_FISHEYE) {
            double[] equiv = fitOpenCv8RadialForFisheye(this.getDistCoeffsArr());
            System.arraycopy(equiv, 0, mrcalIntrinsics, 4, equiv.length);
        } else {
            double[] dist = this.getDistCoeffsArr();
            System.arraycopy(dist, 0, mrcalIntrinsics, 4, Math.min(dist.length, 8));
        }

        var uncertainty = // x, y, uncertainty
                MrCalJNI.computeUncertainty(
                        observationData,
                        mrcalIntrinsics,
                        filteredRtCamRef,
                        boardWidth,
                        boardHeight,
                        calobjectSpacing,
                        (int) resolution.width,
                        (int) resolution.height,
                        60,
                        40,
                        warpX,
                        warpY);
        if (uncertainty == null) {
            logger.error("Failed to compute uncertainty");
            throw new RuntimeException("Failed to compute uncertainty");
        }

        return Arrays.asList(uncertainty);
    }

    /**
     * Fits a pole-free, strictly monotonic radial-only OpenCV8 distortion vector {@code [k1, k2, 0,
     * 0, 0, k4, k5, 0]} whose rational mapping {@code r * (1 + k1*r^2 + k2*r^4) / (1 + k4*r^2 +
     * k5*r^4)} approximates the OpenCV equidistant fisheye mapping {@code theta_d(atan(r))}. Falls
     * back to a guaranteed-monotonic equidistant Padé approximation if the fit is ill-conditioned.
     */
    static double[] fitOpenCv8RadialForFisheye(double[] fisheyeCoeffs) {
        // Guaranteed-monotonic equidistant atan(r)/r Padé fallback: [k1, k2, p1, p2, k3, k4, k5, k6]
        final double[] equidistantFallback = {0.46, 0.01, 0.0, 0.0, 0.0, 0.77, 0.08, 0.0};
        if (fisheyeCoeffs == null || fisheyeCoeffs.length == 0) {
            return equidistantFallback;
        }

        double limit = Math.PI / 2.0 - 1e-4;
        int monoSamples = 1024;
        double thetaWell = 0.0;
        double tdWell = 0.0;
        for (int i = 1; i <= monoSamples; i++) {
            double t = (limit * i) / monoSamples;
            double td = evalFisheyeThetaD(t, fisheyeCoeffs);
            double dtd = evalFisheyeThetaDDerivative(t, fisheyeCoeffs);
            if (!Double.isFinite(td) || !Double.isFinite(dtd) || dtd < 0.5 || td <= tdWell) {
                break;
            }
            thetaWell = t;
            tdWell = td;
        }
        if (thetaWell < 0.1) {
            return equidistantFallback;
        }

        // Solve regularized 4x4 normal equations for [k1, k2, k4, k5] over theta in [0.01, 82 deg].
        int n = 200;
        double maxTheta = Math.toRadians(82.0);
        double[][] ata = new double[4][4];
        double[] atb = new double[4];
        for (int i = 0; i < n; i++) {
            double t = 0.01 + (maxTheta - 0.01) * i / (n - 1);
            double r = Math.tan(t);
            double r2 = r * r;
            double r4 = r2 * r2;
            double td = t <= thetaWell ? evalFisheyeThetaD(t, fisheyeCoeffs) : tdWell + (t - thetaWell);
            double target = td / r;
            double w = 1.0 / (1.0 + Math.pow(r2, 1.5));
            double[] row = {w * r2, w * r4, -w * target * r2, -w * target * r4};
            double rhs = w * (target - 1.0);
            for (int a = 0; a < 4; a++) {
                atb[a] += row[a] * rhs;
                for (int b = 0; b < 4; b++) {
                    ata[a][b] += row[a] * row[b];
                }
            }
        }
        for (int a = 0; a < 4; a++) {
            ata[a][a] += 1e-6;
        }

        double[] sol = solveLinear4x4(ata, atb);
        if (sol == null) {
            return equidistantFallback;
        }
        double k1 = sol[0], k2 = sol[1], k4 = sol[2], k5 = sol[3];
        if (!Double.isFinite(k1)
                || !Double.isFinite(k2)
                || !Double.isFinite(k4)
                || !Double.isFinite(k5)) {
            return equidistantFallback;
        }

        // Verify pole-free denominator and strict monotonicity out to 88 deg.
        double prevRd = -1.0;
        double maxR = Math.tan(Math.toRadians(88.0));
        int verifySamples = 1000;
        for (int i = 0; i <= verifySamples; i++) {
            double r = (maxR * i) / verifySamples;
            double r2 = r * r;
            double denom = 1.0 + k4 * r2 + k5 * r2 * r2;
            if (!Double.isFinite(denom) || denom <= 0.1) {
                return equidistantFallback;
            }
            double rd = r * (1.0 + k1 * r2 + k2 * r2 * r2) / denom;
            if (!Double.isFinite(rd) || rd <= prevRd) {
                return equidistantFallback;
            }
            prevRd = rd;
        }
        if (prevRd < 2.0) {
            return equidistantFallback;
        }

        return new double[] {k1, k2, 0.0, 0.0, 0.0, k4, k5, 0.0};
    }

    private static double evalFisheyeThetaD(double theta, double[] coeffs) {
        double t2 = theta * theta;
        double tPow = t2;
        double poly = 1.0;
        for (double k : coeffs) {
            poly += k * tPow;
            tPow *= t2;
        }
        return theta * poly;
    }

    private static double evalFisheyeThetaDDerivative(double theta, double[] coeffs) {
        double t2 = theta * theta;
        double tPow = t2;
        double deriv = 1.0;
        for (int i = 0; i < coeffs.length; i++) {
            deriv += (2 * i + 3) * coeffs[i] * tPow;
            tPow *= t2;
        }
        return deriv;
    }

    private static double[] solveLinear4x4(double[][] a, double[] b) {
        double[][] m = new double[4][5];
        for (int i = 0; i < 4; i++) {
            System.arraycopy(a[i], 0, m[i], 0, 4);
            m[i][4] = b[i];
        }
        for (int col = 0; col < 4; col++) {
            int pivot = col;
            for (int r = col + 1; r < 4; r++) {
                if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) {
                    pivot = r;
                }
            }
            if (Math.abs(m[pivot][col]) < 1e-12) {
                return null;
            }
            double[] tmp = m[col];
            m[col] = m[pivot];
            m[pivot] = tmp;
            double div = m[col][col];
            for (int j = col; j < 5; j++) {
                m[col][j] /= div;
            }
            for (int r = 0; r < 4; r++) {
                if (r == col) continue;
                double factor = m[r][col];
                for (int j = col; j < 5; j++) {
                    m[r][j] -= factor * m[col][j];
                }
            }
        }
        return new double[] {m[0][4], m[1][4], m[2][4], m[3][4]};
    }
}
