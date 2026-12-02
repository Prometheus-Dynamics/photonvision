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

package org.photonvision.vision.processes;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.avaje.jsonb.Jsonb;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.opencv.core.Size;
import org.photonvision.jni.LibraryLoader;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.calibration.CameraLensModel;
import org.photonvision.vision.calibration.JsonMatOfDouble;
import org.photonvision.vision.camera.PVCameraInfo;

class DefaultCalibrationsTest {
    @Test
    void sanitizeCameraCalibrationDirNameReplacesUnsupportedCharsAndRejectsTraversal() {
        assertEquals(
                "lemnos_cam0-sensor",
                VisionSourceManager.sanitizeCameraCalibrationDirName("lemnos:cam0-sensor"));
        assertEquals(
                "_dev_v4l_by-path_cam0",
                VisionSourceManager.sanitizeCameraCalibrationDirName("/dev/v4l/by-path/cam0"));
        assertEquals("", VisionSourceManager.sanitizeCameraCalibrationDirName(""));
        assertEquals("", VisionSourceManager.sanitizeCameraCalibrationDirName(".."));
        assertEquals("", VisionSourceManager.sanitizeCameraCalibrationDirName("foo/../bar"));
    }

    @Test
    void loadDefaultCalibrationsReadsValidJsonsAndIgnoresMalformed(@TempDir Path tempDir)
            throws IOException {
        assertTrue(LibraryLoader.loadWpiLibraries());

        var csiInfo = PVCameraInfo.fromCSICameraInfo("lemnos:cam0-sensor", "lemnos:cam0-sensor");
        var camDir = tempDir.resolve("lemnos_cam0-sensor");
        Files.createDirectories(camDir);

        var cal =
                new CameraCalibrationCoefficients(
                        new Size(1280, 800),
                        new JsonMatOfDouble(3, 3, new double[] {574.4, 0, 623.8, 0, 575.3, 340.4, 0, 0, 1}),
                        new JsonMatOfDouble(1, 4, new double[] {-0.02, 0.07, -0.08, 0.04}),
                        new double[0],
                        List.of(),
                        new Size(7, 7),
                        0.025,
                        CameraLensModel.LENSMODEL_OPENCV_FISHEYE,
                        null);
        Files.writeString(
                camDir.resolve("1280x800.json"),
                Jsonb.instance().type(CameraCalibrationCoefficients.class).toJson(cal));
        Files.writeString(camDir.resolve("broken.json"), "{not-valid-json");

        try (var vsm = new VisionSourceManager(tempDir)) {
            var loaded = vsm.loadDefaultCalibrations(csiInfo);
            assertEquals(1, loaded.size());
            assertEquals(new Size(1280, 800), loaded.get(0).resolution);
            assertEquals(CameraLensModel.LENSMODEL_OPENCV_FISHEYE, loaded.get(0).lensmodel);
            assertEquals(574.4, loaded.get(0).cameraIntrinsics.data[0], 1e-6);

            // Unknown camera without a directory returns empty cleanly.
            var otherCam = PVCameraInfo.fromCSICameraInfo("lemnos:cam1-sensor", "lemnos:cam1-sensor");
            assertTrue(vsm.loadDefaultCalibrations(otherCam).isEmpty());
        }
    }
}
