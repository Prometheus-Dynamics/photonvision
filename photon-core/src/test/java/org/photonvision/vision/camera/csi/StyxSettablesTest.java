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
package org.photonvision.vision.camera.csi;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import org.junit.jupiter.api.Test;
import org.opencv.core.Size;
import org.photonvision.styx.StyxJNI;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.calibration.CameraLensModel;
import org.photonvision.vision.calibration.JsonMatOfDouble;
import org.photonvision.vision.opencv.ImageRotationMode;

public class StyxSettablesTest {
    @Test
    public void testExposureRawUnitsAndClamping() {
        // Default PhotonVision cameraExposureRaw = 20 maps to 2,000 us (2 ms), matching V4L2 100 us
        // units so first-boot frames are properly exposed instead of pitch-black 20 us.
        assertEquals(2000.0, StyxSettables.exposureRawToUs(20.0));
        assertEquals(600.0, StyxSettables.exposureRawToUs(6.0));
        assertEquals(100.0, StyxSettables.exposureRawToUs(0.0));
        assertEquals(100.0, StyxSettables.exposureRawToUs(-5.0));
        assertEquals(80000.0, StyxSettables.exposureRawToUs(800.0));
        assertEquals(80000.0, StyxSettables.exposureRawToUs(5000.0));
    }

    @Test
    public void testRotationDegreesAndCalibrationRotation() {
        assertEquals(0, StyxSettables.rotationDegrees(null));
        assertEquals(0, StyxSettables.rotationDegrees(ImageRotationMode.DEG_0));
        assertEquals(90, StyxSettables.rotationDegrees(ImageRotationMode.DEG_90_CCW));
        assertEquals(180, StyxSettables.rotationDegrees(ImageRotationMode.DEG_180_CCW));
        assertEquals(270, StyxSettables.rotationDegrees(ImageRotationMode.DEG_270_CCW));

        var cal =
                new CameraCalibrationCoefficients(
                        new Size(1280, 800),
                        new JsonMatOfDouble(3, 3, 6, new double[] {600, 0, 620, 0, 610, 390, 0, 0, 1}),
                        new JsonMatOfDouble(1, 5, 6, new double[] {0.1, -0.2, 0.01, -0.02, 0.03}),
                        new double[0],
                        List.of(),
                        new Size(8, 8),
                        0.02,
                        CameraLensModel.LENSMODEL_OPENCV,
                        null);

        var r180 = cal.rotateCoefficients(ImageRotationMode.DEG_180_CCW);
        assertEquals(1280, r180.resolution.width);
        assertEquals(800, r180.resolution.height);
        assertEquals(660.0, r180.getIntrinsicsArr()[2], 1e-9);
        assertEquals(410.0, r180.getIntrinsicsArr()[5], 1e-9);
        assertEquals(-0.01, r180.getDistCoeffsArr()[2], 1e-9);
        assertEquals(0.02, r180.getDistCoeffsArr()[3], 1e-9);

        var r90 = cal.rotateCoefficients(ImageRotationMode.DEG_90_CCW);
        assertEquals(800, r90.resolution.width);
        assertEquals(1280, r90.resolution.height);
        assertEquals(610.0, r90.getIntrinsicsArr()[0], 1e-9);
        assertEquals(600.0, r90.getIntrinsicsArr()[4], 1e-9);
        assertEquals(390.0, r90.getIntrinsicsArr()[2], 1e-9);
        assertEquals(660.0, r90.getIntrinsicsArr()[5], 1e-9);
    }

    @Test
    public void testBrightnessMappingAndServiceManagedNames() {
        assertEquals(-1.0, StyxSettables.brightnessToUnit(0), 1e-9);
        assertEquals(0.0, StyxSettables.brightnessToUnit(50), 1e-9);
        assertEquals(1.0, StyxSettables.brightnessToUnit(100), 1e-9);
        assertEquals(-0.5, StyxSettables.brightnessToUnit(25), 1e-9);
        assertEquals(0.5, StyxSettables.brightnessToUnit(75), 1e-9);
        assertEquals(-1.0, StyxSettables.brightnessToUnit(-20), 1e-9);
        assertEquals(1.0, StyxSettables.brightnessToUnit(150), 1e-9);

        assertEquals("brightness", StyxSettables.serviceManagedName(StyxJNI.CONTROL_BRIGHTNESS));
        assertEquals(
                "whiteBalanceTemp", StyxSettables.serviceManagedName(StyxJNI.CONTROL_COLOUR_TEMPERATURE));
    }
}
