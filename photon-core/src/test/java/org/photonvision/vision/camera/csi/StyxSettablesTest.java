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

import org.junit.jupiter.api.Test;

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
}
