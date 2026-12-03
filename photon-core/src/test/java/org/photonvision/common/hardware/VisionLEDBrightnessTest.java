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

package org.photonvision.common.hardware;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.diozero.internal.spi.NativeDeviceFactoryInterface;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.photonvision.common.configuration.HardwareConfig;

class VisionLEDBrightnessTest {
    @Test
    void setBrightnessWritesStateFileEvenWhenVisionLedOutputIsOff(@TempDir Path tempDir)
            throws Exception {
        HardwareConfig cfg = new HardwareConfig();
        cfg.ledPins = List.of(13);
        cfg.ledsCanDim = true;
        cfg.ledBrightnessRange = List.of(0, 100);
        cfg.getGPIOCommand = "echo false";
        cfg.setGPIOCommand = "true";
        cfg.setPWMCommand = "true";
        cfg.setPWMFrequencyCommand = "true";
        cfg.releaseGPIOCommand = "true";

        Path brightnessFile = tempDir.resolve("led-brightness");
        try (NativeDeviceFactoryInterface factory = HardwareManager.configureCustomGPIO(cfg);
                VisionLED led = new VisionLED(factory, cfg.ledPins, true, 0, 100, 0, null)) {
            led.setBrightnessFileForTest(brightnessFile);

            // currentOutputState starts false (e.g. AprilTag mode): slider must still persist brightness.
            led.setBrightness(50);
            assertTrue(Files.exists(brightnessFile));
            assertEquals("0.5000", Files.readString(brightnessFile).trim());

            led.setBrightness(0);
            assertEquals("0.0000", Files.readString(brightnessFile).trim());

            led.setBrightness(100);
            assertEquals("1.0000", Files.readString(brightnessFile).trim());
        }
    }
}
