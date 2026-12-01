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

import java.nio.file.Files;
import java.nio.file.Path;

public enum PiVersion {
    PI_B("Pi Model B"),
    COMPUTE_MODULE("Compute Module Rev"),
    ZERO_W("Pi Zero W Rev 1.1"),
    ZERO_2_W("Raspberry Pi Zero 2"),
    PI_3("Pi 3"),
    PI_4("Pi 4"),
    PI_5("Pi 5"),
    COMPUTE_MODULE_3("Compute Module 3"),
    UNKNOWN("UNKNOWN");

    private final String identifier;
    private static final Path MODEL = Path.of("/proc/device-tree/model");
    private static final PiVersion currentPiVersion = calcPiVersion();

    PiVersion(String s) {
        this.identifier = s.toLowerCase();
    }

    public static PiVersion getPiVersion() {
        return currentPiVersion;
    }

    private static PiVersion calcPiVersion() {
        if (!Platform.isRaspberryPi()) return PiVersion.UNKNOWN;
        String piString = getPiVersionString();
        for (PiVersion p : PiVersion.values()) {
            if (piString.toLowerCase().contains(p.identifier)) return p;
        }
        return UNKNOWN;
    }

    // Read /proc/device-tree/model, which names the model of the pi, e.g. "Raspberry Pi 4 Model B
    // Rev 1.4" or "Raspberry Pi Compute Module 5 Rev 1.0", with a trailing NUL. Read in Java, not
    // through a shell: an image may have no bash. A missing or unreadable file gives "" (UNKNOWN).
    // Versions here:
    // https://github.com/raspberrypi/linux/blob/rpi-5.10.y/arch/arm/boot/dts/bcm2710-rpi-cm3.dts
    private static String getPiVersionString() {
        if (!Platform.isRaspberryPi()) return "";
        return modelString(MODEL);
    }

    static String modelString(Path model) {
        try {
            return Files.readString(model).replace("\0", "").strip();
        } catch (Exception e) {
            return "";
        }
    }
}
