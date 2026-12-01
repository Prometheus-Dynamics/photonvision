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

/**
 * Whether this process runs the experimental Styx backend (Styx capture, Eidos AprilTags, no
 * libcamera). Selected with {@code -Dphotonvision.backend=styx} or the environment variable
 * {@code PHOTONVISION_BACKEND=styx}. The normal build leaves it off.
 */
public final class StyxBackend {
    private StyxBackend() {}

    public static boolean enabled() {
        String property = System.getProperty("photonvision.backend");
        if (property != null) return "styx".equalsIgnoreCase(property.trim());
        return "styx".equalsIgnoreCase(System.getenv("PHOTONVISION_BACKEND"));
    }

    /** The made-by code of the newest result (StyxResult.MADE_*), or -1 before the first. */
    private static volatile int lastMadeBy = -1;

    /** Records what made the newest frame (called for every result read). */
    static void noteMadeBy(int madeBy) {
        lastMadeBy = madeBy;
    }

    /**
     * What is doing the image work, from what made the newest frame: the PiSP back end, the soft
     * ISP on the CPU, or the camera itself. Shown on the General page.
     */
    public static String processingLabel() {
        return switch (lastMadeBy) {
            case StyxResult.MADE_PISP -> "Styx (PiSP ISP)";
            case StyxResult.MADE_SOFT -> "Styx (soft ISP on the CPU)";
            case StyxResult.MADE_CAMERA -> "Styx (camera output, no ISP)";
            case -1 -> "Styx (no frames yet)";
            default -> "Styx";
        };
    }
}
