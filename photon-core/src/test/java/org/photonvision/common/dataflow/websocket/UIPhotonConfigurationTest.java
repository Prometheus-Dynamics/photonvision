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

package org.photonvision.common.dataflow.websocket;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.photonvision.common.hardware.Platform;

public class UIPhotonConfigurationTest {
    @Test
    public void thePlatformLabelIsTheImagesOwnName(@TempDir Path dir) throws Exception {
        Path osRelease = dir.resolve("os-release");
        Files.writeString(osRelease, "ID=pvos\nPRETTY_NAME=\"PV OS 2027 (Raze)\"\nVERSION_ID=1\n");
        String label = UIPhotonConfiguration.platformLabel(osRelease);
        assertTrue(label.startsWith("PV OS 2027 (Raze)"), label);
    }

    @Test
    public void withoutOsReleaseItIsThePlatformsName(@TempDir Path dir) {
        assertEquals(
                Platform.getPlatformName(), UIPhotonConfiguration.platformLabel(dir.resolve("absent")));
    }
}
