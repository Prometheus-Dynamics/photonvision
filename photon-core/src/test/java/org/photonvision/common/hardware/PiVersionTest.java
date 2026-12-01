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

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

public class PiVersionTest {
    @Test
    public void modelIsReadWithoutTheTrailingNul(@TempDir Path dir) throws Exception {
        Path model = dir.resolve("model");
        Files.writeString(model, "Raspberry Pi Compute Module 5 Rev 1.0\0");
        assertEquals("Raspberry Pi Compute Module 5 Rev 1.0", PiVersion.modelString(model));
    }

    @Test
    public void aMissingModelIsEmptyNotAnError(@TempDir Path dir) {
        assertEquals("", PiVersion.modelString(dir.resolve("absent")));
    }
}
