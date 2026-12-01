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

@SuppressWarnings("unused")
public class PlatformUtils {
    private static final boolean isRoot = checkForRoot();

    @SuppressWarnings("StatementWithEmptyBody")
    private static boolean checkForRoot() {
        if (Platform.isLinux()) {
            // The effective uid from /proc, in Java: no shell (an image may have no bash), and no
            // wait on a command that never started.
            try {
                for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
                    if (line.startsWith("Uid:")) {
                        String[] ids = line.substring(4).trim().split("\\s+");
                        return ids.length > 1 && ids[1].equals("0");
                    }
                }
            } catch (Exception e) {
                e.printStackTrace();
            }

        } else {
            return true;
        }
        return false;
    }

    public static boolean isRoot() {
        return isRoot;
    }
}
