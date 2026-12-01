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

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import org.junit.jupiter.api.Test;

public class StyxModesTest {
    @Test
    public void sensorModesAndV4l2SizesAndRangesRead() {
        var listing =
                StyxModes.parse(
                        new String[] {
                            "mode 1280 800 120600 GREY 1",
                            "mode 640 400 259800 - 0",
                            "range 16 16 1920 1080 16 8 60000 MJPG 0",
                            "something newer",
                            "mode 1 2",
                        });
        assertEquals(
                List.of(
                        new StyxModes.Mode(1280, 800, 120600, "GREY", true),
                        new StyxModes.Mode(640, 400, 259800, null, false)),
                listing.modes());
        assertEquals(1, listing.ranges().size());
        var range = listing.ranges().get(0);
        assertTrue(range.holds(1280, 720));
        assertFalse(range.holds(1281, 720), "off the step grid");
        assertFalse(range.holds(1920, 1088), "past the range");
    }

    @Test
    public void ratesReachTheModesFastest() {
        assertEquals(List.of(30, 60, 120), StyxModes.rates(120600));
        assertEquals(List.of(30, 60, 120, 259), StyxModes.rates(259800));
        assertEquals(List.of(30, 45), StyxModes.rates(45000));
        assertEquals(List.of(15), StyxModes.rates(15000));
        assertEquals(List.of(30), StyxModes.rates(0));
    }
}
