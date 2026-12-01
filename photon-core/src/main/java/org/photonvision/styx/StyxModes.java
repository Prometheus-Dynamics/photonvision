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

import java.util.ArrayList;
import java.util.List;

/**
 * A camera's modes as the Styx service lists them ({@link StyxJNI#listModes}): a sensor's modes,
 * or a V4L2 node's sizes in each format and its stepwise or continuous size ranges.
 */
public final class StyxModes {
    private StyxModes() {}

    /** One size the camera runs. {@code maxFpsMilli} is 0 when the service does not know it. */
    public record Mode(int width, int height, int maxFpsMilli, String format, boolean current) {}

    /** A V4L2 node's size range in one format: a size on its step grid is the node's. */
    public record Range(
            int minWidth,
            int minHeight,
            int maxWidth,
            int maxHeight,
            int stepWidth,
            int stepHeight,
            int maxFpsMilli,
            String format,
            boolean current) {
        /** Whether {@code width x height} is on the range's grid. */
        public boolean holds(int width, int height) {
            return width >= minWidth
                    && width <= maxWidth
                    && height >= minHeight
                    && height <= maxHeight
                    && (width - minWidth) % Math.max(stepWidth, 1) == 0
                    && (height - minHeight) % Math.max(stepHeight, 1) == 0;
        }
    }

    /** The listing: modes and ranges. */
    public record Listing(List<Mode> modes, List<Range> ranges) {}

    /**
     * Reads {@link StyxJNI#listModes}'s lines: {@code mode <W> <H> <maxFpsMilli> <format|->
     * <current 0|1>} and {@code range <minW> <minH> <maxW> <maxH> <stepW> <stepH> <maxFpsMilli>
     * <format|-> <current 0|1>}. Lines it does not read are passed over.
     */
    public static Listing parse(String[] lines) {
        var modes = new ArrayList<Mode>();
        var ranges = new ArrayList<Range>();
        for (String line : lines) {
            String[] w = line.trim().split("\\s+");
            try {
                if (w.length == 6 && w[0].equals("mode")) {
                    modes.add(
                            new Mode(
                                    Integer.parseInt(w[1]),
                                    Integer.parseInt(w[2]),
                                    Integer.parseInt(w[3]),
                                    w[4].equals("-") ? null : w[4],
                                    w[5].equals("1")));
                } else if (w.length == 10 && w[0].equals("range")) {
                    ranges.add(
                            new Range(
                                    Integer.parseInt(w[1]),
                                    Integer.parseInt(w[2]),
                                    Integer.parseInt(w[3]),
                                    Integer.parseInt(w[4]),
                                    Integer.parseInt(w[5]),
                                    Integer.parseInt(w[6]),
                                    Integer.parseInt(w[7]),
                                    w[8].equals("-") ? null : w[8],
                                    w[9].equals("1")));
                }
            } catch (NumberFormatException e) {
                // A line this build does not read.
            }
        }
        return new Listing(List.copyOf(modes), List.copyOf(ranges));
    }

    /**
     * The rates offered for a mode whose fastest is {@code maxFpsMilli}: 30, 60 and 120 where the
     * mode reaches them, and its fastest whole rate. A mode of unknown rate offers 30.
     */
    public static List<Integer> rates(int maxFpsMilli) {
        var out = new ArrayList<Integer>();
        int max = maxFpsMilli / 1000;
        if (max <= 0) {
            out.add(30);
            return out;
        }
        for (int fps : new int[] {30, 60, 120}) {
            if (fps <= max) out.add(fps);
        }
        if (out.isEmpty() || out.get(out.size() - 1) != max) out.add(max);
        return out;
    }
}
