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

package org.photonvision.common.hardware.metrics;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.photonvision.common.util.ShellExec;

public class SystemMonitorRaspberryPi extends SystemMonitor {
    private final ShellExec runCommand = new ShellExec(true, true);
    private static final boolean HAS_VCGENCMD = onPath("vcgencmd");

    private static boolean onPath(String name) {
        String path = System.getenv("PATH");
        if (path == null) return false;
        for (String dir : path.split(":")) {
            if (!dir.isEmpty() && Files.isExecutable(Path.of(dir, name))) return true;
        }
        return false;
    }

    /**
     * Where the firmware's throttled bits are read without vcgencmd: the Raspberry Pi firmware
     * driver's {@code get_throttled} attribute (hex), found once. Null when this kernel has none.
     */
    private static final Path THROTTLED = findThrottled(Path.of("/sys/devices/platform"));

    /**
     * Without the firmware's bits: the raspberrypi-hwmon sensor ({@code rpi_volt}), whose {@code
     * in0_lcrit_alarm} is the under-voltage bit alone. Null when this kernel has none.
     */
    private static final Path UNDER_VOLTAGE = findUnderVoltage(Path.of("/sys/class/hwmon"));

    /** Reported when neither vcgencmd nor the kernel says anything about throttling. */
    static final String NOT_AVAILABLE = "Not available";

    @Override
    public String getCpuThrottleReason() {
        String output = vcgencmd("get_throttled");
        if (!output.isBlank()) {
            try {
                return decodeThrottled(Integer.decode(output));
            } catch (NumberFormatException e) {
                logger.warn("Could not parse return value: " + output);
            }
        }
        return throttleFromKernel(THROTTLED, UNDER_VOLTAGE);
    }

    /** The firmware's throttled bits as PV names them, the most pressing first. */
    static String decodeThrottled(int state) {
        if ((state & 0x01) != 0) {
            return "LOW VOLTAGE";
        } else if ((state & 0x08) != 0) {
            return "HIGH TEMP";
        } else if ((state & 0x10000) != 0) {
            return "Prev. Low Voltage";
        } else if ((state & 0x80000) != 0) {
            return "Prev. High Temp";
        }
        return "None";
    }

    /**
     * The throttle state from the kernel: the firmware's bits when {@code throttled} is readable,
     * else under-voltage alone from {@code underVoltage} (temperature is not known then, and the
     * answer says so), else {@link #NOT_AVAILABLE}.
     */
    static String throttleFromKernel(Path throttled, Path underVoltage) {
        if (throttled != null) {
            try {
                String text = Files.readString(throttled).strip();
                if (text.startsWith("0x") || text.startsWith("0X")) text = text.substring(2);
                return decodeThrottled(Integer.parseUnsignedInt(text, 16));
            } catch (Exception e) {
                // Fall through to the voltage alarm.
            }
        }
        if (underVoltage != null) {
            try {
                return Files.readString(underVoltage).strip().equals("1")
                        ? "LOW VOLTAGE"
                        : "None (voltage only; temperature not reported)";
            } catch (Exception e) {
                // Fall through.
            }
        }
        return NOT_AVAILABLE;
    }

    /**
     * The firmware driver's {@code get_throttled}: under {@code platform}, in a device directory
     * whose name has "firmware" in it, at the top or one level down ({@code soc/soc:firmware} on a
     * Pi 4, {@code axi/axi:firmware} or similar elsewhere). Null if none.
     */
    static Path findThrottled(Path platform) {
        try (var top = Files.newDirectoryStream(platform)) {
            for (Path dir : top) {
                Path found = throttledIn(dir);
                if (found != null) return found;
                if (!Files.isDirectory(dir)) continue;
                try (var below = Files.newDirectoryStream(dir)) {
                    for (Path sub : below) {
                        found = throttledIn(sub);
                        if (found != null) return found;
                    }
                } catch (Exception e) {
                    // An unreadable directory has no attribute for us.
                }
            }
        } catch (Exception e) {
            return null;
        }
        return null;
    }

    private static Path throttledIn(Path dir) {
        if (!dir.getFileName().toString().contains("firmware")) return null;
        Path attr = dir.resolve("get_throttled");
        return Files.isReadable(attr) ? attr : null;
    }

    /** The {@code rpi_volt} hwmon's {@code in0_lcrit_alarm} under {@code hwmon}, or null. */
    static Path findUnderVoltage(Path hwmon) {
        try (var all = Files.newDirectoryStream(hwmon)) {
            for (Path dir : all) {
                try {
                    if (Files.readString(dir.resolve("name")).strip().equals("rpi_volt")) {
                        Path alarm = dir.resolve("in0_lcrit_alarm");
                        if (Files.isReadable(alarm)) return alarm;
                    }
                } catch (Exception e) {
                    // Not this one.
                }
            }
        } catch (Exception e) {
            return null;
        }
        return null;
    }

    @Override
    public double getGpuMem() {
        String output = vcgencmd("get_mem gpu");
        if (!output.isBlank()) {
            return Integer.parseInt(output);
        }
        return -1.0;
    }

    @Override
    public double getGpuMemUtil() {
        String output = vcgencmd("get_mem malloc");
        if (!output.isBlank()) {
            return Integer.parseInt(output);
        }
        return -1.0;
    }

    private String vcgencmd(String cmd) {
        if (cmd.isBlank()) {
            return "";
        }
        if (!HAS_VCGENCMD) {
            // Not on this image (e.g. busybox only): no metric, and no error on every poll.
            return "";
        }
        String command = "vcgencmd " + cmd;
        try {
            runCommand.executeBashCommand(command, true, false);
            String output = runCommand.getOutput();
            if (runCommand.getExitCode() != 0 || output == null) {
                logger.error("Bad response from vcgencmd: " + output);
                return "";
            }
            String[] parts = output.split("=");
            if (parts.length < 2) {
                logger.error("Bad response from vcgencmd: " + output);
                return "";
            }
            return parts[1].strip().replaceAll("[^\\d.]$", "");
        } catch (IOException e) {
            logger.error("Could not run `vcgencmd`!", e);
            return "";
        }
    }
}
