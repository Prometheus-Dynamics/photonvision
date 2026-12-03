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

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Maps a configured CSI camera path to the name Styx gives the same sensor. A camera configured on
 * a libcamera image keeps libcamera's device path (e.g. {@code /base/.../i2c@88000/ov9782@60}); on
 * Styx the sensor is named by its kernel driver and I2C address ({@code ov9782 (kernel driver i2c
 * 10-0060)}). The sensor model and the I2C address (the {@code @60} is hex 0x60, shown as 0060)
 * identify it on both.
 *
 * <p>Also resolves friendly display names for Lemnos-declared sensors ({@code lemnos:cam0-sensor} ->
 * {@code OV9782}) by querying {@code lemnos-ctl describe <dev>} once per sensor and caching the
 * result.
 */
public final class StyxCameras {
    private static final String LEMNOS_PREFIX = "lemnos:";
    private static final String LEMNOS_CTL = "/usr/bin/lemnos-ctl";
    private static final Pattern LIBCAMERA_PATH = Pattern.compile("/([A-Za-z0-9]+)@([0-9a-fA-F]+)$");
    private static final Pattern LEMNOS_DESCRIBE_HEADER = Pattern.compile("^\\S+\\s+\\(([^()]+)\\)");
    private static final long CACHE_NANOS = 2_000_000_000L;
    private static final long DRIVER_RETRY_NANOS = 5_000_000_000L;
    private static final long LEMNOS_CTL_TIMEOUT_MS = 2_000L;
    private static List<String> cachedNames = List.of();
    private static long cachedAt = Long.MIN_VALUE / 2;
    private static final Map<String, String> cachedDrivers = new HashMap<>();
    private static final Map<String, Long> driverRetryAfter = new HashMap<>();

    private StyxCameras() {}

    /** The Styx camera name for a configured path, or null when no Styx camera matches. */
    public static synchronized String resolve(String configuredPath) {
        if (configuredPath == null) return null;
        return resolve(configuredPath, names());
    }

    /**
     * Resolves friendly display names for the given Styx camera ids. For {@code lemnos:<dev>} ids,
     * queries {@code lemnos-ctl describe <dev>} (cached) and formats the sensor driver name (e.g.
     * {@code "OV9782"}), appending {@code " (<port>)"} only when multiple cameras share the same
     * driver. Falls back to the raw Styx name when no driver can be resolved.
     */
    public static Map<String, String> friendlyNames(List<String> styxNames) {
        return friendlyNames(styxNames, StyxCameras::describeLemnosDriver);
    }

    /** Package-private for unit tests. */
    static Map<String, String> friendlyNames(
            List<String> styxNames, Function<String, String> lemnosDriverLookup) {
        Map<String, String> rawDrivers = new LinkedHashMap<>();
        Map<String, Integer> driverCounts = new HashMap<>();
        for (String styxName : styxNames) {
            if (styxName == null || !styxName.startsWith(LEMNOS_PREFIX)) {
                continue;
            }
            String dev = styxName.substring(LEMNOS_PREFIX.length()).trim();
            if (dev.isEmpty()) continue;
            String driver = lemnosDriverLookup.apply(dev);
            if (driver != null) {
                String normalized = driver.trim().toUpperCase(Locale.ROOT);
                if (!normalized.isEmpty()) {
                    rawDrivers.put(styxName, normalized);
                    driverCounts.merge(normalized, 1, Integer::sum);
                }
            }
        }

        Map<String, String> result = new LinkedHashMap<>();
        for (String styxName : styxNames) {
            if (styxName == null) continue;
            String driver = rawDrivers.get(styxName);
            if (driver == null) {
                result.put(styxName, styxName);
            } else if (driverCounts.getOrDefault(driver, 0) > 1) {
                String dev = styxName.substring(LEMNOS_PREFIX.length()).trim();
                String port =
                        dev.endsWith("-sensor") && dev.length() > "-sensor".length()
                                ? dev.substring(0, dev.length() - "-sensor".length())
                                : dev;
                result.put(styxName, driver + " (" + port + ")");
            } else {
                result.put(styxName, driver);
            }
        }
        return result;
    }

    /** Parses the first line of {@code lemnos-ctl describe <dev>}, e.g. {@code cam0-sensor (ov9782)}. */
    static String parseLemnosDescribeDriver(String firstLine) {
        if (firstLine == null) return null;
        Matcher m = LEMNOS_DESCRIBE_HEADER.matcher(firstLine.trim());
        if (!m.find()) return null;
        String driver = m.group(1).trim();
        return driver.isEmpty() ? null : driver.toUpperCase(Locale.ROOT);
    }

    private static synchronized String describeLemnosDriver(String devName) {
        String cached = cachedDrivers.get(devName);
        if (cached != null) return cached;
        long now = System.nanoTime();
        Long retryAt = driverRetryAfter.get(devName);
        if (retryAt != null && now < retryAt) {
            return null;
        }
        String parsed = queryLemnosCtl(devName);
        if (parsed != null) {
            cachedDrivers.put(devName, parsed);
            driverRetryAfter.remove(devName);
            return parsed;
        }
        driverRetryAfter.put(devName, now + DRIVER_RETRY_NANOS);
        return null;
    }

    private static String queryLemnosCtl(String devName) {
        Process proc = null;
        try {
            proc =
                    new ProcessBuilder(LEMNOS_CTL, "describe", devName)
                            .redirectErrorStream(true)
                            .start();
            String firstLine;
            try (BufferedReader reader =
                    new BufferedReader(
                            new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8))) {
                firstLine = reader.readLine();
                while (reader.readLine() != null) {
                    // Drain remaining stdout so lemnos-ctl never hits SIGPIPE / exit 1.
                }
            }
            if (!proc.waitFor(LEMNOS_CTL_TIMEOUT_MS, TimeUnit.MILLISECONDS)) {
                proc.destroyForcibly();
                return null;
            }
            if (proc.exitValue() != 0) {
                return null;
            }
            return parseLemnosDescribeDriver(firstLine);
        } catch (IOException | RuntimeException e) {
            return null;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return null;
        } finally {
            if (proc != null && proc.isAlive()) {
                proc.destroyForcibly();
            }
        }
    }

    /** The names Styx lists, probed at most every two seconds. */
    private static List<String> names() {
        long now = System.nanoTime();
        if (now - cachedAt > CACHE_NANOS) {
            cachedAt = now;
            try {
                StyxJNI.load();
                cachedNames = List.of(StyxJNI.listCameras());
            } catch (IOException | RuntimeException | UnsatisfiedLinkError e) {
                cachedNames = List.of();
            }
        }
        return cachedNames;
    }

    /** The matching rule, on given names (exposed for tests). */
    static String resolve(String configuredPath, List<String> names) {
        if (names.contains(configuredPath)) return configuredPath;
        Matcher m = LIBCAMERA_PATH.matcher(configuredPath);
        if (!m.find()) return null;
        String sensor = m.group(1).toLowerCase(Locale.ROOT);
        String address = String.format(Locale.ROOT, "%04x", Integer.parseInt(m.group(2), 16));
        for (String name : names) {
            String lower = name.toLowerCase(Locale.ROOT);
            if (lower.contains(sensor) && lower.contains("-" + address)) return name;
        }
        return null;
    }
}
