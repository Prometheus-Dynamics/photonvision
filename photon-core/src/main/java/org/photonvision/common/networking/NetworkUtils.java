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

package org.photonvision.common.networking;

import io.avaje.jsonb.Json;
import java.io.IOException;
import java.net.NetworkInterface;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.hardware.Platform;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.ShellExec;

public class NetworkUtils {
    private static final Logger logger = new Logger(NetworkUtils.class, LogGroup.General);

    public enum NMType {
        NMTYPE_ETHERNET("ethernet"),
        NMTYPE_WIFI("wifi"),
        NMTYPE_UNKNOWN("");

        NMType(String id) {
            identifier = id;
        }

        private final String identifier;

        public static NMType typeForString(String s) {
            for (var t : NMType.values()) {
                if (t.identifier.equals(s)) {
                    return t;
                }
            }
            return NMTYPE_UNKNOWN;
        }
    }

    /**
     * Contains data about network devices retrieved from "nmcli device show"
     *
     * @param connName The human-readable name used by "nmcli con"
     * @param devName The underlying device name, used by dhclient
     * @param nmType The NetworkManager device type
     */
    @Json
    public static record NMDeviceInfo(String connName, String devName, NMType nmType) {
        public NMDeviceInfo(String connName, String devName, String nmType) {
            this(connName, devName, NMType.typeForString(nmType));
        }
    }

    /** Whether nmcli is on this machine: looked up once on PATH, with no command run. */
    private static final boolean NMCLI = Platform.isLinux() && onPath("nmcli");

    /**
     * Whether nmcli is installed. Without it PhotonVision does not manage the network (an image with
     * no NetworkManager leaves the network to the image).
     */
    public static boolean nmcliIsInstalled() {
        return NMCLI;
    }

    static boolean onPath(String name) {
        String path = System.getenv("PATH");
        String dirs = (path == null ? "" : path + ":") + "/usr/bin:/bin:/usr/sbin:/sbin";
        for (String dir : dirs.split(":")) {
            if (!dir.isEmpty() && Files.isExecutable(Path.of(dir, name))) return true;
        }
        return false;
    }

    private static List<NMDeviceInfo> allInterfaces = null;
    private static long lastReadTimestamp = 0;
    private static long timeout = 5000; // milliseconds
    private static long retry = 500; // milliseconds

    public static synchronized List<NMDeviceInfo> getAllInterfaces() {
        var start = System.currentTimeMillis();
        if (start - lastReadTimestamp < 5000) {
            return allInterfaces;
        }
        var ret = new ArrayList<NMDeviceInfo>();

        // Without nmcli there are no NetworkManager devices to list: no command, no error.
        if (Platform.isLinux() && nmcliIsInstalled()) {
            String out = null;
            try {
                var shell = new ShellExec(true, false);
                boolean networkManagerRunning = false;
                boolean tryagain = true;

                do {
                    shell.executeBashCommand(
                            "nmcli -t -f GENERAL.CONNECTION,GENERAL.DEVICE,GENERAL.TYPE,GENERAL.STATE device show",
                            true,
                            true);
                    // nmcli returns an error of 8 if NetworkManager isn't running
                    networkManagerRunning = shell.getExitCode() != 8;
                    tryagain = System.currentTimeMillis() - start < timeout;
                    if (!networkManagerRunning && tryagain) {
                        logger.debug("NetworkManager not running, retrying in " + (retry) + " milliseconds");
                        Thread.sleep(retry);
                    }
                } while (!networkManagerRunning && tryagain);

                timeout = 0; // only try once after the first time

                if (networkManagerRunning) {
                    out = shell.getOutput();
                } else {
                    logger.error(
                            "Timed out trying to reach NetworkManager, may not be able to configure networking");
                }

            } catch (IOException e) {
                logger.error("IO Exception occurred when calling nmcli to get network interfaces!", e);
            } catch (InterruptedException e) {
                logger.error("Interrupted while waiting for NetworkManager", e);
            }
            if (out != null) {
                Pattern pattern =
                        Pattern.compile(
                                "GENERAL.CONNECTION:(.*)\nGENERAL.DEVICE:(.*)\nGENERAL.TYPE:(.*)\nGENERAL.STATE:(.*)");
                Matcher matcher = pattern.matcher(out);
                while (matcher.find()) {
                    if (!matcher.group(2).equals("lo") && !matcher.group(4).contains("unmanaged")) {
                        // only include non-loopback devices that NetworkManager manages (e.g. not a
                        // USB gadget interface like usb0 that is deliberately left unmanaged)
                        ret.add(new NMDeviceInfo(matcher.group(1), matcher.group(2), matcher.group(3)));
                    }
                }
            }
        }
        if (!ret.equals(allInterfaces)) {
            if (ret.isEmpty() && nmcliIsInstalled()) {
                logger.error("Unable to identify network interfaces!");
            } else {
                logger.debug("Found network interfaces: " + ret);
            }
            allInterfaces = ret;
        }
        lastReadTimestamp = System.currentTimeMillis();

        return ret;
    }

    /**
     * Returns an immutable list of active network interfaces.
     *
     * @return The list.
     */
    public static List<NMDeviceInfo> getAllActiveInterfaces() {
        // Seems like if an interface exists but isn't actually connected, the connection name will be
        // an empty string. Check here and only return connections with non-empty names
        return getAllInterfaces().stream().filter(it -> !it.connName.trim().isEmpty()).toList();
    }

    /**
     * Returns an immutable list of all wired network interfaces.
     *
     * @return The list.
     */
    public static List<NMDeviceInfo> getAllWiredInterfaces() {
        return getAllInterfaces().stream()
                .filter(it -> it.nmType.equals(NMType.NMTYPE_ETHERNET))
                .toList();
    }

    /**
     * Returns an immutable list of all wired and active network interfaces.
     *
     * @return The list.
     */
    public static List<NMDeviceInfo> getAllActiveWiredInterfaces() {
        return getAllWiredInterfaces().stream().filter(it -> !it.connName.isBlank()).toList();
    }

    public static NMDeviceInfo getNMinfoForConnName(String connName) {
        for (NMDeviceInfo info : getAllActiveInterfaces()) {
            if (info.connName.equals(connName)) {
                return info;
            }
        }
        return null;
    }

    public static NMDeviceInfo getNMinfoForDevName(String devName) {
        for (NMDeviceInfo info : getAllActiveInterfaces()) {
            if (info.devName.equals(devName)) {
                return info;
            }
        }
        logger.warn("Could not find a match for network device " + devName);
        return null;
    }

    public static String getActiveConnection(String devName) {
        var shell = new ShellExec(true, true);
        try {
            shell.executeBashCommand(
                    "nmcli -g GENERAL.CONNECTION dev show \"" + devName + "\"", true, false);
            return shell.getOutput().strip();
        } catch (Exception e) {
            logger.error("Exception from nmcli!");
        }
        return "";
    }

    public static boolean connDoesNotExist(String connName) {
        var shell = new ShellExec(true, true);
        try {
            shell.executeBashCommand(
                    "nmcli -g GENERAL.STATE connection show \"" + connName + "\"", true, false);
            return (shell.getExitCode() == 10);
        } catch (Exception e) {
            logger.error("Exception from nmcli!");
        }
        return false;
    }

    public static String getIPAddresses(String iFaceName) {
        if (iFaceName == null || iFaceName.isBlank()) {
            return "";
        }
        List<String> addresses = new ArrayList<String>();
        try {
            var iFace = NetworkInterface.getByName(iFaceName);
            if (iFace != null && iFace.isUp()) {
                for (var addr : iFace.getInterfaceAddresses()) {
                    var addrStr = addr.getAddress().toString();
                    if (addrStr.startsWith("/")) {
                        addrStr = addrStr.substring(1);
                    }
                    addrStr = addrStr + "/" + addr.getNetworkPrefixLength();
                    addresses.add(addrStr);
                }
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
        return String.join(", ", addresses);
    }

    /**
     * Gets a MAC address of a network interface. On devices where networking is managed by
     * PhotonVision, this will return the MAC address of the configured interface. Otherwise, this
     * will attempt to search for the network interface in current use and use that interface's MAC
     * address, and if that fails, it will return a MAC address from the first network interface with
     * a MAC address, as sorted by {@link NetworkInterface#networkInterfaces()}.
     *
     * @return The MAC address.
     */
    /** One network interface as {@link #chooseMacAddress} sees it. */
    record Iface(String name, boolean up, boolean loopback, byte[] mac) {}

    /**
     * This device's MAC address, for the coprocessor table: the configured interface's, else the
     * interface with the default route, else the first interface that is up, not loopback and has a
     * hardware address. Empty when there is none. Never throws.
     */
    public static String getMacAddress() {
        try {
            String configured = "";
            try {
                configured =
                        ConfigProvider.getInstance().getConfig().getNetworkConfig().networkManagerIface;
            } catch (Exception e) {
                // No config yet: no configured interface.
            }
            List<Iface> ifaces = new ArrayList<>();
            for (var iface : NetworkInterface.networkInterfaces().toList()) {
                try {
                    ifaces.add(
                            new Iface(
                                    iface.getName(), iface.isUp(), iface.isLoopback(), iface.getHardwareAddress()));
                } catch (Exception e) {
                    // An interface that went away while listed.
                }
            }
            return chooseMacAddress(
                    configured, defaultRouteInterface(Path.of("/proc/net/route")), ifaces);
        } catch (Exception e) {
            logger.debug("No MAC address: " + e);
            return "";
        }
    }

    /**
     * The MAC address of {@code configured} if it has one, else of {@code defaultRoute}'s interface,
     * else of the first interface that is up, not loopback and has one, formatted as {@code
     * AA-BB-CC-DD-EE-FF}. Empty when none has one.
     */
    static String chooseMacAddress(String configured, String defaultRoute, List<Iface> ifaces) {
        for (String wanted : new String[] {configured, defaultRoute}) {
            if (wanted == null || wanted.isBlank()) continue;
            for (Iface iface : ifaces) {
                if (iface.name().equals(wanted) && hasMac(iface)) return formatMacAddress(iface.mac());
            }
        }
        for (Iface iface : ifaces) {
            if (iface.up() && !iface.loopback() && hasMac(iface)) return formatMacAddress(iface.mac());
        }
        return "";
    }

    private static boolean hasMac(Iface iface) {
        if (iface.mac() == null || iface.mac().length == 0) return false;
        for (byte b : iface.mac()) {
            if (b != 0) return true;
        }
        return false;
    }

    /**
     * This device's hostname as the kernel has it now ({@code /proc/sys/kernel/hostname} on Linux,
     * else the local host's name). Empty when it cannot be read. Never throws.
     */
    public static String actualHostname() {
        if (Platform.isLinux()) {
            String name = readHostname(Path.of("/proc/sys/kernel/hostname"));
            if (!name.isEmpty()) return name;
        }
        try {
            return java.net.InetAddress.getLocalHost().getHostName().trim();
        } catch (Exception e) {
            return "";
        }
    }

    /** The first line of {@code file}, trimmed, or empty. */
    static String readHostname(Path file) {
        try {
            var lines = Files.readAllLines(file);
            return lines.isEmpty() ? "" : lines.get(0).trim();
        } catch (Exception e) {
            return "";
        }
    }

    /** The interface of this device's default route now, or empty. */
    public static String currentInterface() {
        return Platform.isLinux() ? defaultRouteInterface(Path.of("/proc/net/route")) : "";
    }

    /**
     * The interface of the default route with the lowest metric in {@code route} (the kernel's {@code
     * /proc/net/route}), or empty.
     */
    static String defaultRouteInterface(Path route) {
        String best = "";
        long bestMetric = Long.MAX_VALUE;
        try {
            for (String line : Files.readAllLines(route)) {
                String[] f = line.trim().split("\\s+");
                // Iface Destination Gateway Flags RefCnt Use Metric Mask ...
                if (f.length < 8 || f[0].equals("Iface")) continue;
                if (!f[1].equals("00000000") || !f[7].equals("00000000")) continue;
                long metric;
                try {
                    metric = Long.parseLong(f[6]);
                } catch (NumberFormatException e) {
                    continue;
                }
                if (metric < bestMetric) {
                    bestMetric = metric;
                    best = f[0];
                }
            }
        } catch (Exception e) {
            return "";
        }
        return best;
    }

    private static String formatMacAddress(byte[] mac) {
        return HexFormat.ofDelimiter("-").withUpperCase().formatHex(mac);
    }
}
