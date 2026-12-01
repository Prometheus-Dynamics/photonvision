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

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.photonvision.common.networking.NetworkUtils.Iface;

/** The interfaces of a Raze: wired end0, Lemnos' lemnos0 (no hardware address), wlan0, lo. */
public class NetworkUtilsTest {
    private static final byte[] END0 = {0x2c, (byte) 0xcf, 0x67, 0x01, 0x02, 0x03};
    private static final byte[] WLAN0 = {(byte) 0xd8, 0x3a, (byte) 0xdd, 0x0a, 0x0b, 0x0c};
    private static final List<Iface> RAZE =
            List.of(
                    new Iface("lo", true, true, null),
                    new Iface("lemnos0", true, false, new byte[0]),
                    new Iface("end0", true, false, END0),
                    new Iface("wlan0", true, false, WLAN0));

    @Test
    public void theConfiguredInterfaceWins() {
        assertEquals("D8-3A-DD-0A-0B-0C", NetworkUtils.chooseMacAddress("wlan0", "end0", RAZE));
    }

    @Test
    public void theDefaultRouteIsNextWhenNothingIsConfigured() {
        assertEquals("2C-CF-67-01-02-03", NetworkUtils.chooseMacAddress("", "end0", RAZE));
        assertEquals("D8-3A-DD-0A-0B-0C", NetworkUtils.chooseMacAddress(null, "wlan0", RAZE));
    }

    @Test
    public void aConfiguredInterfaceWithoutAnAddressFallsThrough() {
        // lemnos0 has no hardware address; eth0 does not exist on this device.
        assertEquals("2C-CF-67-01-02-03", NetworkUtils.chooseMacAddress("lemnos0", "end0", RAZE));
        assertEquals("2C-CF-67-01-02-03", NetworkUtils.chooseMacAddress("eth0", "", RAZE));
    }

    @Test
    public void allZeroDownAndLoopbackAreSkippedAndNoneIsEmpty() {
        List<Iface> none =
                List.of(
                        new Iface("lo", true, true, new byte[] {1, 2, 3, 4, 5, 6}),
                        new Iface("end0", false, false, END0),
                        new Iface("lemnos0", true, false, new byte[6]));
        assertEquals("", NetworkUtils.chooseMacAddress("", "", none));
        assertEquals("", NetworkUtils.chooseMacAddress("eth0", "eth0", List.of()));
        // A down interface still counts when it is the one asked for.
        assertEquals("2C-CF-67-01-02-03", NetworkUtils.chooseMacAddress("end0", "", none));
    }

    @Test
    public void theDefaultRouteWithTheLowestMetricIsFound(@TempDir Path dir) throws Exception {
        Path route = dir.resolve("route");
        Files.writeString(
                route,
                "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
                        + "wlan0\t00000000\t0101A8C0\t0003\t0\t0\t600\t00000000\t0\t0\t0\n"
                        + "end0\t00000000\t01020A0A\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
                        + "end0\t00020A0A\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0\n"
                        + "lemnos0\t0000FEA9\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n");
        assertEquals("end0", NetworkUtils.defaultRouteInterface(route));
        Files.writeString(
                route,
                "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
                        + "lemnos0\t0000FEA9\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n");
        assertEquals("", NetworkUtils.defaultRouteInterface(route));
        assertEquals("", NetworkUtils.defaultRouteInterface(dir.resolve("missing")));
    }

    @Test
    public void getMacAddressNeverThrows() {
        NetworkUtils.getMacAddress();
    }

    @Test
    public void readHostnameTakesTheFirstLineTrimmed(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("hostname");
        Files.writeString(file, "raze-7f2a \n");
        assertEquals("raze-7f2a", NetworkUtils.readHostname(file));
    }

    @Test
    public void readHostnameIsEmptyForAMissingOrEmptyFile(@TempDir Path dir) throws Exception {
        assertEquals("", NetworkUtils.readHostname(dir.resolve("absent")));
        Path empty = dir.resolve("empty");
        Files.writeString(empty, "");
        assertEquals("", NetworkUtils.readHostname(empty));
    }

    @Test
    public void actualHostnameNeverThrows() {
        NetworkUtils.actualHostname();
        NetworkUtils.currentInterface();
    }
}
