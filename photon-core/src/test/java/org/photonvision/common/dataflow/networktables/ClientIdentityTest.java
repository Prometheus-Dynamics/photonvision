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

package org.photonvision.common.dataflow.networktables;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import org.photonvision.common.configuration.NetworkConfig;

/** The name a coprocessor uses on NetworkTables. */
public class ClientIdentityTest {
    private static NetworkConfig saved(String hostname) {
        var config = new NetworkConfig();
        config.hostname = hostname;
        return config;
    }

    @Test
    public void anUnmanagedDeviceUsesItsActualHostnameNotTheSavedDefault() {
        assertEquals(
                "raze-7f2a",
                NetworkTablesManager.clientIdentity(saved("photonvision"), false, "raze-7f2a"));
    }

    @Test
    public void aManagedDeviceUsesTheSavedHostnameItApplies() {
        assertEquals(
                "front-cam", NetworkTablesManager.clientIdentity(saved("front-cam"), true, "photonvision"));
    }

    @Test
    public void aManagedDeviceWithNoSavedNameUsesItsActualHostname() {
        assertEquals("raze-7f2a", NetworkTablesManager.clientIdentity(saved(" "), true, "raze-7f2a"));
    }

    @Test
    public void anUnreadableActualHostnameFallsBackToTheSavedOne() {
        assertEquals(
                "photonvision", NetworkTablesManager.clientIdentity(saved("photonvision"), false, ""));
        assertEquals("", NetworkTablesManager.clientIdentity(saved(""), false, null));
    }
}
