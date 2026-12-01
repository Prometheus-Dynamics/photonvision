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

import io.avaje.jsonb.Json;
import java.util.List;
import org.photonvision.common.configuration.NetworkConfig;
import org.photonvision.common.networking.NetworkUtils;
import org.photonvision.common.networking.NetworkUtils.NMDeviceInfo;

@Json
public class UINetConfig extends NetworkConfig {
    // Constructor for JSON to allow all properties to be set directly
    public UINetConfig() {
        this.canManage = this.deviceCanManageNetwork();
    }

    public UINetConfig(
            NetworkConfig config, List<NMDeviceInfo> networkInterfaceNames, boolean networkingDisabled) {
        super(config);
        this.networkInterfaceNames = networkInterfaceNames;
        this.networkingDisabled = networkingDisabled;
        this.canManage = this.deviceCanManageNetwork();
        this.actualHostname = NetworkUtils.actualHostname();
        this.currentInterface = NetworkUtils.currentInterface();
        this.currentAddresses = NetworkUtils.getIPAddresses(this.currentInterface);
    }

    public List<NMDeviceInfo> networkInterfaceNames;
    public boolean networkingDisabled;

    @Json.Ignore(serialize = true)
    public boolean canManage;

    /** The hostname the device has now (shown when PhotonVision does not manage the network). */
    @Json.Ignore(serialize = true)
    public String actualHostname = "";

    /** The default route's interface now, and its addresses (shown read-only when not managed). */
    @Json.Ignore(serialize = true)
    public String currentInterface = "";

    @Json.Ignore(serialize = true)
    public String currentAddresses = "";
}
