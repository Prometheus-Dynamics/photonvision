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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.photonvision.PhotonVersion;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.LoadJNI.JNITypes;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.common.configuration.PhotonConfiguration;
import org.photonvision.common.dataflow.networktables.NetworkTablesManager;
import org.photonvision.common.hardware.OsImageData;
import org.photonvision.common.hardware.Platform;
import org.photonvision.common.networking.NetworkManager;
import org.photonvision.common.networking.NetworkUtils;
import org.photonvision.styx.StyxBackend;
import org.photonvision.vision.processes.VisionModule;
import org.photonvision.vision.processes.VisionSourceManager;

@Json
public class UIPhotonConfiguration {
    public List<UICameraConfiguration> cameraSettings;
    public UIProgramSettings settings;

    public UIPhotonConfiguration(
            UIProgramSettings settings, List<UICameraConfiguration> cameraSettings) {
        this.cameraSettings = cameraSettings;
        this.settings = settings;
    }

    public static UIPhotonConfiguration programStateToUi(PhotonConfiguration c) {
        return new UIPhotonConfiguration(
                new UIProgramSettings(
                        new UINetConfig(
                                c.getNetworkConfig(),
                                NetworkUtils.getAllActiveWiredInterfaces(),
                                NetworkManager.getInstance().networkingIsDisabled),
                        new UILightingConfig(
                                c.getHardwareSettings().ledBrightnessPercentage,
                                !c.getHardwareConfig().ledPins.isEmpty()),
                        new UIGeneralSettings(
                                PhotonVersion.versionString,
                                OsImageData.IMAGE_METADATA.isPresent()
                                        ? OsImageData.IMAGE_METADATA.get().commitTag()
                                        : "",
                                // TODO add support for other types of GPU accel
                                LoadJNI.hasLoaded(JNITypes.LIBCAMERA) ? "Zerocopy Libcamera Working" : "",
                                StyxBackend.enabled() ? StyxBackend.processingLabel() : "",
                                LoadJNI.hasLoaded(JNITypes.MRCAL),
                                c.getNeuralNetworkProperties().getModels(),
                                NeuralNetworkModelManager.getInstance().getSupportedBackends(),
                                c.getHardwareConfig().deviceName.isEmpty()
                                        ? Platform.getHardwareModel()
                                        : c.getHardwareConfig().deviceName,
                                platformLabel(Path.of("/etc/os-release")),
                                Platform.getNativePlatform(),
                                NetworkTablesManager.getInstance().conflictingHostname,
                                NetworkTablesManager.getInstance().conflictingCameras),
                        c.getFieldLayout()),
                VisionSourceManager.getInstance().getVisionModules().stream()
                        .map(VisionModule::toUICameraConfig)
                        .toList());
    }

    /**
     * The Platform line the UI shows: the OS the image says it is ({@code PRETTY_NAME} in os-release)
     * with the platform's architecture, else the platform's own name. Only the label: {@link
     * Platform} itself still decides behaviour (it calls a Raspberry Pi kernel "Raspbian" whatever
     * image runs on it).
     */
    static String platformLabel(Path osRelease) {
        try {
            for (String line : Files.readAllLines(osRelease)) {
                if (line.startsWith("PRETTY_NAME=")) {
                    String name = line.substring("PRETTY_NAME=".length()).strip();
                    if (name.length() >= 2 && name.startsWith("\"") && name.endsWith("\"")) {
                        name = name.substring(1, name.length() - 1);
                    }
                    if (!name.isBlank()) {
                        String arch = Platform.getNativePlatform();
                        return arch.isEmpty() ? name : name + " (" + arch + ")";
                    }
                }
            }
        } catch (Exception e) {
            // No os-release: the platform's name.
        }
        return Platform.getPlatformName();
    }
}
