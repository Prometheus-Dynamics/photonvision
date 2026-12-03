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

package org.photonvision.vision.processes;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.photonvision.common.configuration.CameraConfiguration;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.vision.camera.PVCameraInfo;
import org.wpilib.vision.camera.UsbCameraInfo;

/**
 * A camera the board declares (Styx backend, {@code lemnos:} id) is active on first boot; a user's
 * deactivation sticks; other cameras keep the stock behaviour. No camera is opened and no native
 * library is loaded.
 */
public class BoardCameraActivationTest {
    @BeforeEach
    public void clearConfig() {
        ConfigProvider.getInstance().clearConfig();
    }

    /** Records the board cameras it would assign, without opening a camera. */
    private static class RecordingVsm extends VisionSourceManager {
        List<PVCameraInfo> testCameras = new ArrayList<>();

        @Override
        protected List<PVCameraInfo> getConnectedCameras() {
            return testCameras;
        }

        final List<String> assigned = new ArrayList<>();

        @Override
        public synchronized boolean assignUnmatchedCamera(PVCameraInfo cameraInfo) {
            assigned.add(cameraInfo.uniquePath());
            return true;
        }
    }

    private static final PVCameraInfo BOARD_CAM =
            PVCameraInfo.fromCSICameraInfo("lemnos:cam0-sensor", "lemnos:cam0-sensor");

    @Test
    public void aBoardCameraWithNoConfigIsAssignedOnceAtFirstSight() {
        try (var vsm = new RecordingVsm()) {
            vsm.registerLoadedConfigs(List.of());
            vsm.testCameras = List.of(BOARD_CAM);
            vsm.activateBoardCameras();
            vsm.activateBoardCameras();
            assertEquals(List.of("lemnos:cam0-sensor"), vsm.assigned);
        }
    }

    @Test
    public void aBoardCameraTheUserDeactivatedStaysDeactivated() {
        try (var vsm = new RecordingVsm()) {
            var config = new CameraConfiguration(BOARD_CAM);
            config.deactivated = true;
            vsm.registerLoadedConfigs(List.of(config));
            vsm.testCameras = List.of(BOARD_CAM);
            vsm.activateBoardCameras();
            assertEquals(List.of(), vsm.assigned);
            assertEquals(1, vsm.getVsmState().disabledConfigs.size());
        }
    }

    @Test
    public void aBoardCameraListedLaterIsAssignedWhenItAppears() {
        try (var vsm = new RecordingVsm()) {
            vsm.registerLoadedConfigs(List.of());
            vsm.activateBoardCameras();
            vsm.testCameras = List.of(BOARD_CAM);
            vsm.activateBoardCameras();
            assertEquals(List.of("lemnos:cam0-sensor"), vsm.assigned);
        }
    }

    @Test
    public void usbAndOtherStyxCamerasKeepTheStockBehaviour() {
        try (var vsm = new RecordingVsm()) {
            vsm.registerLoadedConfigs(List.of());
            var usb =
                    PVCameraInfo.fromUsbCameraInfo(
                            new UsbCameraInfo(
                                    0,
                                    "/dev/video0",
                                    "USB Camera",
                                    new String[] {"/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:1:1.0-video-index0"},
                                    1,
                                    2));
            var v4l2 = PVCameraInfo.fromCSICameraInfo("v4l2:/dev/video4", "v4l2:/dev/video4");
            vsm.testCameras = List.of(usb, v4l2);
            vsm.activateBoardCameras();
            assertEquals(List.of(), vsm.assigned);
            assertTrue(VisionSourceManager.isBoardCamera(BOARD_CAM));
            assertFalse(VisionSourceManager.isBoardCamera(usb));
            assertFalse(VisionSourceManager.isBoardCamera(v4l2));
        }
    }

    @Test
    public void legacyBoardCameraConfigMigratesToFriendlyNameWithoutBreakingPathOrCustomNickname() {
        var defaultNickConfig = new CameraConfiguration(BOARD_CAM);
        assertEquals("lemnos:cam0-sensor", defaultNickConfig.nickname);
        assertTrue(
                VisionSourceManager.migrateLegacyBoardCameraConfig(
                        defaultNickConfig, Map.of("lemnos:cam0-sensor", "OV9782")));
        assertEquals("OV9782", defaultNickConfig.matchedCameraInfo.name());
        assertEquals("lemnos:cam0-sensor", defaultNickConfig.matchedCameraInfo.uniquePath());
        assertEquals("OV9782", defaultNickConfig.nickname);
        assertEquals(
                PVCameraInfo.fromCSICameraInfo("lemnos:cam0-sensor", "OV9782"),
                defaultNickConfig.matchedCameraInfo);
        assertEquals(
                "lemnos_cam0-sensor",
                VisionSourceManager.sanitizeCameraCalibrationDirName(
                        defaultNickConfig.matchedCameraInfo.uniquePath()));

        var customNickConfig = new CameraConfiguration(BOARD_CAM);
        customNickConfig.nickname = "FrontLeft";
        assertTrue(
                VisionSourceManager.migrateLegacyBoardCameraConfig(
                        customNickConfig, Map.of("lemnos:cam0-sensor", "OV9782")));
        assertEquals("OV9782", customNickConfig.matchedCameraInfo.name());
        assertEquals("FrontLeft", customNickConfig.nickname);
    }
}
