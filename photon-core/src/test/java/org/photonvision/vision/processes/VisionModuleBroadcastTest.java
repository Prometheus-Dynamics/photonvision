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
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.photonvision.common.configuration.CameraConfiguration;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.dataflow.DataChangeService;
import org.photonvision.common.dataflow.DataChangeSubscriber;
import org.photonvision.common.dataflow.events.DataChangeEvent;
import org.photonvision.common.dataflow.events.OutgoingUIEvent;
import org.photonvision.common.util.TestUtils;
import org.photonvision.jni.LibraryLoader;
import org.photonvision.vision.camera.PVCameraInfo;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.FrameProvider;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.provider.FileFrameProvider;
import org.wpilib.vision.camera.VideoMode;

/**
 * A single-setting change is broadcast to the other open UIs with the camera it belongs to: the
 * client (App.vue) applies {@code mutatePipelineSettings} only with {@code cameraUniqueName}.
 */
public class VisionModuleBroadcastTest {
    @BeforeAll
    public static void init() {
        assertTrue(LibraryLoader.loadWpiLibraries());
        assertTrue(LibraryLoader.loadTargeting());
    }

    private static class TestSource extends VisionSource {
        private final FrameProvider provider;

        public TestSource(FrameProvider provider, CameraConfiguration cameraConfiguration) {
            super(cameraConfiguration);
            this.provider = provider;
            if (getCameraConfiguration().cameraQuirks == null)
                getCameraConfiguration().cameraQuirks = QuirkyCamera.DefaultCamera;
        }

        @Override
        public FrameProvider getFrameProvider() {
            return provider;
        }

        @Override
        public VisionSourceSettables getSettables() {
            return new TestSettables(getCameraConfiguration());
        }

        @Override
        public boolean isVendorCamera() {
            return false;
        }

        @Override
        public boolean hasLEDs() {
            return false;
        }

        @Override
        public void remakeSettables() {
            return;
        }

        @Override
        public void release() {
            provider.release();
        }
    }

    private static class TestSettables extends VisionSourceSettables {
        protected TestSettables(CameraConfiguration configuration) {
            super(configuration);
        }

        @Override
        public void setExposureRaw(double exposure) {}

        @Override
        public void setBrightness(int brightness) {}

        @Override
        public void setGain(int gain) {}

        @Override
        public VideoMode getCurrentVideoMode() {
            return new VideoMode(0, 320, 240, 254);
        }

        @Override
        public void setVideoModeInternal(VideoMode videoMode) {
            this.frameStaticProperties = new FrameStaticProperties(getCurrentVideoMode(), getFOV(), null);
        }

        @Override
        public List<VideoMode> getAllVideoModes() {
            var ret = new ArrayList<VideoMode>();
            ret.add(getCurrentVideoMode());
            return ret;
        }

        @Override
        public void setAutoExposure(boolean cameraAutoExposure) {}

        @Override
        public double getMinExposureRaw() {
            return 1;
        }

        @Override
        public double getMaxExposureRaw() {
            return 1234;
        }

        @Override
        public void setAutoWhiteBalance(boolean autowb) {}

        @Override
        public void setWhiteBalanceTemp(double temp) {}

        @Override
        public double getMaxWhiteBalanceTemp() {
            return 1;
        }

        @Override
        public double getMinWhiteBalanceTemp() {
            return 2;
        }
    }

    @Test
    public void mutationBroadcastNamesItsCamera() throws Exception {
        ConfigProvider.getInstance().load();

        try (var vmm = new VisionModuleManager()) {
            var conf = new CameraConfiguration(PVCameraInfo.fromFileInfo("Foo", "Bar"));
            var ffp =
                    new FileFrameProvider(
                            TestUtils.getWPIImagePath(
                                    TestUtils.WPI2019Image.kCargoStraightDark72in_HighRes, false),
                            TestUtils.WPI2019Image.FOV);
            var module = vmm.addSource(new TestSource(ffp, conf));

            var seen = new CompletableFuture<Object>();
            var handle =
                    DataChangeService.getInstance()
                            .addSubscriber(
                                    new DataChangeSubscriber() {
                                        @Override
                                        public <T> void onDataChangeEvent(DataChangeEvent<T> event) {
                                            if (event instanceof OutgoingUIEvent
                                                    && "mutatePipeline".equals(event.propertyName)) {
                                                seen.complete(event.data);
                                            }
                                        }
                                    });
            try {
                module.saveAndBroadcastSelective(null, "cameraExposureRaw", 42.0);

                var message = (Map<?, ?>) seen.get(5, TimeUnit.SECONDS);
                assertEquals(module.uniqueName(), message.get("cameraUniqueName"));
                assertEquals(Map.of("cameraExposureRaw", 42.0), message.get("mutatePipelineSettings"));
            } finally {
                handle.stop();
            }
        }
    }
}
