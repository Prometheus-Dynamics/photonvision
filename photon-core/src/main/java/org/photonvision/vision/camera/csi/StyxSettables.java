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
package org.photonvision.vision.camera.csi;

import java.io.IOException;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import org.opencv.core.Size;
import org.photonvision.common.configuration.CameraConfiguration;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.math.MathUtils;
import org.photonvision.styx.StyxCameras;
import org.photonvision.styx.StyxJNI;
import org.photonvision.styx.StyxModes;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.calibration.JsonMatOfDouble;
import org.photonvision.vision.camera.csi.LibcameraGpuSource.FPSRatedVideoMode;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.opencv.ImageRotationMode;
import org.photonvision.vision.processes.VisionSourceSettables;
import org.wpilib.util.PixelFormat;
import org.wpilib.vision.camera.VideoMode;

/**
 * Settings of a camera on the Styx backend. The video modes are the ones the Styx service lists
 * for the camera (a sensor's modes, or a V4L2 node's sizes), or the Raze OV9782's table below when
 * the service lists none. Changing the mode switches the camera at run time: the service ends the
 * camera's frame streams as reconfigured, and the session's readers connect again to the new
 * mode's frames. A service that refuses the switch (or predates it) gets the old path: the session
 * is closed, and opened again in the new mode. Controls map to Styx's standard controls.
 */
public class StyxSettables extends VisionSourceSettables {
    private static final Logger logger = new Logger(StyxSettables.class, LogGroup.Camera);

    /**
     * The Raze OV9782 modes (grey, the sensor's 3A-processed luma), opened at exactly this rate: the
     * sensor's three native modes (Styx's ov9782.toml: the full array, its top 720 lines, and the
     * array subsampled 2x2), up to 120.6, 144.2 and 259.8 fps (exact rates). The Raze image drives
     * the sensor through Styx's sensor bridge, which sets the sensor's timing itself; exact rates and
     * 640x400 were only unreliable on the kernel-driven sensor (ov9282 driver), which the image no
     * longer binds.
     */
    private static final int[][] MODES = {
        {1280, 800, 30},
        {1280, 800, 60},
        {1280, 800, 120},
        {1280, 720, 30},
        {1280, 720, 60},
        {1280, 720, 120},
        {1280, 720, 144},
        {640, 400, 30},
        {640, 400, 60},
        {640, 400, 120},
        {640, 400, 240},
        // The centred 1280x480 window (Styx's ov9282 module): full pixel pitch, 480 of the 800 rows,
        // so readout is about 40% shorter. Calibrations of the full field apply, shifted by the window.
        {1280, 480, 30},
        {1280, 480, 60},
        {1280, 480, 120},
        {1280, 480, 200},
    };

    /**
     * The opened mode's window in the full field ({x, y, width, height}); empty for the full field.
     */
    private int[] crop = new int[0];

    private FPSRatedVideoMode currentVideoMode;
    /** The format each service-listed mode names (none for the table's modes). */
    private final Map<VideoMode, String> formats = new IdentityHashMap<>();
    /** Whether the modes came from the service (which then switches them at run time). */
    private boolean serviceModes = false;
    /**
     * Raw exposure slider units are 100 us (0.1 ms), matching V4L2_CID_EXPOSURE_ABSOLUTE and
     * PhotonVision's default pipeline values (cameraExposureRaw = 20 -> 2,000 us = 2 ms; 6 -> 600
     * us). Range 1..800 maps to 100 us..80,000 us (0.1 ms..80 ms).
     */
    static final double EXPOSURE_UNIT_US = 100.0;

    static final double MIN_EXPOSURE_RAW = 1.0;
    static final double MAX_EXPOSURE_RAW = 800.0;

    private enum ManualWbMode {
        TEMP,
        GAINS
    }

    private long handle = 0;
    private volatile ImageRotationMode rotation = ImageRotationMode.DEG_0;
    private double lastExposureRaw = 20.0;
    private boolean lastAutoExposure = false;
    private int lastBrightness = 50;
    private int lastGain = 50;
    private boolean lastAwb = true;
    private ManualWbMode lastManualWbMode = ManualWbMode.GAINS;
    private double lastColourTemp = 5000;
    private double lastRedGain = 1.1;
    private double lastBlueGain = 2.0;

    public final Object CAMERA_LOCK = new Object();

    public StyxSettables(CameraConfiguration configuration) {
        super(configuration);
        try {
            StyxJNI.load();
        } catch (IOException | UnsatisfiedLinkError e) {
            logger.error("Unable to load libphotonstyx", e);
        }
        videoModes = new ArrayList<>();
        FPSRatedVideoMode current = listServiceModes();
        if (videoModes.isEmpty()) {
            for (int[] m : MODES) {
                videoModes.add(new FPSRatedVideoMode(PixelFormat.GRAY, m[0], m[1], m[2], m[2], 1));
            }
        }
        currentVideoMode = current != null ? current : (FPSRatedVideoMode) videoModes.get(0);
        this.cameraPropertiesCached = true;
    }

    /**
     * Fills {@link #videoModes} from the service's {@code modes} for this camera: each listed mode
     * or size at 30, 60 and 120 fps where it reaches them and at its fastest. A V4L2 node's size
     * ranges are not offered as modes (a size on a range's grid can still be switched to). Returns
     * the mode in force, or null. Leaves the list empty when the service lists nothing.
     */
    private FPSRatedVideoMode listServiceModes() {
        String styxName = StyxCameras.resolve(getConfiguration().matchedCameraInfo.path());
        if (styxName == null) return null;
        StyxModes.Listing listing;
        try {
            listing = StyxModes.parse(StyxJNI.listModes(styxName));
        } catch (RuntimeException | UnsatisfiedLinkError e) {
            logger.info("The Styx service lists no modes for " + styxName + ": the OV9782 table is used");
            return null;
        }
        FPSRatedVideoMode current = null;
        for (var m : listing.modes()) {
            var rates = StyxModes.rates(m.maxFpsMilli());
            for (int fps : rates) {
                var mode = new FPSRatedVideoMode(PixelFormat.GRAY, m.width(), m.height(), fps, fps, 1);
                videoModes.add(mode);
                if (m.format() != null) formats.put(mode, m.format());
                // The mode in force, at its fastest listed rate.
                if (m.current() && fps == rates.get(rates.size() - 1)) current = mode;
            }
        }
        serviceModes = !videoModes.isEmpty();
        return current;
    }

    /** The Styx session handle, or 0 while the camera is closed. */
    public long handle() {
        synchronized (CAMERA_LOCK) {
            return handle;
        }
    }

    /** Degrees CCW for {@link StyxJNI#setRotation}, matching {@link ImageRotationMode}. */
    static int rotationDegrees(ImageRotationMode mode) {
        if (mode == null) return 0;
        return switch (mode) {
            case DEG_0 -> 0;
            case DEG_90_CCW -> 90;
            case DEG_180_CCW -> 180;
            case DEG_270_CCW -> 270;
        };
    }

    public ImageRotationMode getRotation() {
        return rotation;
    }

    public void setRotation(ImageRotationMode rotationMode) {
        ImageRotationMode next = rotationMode == null ? ImageRotationMode.DEG_0 : rotationMode;
        synchronized (CAMERA_LOCK) {
            if (rotation == next && handle != 0) return;
            rotation = next;
            if (handle != 0) {
                try {
                    StyxJNI.setRotation(handle, rotationDegrees(next));
                } catch (RuntimeException e) {
                    logger.warn("Could not apply Styx rotation " + next + ": " + e.getMessage());
                }
            }
        }
    }

    /** Close the session (the camera is released). */
    public void close() {
        synchronized (CAMERA_LOCK) {
            if (handle != 0) {
                StyxJNI.close(handle);
                handle = 0;
            }
        }
    }

    @Override
    public FPSRatedVideoMode getCurrentVideoMode() {
        return currentVideoMode;
    }

    @Override
    protected void setVideoModeInternal(VideoMode videoMode) {
        var mode = (FPSRatedVideoMode) videoMode;
        synchronized (CAMERA_LOCK) {
            if (handle != 0
                    && currentVideoMode != null
                    && currentVideoMode.width == mode.width
                    && currentVideoMode.height == mode.height
                    && currentVideoMode.fps == mode.fps
                    && java.util.Objects.equals(formats.get(currentVideoMode), formats.get(mode))) {
                currentVideoMode = mode;
                return;
            }
            String styxName = StyxCameras.resolve(getConfiguration().matchedCameraInfo.path());
            if (handle != 0 && serviceModes && styxName != null) {
                // Switched at run time: the session goes on, its readers connect again to the new
                // mode's frames, and the controls asked stay in force on the service.
                try {
                    String answer =
                            StyxJNI.switchMode(
                                    styxName, mode.width, mode.height, mode.fps * 1000, formats.get(mode), handle);
                    crop = StyxJNI.cropRect(handle);
                    currentVideoMode = mode;
                    logger.info("Switched Styx camera " + getConfiguration().nickname + ": " + answer);
                    return;
                } catch (RuntimeException e) {
                    logger.warn(
                            "The Styx service did not switch to "
                                    + mode.width
                                    + "x"
                                    + mode.height
                                    + "@"
                                    + mode.fps
                                    + " ("
                                    + e.getMessage()
                                    + "): opening the camera again");
                }
            }
            close();
            if (styxName != null && serviceModes) {
                // The service owns the mode: switch it first, then open the session in it.
                try {
                    StyxJNI.switchMode(styxName, mode.width, mode.height, mode.fps * 1000, formats.get(mode), 0);
                } catch (RuntimeException e) {
                    logger.error("The Styx service refused " + mode.width + "x" + mode.height + ": " + e.getMessage());
                }
            }
            if (styxName == null) {
                logger.error("No Styx camera matches " + getConfiguration().matchedCameraInfo.path());
                handle = 0;
                currentVideoMode = mode;
                return;
            }
            try {
                handle = StyxJNI.open(styxName, mode.width, mode.height, mode.fps);
                crop = StyxJNI.cropRect(handle);
                StyxJNI.setRotation(handle, rotationDegrees(rotation));
                logger.info(
                        "Opened Styx camera "
                                + getConfiguration().nickname
                                + " at "
                                + mode.width
                                + "x"
                                + mode.height
                                + "@"
                                + mode.fps);
            } catch (RuntimeException e) {
                logger.error("Could not open the Styx camera in mode " + mode.width + "x" + mode.height, e);
                handle = 0;
            }
        }
        currentVideoMode = mode;
        // The session starts with its defaults: reapply what the user set.
        setAutoExposure(lastAutoExposure);
        setBrightness(lastBrightness);
        setGain(lastGain);
        setAutoWhiteBalance(lastAwb);
        if (!lastAwb) {
            if (lastManualWbMode == ManualWbMode.TEMP) {
                setWhiteBalanceTemp(lastColourTemp);
            } else {
                setRedGain((int) Math.round(lastRedGain * 10));
                setBlueGain((int) Math.round(lastBlueGain * 10));
            }
        }
    }

    /**
     * Change the camera's processed outputs on the service at run time (see {@link
     * StyxJNI#setIspOutputs}); an open session's readers connect again to the new outputs.
     * Returns the service's answer; throws IllegalArgumentException with its refusal.
     */
    public String setIspOutputs(String keys) {
        synchronized (CAMERA_LOCK) {
            String styxName = StyxCameras.resolve(getConfiguration().matchedCameraInfo.path());
            if (styxName == null) {
                throw new IllegalArgumentException(
                        "No Styx camera matches " + getConfiguration().matchedCameraInfo.path());
            }
            String answer = StyxJNI.setIspOutputs(styxName, keys);
            logger.info("Styx camera " + getConfiguration().nickname + " outputs: " + answer);
            return answer;
        }
    }

    @Override
    public List<VideoMode> getAllVideoModes() {
        return videoModes;
    }

    /** Format label for the UI video-mode dropdown (the service's format name, or "Styx"). */
    public String formatLabel(VideoMode videoMode) {
        String fmt = formats.get(videoMode);
        return (fmt != null && !fmt.isEmpty()) ? fmt : "Styx";
    }

    /**
     * A windowed mode (e.g. 1280x480) without a calibration of its own uses the full field's: the
     * same lens, so the same focal lengths and distortion, with the principal point moved by the
     * window's offset (cx - x, cy - y).
     */
    @Override
    protected void calculateFrameStaticProps() {
        super.calculateFrameStaticProps();
        var mode = getCurrentVideoMode();
        if (frameStaticProperties.cameraCalibration != null || crop.length != 4 || mode == null) {
            return;
        }
        int x = crop[0], y = crop[1];
        var full =
                getConfiguration().calibrations.stream()
                        .filter(
                                c ->
                                        c.resolution.width >= x + mode.width
                                                && c.resolution.height >= y + mode.height
                                                && (c.resolution.width > mode.width || c.resolution.height > mode.height))
                        .findFirst()
                        .orElse(null);
        if (full == null) return;
        double[] k = full.cameraIntrinsics.data.clone(); // row-major 3x3
        k[2] -= x;
        k[5] -= y;
        var windowed =
                new CameraCalibrationCoefficients(
                        new Size(mode.width, mode.height),
                        new JsonMatOfDouble(
                                full.cameraIntrinsics.rows,
                                full.cameraIntrinsics.cols,
                                full.cameraIntrinsics.type,
                                k),
                        full.distCoeffs,
                        full.calobjectWarp,
                        List.of(),
                        full.calobjectSize,
                        full.calobjectSpacing,
                        full.lensmodel,
                        null);
        frameStaticProperties = new FrameStaticProperties(mode, getFOV(), windowed);
    }

    /** Converts PhotonVision's raw exposure value (100 us units) to clamped microseconds. */
    static double exposureRawToUs(double exposureRaw) {
        return Math.clamp(exposureRaw, MIN_EXPOSURE_RAW, MAX_EXPOSURE_RAW) * EXPOSURE_UNIT_US;
    }

    @Override
    public void setExposureRaw(double exposureRaw) {
        lastExposureRaw = exposureRaw;
        setControl(StyxJNI.CONTROL_AE, 0);
        setControl(StyxJNI.CONTROL_EXPOSURE_US, exposureRawToUs(exposureRaw));
    }

    @Override
    public double getMinExposureRaw() {
        return MIN_EXPOSURE_RAW;
    }

    @Override
    public double getMaxExposureRaw() {
        return MAX_EXPOSURE_RAW;
    }

    @Override
    public void setAutoExposure(boolean cameraAutoExposure) {
        lastAutoExposure = cameraAutoExposure;
        setControl(StyxJNI.CONTROL_AE, cameraAutoExposure ? 1 : 0);
        if (!cameraAutoExposure) {
            setControl(StyxJNI.CONTROL_EXPOSURE_US, exposureRawToUs(lastExposureRaw));
        }
    }

    @Override
    public void setWhiteBalanceTemp(double temp) {
        lastAwb = false;
        lastManualWbMode = ManualWbMode.TEMP;
        lastColourTemp = temp;
        setControl(StyxJNI.CONTROL_COLOUR_TEMPERATURE, temp);
    }

    @Override
    public void setAutoWhiteBalance(boolean autowb) {
        lastAwb = autowb;
        setControl(StyxJNI.CONTROL_AWB, autowb ? 1 : 0);
    }

    @Override
    public double getMinWhiteBalanceTemp() {
        return 2500;
    }

    @Override
    public double getMaxWhiteBalanceTemp() {
        return 8000;
    }

    /** Maps PhotonVision's 0..100 brightness slider (50 neutral) to Styx's -1.0..1.0 range. */
    static double brightnessToUnit(int brightness) {
        return Math.clamp((brightness - 50) / 50.0, -1.0, 1.0);
    }

    @Override
    public void setBrightness(int brightness) {
        lastBrightness = Math.clamp(brightness, 0, 100);
        setControl(StyxJNI.CONTROL_BRIGHTNESS, brightnessToUnit(lastBrightness));
    }

    @Override
    public void setGain(int gain) {
        lastGain = gain;
        // The UI's 0-100 maps to a total gain of 1 to 10, as on the libcamera path.
        setControl(
                StyxJNI.CONTROL_GAIN, Math.clamp(MathUtils.map(gain, 0.0, 100.0, 1.0, 10.0), 1.0, 10.0));
    }

    @Override
    public void setRedGain(int red) {
        lastAwb = false;
        lastManualWbMode = ManualWbMode.GAINS;
        lastRedGain = red / 10.0;
        setControl(StyxJNI.CONTROL_RED_GAIN, lastRedGain);
    }

    @Override
    public void setBlueGain(int blue) {
        lastAwb = false;
        lastManualWbMode = ManualWbMode.GAINS;
        lastBlueGain = blue / 10.0;
        setControl(StyxJNI.CONTROL_BLUE_GAIN, lastBlueGain);
    }

    /**
     * The service's refusal of each control it did not accept, by the UI's name. A control is shown
     * as managed by the service only while its last write was refused; an accepted write clears it.
     */
    private final java.util.Map<String, String> serviceRefusals =
            new java.util.concurrent.ConcurrentHashMap<>();

    @Override
    public java.util.Map<String, String> serviceManagedControls() {
        return java.util.Map.copyOf(serviceRefusals);
    }

    /**
     * The UI name of a 3A control kind, or {@code null} for a control the service does not manage.
     */
    static String serviceManagedName(int kind) {
        return switch (kind) {
            case StyxJNI.CONTROL_AE -> "autoExposure";
            case StyxJNI.CONTROL_AWB -> "autoWhiteBalance";
            case StyxJNI.CONTROL_EV -> "ev";
            case StyxJNI.CONTROL_COLOUR_TEMPERATURE -> "whiteBalanceTemp";
            case StyxJNI.CONTROL_RED_GAIN -> "redGain";
            case StyxJNI.CONTROL_BLUE_GAIN -> "blueGain";
            case StyxJNI.CONTROL_BRIGHTNESS -> "brightness";
            default -> null;
        };
    }

    private void setControl(int kind, double value) {
        synchronized (CAMERA_LOCK) {
            if (handle == 0) return;
            String managed = serviceManagedName(kind);
            try {
                StyxJNI.setControl(handle, kind, value);
                if (managed != null) serviceRefusals.remove(managed);
            } catch (RuntimeException e) {
                if (managed != null) {
                    // The service refused it: show its reason in the settings, not only in the log.
                    serviceRefusals.put(managed, "Managed by the camera service: " + e.getMessage());
                }
                // The 3A controls (AE, EV, AWB, red and blue gain) belong to the Styx service's 3A loop:
                // the service refuses them, with its reason, when its loop is off. Say so, not just
                // "failed".
                logger.warn(
                        "Styx control "
                                + kind
                                + " = "
                                + value
                                + " not applied (3A controls are managed by the Styx service; the service's"
                                + " answer: "
                                + e.getMessage()
                                + ")");
            }
        }
    }
}
