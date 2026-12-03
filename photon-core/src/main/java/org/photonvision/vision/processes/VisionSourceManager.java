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

import io.avaje.json.JsonException;
import io.avaje.jsonb.Json;
import io.avaje.jsonb.Jsonb;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Predicate;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.LoadJNI.JNITypes;
import org.photonvision.common.configuration.CameraConfiguration;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.dataflow.DataChangeService;
import org.photonvision.common.dataflow.events.OutgoingUIEvent;
import org.photonvision.common.dataflow.networktables.NetworkTablesManager;
import org.photonvision.common.dataflow.websocket.UICameraConfiguration;
import org.photonvision.common.dataflow.websocket.UIPhotonConfiguration;
import org.photonvision.common.hardware.Platform;
import org.photonvision.common.hardware.Platform.OSType;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.TimedTaskManager;
import org.photonvision.raspi.LibCameraJNI;
import org.photonvision.styx.StyxBackend;
import org.photonvision.styx.StyxCameras;
import org.photonvision.styx.StyxJNI;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.camera.CameraType;
import org.photonvision.vision.camera.FileVisionSource;
import org.photonvision.vision.camera.PVCameraInfo;
import org.photonvision.vision.camera.USBCameras.USBCameraSource;
import org.photonvision.vision.camera.csi.LibcameraGpuSource;
import org.photonvision.vision.camera.csi.StyxCameraSource;
import org.wpilib.vision.camera.UsbCamera;

/**
 * This class manages starting up VisionModules for serialized devices ({@link
 * VisionSourceManager#loadVisionSourceFromCamConfig}), as well as handling requests from users to
 * disable (release the camera device, but keep the configuration around) ({@link
 * VisionSourceManager#deactivateVisionSource}), reactivate (recreate a VisionModule from a saved
 * and currently disabled configuration) ({@link
 * VisionSourceManager#reactivateDisabledCameraConfig}), and create a new VisionModule from a {@link
 * PVCameraInfo} ({@link VisionSourceManager#assignUnmatchedCamera}).
 *
 * <p>We now require user interaction for pretty much every operation this undertakes.
 */
public class VisionSourceManager implements AutoCloseable {
    private static final Logger logger = new Logger(VisionSourceManager.class, LogGroup.Camera);

    private static final List<String> deviceBlacklist = List.of("bcm2835-isp");

    /** Fallback directory where a read-only OS image ships factory camera calibration JSON files. */
    static final Path OS_IMAGE_DEFAULT_CALIBRATIONS_DIR =
            Path.of("/opt/photonvision/photonvision_config/default_calibrations");

    private final Path osImageDefaultCalibrationsDir;

    protected VisionSourceManager() {
        this(OS_IMAGE_DEFAULT_CALIBRATIONS_DIR);
    }

    VisionSourceManager(Path osImageDefaultCalibrationsDir) {
        this.osImageDefaultCalibrationsDir = osImageDefaultCalibrationsDir;
    }

    private static class SingletonHolder {
        private static final VisionSourceManager INSTANCE = new VisionSourceManager();
    }

    public static VisionSourceManager getInstance() {
        return SingletonHolder.INSTANCE;
    }

    @Json
    public static class VisionSourceManagerState {
        public List<UICameraConfiguration> disabledConfigs;
        public List<PVCameraInfo> allConnectedCameras;
    }

    // Map of (unique name) -> (all CameraConfigurations) that have been registered
    protected final HashMap<String, CameraConfiguration> disabledCameraConfigs = new HashMap<>();

    // The subset of cameras that are "active", converted to VisionModules
    public VisionModuleManager vmm = new VisionModuleManager();

    public void registerTimedTasks() {
        TimedTaskManager.getInstance().addTask("CameraDeviceExplorer", this::pushUiUpdate, 1000);
        if (StyxBackend.enabled()) {
            TimedTaskManager.getInstance()
                    .addTask("BoardCameraActivator", this::activateBoardCameras, 1000);
        } else if (AUTO_ACTIVATE_BUILTIN_CAMERA) {
            TimedTaskManager.getInstance()
                    .addTask("BuiltinCameraActivator", this::activateBuiltinCamera, 1000);
        }
    }

    /**
     * On a device whose camera is part of the board (PHOTONVISION_AUTO_ACTIVATE_CSI=1, set by the
     * image), a fresh install has no camera configs, so the built-in CSI camera would sit unassigned
     * until someone activates it in the UI. Activate it once, and only when there are no camera
     * configs at all: a camera the user deactivated or reassigned stays as they left it.
     */
    private static final boolean AUTO_ACTIVATE_BUILTIN_CAMERA =
            "1".equals(System.getenv("PHOTONVISION_AUTO_ACTIVATE_CSI"));

    private boolean builtinCameraChecked = false;

    protected synchronized void activateBuiltinCamera() {
        if (builtinCameraChecked) return;
        if (!vmm.getModules().isEmpty() || !disabledCameraConfigs.isEmpty()) {
            builtinCameraChecked = true;
            return;
        }
        for (PVCameraInfo info : filterAllowedDevices(getConnectedCameras())) {
            if (info.type() == CameraType.ZeroCopyPicam) {
                logger.info("Activating the built-in camera " + info.name());
                builtinCameraChecked = assignUnmatchedCamera(info);
                return;
            }
        }
    }

    /** Prefix of the Styx ids of cameras a board declares (lemnosd's, listed by styx-service). */
    static final String BOARD_CAMERA_PREFIX = "lemnos:";

    /**
     * Whether {@code info} is a camera the board declares: built in, so it is expected to be active
     * without anyone assigning it. USB, V4L2 and file cameras are not.
     */
    static boolean isBoardCamera(PVCameraInfo info) {
        return info instanceof PVCameraInfo.PVCSICameraInfo
                && info.uniquePath().startsWith(BOARD_CAMERA_PREFIX);
    }

    /** Board cameras already considered this run: each is auto-assigned at most once. */
    private final Set<String> boardCamerasConsidered = new HashSet<>();

    /**
     * Styx backend: assign each camera the board declares that has no camera config, the first time
     * it is listed in this run. A camera with any config (active, or deactivated by the user) is left
     * as it is; deactivation is saved with the config, so it sticks across restarts. A camera seen
     * once is not looked at again this run, so deleting its config does not bring it straight back.
     * Other cameras keep the stock behaviour (assigned by the user).
     */
    protected synchronized void activateBoardCameras() {
        for (PVCameraInfo info : filterAllowedDevices(getConnectedCameras())) {
            if (!isBoardCamera(info) || !boardCamerasConsidered.add(info.uniquePath())) continue;
            if (hasCameraConfig(info)) continue;
            logger.info("Activating the board's camera " + info.uniquePath());
            assignUnmatchedCamera(info);
        }
    }

    /** Whether an active module or a deactivated config already holds {@code info}'s unique path. */
    private boolean hasCameraConfig(PVCameraInfo info) {
        String path = info.uniquePath();
        return vmm.getModules().stream()
                        .anyMatch(m -> m.getCameraConfiguration().matchedCameraInfo.uniquePath().equals(path))
                || disabledCameraConfigs.values().stream()
                        .anyMatch(c -> c.matchedCameraInfo.uniquePath().equals(path));
    }

    /**
     * Register new camera configs loaded from disk. This will create vision modules for each camera
     * config and start them.
     *
     * @param configs The loaded camera configs.
     */
    public synchronized void registerLoadedConfigs(Collection<CameraConfiguration> configs) {
        logger.info("Registering loaded camera configs");

        final HashMap<String, CameraConfiguration> deserializedConfigs = new HashMap<>();

        // 1. Verify all camera unique names are unique and paths/types are unique for paranoia. This
        // seems redundant, consider deleting
        for (var config : configs) {
            Predicate<PVCameraInfo> checkDuplicateCamera =
                    (other) ->
                            (other.type().equals(config.matchedCameraInfo.type())
                                    && other.uniquePath().equals(config.matchedCameraInfo.uniquePath()));

            if (deserializedConfigs.containsKey(config.uniqueName)) {
                logger.error(
                        "Duplicate unique name for config " + config.uniqueName + " -- not overwriting");
            } else if (deserializedConfigs.values().stream()
                    .map(it -> it.matchedCameraInfo)
                    .anyMatch(checkDuplicateCamera)) {
                logger.error(
                        "Duplicate camera type & path for config " + config.uniqueName + " -- not overwriting");
            } else {
                deserializedConfigs.put(config.uniqueName, config);
            }
        }

        // 1b. Migrate legacy Lemnos CSI camera configs that saved the raw "lemnos:<dev>" id as
        // baseName (and default nickname) to the friendly sensor name (e.g. "OV9782") while keeping
        // path/uniquePath unchanged so existing calibrations and default_calibrations/ still match.
        if (StyxBackend.enabled()) {
            List<String> legacyPaths =
                    deserializedConfigs.values().stream()
                            .map(c -> c.matchedCameraInfo)
                            .filter(PVCameraInfo.PVCSICameraInfo.class::isInstance)
                            .map(PVCameraInfo.PVCSICameraInfo.class::cast)
                            .filter(
                                    csi ->
                                            csi.path.startsWith(BOARD_CAMERA_PREFIX)
                                                    && csi.baseName.equals(csi.path))
                            .map(csi -> csi.path)
                            .toList();
            if (!legacyPaths.isEmpty()) {
                List<String> lookupNames = new ArrayList<>(styxCameraNames());
                for (String path : legacyPaths) {
                    if (!lookupNames.contains(path)) {
                        lookupNames.add(path);
                    }
                }
                Map<String, String> friendly = resolveStyxFriendlyNames(lookupNames);
                boolean migrated = false;
                for (var config : deserializedConfigs.values()) {
                    if (migrateLegacyBoardCameraConfig(config, friendly)) {
                        migrated = true;
                    }
                }
                if (migrated) {
                    ConfigProvider.getInstance().requestSave();
                }
            }
        }

        // 2. create sources -> VMMs for all active cameras and add to our VMM. We don't care about if
        // the underlying device is currently connected or not.
        deserializedConfigs.values().stream()
                .filter(it -> !it.deactivated)
                .map(this::loadVisionSourceFromCamConfig)
                .forEach(vmm::addSource);

        // 3. write down all disabled sources for later
        deserializedConfigs.entrySet().stream()
                .filter(it -> it.getValue().deactivated)
                .forEach(it -> this.disabledCameraConfigs.put(it.getKey(), it.getValue()));

        logger.info(
                "Finished registering loaded camera configs! Started "
                        + vmm.getModules().size()
                        + " active VisionModules, with "
                        + deserializedConfigs.size()
                        + " disabled VisionModules");
    }

    /**
     * Reactivate a previously created vision source
     *
     * @param uniqueName
     */
    public synchronized boolean reactivateDisabledCameraConfig(String uniqueName) {
        // Make sure we have an old, currently -inactive- camera around
        var deactivatedConfig = Optional.ofNullable(this.disabledCameraConfigs.remove(uniqueName));
        if (deactivatedConfig.isEmpty() || !deactivatedConfig.get().deactivated) {
            // Not in map, give up
            return false;
        }

        // Check if the camera is already in use by another module
        if (vmm.getModules().stream()
                .anyMatch(
                        module ->
                                module
                                        .getCameraConfiguration()
                                        .matchedCameraInfo
                                        .uniquePath()
                                        .equals(deactivatedConfig.get().matchedCameraInfo.uniquePath()))) {
            logger.error(
                    "Camera unique-path already in use by active VisionModule! Cannot reactivate "
                            + deactivatedConfig.get().nickname);
        }

        // transform the camera info all the way to a VisionModule and then start it
        var created =
                deactivatedConfig.map(this::loadVisionSourceFromCamConfig).map(vmm::addSource).isPresent();

        if (!created) {
            // Couldn't create a VM for this config - restore state
            this.disabledCameraConfigs.put(uniqueName, deactivatedConfig.get());
        }

        // We have a new camera! Tell the world about it
        DataChangeService.getInstance()
                .publishEvent(
                        new OutgoingUIEvent<>(
                                "fullsettings",
                                UIPhotonConfiguration.programStateToUi(ConfigProvider.getInstance().getConfig())));

        pushUiUpdate();

        return created;
    }

    /**
     * Assign a camera that currently has no associated CameraConfiguration loaded.
     *
     * @param cameraInfo
     */
    public synchronized boolean assignUnmatchedCamera(PVCameraInfo cameraInfo) {
        // Check if the camera is already in use by another module
        if (vmm.getModules().stream()
                .anyMatch(
                        module ->
                                module
                                        .getCameraConfiguration()
                                        .matchedCameraInfo
                                        .uniquePath()
                                        .equals(cameraInfo.uniquePath()))) {
            logger.error(
                    "Camera unique-path already in use by active VisionModule! Cannot add " + cameraInfo);
            return false;
        }

        var newConfig = new CameraConfiguration(cameraInfo);
        for (var cal : loadDefaultCalibrations(cameraInfo)) {
            newConfig.addCalibration(cal);
        }
        var source = loadVisionSourceFromCamConfig(newConfig);
        vmm.addSource(source);

        // We have a new camera! Tell the world about it
        DataChangeService.getInstance()
                .publishEvent(
                        new OutgoingUIEvent<>(
                                "fullsettings",
                                UIPhotonConfiguration.programStateToUi(ConfigProvider.getInstance().getConfig())));

        pushUiUpdate();

        return true;
    }

    public synchronized boolean deleteVisionSource(String uniqueName) {
        deactivateVisionSource(uniqueName);
        var config = disabledCameraConfigs.remove(uniqueName);
        ConfigProvider.getInstance().getConfig().removeCameraConfig(uniqueName);
        ConfigProvider.getInstance().saveToDisk();

        DataChangeService.getInstance()
                .publishEvent(
                        new OutgoingUIEvent<>(
                                "fullsettings",
                                UIPhotonConfiguration.programStateToUi(ConfigProvider.getInstance().getConfig())));
        pushUiUpdate();

        return config != null;
    }

    public synchronized boolean deactivateVisionSource(String uniqueName) {
        // try to find the module. If we find it, remove it from the VMM
        var removedConfig =
                vmm.getModules().stream()
                        .filter(module -> module.uniqueName().equals(uniqueName))
                        .findFirst()
                        .map(
                                module -> {
                                    module.getCameraConfiguration().deactivated = true;
                                    return vmm.removeModule(module);
                                });

        if (removedConfig.isEmpty()) {
            logger.error("Could not find module " + uniqueName);
            return false;
        }

        // And stuff it into our list of disabled camera configs
        disabledCameraConfigs.put(removedConfig.get().uniqueName, removedConfig.get());

        logger.info("Disabled the VisionModule for " + removedConfig.get().nickname);

        pushUiUpdate();

        return true;
    }

    protected synchronized VisionSourceManagerState getVsmState() {
        var ret = new VisionSourceManagerState();

        ret.allConnectedCameras = filterAllowedDevices(getConnectedCameras());
        ret.disabledConfigs =
                disabledCameraConfigs.values().stream().map(it -> it.toUiConfig()).toList();

        return ret;
    }

    protected void pushUiUpdate() {
        DataChangeService.getInstance()
                .publishEvent(OutgoingUIEvent.wrappedOf("visionSourceManager", getVsmState()));
    }

    protected List<PVCameraInfo> getConnectedCameras() {
        List<PVCameraInfo> cameraInfos = new ArrayList<>();
        // find all connected cameras
        // cscore can return usb and csi cameras but csi are filtered out
        Stream.of(UsbCamera.enumerateUsbCameras())
                .map(c -> PVCameraInfo.fromUsbCameraInfo(c))
                .filter(c -> !(String.join("", c.otherPaths()).contains("csi-video")))
                .filter(c -> !c.name().equals("unicam"))
                .forEach(cameraInfos::add);
        if (StyxBackend.enabled()) {
            // Styx backend: the CSI cameras Styx finds (no libcamera), and no cscore duplicates of
            // the sensor's own V4L2 nodes. Keep uniquePath as the stable Styx id ("lemnos:cam0-sensor")
            // while showing the friendly sensor driver name (e.g. "OV9782") as baseName.
            cameraInfos.removeIf(c -> c.name().contains("rp1-cfe") || c.name().contains("pisp"));
            List<String> names = styxCameraNames();
            Map<String, String> friendly = resolveStyxFriendlyNames(names);
            for (String name : names) {
                cameraInfos.add(PVCameraInfo.fromCSICameraInfo(name, friendly.getOrDefault(name, name)));
            }
        } else if (LoadJNI.hasLoaded(JNITypes.LIBCAMERA)) {
            // find all CSI cameras (Raspberry Pi cameras)
            Stream.of(LibCameraJNI.getCameraNames())
                    .map(
                            path -> {
                                String name = LibCameraJNI.getSensorModel(path).getFriendlyName();
                                return PVCameraInfo.fromCSICameraInfo(path, name);
                            })
                    .forEach(cameraInfos::add);
        }

        // FileVisionSources are a bit quirky. They aren't enumerated by the above, but I still want my
        // UI to look like it ought to work
        vmm.getModules().stream()
                .map(it -> it.getCameraConfiguration().matchedCameraInfo)
                .filter(info -> info instanceof PVCameraInfo.PVFileCameraInfo)
                .forEach(cameraInfos::add);

        checkMismatches(cameraInfos);

        return cameraInfos;
    }

    /**
     * Check for mismatches between connected cameras and saved camera configurations.
     *
     * <p>Note that if the information for a camera spontaneously changes without it being
     * disconnected/unplugged and reconnected/replugged, we may experience unexpected behavior.
     *
     * @param cameraInfos List of currently connected camera infos, checked against saved configs
     */
    protected void checkMismatches(List<PVCameraInfo> cameraInfos) {
        // from the listed physical camera infos, match them to the camera configs and check for
        // mismatches
        for (VisionModule module : vmm.getModules()) {
            PVCameraInfo matchedCameraInfo = module.getCameraConfiguration().matchedCameraInfo;
            // We use unique paths to determine if the module has a camera in the port. If no unique path
            // is found that matches the module, it's removed from the mismatched set as a disconnected
            // camera cannot be mismatched.
            if (!cameraInfos.stream()
                    .map(PVCameraInfo::uniquePath)
                    .toList()
                    .contains(matchedCameraInfo.uniquePath())) {
                module.mismatch = false;
                continue;
            }

            for (PVCameraInfo info : cameraInfos) {
                // if the unique path doesn't match, skip cause it's not in the same port
                if (!matchedCameraInfo.uniquePath().equals(info.uniquePath())) {
                    continue;
                }

                // If the camera info doesn't match, log an error
                if (!matchedCameraInfo.equals(info) && !module.mismatch) {
                    logger.error("Camera mismatch error!");
                    logger.error("Camera config mismatch for " + matchedCameraInfo.name());
                    logCameraInfoDiff(matchedCameraInfo, info);
                    module.mismatch = true;
                }
            }
        }

        // Set the NetworkTables mismatch alert
        if (vmm.getModules().stream().anyMatch(m -> m.mismatch)) {
            NetworkTablesManager.getInstance()
                    .setMismatchAlert(
                            true,
                            "Camera mismatch error! See logs for details. ("
                                    + vmm.getModules().stream()
                                            .filter(m -> m.mismatch)
                                            .map(m -> m.getCameraConfiguration().nickname)
                                            .toList()
                                            .toString()
                                            .replaceAll("[\\[\\]()]", "")
                                    + " affected)");
        } else {
            NetworkTablesManager.getInstance().setMismatchAlert(false, "");
        }
    }

    private static List<String> styxCameraNames() {
        try {
            StyxJNI.load();
            return List.of(StyxJNI.listCameras());
        } catch (IOException | RuntimeException | UnsatisfiedLinkError e) {
            logger.error("Could not list Styx cameras", e);
            return List.of();
        }
    }

    /** Resolves friendly display names for Styx cameras. Overridable for tests. */
    protected Map<String, String> resolveStyxFriendlyNames(List<String> styxNames) {
        return StyxCameras.friendlyNames(styxNames);
    }

    /**
     * Migrates a saved {@link CameraConfiguration} whose {@code matchedCameraInfo} stored the raw
     * {@code lemnos:<dev>} id as its {@code baseName} to the resolved friendly sensor name (e.g.
     * {@code "OV9782"}). Keeps {@code path} / {@code uniquePath} intact and preserves any
     * user-customized {@code nickname}.
     */
    static boolean migrateLegacyBoardCameraConfig(
            CameraConfiguration config, Map<String, String> friendlyNames) {
        if (config == null
                || !(config.matchedCameraInfo instanceof PVCameraInfo.PVCSICameraInfo csi)
                || !csi.path.startsWith(BOARD_CAMERA_PREFIX)
                || !csi.baseName.equals(csi.path)) {
            return false;
        }
        String resolved = friendlyNames.get(csi.path);
        if (resolved == null || resolved.isEmpty() || resolved.equals(csi.baseName)) {
            return false;
        }
        PVCameraInfo updated = PVCameraInfo.fromCSICameraInfo(csi.path, resolved);
        config.matchedCameraInfo = updated;
        if (csi.path.equals(config.nickname) || csi.humanReadableName().equals(config.nickname)) {
            config.nickname = updated.humanReadableName();
        }
        logger.info(
                "Migrated camera "
                        + csi.path
                        + " display name to "
                        + resolved
                        + " (nickname="
                        + config.nickname
                        + ")");
        return true;
    }

    /** Log the differences between two PVCameraInfo objects. */
    private static void logCameraInfoDiff(PVCameraInfo saved, PVCameraInfo current) {
        String expected = "Expected: Name: " + saved.name();
        String actual = "Actual: Name: " + current.name();
        if (saved instanceof PVCameraInfo.PVCSICameraInfo savedCsi
                && current instanceof PVCameraInfo.PVCSICameraInfo currentCsi) {
            expected += " Base Name: " + savedCsi.baseName;
            actual += " Base Name: " + currentCsi.baseName;
        }

        expected += " Type: " + saved.type().toString();
        actual += " Type: " + current.type().toString();

        if (saved instanceof PVCameraInfo.PVUsbCameraInfo savedUsb
                && current instanceof PVCameraInfo.PVUsbCameraInfo currentUsb) {
            expected +=
                    " Device Number: "
                            + savedUsb.dev
                            + " Vendor ID: "
                            + savedUsb.vendorId
                            + " Product ID: "
                            + savedUsb.productId;
            actual +=
                    " Device Number: "
                            + currentUsb.dev
                            + " Vendor ID: "
                            + currentUsb.vendorId
                            + " Product ID: "
                            + currentUsb.productId;
        }

        expected += " Path: " + saved.path();
        actual += " Path: " + current.path();
        expected += " Unique Path: " + saved.uniquePath();
        actual += " Unique Path: " + current.uniquePath();
        expected += " Other Paths: " + Arrays.toString(saved.otherPaths());
        actual += " Other Paths: " + Arrays.toString(current.otherPaths());

        logger.error(expected);
        logger.error(actual);
    }

    private static List<PVCameraInfo> filterAllowedDevices(List<PVCameraInfo> allDevices) {
        Platform platform = Platform.getCurrentPlatform();
        ArrayList<PVCameraInfo> filteredDevices = new ArrayList<>();
        for (var device : allDevices) {
            boolean valid = false;
            if (deviceBlacklist.contains(device.name())) {
                logger.trace(
                        "Skipping blacklisted device: \"" + device.name() + "\" at \"" + device.path() + "\"");
            } else if (device instanceof PVCameraInfo.PVUsbCameraInfo usbDevice) {
                if (usbDevice.otherPaths.length == 0
                        && platform.osType == OSType.LINUX
                        && device.type() == CameraType.UsbCamera) {
                    logger.trace(
                            "Skipping device with no other paths: \""
                                    + device.name()
                                    + "\" at \""
                                    + device.path());
                } else if (Arrays.stream(usbDevice.otherPaths).anyMatch(it -> it.contains("csi-video"))
                        || usbDevice.name().equals("unicam")) {
                    logger.trace(
                            "Skipping CSI device from CSCore: \""
                                    + device.name()
                                    + "\" at \""
                                    + device.path()
                                    + "\"");
                } else {
                    valid = true;
                }
            } else {
                valid = true;
            }
            if (valid) {
                filteredDevices.add(device);
                logger.trace(
                        "Adding local video device - \"" + device.name() + "\" at \"" + device.path() + "\"");
            }
        }
        return filteredDevices;
    }

    /**
     * Convert a configuration into a VisionSource. The VisionSource type is pulled from the {@link
     * CameraConfiguration}'s matchedCameraInfo. We depend on the underlying {@link VisionSource} to
     * be robust to disconnected sources at boot
     *
     * <p>Verify that nickname is unique within the set of deserialized camera configurations, adding
     * random characters if this isn't the case
     */
    protected VisionSource loadVisionSourceFromCamConfig(CameraConfiguration configuration) {
        logger.debug("Creating VisionSource for " + configuration.toShortString());

        // First, make sure that nickname is globally unique since we use the nickname in NetworkTables.
        // "Just one more source of truth bro it'll real this time I promise"
        var currentNicknames = new ArrayList<String>();
        this.disabledCameraConfigs.values().stream()
                .map(it -> it.nickname)
                .forEach(currentNicknames::add);
        this.vmm.getModules().stream()
                .map(it -> it.getCameraConfiguration().nickname)
                .forEach(currentNicknames::add);
        // while it's a duplicate
        while (currentNicknames.contains(configuration.nickname)) {
            // if we already have a number, extract
            var pattern = Pattern.compile("(^.*) \\(([0-9]+)\\)$");
            var matcher = pattern.matcher(configuration.nickname);
            if (matcher.find()) {
                int oldNumber = Integer.parseInt(matcher.group(2));
                int newNumber = oldNumber + 1;
                configuration.nickname = matcher.group(1) + " (" + newNumber + ")";
            } else {
                configuration.nickname += " (1)";
            }
        }

        VisionSource source =
                switch (configuration.matchedCameraInfo.type()) {
                    case UsbCamera -> new USBCameraSource(configuration);
                    case ZeroCopyPicam ->
                            StyxBackend.enabled()
                                    ? new StyxCameraSource(configuration)
                                    : new LibcameraGpuSource(configuration);
                    case FileCamera -> new FileVisionSource(configuration);
                };

        if (source.getFrameProvider() == null) {
            logger.error("Frame provider is null?");
        }
        if (source.getSettables() == null) {
            logger.error("Settables are null?");
        }

        return source;
    }

    /**
     * Sanitizes a camera {@code uniquePath} into a single directory name under
     * {@code default_calibrations/}: characters outside {@code [A-Za-z0-9._-]} become {@code _} (so
     * {@code "lemnos:cam0-sensor"} maps to {@code "lemnos_cam0-sensor"}).
     */
    static String sanitizeCameraCalibrationDirName(String uniquePath) {
        if (uniquePath == null || uniquePath.isEmpty()) {
            return "";
        }
        String sanitized = uniquePath.replaceAll("[^A-Za-z0-9._-]", "_");
        if (sanitized.equals(".") || sanitized.equals("..") || sanitized.contains("..")) {
            return "";
        }
        return sanitized;
    }

    /**
     * Loads any factory camera calibration JSON files shipped in the read-only OS image under
     * {@code <default_calibrations>/<sanitized-uniquePath>/*.json}. Used only when initializing a
     * brand-new {@link CameraConfiguration}, so user calibrations (or deletions) persisted in
     * {@code photon.sqlite} are never overwritten.
     */
    List<CameraCalibrationCoefficients> loadDefaultCalibrations(PVCameraInfo cameraInfo) {
        if (osImageDefaultCalibrationsDir == null || cameraInfo == null) {
            return List.of();
        }
        String dirName = sanitizeCameraCalibrationDirName(cameraInfo.uniquePath());
        if (dirName.isEmpty()) {
            return List.of();
        }
        Path camDir = osImageDefaultCalibrationsDir.resolve(dirName);
        if (!Files.isDirectory(camDir)) {
            return List.of();
        }

        List<Path> jsonFiles;
        try (Stream<Path> entries = Files.list(camDir)) {
            jsonFiles =
                    entries
                            .filter(Files::isRegularFile)
                            .filter(p -> p.getFileName().toString().endsWith(".json"))
                            .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                            .toList();
        } catch (IOException e) {
            logger.warn(
                    "Could not list OS image default calibrations in " + camDir + ": " + e.getMessage());
            return List.of();
        }

        List<CameraCalibrationCoefficients> loaded = new ArrayList<>();
        for (Path jsonFile : jsonFiles) {
            try {
                String raw = Files.readString(jsonFile);
                CameraCalibrationCoefficients cal =
                        Jsonb.instance().type(CameraCalibrationCoefficients.class).fromJson(raw);
                if (cal == null
                        || cal.resolution == null
                        || cal.cameraIntrinsics == null
                        || cal.distCoeffs == null) {
                    logger.warn("Ignoring incomplete OS image calibration file " + jsonFile);
                    continue;
                }
                loaded.add(cal);
                logger.info(
                        "Loaded OS image default calibration "
                                + cal.resolution
                                + " for "
                                + cameraInfo.uniquePath()
                                + " from "
                                + jsonFile);
            } catch (IOException | IllegalStateException | JsonException e) {
                logger.warn(
                        "Ignoring unreadable OS image calibration file " + jsonFile + ": " + e.getMessage());
            }
        }
        return loaded;
    }

    public List<VisionModule> getVisionModules() {
        return vmm.getModules();
    }

    @Override
    public void close() {
        vmm.close();
    }
}
