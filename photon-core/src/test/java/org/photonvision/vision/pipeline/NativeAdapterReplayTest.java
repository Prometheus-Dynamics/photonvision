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

package org.photonvision.vision.pipeline;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.util.TestUtils;
import org.photonvision.vision.apriltag.AprilTagFamily;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipeline.result.CVPipelineResult;
import org.photonvision.vision.target.TargetModel;
import org.wpilib.fields.Field;
import org.wpilib.fields.Fields;
import org.wpilib.math.geometry.Transform3d;
import org.wpilib.vision.apriltag.AprilTagDetector;

/**
 * Step (a) of route N: stock PhotonVision's AprilTag pipeline, unmodified, on replayed frames.
 *
 * <p>Runs only with {@code -PreplayOut=<dir>} (see photon-core/build.gradle and
 * photon-styx/tools/replay.sh): once with the native adapter in place of OpenCV and apriltag
 * ({@code -PnativeAdapter}), once with the stock natives, each writing {@code <label>.jsonl}. The
 * frames are the 2024 field images (LifeCam, 1280x720) as grey bytes, written to {@code
 * <dir>/frames} with the fork's own pipeline config, so the fork's Rust detector replays exactly
 * the same input.
 */
public class NativeAdapterReplayTest {
    @Test
    public void replayStockAprilTagPipeline() throws IOException {
        String outDir = System.getProperty("photonvision.replay.out");
        assumeTrue(outDir != null && !outDir.isBlank(), "set -PreplayOut to run the replay");
        boolean adapter = Boolean.parseBoolean(System.getProperty("photonvision.replay.adapter"));
        Path out = Path.of(outDir);
        Path frames = out.resolve("frames");
        Files.createDirectories(frames);

        assertTrue(LoadJNI.loadLibraries());
        // Which OpenCV answered: the adapter does not provide getBuildInformation, and says so.
        String opencv;
        try {
            opencv = Core.getBuildInformation().lines().findFirst().orElse("OpenCV");
        } catch (UnsupportedOperationException e) {
            opencv = e.getMessage();
        }
        assertEquals(adapter, opencv.startsWith("HeliOS adapter"), opencv);

        ConfigProvider.getInstance().load();
        Field field = Field.loadField(Fields.FRC_2024_CRESCENDO);
        ConfigProvider.getInstance().getConfig().setFieldLayout(field);
        // For the comparison's OpenCV oracle (tools/replay_compare.py): the same layout and camera.
        Files.writeString(out.resolve("field.json"), field.getJson());
        var coeffs = TestUtils.getCoeffs(TestUtils.LIFECAM_1280P_CAL_FILE, false);

        var pipeline = new AprilTagPipeline();
        var settings = pipeline.getSettings();
        settings.tagFamily = AprilTagFamily.kTag36h11;
        settings.targetModel = TargetModel.kAprilTag6p5in_36h11;
        settings.solvePNPEnabled = true;
        settings.doMultiTarget = true;
        settings.doSingleTargetAlways = true;
        // The fork has no decision-margin filter; margins are recorded per detection instead.
        settings.decisionMargin = 0;

        // The same settings for the fork's detector (its own config builder, as on the board).
        var eidos = new EidosAprilTagPipelineSettings();
        eidos.tagFamily = AprilTagFamily.kTag36h11;
        eidos.solvePNPEnabled = true;
        eidos.doMultiTarget = true;
        eidos.fullSearchEvery = 1;
        eidos.outputShouldDraw = false;

        // A detector on its own, for the decision margins and homographies the pipeline drops.
        var detector = new AprilTagDetector();
        detector.addFamily("tag36h11");

        // The frames: the 2024 field images (LifeCam, 1280x720) as grey, then the reference
        // rendering of tags at known poses (TagTruthRenderer; rendered with the stock natives, since
        // the AprilTag library draws the tags, and read back from disk by the adapter's run).
        record Input(String name, int w, int h, byte[] grey) {}
        var inputs = new ArrayList<Input>();
        List<Path> images;
        try (var list = Files.list(TestUtils.getTestImagesPath(false).resolve("2024"))) {
            images = list.filter(p -> p.toString().endsWith(".jpg")).sorted().toList();
        }
        for (Path image : images) {
            String name = image.getFileName().toString().replace(".jpg", "");
            var rgb = ImageIO.read(image.toFile());
            int w = rgb.getWidth();
            int h = rgb.getHeight();
            // OpenCV's BGR2GRAY, fixed point (the stock frame provider's conversion).
            byte[] grey = new byte[w * h];
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    int p = rgb.getRGB(x, y);
                    int r = (p >> 16) & 0xFF, g = (p >> 8) & 0xFF, b = p & 0xFF;
                    grey[y * w + x] = (byte) ((r * 4899 + g * 9617 + b * 1868 + (1 << 13)) >> 14);
                }
            }
            inputs.add(new Input(name, w, h, grey));
        }
        Path truth = out.resolve("truth.jsonl");
        if (!adapter) {
            var renderer =
                    new TagTruthRenderer(coeffs.getIntrinsicsArr(), coeffs.getDistCoeffsArr(), 1280, 720, field);
            var truthLines = new StringBuilder();
            for (var scene : TagTruthRenderer.scenes()) {
                var t = renderer.render(scene);
                Files.write(frames.resolve(t.name() + ".gray"), t.grey());
                truthLines.append(TagTruthRenderer.json(t)).append('\n');
            }
            Files.writeString(truth, truthLines.toString());
            try {
                Files.writeString(out.resolve("reference-36h11.txt"), TagTruthRenderer.fingerprint());
            } catch (java.security.NoSuchAlgorithmException e) {
                throw new IllegalStateException(e);
            }
        }
        for (String line : Files.readAllLines(truth)) {
            if (line.isBlank()) continue;
            String name = line.substring(line.indexOf("\"frame\":\"") + 9, line.indexOf("\",\"camera\""));
            inputs.add(new Input(name, 1280, 720, Files.readAllBytes(frames.resolve(name + ".gray"))));
        }

        var index = new StringBuilder("{\"frames\":[");
        var lines = new StringBuilder();
        String forkConfig = null;
        long seq = 0;
        for (Input input : inputs) {
            String name = input.name();
            int w = input.w();
            int h = input.h();
            byte[] grey = input.grey();
            Files.write(frames.resolve(name + ".gray"), grey);
            if (seq > 0) index.append(',');
            index.append(String.format("{\"name\":\"%s\",\"width\":%d,\"height\":%d}", name, w, h));

            var props = new FrameStaticProperties(w, h, TestUtils.WPI2024Images.FOV, coeffs);
            if (forkConfig == null) forkConfig = EidosDetectorConfig.json(eidos, props);
            Mat greyMat = new Mat(h, w, CvType.CV_8UC1);
            greyMat.put(0, 0, grey);

            var margins = new StringBuilder("[");
            for (var d : detector.detect(greyMat)) {
                if (margins.length() > 1) margins.append(',');
                margins.append(
                        String.format(
                                Locale.ROOT,
                                "{\"id\":%d,\"hamming\":%d,\"margin\":%.4f,\"center\":[%.6f,%.6f]}",
                                d.getId(),
                                d.getHamming(),
                                d.getDecisionMargin(),
                                d.getCenterX(),
                                d.getCenterY()));
            }
            margins.append(']');

            var frame =
                    new Frame(
                            seq++,
                            new CVMat(new Mat()),
                            new CVMat(greyMat),
                            FrameThresholdType.GREYSCALE,
                            0,
                            props);
            CVPipelineResult result = pipeline.run(frame, QuirkyCamera.DefaultCamera);
            var targets = new ArrayList<String>();
            for (var t : result.targets) {
                var c = t.getTargetCorners();
                targets.add(
                        String.format(
                                Locale.ROOT,
                                "{\"id\":%d,\"corners\":[%s],\"best\":%s,\"alt\":%s,\"ambiguity\":%.9f,\"yaw\":%.6f,\"pitch\":%.6f,\"area\":%.6f}",
                                t.getFiducialId(),
                                String.join(
                                        ",",
                                        c.stream()
                                                .map(p -> String.format(Locale.ROOT, "%.6f,%.6f", p.x, p.y))
                                                .toList()),
                                pose(t.getBestCameraToTarget3d()),
                                pose(t.getAltCameraToTarget3d()),
                                t.getPoseAmbiguity(),
                                t.getYaw(),
                                t.getPitch(),
                                t.getArea()));
            }
            String multi = "null";
            if (result.multiTagResult.isPresent()) {
                var m = result.multiTagResult.get();
                multi =
                        String.format(
                                Locale.ROOT,
                                "{\"pose\":%s,\"ids\":%s,\"reprojErr\":%.6f}",
                                pose(m.estimatedPose.best),
                                m.fiducialIDsUsed,
                                m.estimatedPose.bestReprojErr);
            }
            lines.append(
                    String.format(
                            "{\"frame\":\"%s\",\"targets\":[%s],\"multi\":%s,\"detections\":%s}%n",
                            name, String.join(",", targets), multi, margins));
            result.release();
            greyMat.release();
        }
        index.append("],\"forkConfig\":").append(quote(forkConfig));
        index
                .append(",\"oracle\":{\"field\":")
                .append(quote(out.resolve("field.json").toString()))
                .append(",\"calibration\":")
                .append(
                        quote(
                                TestUtils.getCalibrationPath(false)
                                        .resolve(TestUtils.LIFECAM_1280P_CAL_FILE)
                                        .toAbsolutePath()
                                        .toString()))
                .append(",\"tagSize\":0.1651}}");
        Files.writeString(out.resolve("index.json"), index.toString());
        String label = adapter ? "adapter" : "stock";
        Files.writeString(out.resolve(label + ".jsonl"), lines.toString());
        Files.writeString(out.resolve(label + ".opencv.txt"), opencv + "\n");
        detector.close();
        pipeline.release();
        Path fork = out.resolve("fork.txt");
        if (Files.exists(fork)) Files.writeString(out.resolve("fork-photon.jsonl"), forkAsPhoton(fork));
    }

    /**
     * The fork's results (photon-styx's replay_fork_reference) as the fork's own Java publishes them:
     * corners via StyxTargetMath.photonCorners, poses via opticalPoseToPhoton and fieldPose.
     */
    static String forkAsPhoton(Path fork) throws IOException {
        var byFrame = new java.util.LinkedHashMap<String, List<String>>();
        var multi = new java.util.HashMap<String, String>();
        for (String line : Files.readAllLines(fork)) {
            String[] f = line.trim().split(" ");
            byFrame.computeIfAbsent(f[1], k -> new ArrayList<>());
            double[] v = new double[f.length - 2];
            for (int i = 2; i < f.length; i++) v[i - 2] = Double.parseDouble(f[i]);
            if (f[0].equals("T")) {
                double[] corners = java.util.Arrays.copyOfRange(v, 1, 9);
                double[] best = java.util.Arrays.copyOfRange(v, 9, 16);
                var pc = org.photonvision.styx.StyxTargetMath.photonCorners(corners);
                byFrame
                        .get(f[1])
                        .add(
                                String.format(
                                        Locale.ROOT,
                                        "{\"id\":%d,\"corners\":[%s],\"best\":%s,\"ambiguity\":%.9f}",
                                        (int) v[0],
                                        String.join(
                                                ",",
                                                pc.stream()
                                                        .map(p -> String.format(Locale.ROOT, "%.6f,%.6f", p.x, p.y))
                                                        .toList()),
                                        pose(org.photonvision.styx.StyxTargetMath.opticalPoseToPhoton(best)),
                                        v[16]));
            } else {
                multi.put(
                        f[1],
                        "{\"pose\":"
                                + pose(
                                        org.photonvision.styx.StyxTargetMath.fieldPose(java.util.Arrays.copyOf(v, 7)))
                                + "}");
            }
        }
        var sb = new StringBuilder();
        for (var e : byFrame.entrySet()) {
            sb.append(
                    String.format(
                            "{\"frame\":\"%s\",\"targets\":[%s],\"multi\":%s}%n",
                            e.getKey(), String.join(",", e.getValue()), multi.getOrDefault(e.getKey(), "null")));
        }
        return sb.toString();
    }

    private static String pose(Transform3d t) {
        var q = t.getRotation().getQuaternion();
        return String.format(
                Locale.ROOT,
                "[%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f]",
                t.getX(),
                t.getY(),
                t.getZ(),
                q.getW(),
                q.getX(),
                q.getY(),
                q.getZ());
    }

    private static String quote(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }
}
