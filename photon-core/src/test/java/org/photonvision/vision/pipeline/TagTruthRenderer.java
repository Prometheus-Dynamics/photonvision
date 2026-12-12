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

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.wpilib.fields.Field;
import org.wpilib.fields.FieldTag;
import org.wpilib.math.geometry.Pose3d;
import org.wpilib.math.geometry.Rotation3d;
import org.wpilib.math.geometry.Transform3d;
import org.wpilib.math.geometry.Translation3d;
import org.wpilib.util.RawFrame;
import org.wpilib.vision.apriltag.AprilTagImageGenerator;

/**
 * The reference rendering for pose truth: tag36h11 as the AprilTag library prints it (WPILib's
 * {@code AprilTagImageGenerator}, the library's {@code apriltag_to_image}), placed at its field
 * pose (WPILib tag frame: x out of the face, y to the viewer's right, z up; the printed image's
 * top row is +z) and seen by a camera at a known field pose through an OpenCV-model calibration
 * (pinhole with the 8 rational distortion coefficients). Each pixel is the mean of 3x3 rays,
 * undistorted iteratively and cast onto the tag planes.
 *
 * <p>The truth is the camera's field pose, each tag's camera-to-target (PhotonVision's
 * convention: camera NWU, target in the WPILib tag frame) and each tag's corners in TargetModel's
 * (apriltag's) order, in OpenCV's pixel-centre convention. Stock PhotonVision detecting these
 * frames at the truth is the check that the rendering's orientation is the AprilTag library's.
 */
final class TagTruthRenderer {
    static final double TAG_SIZE = 0.1651; // 6.5 in, the black border's outer edge
    static final int BACKGROUND = 150;

    record Scene(String name, Pose3d camera, int[] tags) {}

    record Truth(String name, Pose3d camera, List<TagTruth> tags, byte[] grey) {}

    record TagTruth(int id, Transform3d cameraToTarget, double[] corners) {}

    private final double fx, fy, cx, cy;
    private final double[] d; // k1 k2 p1 p2 k3 k4 k5 k6
    private final int width, height;
    private final Map<Integer, Pose3d> field = new HashMap<>();
    private final Map<Integer, byte[]> patterns = new HashMap<>();

    TagTruthRenderer(double[] k, double[] dist, int width, int height, Field layout) {
        fx = k[0];
        fy = k[4];
        cx = k[2];
        cy = k[5];
        d = new double[8];
        System.arraycopy(dist, 0, d, 0, Math.min(8, dist.length));
        this.width = width;
        this.height = height;
        for (FieldTag t : layout.getTags()) field.put(t.getID(), t.getPose());
    }

    /** The scenes of the truth set: camera field poses looking at 2024 field tags. */
    static List<Scene> scenes() {
        var out = new ArrayList<Scene>();
        // Blue speaker (7, 8 at x -0.04, facing +x), from in front and below; then at an angle, rolled.
        out.add(new Scene("truth_speaker_blue_front", lookAt(2.2, 5.0, 0.55, -0.038, 5.27, 1.45, 0), new int[] {7, 8}));
        out.add(new Scene("truth_speaker_blue_oblique", lookAt(2.6, 3.9, 0.45, -0.038, 5.27, 1.45, 6), new int[] {7, 8}));
        // Blue amp (6, facing -y), one tag, from the left and above its height.
        out.add(new Scene("truth_amp_blue_single", lookAt(1.2, 6.6, 1.6, 1.841, 8.204, 1.356, 0), new int[] {6}));
        // Red speaker (3, 4 at x 16.58, facing -x), from the right, rolled the other way.
        out.add(new Scene("truth_speaker_red_right", lookAt(14.3, 4.3, 0.7, 16.579, 5.27, 1.45, -4), new int[] {3, 4}));
        // Blue source (1, 2, facing 120 degrees), two tags 1.3 m apart, from 2 m.
        out.add(new Scene("truth_source_blue", lookAt(14.63, 2.30, 0.8, 15.63, 0.565, 1.356, 0), new int[] {1, 2}));
        return out;
    }

    /** A camera at (x, y, z) looking at (tx, ty, tz), rolled by {@code rollDeg} about its axis. */
    static Pose3d lookAt(double x, double y, double z, double tx, double ty, double tz, double rollDeg) {
        double dx = tx - x, dy = ty - y, dz = tz - z;
        double yaw = Math.atan2(dy, dx);
        double pitch = -Math.atan2(dz, Math.hypot(dx, dy)); // NWU: +pitch tips x down
        return new Pose3d(new Translation3d(x, y, z), new Rotation3d(Math.toRadians(rollDeg), pitch, yaw));
    }

    /** The AprilTag library's 36h11 image of {@code id}: 10x10, row 0 the printed top. */
    static byte[] pattern36h11(int id) {
        try (RawFrame f = AprilTagImageGenerator.generate36h11AprilTagImage(id)) {
            int w = f.getWidth(), h = f.getHeight(), stride = f.getStride();
            if (w != 10 || h != 10) throw new IllegalStateException("36h11 image " + w + "x" + h);
            ByteBuffer data = f.getData();
            byte[] out = new byte[100];
            for (int y = 0; y < 10; y++) for (int x = 0; x < 10; x++) out[y * 10 + x] = data.get(y * stride + x);
            return out;
        }
    }

    /**
     * Eidos's fingerprint of the shared reference: sha256 over every 36h11 id in order, one byte per
     * pixel (1 white, 0 black), rows top-down; and id 5 drawn with # for black.
     */
    static String fingerprint() throws NoSuchAlgorithmException {
        var sha = MessageDigest.getInstance("SHA-256");
        for (int id = 0; id < 587; id++) {
            byte[] p = pattern36h11(id);
            for (byte b : p) sha.update((byte) ((b & 0xFF) >= 128 ? 1 : 0));
        }
        var sb = new StringBuilder(HexFormat.of().formatHex(sha.digest())).append('\n');
        byte[] five = pattern36h11(5);
        for (int y = 0; y < 10; y++) {
            for (int x = 0; x < 10; x++) sb.append((five[y * 10 + x] & 0xFF) >= 128 ? '.' : '#');
            sb.append('\n');
        }
        return sb.toString();
    }

    Truth render(Scene scene) {
        var tags = new ArrayList<TagTruth>();
        var planes = new ArrayList<double[]>(); // per tag: R^T (row-major, field from tag), t
        var pats = new ArrayList<byte[]>();
        int x0 = width, y0 = height, x1 = 0, y1 = 0;
        for (int id : scene.tags()) {
            Pose3d tag = field.get(id);
            double h = TAG_SIZE / 2;
            // TargetModel's order: (0,-h,-h), (0,h,-h), (0,h,h), (0,-h,h).
            double[][] model = {{0, -h, -h}, {0, h, -h}, {0, h, h}, {0, -h, h}};
            double[] corners = new double[8];
            for (int i = 0; i < 4; i++) {
                double[] uv = project(scene.camera(), tag, model[i]);
                corners[2 * i] = uv[0];
                corners[2 * i + 1] = uv[1];
            }
            // The bounding box of the whole printed square (white ring included, 1.25 x side).
            double r = 1.25 * h;
            for (double[] m : new double[][] {{0, -r, -r}, {0, r, -r}, {0, r, r}, {0, -r, r}}) {
                double[] uv = project(scene.camera(), tag, m);
                x0 = Math.min(x0, (int) Math.floor(uv[0]) - 3);
                y0 = Math.min(y0, (int) Math.floor(uv[1]) - 3);
                x1 = Math.max(x1, (int) Math.ceil(uv[0]) + 3);
                y1 = Math.max(y1, (int) Math.ceil(uv[1]) + 3);
            }
            tags.add(new TagTruth(id, new Transform3d(scene.camera(), tag), corners));
            planes.add(rt(tag));
            pats.add(patterns.computeIfAbsent(id, TagTruthRenderer::pattern36h11));
        }
        byte[] grey = new byte[width * height];
        java.util.Arrays.fill(grey, (byte) BACKGROUND);
        double[] cam = rt(scene.camera());
        x0 = Math.max(0, x0);
        y0 = Math.max(0, y0);
        x1 = Math.min(width - 1, x1);
        y1 = Math.min(height - 1, y1);
        for (int v = y0; v <= y1; v++) {
            for (int u = x0; u <= x1; u++) {
                double sum = 0;
                int n = 0;
                for (int sy = 0; sy < 3; sy++) {
                    for (int sx = 0; sx < 3; sx++) {
                        double pu = u + (sx - 1) / 3.0, pv = v + (sy - 1) / 3.0;
                        double[] ray = undistort((pu - cx) / fx, (pv - cy) / fy);
                        if (ray == null) continue;
                        sum += sample(cam, ray, planes, pats);
                        n++;
                    }
                }
                if (n > 0) grey[v * width + u] = (byte) Math.round(sum / n);
            }
        }
        return new Truth(scene.name(), scene.camera(), tags, grey);
    }

    /** Grey value along a camera ray (normalized EDN x, y): the nearest tag hit, else background. */
    private double sample(double[] cam, double[] n, List<double[]> planes, List<byte[]> pats) {
        // The ray in camera NWU is (1, -x, -y); in the field, R_cam * that, from t_cam.
        double[] dc = {1, -n[0], -n[1]};
        double[] dw = mulT(cam, dc, true);
        double best = Double.POSITIVE_INFINITY;
        double value = BACKGROUND;
        for (int i = 0; i < planes.size(); i++) {
            double[] p = planes.get(i);
            double[] o = {cam[9] - p[9], cam[10] - p[10], cam[11] - p[11]};
            double[] ot = mulT(p, o, false); // tag frame: R_tag^T (t_cam - t_tag)
            double[] dt = mulT(p, dw, false);
            if (ot[0] <= 0 || dt[0] >= 0) continue; // camera behind the face, or ray away
            double s = -ot[0] / dt[0];
            if (s >= best) continue;
            double y = ot[1] + s * dt[1], z = ot[2] + s * dt[2];
            double cell = TAG_SIZE / 8;
            double cu = y / cell + 5, cv = 5 - z / cell;
            if (cu < 0 || cv < 0 || cu >= 10 || cv >= 10) continue;
            best = s;
            value = pats.get(i)[(int) cv * 10 + (int) cu] & 0xFF;
        }
        return value;
    }

    /** Pixel (OpenCV pixel-centre convention) of a point given in a tag's own frame. */
    private double[] project(Pose3d camera, Pose3d tag, double[] p) {
        Translation3d w = new Translation3d(p[0], p[1], p[2]).rotateBy(tag.getRotation()).plus(tag.getTranslation());
        Translation3d c = w.minus(camera.getTranslation()).rotateBy(camera.getRotation().inverse());
        // NWU -> EDN
        double x = -c.getY() / c.getX(), y = -c.getZ() / c.getX();
        double[] dd = distort(x, y);
        return new double[] {fx * dd[0] + cx, fy * dd[1] + cy};
    }

    private double[] distort(double x, double y) {
        double r2 = x * x + y * y;
        double radial = (1 + d[0] * r2 + d[1] * r2 * r2 + d[4] * r2 * r2 * r2) / (1 + d[5] * r2 + d[6] * r2 * r2 + d[7] * r2 * r2 * r2);
        return new double[] {
            x * radial + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x),
            y * radial + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y
        };
    }

    /** Inverse of {@link #distort}, iterated to 1e-12; null where it does not converge. */
    private double[] undistort(double xd, double yd) {
        double x = xd, y = yd;
        for (int i = 0; i < 100; i++) {
            double r2 = x * x + y * y;
            double icdist = (1 + d[5] * r2 + d[6] * r2 * r2 + d[7] * r2 * r2 * r2) / (1 + d[0] * r2 + d[1] * r2 * r2 + d[4] * r2 * r2 * r2);
            double dx = 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x);
            double dy = d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y;
            x = (xd - dx) * icdist;
            y = (yd - dy) * icdist;
        }
        double[] back = distort(x, y);
        if (Math.abs(back[0] - xd) > 1e-12 || Math.abs(back[1] - yd) > 1e-12) return null;
        return new double[] {x, y};
    }

    /** Rotation matrix (row-major, 9) and translation (3) of a pose: [R | t]. */
    private static double[] rt(Pose3d p) {
        var q = p.getRotation().getQuaternion();
        double w = q.getW(), x = q.getX(), y = q.getY(), z = q.getZ();
        return new double[] {
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            p.getX(), p.getY(), p.getZ()
        };
    }

    /** R v (forward) or R^T v (forward false) for an {@link #rt} array. */
    private static double[] mulT(double[] m, double[] v, boolean forward) {
        double[] out = new double[3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) out[i] += (forward ? m[i * 3 + j] : m[j * 3 + i]) * v[j];
        }
        return out;
    }

    static String json(Truth t) {
        var tags = new ArrayList<String>();
        for (var g : t.tags()) {
            var c = g.corners();
            tags.add(
                    String.format(
                            Locale.ROOT,
                            "{\"id\":%d,\"cameraToTarget\":%s,\"corners\":[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]}",
                            g.id(),
                            pose(g.cameraToTarget().getTranslation(), g.cameraToTarget().getRotation()),
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]));
        }
        return String.format(
                "{\"frame\":\"%s\",\"camera\":%s,\"tags\":[%s]}",
                t.name(), pose(t.camera().getTranslation(), t.camera().getRotation()), String.join(",", tags));
    }

    private static String pose(Translation3d t, Rotation3d r) {
        var q = r.getQuaternion();
        return String.format(
                Locale.ROOT,
                "[%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f]",
                t.getX(), t.getY(), t.getZ(), q.getW(), q.getX(), q.getY(), q.getZ());
    }
}
