//! `libphotonstyx.so`: PhotonVision's experimental Styx capture and Eidos AprilTag backend,
//! as JNI for `org.photonvision.styx.StyxJNI`.
//!
//! Handles are positive `long`s into a process-wide table. Each JNI entry point catches panics
//! and turns them into Java exceptions (a panic must never unwind into the JVM).

#[cfg(feature = "adapter")]
pub mod adapter;
pub mod calibrate;
pub mod config;
pub mod detect;
pub mod geometry;
pub mod modes;
pub mod overlay;
pub mod pack;
pub mod session;
mod tagframe;

#[cfg(test)]
mod e2e_tests;
#[cfg(test)]
mod pose_tests;
#[cfg(test)]
mod replay_tests;

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use jni::JNIEnv;
use eidos_calibration::PixelCoordinate;
use jni::objects::{JByteArray, JClass, JDoubleArray, JIntArray, JObjectArray, JString};
use jni::sys::{jdouble, jint, jlong};

use config::PipelineConfig;
use session::Session;

static SESSIONS: LazyLock<Mutex<HashMap<i64, Arc<Session>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_HANDLE: AtomicI64 = AtomicI64::new(1);

fn sessions() -> MutexGuard<'static, HashMap<i64, Arc<Session>>> {
    SESSIONS.lock().unwrap_or_else(|e| e.into_inner())
}

fn session(handle: i64) -> Result<Arc<Session>, String> {
    sessions()
        .get(&handle)
        .cloned()
        .ok_or_else(|| format!("no open camera for handle {handle}"))
}

/// Run `body`, turning an error into a Java exception of `exception` and a panic into an
/// `IllegalStateException`. Returns `fallback` on either.
fn guarded<'l, T>(
    env: &mut JNIEnv<'l>,
    exception: &str,
    fallback: T,
    body: impl FnOnce(&mut JNIEnv<'l>) -> Result<T, String>,
) -> T {
    let outcome = catch_unwind(AssertUnwindSafe(|| body(env)));
    match outcome {
        Ok(Ok(value)) => value,
        Ok(Err(message)) => {
            let _ = env.throw_new(exception, message);
            fallback
        }
        Err(_) => {
            let _ = env.throw_new("java/lang/IllegalStateException", "photonstyx panicked");
            fallback
        }
    }
}

fn millis(ms: jlong) -> Duration {
    Duration::from_millis(ms.max(0) as u64)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_listCameras<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
) -> JObjectArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JObjectArray::default(), |env| {
        let names = session::list_cameras();
        let string_class = env.find_class("java/lang/String").map_err(|e| e.to_string())?;
        let array = env
            .new_object_array(names.len() as i32, string_class, JString::default())
            .map_err(|e| e.to_string())?;
        for (i, name) in names.iter().enumerate() {
            let js = env.new_string(name).map_err(|e| e.to_string())?;
            env.set_object_array_element(&array, i as i32, js).map_err(|e| e.to_string())?;
        }
        Ok(array)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_open<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    camera: JString<'l>,
    width: jint,
    height: jint,
    fps: jint,
) -> jlong {
    guarded(&mut env, "java/lang/IllegalStateException", 0, |env| {
        let camera: String = env.get_string(&camera).map_err(|e| e.to_string())?.into();
        let opened = Session::open(&camera, width.max(1) as u32, height.max(1) as u32, fps.max(0) as u32)?;
        let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        sessions().insert(handle, Arc::new(opened));
        Ok(handle)
    })
}

/// The opened mode's window in the sensor's full field as `[x, y, width, height]`, or an empty
/// array for a full-field mode.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_cropRect<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
) -> JIntArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JIntArray::default(), |env| {
        let crop = session(handle)?.crop();
        let values: &[i32] = crop.as_ref().map_or(&[], |c| c.as_slice());
        let array = env.new_int_array(values.len() as i32).map_err(|e| e.to_string())?;
        env.set_int_array_region(&array, 0, values).map_err(|e| e.to_string())?;
        Ok(array)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_close(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    guarded(&mut env, "java/lang/IllegalStateException", (), |_| {
        let removed = sessions().remove(&handle);
        if let Some(session) = removed {
            session.stop();
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_configure(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    json: JString<'_>,
) {
    guarded(&mut env, "java/lang/IllegalArgumentException", (), |env| {
        let json: String = env.get_string(&json).map_err(|e| e.to_string())?.into();
        let config = PipelineConfig::parse(&json)?;
        session(handle)?.configure(&config)
    })
}

/// Set the session's output rotation (`0`, `90`, `180` or `270` degrees CCW, matching
/// `ImageRotationMode`). Applies to raw preview, processed preview, and AprilTag coordinates.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_setRotation(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    degrees: jint,
) {
    guarded(&mut env, "java/lang/IllegalArgumentException", (), |_| {
        session(handle)?.set_rotation(degrees)
    })
}

/// Apply a standard camera control (`session::CONTROL_*`); returns the value in effect.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_setControl<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
    kind: jint,
    value: jdouble,
) -> jdouble {
    guarded(&mut env, "java/lang/IllegalStateException", f64::NAN, |_| {
        session(handle)?.set_control(kind, value)
    })
}

/// Wait up to `timeoutMs` for a frame and run the detector on it. Returns the packed result
/// (see `pack.rs`), or an empty array on timeout.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_processFrame<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
    timeout_ms: jlong,
) -> JByteArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JByteArray::default(), |env| {
        let bytes = session(handle)?.process(millis(timeout_ms))?.unwrap_or_default();
        env.byte_array_from_slice(&bytes).map_err(|e| e.to_string())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_rawJpeg<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
    timeout_ms: jlong,
) -> JByteArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JByteArray::default(), |env| {
        let bytes = session(handle)?.raw_jpeg(millis(timeout_ms)).unwrap_or_default();
        env.byte_array_from_slice(&bytes).map_err(|e| e.to_string())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_processedJpeg<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
    timeout_ms: jlong,
) -> JByteArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JByteArray::default(), |env| {
        let bytes = session(handle)?.processed_jpeg(millis(timeout_ms)).unwrap_or_default();
        env.byte_array_from_slice(&bytes).map_err(|e| e.to_string())
    })
}

/// CLOCK_BOOTTIME now, the clock frame capture times are on.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_nowBoottimeNanos(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jlong {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes one timespec through a valid pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut ts) };
    ts.tv_sec as jlong * 1_000_000_000 + ts.tv_nsec as jlong
}

/// Ask for a board detection (`calibrate::BoardConfig` JSON) on the next camera frame. The result
/// rides in that frame's record (`FrameRecord::board`, see `pack.rs`).
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_requestBoard(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    board: JString<'_>,
) {
    guarded(&mut env, "java/lang/IllegalArgumentException", (), |env| {
        let json: String = env.get_string(&board).map_err(|e| e.to_string())?.into();
        let board = calibrate::BoardConfig::parse(&json)?;
        session(handle)?.request_board(board);
        Ok(())
    })
}

/// Enable or disable continuous calibration-board preview detection on the processed stream.
/// Passing null or an empty string clears the preview board and any drawn board overlay.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_setBoardPreview<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
    board: JString<'l>,
) {
    guarded(&mut env, "java/lang/IllegalArgumentException", (), |env| {
        let parsed = if board.is_null() {
            None
        } else {
            let json: String = env.get_string(&board).map_err(|e| e.to_string())?.into();
            if json.trim().is_empty() {
                None
            } else {
                Some(calibrate::BoardConfig::parse(&json)?)
            }
        };
        session(handle)?.set_board_preview(parsed);
        Ok(())
    })
}

/// Takes the full-resolution JPEG captured on the most recent accepted board snapshot, or an empty
/// byte array when none is available.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_takeBoardSnapshotJpeg<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    handle: jlong,
) -> JByteArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JByteArray::default(), |env| {
        let bytes = session(handle)?.take_board_snapshot_jpeg().unwrap_or_default();
        env.byte_array_from_slice(&bytes).map_err(|e| e.to_string())
    })
}

/// Solve the camera from board views. Views are flat: `viewSizes[v]` corners of view `v`, taken in
/// order from `ids` (chessboard or ChArUco corner ids) and `corners` (u, v pairs). Returns
/// `[fx, fy, cx, cy, skew, rms, distortionCount, converged, distortion..., viewRms...,
///   poses (V * 6: rx ry rz tx ty tz), objectPoints (total * 3: x y z),
///   reprojectionErrors (total * 2: du dv)]`,
/// with distortion in OpenCV's order (k1 k2 p1 p2 k3 for `pinhole`, k1 k2 k3 k4 for `fisheye`).
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_calibrate<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    board: JString<'l>,
    lens: JString<'l>,
    view_sizes: JIntArray<'l>,
    ids: JIntArray<'l>,
    corners: JDoubleArray<'l>,
) -> JDoubleArray<'l> {
    guarded(&mut env, "java/lang/IllegalArgumentException", JDoubleArray::default(), |env| {
        let board: String = env.get_string(&board).map_err(|e| e.to_string())?.into();
        let lens: String = env.get_string(&lens).map_err(|e| e.to_string())?.into();
        let board = calibrate::BoardConfig::parse(&board)?;
        let lens = calibrate::lens_model(&lens)?;
        let sizes = int_array(env, &view_sizes)?;
        let ids = int_array(env, &ids)?;
        let corners = double_array(env, &corners)?;
        let views = split_views(&sizes, &ids, &corners)?;
        let solved = calibrate::solve(&board, lens, &views)?;

        let total_corners: usize = views.iter().map(|v| v.ids.len()).sum();
        let mut out = Vec::with_capacity(
            8 + solved.distortion.len()
                + solved.view_rms.len()
                + solved.poses.len() * 6
                + total_corners * 5,
        );
        out.extend([
            solved.fx,
            solved.fy,
            solved.cx,
            solved.cy,
            solved.skew,
            solved.rms,
            solved.distortion.len() as f64,
            if solved.converged { 1.0 } else { 0.0 },
        ]);
        out.extend(&solved.distortion);
        out.extend(&solved.view_rms);
        for pose in &solved.poses {
            out.extend(pose);
        }
        for view_obj in &solved.object_points {
            for pt in view_obj {
                out.extend(pt);
            }
        }
        for view_err in &solved.reprojection_errors {
            for err in view_err {
                out.extend(err);
            }
        }
        let array = env.new_double_array(out.len() as i32).map_err(|e| e.to_string())?;
        env.set_double_array_region(&array, 0, &out).map_err(|e| e.to_string())?;
        Ok(array)
    })
}

fn int_array(env: &mut JNIEnv<'_>, array: &JIntArray<'_>) -> Result<Vec<i32>, String> {
    let len = env.get_array_length(array).map_err(|e| e.to_string())? as usize;
    let mut out = vec![0i32; len];
    env.get_int_array_region(array, 0, &mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn double_array(env: &mut JNIEnv<'_>, array: &JDoubleArray<'_>) -> Result<Vec<f64>, String> {
    let len = env.get_array_length(array).map_err(|e| e.to_string())? as usize;
    let mut out = vec![0f64; len];
    env.get_double_array_region(array, 0, &mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Splits the flat view arrays (see `calibrate` above) into views, checking their sizes.
fn split_views(sizes: &[i32], ids: &[i32], corners: &[f64]) -> Result<Vec<calibrate::View>, String> {
    if corners.len() != 2 * ids.len() {
        return Err(format!("{} corner coordinates for {} corner ids", corners.len(), ids.len()));
    }
    let mut views = Vec::with_capacity(sizes.len());
    let mut at = 0usize;
    for &size in sizes {
        let size = usize::try_from(size).map_err(|_| format!("bad view size {size}"))?;
        if at + size > ids.len() {
            return Err("the view sizes name more corners than were given".into());
        }
        let mut view = calibrate::View::default();
        for i in at..at + size {
            let id = u32::try_from(ids[i]).map_err(|_| format!("bad corner id {}", ids[i]))?;
            view.ids.push(id);
            view.corners.push(PixelCoordinate {
                u: corners[2 * i],
                v: corners[2 * i + 1],
            });
        }
        views.push(view);
        at += size;
    }
    if at != ids.len() {
        return Err(format!("the view sizes name {at} corners, but {} were given", ids.len()));
    }
    Ok(views)
}

/// Strings from `items` as a Java `String[]`.
fn string_array<'l>(env: &mut JNIEnv<'l>, items: &[String]) -> Result<JObjectArray<'l>, String> {
    let string_class = env.find_class("java/lang/String").map_err(|e| e.to_string())?;
    let array = env
        .new_object_array(items.len() as i32, string_class, JString::default())
        .map_err(|e| e.to_string())?;
    for (i, item) in items.iter().enumerate() {
        let js = env.new_string(item).map_err(|e| e.to_string())?;
        env.set_object_array_element(&array, i as i32, js).map_err(|e| e.to_string())?;
    }
    Ok(array)
}

/// The camera's modes or sizes, one line each (see `modes::jni_lines`). An `IllegalStateException`
/// when the service does not answer `modes` (one built before it).
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_listModes<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    camera: JString<'l>,
) -> JObjectArray<'l> {
    guarded(&mut env, "java/lang/IllegalStateException", JObjectArray::default(), |env| {
        let camera: String = env.get_string(&camera).map_err(|e| e.to_string())?.into();
        let lines = modes::jni_lines(&modes::list(&camera)?);
        string_array(env, &lines)
    })
}

/// Switches the camera's mode at run time (`fpsMilli` 0 for the mode's fastest, `format` null to
/// keep the one in force); the service's answer line. With `handle` an open session of the
/// camera, its crop is the new mode's on return and its readers connect again on their own; 0 for
/// a camera not open. An `IllegalArgumentException` carries the service's refusal.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_switchMode<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    camera: JString<'l>,
    width: jint,
    height: jint,
    fps_milli: jint,
    format: JString<'l>,
    handle: jlong,
) -> JString<'l> {
    guarded(&mut env, "java/lang/IllegalArgumentException", JString::default(), |env| {
        let camera: String = env.get_string(&camera).map_err(|e| e.to_string())?.into();
        let format: Option<String> = if format.is_null() {
            None
        } else {
            Some(env.get_string(&format).map_err(|e| e.to_string())?.into())
        };
        let (width, height, fps_milli) = (width.max(0) as u32, height.max(0) as u32, fps_milli.max(0) as u32);
        let answer = if handle != 0 {
            session(handle)?.switch_mode(width, height, fps_milli, format.as_deref())?
        } else {
            modes::switch(&camera, width, height, fps_milli, format.as_deref())?
        };
        env.new_string(answer).map_err(|e| e.to_string())
    })
}

/// Changes the camera's processed outputs at run time from space-separated keys
/// (`format=<fourcc> size=<W>x<H>|raw second=<fourcc>:<W>x<H>|off`); the service's answer line.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_setIspOutputs<'l>(
    mut env: JNIEnv<'l>,
    _class: JClass<'l>,
    camera: JString<'l>,
    keys: JString<'l>,
) -> JString<'l> {
    guarded(&mut env, "java/lang/IllegalArgumentException", JString::default(), |env| {
        let camera: String = env.get_string(&camera).map_err(|e| e.to_string())?.into();
        let keys: String = env.get_string(&keys).map_err(|e| e.to_string())?.into();
        let keys: Vec<&str> = keys.split_ascii_whitespace().collect();
        let answer = modes::isp(&camera, &keys)?;
        env.new_string(answer).map_err(|e| e.to_string())
    })
}

/// Run-time changes the session's readers came back from.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_photonvision_styx_StyxJNI_reconfigures(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jlong {
    guarded(&mut env, "java/lang/IllegalStateException", 0, |_| {
        Ok(session(handle)?.reconfigures() as jlong)
    })
}
