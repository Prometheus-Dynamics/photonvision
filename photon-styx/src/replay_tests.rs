//! Step (a)'s reference: today's fork (this crate's own `Detector`) on the frames
//! `NativeAdapterReplayTest` wrote, with the `PipelineConfig` the fork's Java builds for the same
//! settings. Run by hand: `REPLAY_DIR=<dir> cargo test --lib replay_fork_reference -- --ignored`.
//! Writes `<dir>/fork.jsonl`, one line per frame, and `<dir>/fork.txt` (flat, for the Java side).

use std::fs;
use std::io::Write as _;
use std::path::PathBuf;

use eidos_core::frame_from_visible_bytes;
use serde_json::{Value, json};
use styx_format::{ColorRange, ColorSpace, FourCc, MediaFormat, Resolution};

use crate::config::PipelineConfig;
use crate::detect::Detector;
use crate::geometry::Rotation;

#[test]
#[ignore = "run by tools/replay.sh with REPLAY_DIR set"]
fn replay_fork_reference() {
    let dir = PathBuf::from(std::env::var("REPLAY_DIR").expect("REPLAY_DIR"));
    let index: Value = serde_json::from_str(&fs::read_to_string(dir.join("index.json")).unwrap()).unwrap();
    let config: PipelineConfig = serde_json::from_str(index["forkConfig"].as_str().unwrap()).unwrap();
    let mut detector = Detector::new(&config).unwrap();
    let mut out = fs::File::create(dir.join("fork.jsonl")).unwrap();
    // The same, flat, for the Java side to convert with the fork's own StyxTargetMath:
    // "T <frame> <id> <8 corners> <7 best> <ambiguity>" and "M <frame> <7 field pose>".
    let mut flat = fs::File::create(dir.join("fork.txt")).unwrap();
    for frame in index["frames"].as_array().unwrap() {
        let (w, h) = (frame["width"].as_u64().unwrap() as u32, frame["height"].as_u64().unwrap() as u32);
        let name = frame["name"].as_str().unwrap();
        let pixels = fs::read(dir.join("frames").join(format!("{name}.gray"))).unwrap();
        let format = MediaFormat::new(FourCc::GREY, Resolution::new(w, h).unwrap(), ColorSpace::Unknown, ColorRange::Unknown);
        let lease = frame_from_visible_bytes(format, 0, &pixels).unwrap();
        let d = detector.process(&lease, &lease, Rotation::Deg0).unwrap();
        let targets: Vec<Value> = d
            .targets
            .iter()
            .map(|t| {
                json!({
                    "id": t.id, "hamming": t.hamming, "corners": t.corners, "best": t.best,
                    "alt": t.alt, "ambiguity": t.ambiguity, "usedInMulti": t.used_in_multi,
                })
            })
            .collect();
        for t in &d.targets {
            let nums: Vec<String> = t.corners.iter().chain(t.best.iter()).chain(std::iter::once(&t.ambiguity)).map(|v| format!("{v:.12}")).collect();
            writeln!(flat, "T {name} {} {}", t.id, nums.join(" ")).unwrap();
        }
        if d.multi.valid {
            let nums: Vec<String> = d.multi.pose.iter().map(|v| format!("{v:.12}")).collect();
            writeln!(flat, "M {name} {}", nums.join(" ")).unwrap();
        }
        let multi = if d.multi.valid { json!({"pose": d.multi.pose, "inliers": d.multi.inlier_tags}) } else { Value::Null };
        writeln!(out, "{}", json!({"frame": name, "targets": targets, "multi": multi})).unwrap();
    }
}
