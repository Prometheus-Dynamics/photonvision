//! The service's run-time mode commands, as PhotonVision uses them: `modes` (a sensor's modes, or
//! a V4L2 node's sizes and size ranges), `mode` (a switch at run time) and `isp` (the processed
//! outputs changed at run time). They are lines on the control socket, read here so this crate
//! needs no newer Styx client: a service without them answers `err`, which is passed on.

use std::time::Duration;

use styx_control_client::{ControlClient, Options};

/// How long a switch or an output change may take to be answered: the service's own bound for a
/// switch's first frame (`SWITCH_ANSWER`, 20 s) and a second more.
pub const CHANGE_ANSWER: Duration = Duration::from_secs(21);

/// One size the camera runs: a sensor mode, or a V4L2 node's listed size in one format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mode {
    pub width: u32,
    pub height: u32,
    /// The fastest rate, in milli-fps; 0 when the service does not know it.
    pub max_fps_milli: u32,
    /// The format's four-character code, when the line names one.
    pub format: Option<String>,
    /// The mode in force.
    pub current: bool,
}

/// A V4L2 node's stepwise or continuous sizes in one format: a size on its step grid is the
/// node's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Range {
    pub min: (u32, u32),
    pub max: (u32, u32),
    pub step: (u32, u32),
    pub max_fps_milli: u32,
    pub format: Option<String>,
    pub current: bool,
}

/// The `modes` answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Listing {
    pub modes: Vec<Mode>,
    pub ranges: Vec<Range>,
}

fn size(word: &str) -> Option<(u32, u32)> {
    let (w, h) = word.split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?))
}

/// `120.000` (or `120`) as milli-fps.
fn milli(text: &str) -> Option<u32> {
    let (whole, frac) = text.split_once('.').unwrap_or((text, ""));
    let mut frac = frac.to_string();
    frac.truncate(3);
    while frac.len() < 3 {
        frac.push('0');
    }
    Some(whole.parse::<u32>().ok()?.checked_mul(1000)? + frac.parse::<u32>().ok()?)
}

/// The words after a line's sizes: `max_fps=`, `format=`, `step=` and `current` (`-` is not
/// known; anything else is passed over, so newer keys read).
struct Keys {
    max_fps_milli: u32,
    format: Option<String>,
    step: Option<(u32, u32)>,
    current: bool,
}

fn keys<'a>(words: impl Iterator<Item = &'a str>) -> Option<Keys> {
    let mut k = Keys {
        max_fps_milli: 0,
        format: None,
        step: None,
        current: false,
    };
    for word in words {
        match word.split_once('=') {
            Some(("max_fps", "-")) => {}
            Some(("max_fps", v)) => k.max_fps_milli = milli(v)?,
            Some(("format", v)) => k.format = (v != "none" && v != "-").then(|| v.to_string()),
            Some(("step", v)) => k.step = Some(size(v)?),
            None if word == "current" => k.current = true,
            _ => {}
        }
    }
    Some(k)
}

/// Reads the `modes` answer's lines (`mode <i> <W>x<H> ..` and `range <i> <min> <max> ..`);
/// other lines are passed over.
pub fn parse(lines: &[String]) -> Listing {
    let mut listing = Listing::default();
    for line in lines {
        let mut words = line.split_ascii_whitespace();
        match words.next() {
            Some("mode") => {
                let parsed = (|| {
                    let _index: u32 = words.next()?.parse().ok()?;
                    let (width, height) = size(words.next()?)?;
                    let k = keys(words)?;
                    Some(Mode {
                        width,
                        height,
                        max_fps_milli: k.max_fps_milli,
                        format: k.format,
                        current: k.current,
                    })
                })();
                listing.modes.extend(parsed);
            }
            Some("range") => {
                let parsed = (|| {
                    let _index: u32 = words.next()?.parse().ok()?;
                    let min = size(words.next()?)?;
                    let max = size(words.next()?)?;
                    let k = keys(words)?;
                    Some(Range {
                        min,
                        max,
                        step: k.step.unwrap_or((1, 1)),
                        max_fps_milli: k.max_fps_milli,
                        format: k.format,
                        current: k.current,
                    })
                })();
                listing.ranges.extend(parsed);
            }
            _ => {}
        }
    }
    listing
}

/// A word the control socket takes as one argument.
fn word(text: &str, what: &str) -> Result<(), String> {
    if text.is_empty() || text.contains(|c: char| c.is_ascii_whitespace() || c.is_control()) {
        return Err(format!("{what} {text:?} is not one word"));
    }
    Ok(())
}

/// The `mode` request: `mode <id> <W>x<H>[@fps] [format]`, `fps_milli` 0 for the mode's fastest.
pub fn switch_request(camera: &str, width: u32, height: u32, fps_milli: u32, format: Option<&str>) -> Result<String, String> {
    word(camera, "camera id")?;
    if width == 0 || height == 0 {
        return Err("a mode's width and height are above 0".into());
    }
    let mut request = format!("mode {camera} {width}x{height}");
    if fps_milli != 0 {
        request.push_str(&format!("@{}.{:03}", fps_milli / 1000, fps_milli % 1000));
    }
    if let Some(format) = format {
        word(format, "format")?;
        request.push(' ');
        request.push_str(format);
    }
    Ok(request)
}

/// The `isp` request from its keys (`format=<fourcc>`, `size=<W>x<H>|raw`,
/// `second=<fourcc>:<W>x<H>|off`), each one word.
pub fn isp_request(camera: &str, keys: &[&str]) -> Result<String, String> {
    word(camera, "camera id")?;
    if keys.is_empty() {
        return Err("isp needs at least one of format=, size= and second=".into());
    }
    let mut request = format!("isp {camera}");
    for key in keys {
        word(key, "isp key")?;
        match key.split_once('=') {
            Some(("format" | "size" | "second", v)) if !v.is_empty() => {}
            _ => return Err(format!("isp key {key:?} is not format=, size= or second=")),
        }
        request.push(' ');
        request.push_str(key);
    }
    Ok(request)
}

/// A control client whose requests may wait for a switch's answer.
pub fn change_client(path: std::path::PathBuf) -> ControlClient {
    ControlClient::with_options(
        path,
        Options {
            timeout: CHANGE_ANSWER,
            ..Options::default()
        },
    )
}

/// `camera`'s modes (a sensor's) or sizes and ranges (a V4L2 node's).
pub fn list(camera: &str) -> Result<Listing, String> {
    list_at(crate::session::control_socket(), camera)
}

/// [`list`] on the control socket at `path`. A service built before `modes` answers
/// `err unknown request modes`: that is the `Err`, and the caller keeps its own modes.
pub fn list_at(path: std::path::PathBuf, camera: &str) -> Result<Listing, String> {
    word(camera, "camera id")?;
    let lines = ControlClient::new(path)
        .ask(&format!("modes {camera}"))
        .map_err(|e| format!("modes {camera}: {e}"))?;
    Ok(parse(&lines))
}

/// Switches `camera` at run time; the answer line (`switched ..`, or `pending ..` for a camera
/// not streaming). Its readers see their streams end as reconfigured and connect again.
pub fn switch(camera: &str, width: u32, height: u32, fps_milli: u32, format: Option<&str>) -> Result<String, String> {
    switch_at(crate::session::control_socket(), camera, width, height, fps_milli, format)
}

/// [`switch`] on the control socket at `path`; a service built before `mode` refuses it (`Err`).
pub fn switch_at(
    path: std::path::PathBuf,
    camera: &str,
    width: u32,
    height: u32,
    fps_milli: u32,
    format: Option<&str>,
) -> Result<String, String> {
    let request = switch_request(camera, width, height, fps_milli, format)?;
    let lines = change_client(path)
        .ask(&request)
        .map_err(|e| format!("{request}: {e}"))?;
    Ok(lines.into_iter().next().unwrap_or_default())
}

/// Changes `camera`'s processed outputs at run time; the answer line (`isp-changed ..` or
/// `pending ..`).
pub fn isp(camera: &str, keys: &[&str]) -> Result<String, String> {
    isp_at(crate::session::control_socket(), camera, keys)
}

/// [`isp`] on the control socket at `path`; a service built before `isp` refuses it (`Err`).
pub fn isp_at(path: std::path::PathBuf, camera: &str, keys: &[&str]) -> Result<String, String> {
    let request = isp_request(camera, keys)?;
    let lines = change_client(path)
        .ask(&request)
        .map_err(|e| format!("{request}: {e}"))?;
    Ok(lines.into_iter().next().unwrap_or_default())
}

/// The listing as `StyxJNI.listModes` gives it, one string a line: `mode <W> <H> <max fps milli>
/// <format|-> <current 0|1>` and `range <minW> <minH> <maxW> <maxH> <stepW> <stepH> <max fps
/// milli> <format|-> <current 0|1>`.
pub fn jni_lines(listing: &Listing) -> Vec<String> {
    let f = |format: &Option<String>| format.clone().unwrap_or_else(|| "-".into());
    listing
        .modes
        .iter()
        .map(|m| format!("mode {} {} {} {} {}", m.width, m.height, m.max_fps_milli, f(&m.format), u8::from(m.current)))
        .chain(listing.ranges.iter().map(|r| {
            format!(
                "range {} {} {} {} {} {} {} {} {}",
                r.min.0,
                r.min.1,
                r.max.0,
                r.max.1,
                r.step.0,
                r.step.1,
                r.max_fps_milli,
                f(&r.format),
                u8::from(r.current)
            )
        }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &[&str]) -> Vec<String> {
        text.iter().map(|l| (*l).to_string()).collect()
    }

    #[test]
    fn sensor_modes_and_v4l2_sizes_and_ranges_read() {
        let listing = parse(&lines(&[
            "mode 0 1280x800 max_fps=120.600 bits=8 format=GREY current",
            "mode 1 640x400 max_fps=259.800 bits=8 format=GREY",
            "mode 2 1920x1080 max_fps=- bits=- format=MJPG",
            "range 3 16x16 1920x1080 step=16x8 max_fps=60.000 bits=- format=MJPG",
            "something newer",
        ]));
        assert_eq!(listing.modes.len(), 3);
        assert_eq!(
            listing.modes[0],
            Mode {
                width: 1280,
                height: 800,
                max_fps_milli: 120_600,
                format: Some("GREY".into()),
                current: true
            }
        );
        assert_eq!(listing.modes[2].max_fps_milli, 0);
        assert!(!listing.modes[1].current);
        assert_eq!(
            listing.ranges,
            vec![Range {
                min: (16, 16),
                max: (1920, 1080),
                step: (16, 8),
                max_fps_milli: 60_000,
                format: Some("MJPG".into()),
                current: false
            }]
        );
    }

    #[test]
    fn requests_are_one_line_of_words() {
        assert_eq!(switch_request("video:/dev/video1", 640, 480, 0, None).unwrap(), "mode video:/dev/video1 640x480");
        assert_eq!(
            switch_request("cam", 1280, 720, 60_000, Some("YUYV")).unwrap(),
            "mode cam 1280x720@60.000 YUYV"
        );
        assert!(switch_request("cam", 0, 720, 0, None).is_err());
        assert!(switch_request("c a", 640, 480, 0, None).is_err());
        assert_eq!(
            isp_request("cam", &["format=NV12", "second=off"]).unwrap(),
            "isp cam format=NV12 second=off"
        );
        assert!(isp_request("cam", &[]).is_err());
        assert!(isp_request("cam", &["gain=2"]).is_err());
        assert!(isp_request("cam", &["size=1 2"]).is_err());
    }

    /// A stub control socket answering each request line with `answer(line)` (lines, the last
    /// `ok` or `err ..`), for `requests` requests.
    fn stub(name: &str, requests: usize, answer: fn(&str) -> Vec<String>) -> (std::path::PathBuf, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader, Write};
        let path = std::env::temp_dir().join(format!("photonstyx-{name}-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).expect("bind the stub");
        let thread = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for _ in 0..requests {
                let (stream, _) = listener.accept().expect("a request");
                let mut line = String::new();
                BufReader::new(&stream).read_line(&mut line).expect("the request line");
                let line = line.trim_end().to_string();
                let mut out = &stream;
                for reply in answer(&line) {
                    writeln!(out, "{reply}").expect("answer");
                }
                seen.push(line);
            }
            seen
        });
        (path, thread)
    }

    /// The service in the pv1494 image (Styx `next` 48186131) predates `modes`, `mode` and `isp`
    /// and answers each `err unknown request <verb>`: each call is a plain `Err` (the caller keeps
    /// the OV9782 table and closes and opens the session as before), never a panic or a hang.
    #[test]
    fn an_old_service_refuses_the_mode_commands_with_a_plain_error() {
        let (path, thread) = stub("old", 3, |line| {
            let verb = line.split_ascii_whitespace().next().unwrap_or("");
            vec![format!("err unknown request {verb}")]
        });
        let listed = list_at(path.clone(), "cam0");
        assert!(listed.as_ref().is_err_and(|e| e.contains("unknown request modes")), "{listed:?}");
        let switched = switch_at(path.clone(), "cam0", 640, 400, 60_000, None);
        assert!(switched.as_ref().is_err_and(|e| e.contains("unknown request mode")), "{switched:?}");
        let changed = isp_at(path.clone(), "cam0", &["second=off"]);
        assert!(changed.as_ref().is_err_and(|e| e.contains("unknown request isp")), "{changed:?}");
        assert_eq!(
            thread.join().expect("the stub"),
            vec!["modes cam0", "mode cam0 640x400@60.000", "isp cam0 second=off"]
        );
        let _ = std::fs::remove_file(path);
    }

    /// A newer service answers the three commands: the listing reads, and the answer lines come
    /// back as they are.
    #[test]
    fn a_new_service_lists_switches_and_changes_the_outputs() {
        let (path, thread) = stub("new", 3, |line| match line.split_ascii_whitespace().next() {
            Some("modes") => vec![
                "mode 0 1280x800 max_fps=120.600 bits=8 format=GREY current".into(),
                "mode 1 640x400 max_fps=259.800 bits=8 format=GREY".into(),
                "ok".into(),
            ],
            Some("mode") => vec![
                "switched mode=1 size=640x400 fps=59.984 format=GREY generation=3 aaa=seeded".into(),
                "ok".into(),
            ],
            _ => vec!["isp-changed output0=NV12:1280x800 output1=off generation=4".into(), "ok".into()],
        });
        let listed = list_at(path.clone(), "cam0").expect("the listing");
        assert_eq!(listed.modes.len(), 2);
        assert!(listed.modes[0].current);
        assert!(switch_at(path.clone(), "cam0", 640, 400, 60_000, None).unwrap().starts_with("switched mode=1"));
        assert!(isp_at(path.clone(), "cam0", &["second=off"]).unwrap().starts_with("isp-changed"));
        thread.join().expect("the stub");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn the_jni_lines_carry_every_field() {
        let listing = parse(&lines(&[
            "mode 0 1280x800 max_fps=120.600 bits=8 format=GREY current",
            "range 1 16x16 1920x1080 step=16x8 max_fps=- bits=- format=MJPG",
        ]));
        assert_eq!(
            jni_lines(&listing),
            vec!["mode 1280 800 120600 GREY 1", "range 16 16 1920 1080 16 8 0 MJPG 0"]
        );
    }
}
