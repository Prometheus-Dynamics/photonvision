//! Generates the native adapter's JNI exports (route N, `src/adapter/`), only with the `adapter`
//! feature. One export per native in `src/adapter/natives.list` (every native the adapted jars
//! declare, from `tools/natives.py declare`): the implementation `src/adapter/natives.table` names
//! for it, or a stub that throws `UnsupportedOperationException` naming the function. Exports use
//! JNI's long (overload-safe) names.
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=src/adapter/natives.list");
    println!("cargo:rerun-if-changed=src/adapter/natives.table");
    println!("cargo:rerun-if-changed=build.rs");
    let out = Path::new(&env::var("OUT_DIR").unwrap()).join("adapter_exports.rs");
    if env::var_os("CARGO_FEATURE_ADAPTER").is_none() {
        fs::write(&out, "").unwrap();
        return;
    }
    let dir = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/adapter");
    let list = fs::read_to_string(dir.join("natives.list")).expect("src/adapter/natives.list");
    let table_src = fs::read_to_string(dir.join("natives.table")).expect("src/adapter/natives.table");
    let mut table = BTreeMap::new();
    for (n, line) in table_src.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        assert!(f.len() == 4, "natives.table:{}: expected <class> <name> <descriptor> <rust path>", n + 1);
        table.insert((f[0].to_owned(), f[1].to_owned(), f[2].to_owned()), f[3].to_owned());
    }
    let mut code = String::new();
    let mut used = 0;
    for line in list.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 3 {
            continue;
        }
        let (class, name, desc) = (f[0], f[1], f[2]);
        let (args, ret) = parse_descriptor(desc);
        let symbol = format!("Java_{}_{}__{}", mangle(class), mangle(name), mangle(&desc[1..desc.find(')').unwrap()]));
        let rty = rust_type(&ret);
        let key = (class.to_owned(), name.to_owned(), desc.to_owned());
        writeln!(code, "#[unsafe(no_mangle)]").unwrap();
        if let Some(path) = table.get(&key) {
            used += 1;
            let params: String = args.iter().enumerate().map(|(i, a)| format!(", a{i}: {}", rust_type(a))).collect();
            let call_args: String = (0..args.len()).map(|i| format!(", a{i}")).collect();
            writeln!(
                code,
                "pub extern \"system\" fn {symbol}(env: *mut jni::sys::JNIEnv, _class: jni::sys::jclass{params}) -> {rty} {{\n    crate::adapter::jcall(env, \"{class}.{name}\", |env| crate::adapter::{path}(env{call_args}))\n}}"
            )
            .unwrap();
        } else {
            let (library, java) = describe(class, name);
            writeln!(
                code,
                "pub extern \"system\" fn {symbol}(env: *mut jni::sys::JNIEnv, _class: jni::sys::jclass) -> {rty} {{\n    crate::adapter::unsupported(env, \"HeliOS adapter: {library} {java}(...) is not provided (native {name}{desc})\");\n    <{rty} as crate::adapter::Zero>::ZERO\n}}"
            )
            .unwrap();
        }
    }
    assert_eq!(used, table.len(), "natives.table names a native that natives.list does not declare");
    fs::write(&out, code).unwrap();
}

/// "OpenCV Imgproc.HoughCircles" from org/opencv/imgproc/Imgproc + HoughCircles_0.
fn describe(class: &str, name: &str) -> (&'static str, String) {
    let library = if class.starts_with("org/opencv/") { "OpenCV" } else { "AprilTag" };
    let simple = class.rsplit('/').next().unwrap().replace('$', ".");
    let mut func = name.strip_prefix("n_").unwrap_or(name);
    if let Some(i) = func.rfind('_')
        && func[i + 1..].chars().all(|c| c.is_ascii_digit())
        && i + 1 < func.len()
    {
        func = &func[..i];
    }
    (library, format!("{simple}.{func}"))
}

/// JNI name mangling (JNI spec, "Resolving Native Method Names").
fn mangle(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '/' => out.push('_'),
            '_' => out.push_str("_1"),
            ';' => out.push_str("_2"),
            '[' => out.push_str("_3"),
            c if c.is_ascii_alphanumeric() => out.push(c),
            c => write!(out, "_0{:04x}", c as u32).unwrap(),
        }
    }
    out
}

/// Argument types and the return type of a method descriptor, each as a field descriptor.
fn parse_descriptor(desc: &str) -> (Vec<String>, String) {
    let close = desc.find(')').unwrap();
    let mut args = Vec::new();
    let b = desc[1..close].as_bytes();
    let mut i = 0;
    while i < b.len() {
        let start = i;
        while b[i] == b'[' {
            i += 1;
        }
        if b[i] == b'L' {
            while b[i] != b';' {
                i += 1;
            }
        }
        i += 1;
        args.push(String::from_utf8(b[start..i].to_vec()).unwrap());
    }
    (args, desc[close + 1..].to_owned())
}

fn rust_type(t: &str) -> &'static str {
    match t {
        "V" => "()",
        "Z" => "jni::sys::jboolean",
        "B" => "jni::sys::jbyte",
        "C" => "jni::sys::jchar",
        "S" => "jni::sys::jshort",
        "I" => "jni::sys::jint",
        "J" => "jni::sys::jlong",
        "F" => "jni::sys::jfloat",
        "D" => "jni::sys::jdouble",
        _ => "jni::sys::jobject",
    }
}
