//! The adapter's image object, standing in for `cv::Mat` behind OpenCV Java's `Mat.nativeObj`.
//!
//! A [`Mat`] is a header (rows, cols, type, row step, offset) over shared [`Storage`]. Headers
//! share storage the way `cv::Mat` headers share data: a row view or a `Mat(Mat, Range)` writes
//! through to the same pixels, and `clone`/`copyTo` copy. Storage is the adapter's own heap, a
//! Java direct `ByteBuffer`, or memory someone else owns (a Styx lease): read-only memory is
//! copied before the first write to it through this header (copy on write), never written.
//!
//! Only 2-D matrices are provided (OpenCV's n-dimensional forms throw).

use std::any::Any;
use std::sync::Arc;

use jni::JNIEnv;
use jni::objects::{JByteBuffer, JDoubleArray, JFloatArray, JIntArray, JByteArray, JShortArray, JPrimitiveArray};
use jni::sys::{jboolean, jdouble, jint, jlong, jobject, jdoubleArray};

use super::{Error, Result, cv};

pub const CV_8U: i32 = 0;
pub const CV_8S: i32 = 1;
pub const CV_16U: i32 = 2;
pub const CV_16S: i32 = 3;
pub const CV_32S: i32 = 4;
pub const CV_32F: i32 = 5;
pub const CV_64F: i32 = 6;
pub const CV_16F: i32 = 7;

pub fn make_type(depth: i32, channels: i32) -> i32 {
    (depth & 7) + ((channels - 1) << 3)
}
pub fn depth_of(typ: i32) -> i32 {
    typ & 7
}
pub fn channels_of(typ: i32) -> i32 {
    ((typ >> 3) & 511) + 1
}
pub fn size1_of(depth: i32) -> usize {
    [1, 1, 2, 2, 4, 4, 8, 2][(depth & 7) as usize]
}
pub fn elem_size_of(typ: i32) -> usize {
    size1_of(depth_of(typ)) * channels_of(typ) as usize
}

enum Owner {
    /// The adapter's own allocation (8-byte aligned).
    Heap(#[allow(dead_code)] Vec<u64>),
    /// A Java direct buffer, kept alive by a global reference.
    Java(#[allow(dead_code)] jni::objects::GlobalRef),
    /// Memory someone else owns (a Styx lease), kept alive while any header uses it.
    External(#[allow(dead_code)] Box<dyn Any + Send + Sync>),
}

/// Pixel memory shared by [`Mat`] headers.
pub struct Storage {
    ptr: *mut u8,
    len: usize,
    writable: bool,
    _owner: Owner,
}

// SAFETY: the pointer is owned by `_owner` for the storage's life; access discipline is OpenCV's
// (the caller does not write a Mat from two threads at once).
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

impl Storage {
    fn heap(len: usize) -> Arc<Self> {
        let mut words = vec![0u64; len.div_ceil(8).max(1)];
        let ptr = words.as_mut_ptr().cast::<u8>();
        Arc::new(Self { ptr, len, writable: true, _owner: Owner::Heap(words) })
    }

    /// Memory at `ptr` (`len` bytes) that `owner` keeps alive.
    ///
    /// # Safety
    /// `ptr..ptr+len` must stay valid (and, if `writable`, writable) while `owner` lives.
    pub unsafe fn external(ptr: *mut u8, len: usize, writable: bool, owner: Box<dyn Any + Send + Sync>) -> Arc<Self> {
        Arc::new(Self { ptr, len, writable, _owner: Owner::External(owner) })
    }
}

/// The adapter's `cv::Mat`.
#[derive(Clone, Default)]
pub struct Mat {
    pub rows: i32,
    pub cols: i32,
    pub typ: i32,
    /// Bytes from one row to the next.
    pub step: usize,
    /// Byte offset of element (0, 0) in `data`.
    pub offset: usize,
    pub data: Option<Arc<Storage>>,
    pub submatrix: bool,
}

impl Mat {
    pub fn new(rows: i32, cols: i32, typ: i32) -> Result<Self> {
        if rows < 0 || cols < 0 {
            return cv(format!("negative size {rows}x{cols}"));
        }
        let typ = typ & 0xFFF;
        if rows == 0 || cols == 0 {
            return Ok(Self { rows, cols, typ, ..Self::default() });
        }
        let step = cols as usize * elem_size_of(typ);
        Ok(Self {
            rows,
            cols,
            typ,
            step,
            offset: 0,
            data: Some(Storage::heap(step * rows as usize)),
            submatrix: false,
        })
    }

    /// A header over `storage`, `step` bytes per row, starting at `offset`.
    pub fn over(storage: Arc<Storage>, rows: i32, cols: i32, typ: i32, step: usize, offset: usize) -> Result<Self> {
        let row_bytes = cols as usize * elem_size_of(typ);
        if rows < 0 || cols < 0 || step < row_bytes {
            return cv(format!("bad layout {rows}x{cols} step {step}"));
        }
        let need = if rows == 0 { 0 } else { offset + step * (rows as usize - 1) + row_bytes };
        if need > storage.len {
            return cv(format!("{rows}x{cols} step {step} needs {need} bytes, buffer has {}", storage.len));
        }
        Ok(Self { rows, cols, typ, step, offset, data: Some(storage), submatrix: false })
    }

    pub fn depth(&self) -> i32 {
        depth_of(self.typ)
    }
    pub fn channels(&self) -> i32 {
        channels_of(self.typ)
    }
    pub fn elem_size(&self) -> usize {
        elem_size_of(self.typ)
    }
    pub fn total(&self) -> usize {
        self.rows as usize * self.cols as usize
    }
    pub fn empty(&self) -> bool {
        self.data.is_none() || self.total() == 0
    }
    pub fn row_bytes(&self) -> usize {
        self.cols as usize * self.elem_size()
    }
    pub fn is_continuous(&self) -> bool {
        self.rows <= 1 || self.step == self.row_bytes()
    }
    pub fn writable(&self) -> bool {
        self.data.as_ref().is_some_and(|d| d.writable)
    }

    /// Address of element (0, 0); null when empty.
    pub fn ptr(&self) -> *mut u8 {
        match &self.data {
            // SAFETY: `offset` lies within the storage (checked when the header was made).
            Some(d) => unsafe { d.ptr.add(self.offset) },
            None => std::ptr::null_mut(),
        }
    }

    /// Row `r`'s bytes.
    pub fn row(&self, r: usize) -> &[u8] {
        debug_assert!(r < self.rows as usize);
        // SAFETY: row `r` lies within the storage, which outlives `self`'s borrow.
        unsafe { std::slice::from_raw_parts(self.ptr().add(r * self.step), self.row_bytes()) }
    }

    /// Row `r`'s bytes for writing; read-only memory is copied first.
    pub fn row_mut(&mut self, r: usize) -> &mut [u8] {
        self.make_writable();
        // SAFETY: as in `row`; the storage is writable.
        unsafe { std::slice::from_raw_parts_mut(self.ptr().add(r * self.step), self.row_bytes()) }
    }

    /// Copy read-only pixels into the adapter's own memory before writing through this header.
    pub fn make_writable(&mut self) {
        if self.data.as_ref().is_some_and(|d| !d.writable) {
            *self = self.deep_clone();
        }
    }

    /// A continuous copy.
    pub fn deep_clone(&self) -> Self {
        if self.empty() {
            return Self { rows: self.rows, cols: self.cols, typ: self.typ, ..Self::default() };
        }
        let mut out = Self::new(self.rows, self.cols, self.typ).expect("size checked");
        for r in 0..self.rows as usize {
            out.row_mut(r).copy_from_slice(self.row(r));
        }
        out
    }

    /// `cv::Mat::create`: keep the pixels when size and type already match, else reallocate.
    pub fn create(&mut self, rows: i32, cols: i32, typ: i32) -> Result<()> {
        let typ = typ & 0xFFF;
        if self.rows == rows && self.cols == cols && self.typ == typ && (self.data.is_some() || rows * cols == 0) {
            return Ok(());
        }
        *self = Self::new(rows, cols, typ)?;
        Ok(())
    }

    /// Rows `start..end` as a header over the same pixels.
    pub fn row_range(&self, start: i32, end: i32) -> Result<Self> {
        if start < 0 || end < start || end > self.rows {
            return cv(format!("row range {start}..{end} outside 0..{}", self.rows));
        }
        let mut out = self.clone();
        out.rows = end - start;
        out.offset = self.offset + start as usize * self.step;
        out.submatrix = out.rows != self.rows || self.submatrix;
        if out.rows == 0 {
            out.data = None;
        }
        Ok(out)
    }

    /// Columns `start..end` as a header over the same pixels.
    pub fn col_range(&self, start: i32, end: i32) -> Result<Self> {
        if start < 0 || end < start || end > self.cols {
            return cv(format!("col range {start}..{end} outside 0..{}", self.cols));
        }
        let mut out = self.clone();
        out.cols = end - start;
        out.offset = self.offset + start as usize * self.elem_size();
        out.submatrix = out.cols != self.cols || self.submatrix;
        if out.cols == 0 {
            out.data = None;
        }
        Ok(out)
    }

    /// Element `(r, c)` channel `ch` as f64.
    pub fn get_f64(&self, r: usize, c: usize, ch: usize) -> f64 {
        let at = c * self.elem_size() + ch * size1_of(self.depth());
        read_f64(self.depth(), &self.row(r)[at..])
    }

    /// Set element `(r, c)` channel `ch`, saturating as OpenCV does.
    pub fn set_f64(&mut self, r: usize, c: usize, ch: usize, v: f64) {
        let at = c * self.elem_size() + ch * size1_of(self.depth());
        let depth = self.depth();
        write_saturate(depth, &mut self.row_mut(r)[at..], v);
    }

    /// Every element of every channel, row-major, as f64.
    pub fn to_f64(&self) -> Vec<f64> {
        let cn = self.channels() as usize;
        let mut out = Vec::with_capacity(self.total() * cn);
        for r in 0..self.rows as usize {
            for c in 0..self.cols as usize {
                for ch in 0..cn {
                    out.push(self.get_f64(r, c, ch));
                }
            }
        }
        out
    }

    /// A `rows x cols` matrix of `typ` holding `values` (row-major, channels interleaved).
    pub fn from_f64(rows: i32, cols: i32, typ: i32, values: &[f64]) -> Result<Self> {
        let mut m = Self::new(rows, cols, typ)?;
        let cn = m.channels() as usize;
        let mut it = values.iter();
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                for ch in 0..cn {
                    m.set_f64(r, c, ch, *it.next().unwrap_or(&0.0));
                }
            }
        }
        Ok(m)
    }

    /// `checkVector(elemChannels, depth, requireContinuous)`: the element count when this is a
    /// vector of `elem_channels`-channel elements, else -1.
    pub fn check_vector(&self, elem_channels: i32, depth: i32, require_continuous: bool) -> i32 {
        let ok = self.data.is_some()
            && (depth <= 0 || self.depth() == depth)
            && (self.is_continuous() || !require_continuous)
            && (((self.rows == 1 || self.cols == 1) && self.channels() == elem_channels)
                || (self.cols == elem_channels && self.channels() == 1));
        if ok { (self.total() as i32 * self.channels()) / elem_channels } else { -1 }
    }
}

pub fn read_f64(depth: i32, b: &[u8]) -> f64 {
    match depth {
        CV_8U => f64::from(b[0]),
        CV_8S => f64::from(b[0] as i8),
        CV_16U => f64::from(u16::from_ne_bytes([b[0], b[1]])),
        CV_16S => f64::from(i16::from_ne_bytes([b[0], b[1]])),
        CV_32S => f64::from(i32::from_ne_bytes(b[..4].try_into().unwrap())),
        CV_32F => f64::from(f32::from_ne_bytes(b[..4].try_into().unwrap())),
        CV_64F => f64::from_ne_bytes(b[..8].try_into().unwrap()),
        _ => f64::from(half_to_f32(u16::from_ne_bytes([b[0], b[1]]))),
    }
}

/// `cv::saturate_cast`: round half to even for integer targets, clamp to range.
pub fn write_saturate(depth: i32, b: &mut [u8], v: f64) {
    fn int(v: f64, lo: f64, hi: f64) -> f64 {
        if v.is_nan() { 0.0 } else { v.round_ties_even().clamp(lo, hi) }
    }
    match depth {
        CV_8U => b[0] = int(v, 0.0, 255.0) as u8,
        CV_8S => b[0] = int(v, -128.0, 127.0) as i8 as u8,
        CV_16U => b[..2].copy_from_slice(&(int(v, 0.0, 65535.0) as u16).to_ne_bytes()),
        CV_16S => b[..2].copy_from_slice(&(int(v, -32768.0, 32767.0) as i16).to_ne_bytes()),
        CV_32S => b[..4].copy_from_slice(&(int(v, i32::MIN as f64, i32::MAX as f64) as i32).to_ne_bytes()),
        CV_32F => b[..4].copy_from_slice(&(v as f32).to_ne_bytes()),
        CV_64F => b[..8].copy_from_slice(&v.to_ne_bytes()),
        _ => b[..2].copy_from_slice(&f32_to_half(v as f32).to_ne_bytes()),
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x3FF);
    let bits = match exp {
        0 if frac == 0 => sign,
        0 => {
            let v = frac as f32 / 1024.0 * 2f32.powi(-14);
            return if sign != 0 { -v } else { v };
        }
        31 => sign | 0x7F80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

fn f32_to_half(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x7F_FFFF;
    if exp >= 31 {
        return sign | 0x7C00 | if f.is_nan() { 0x200 } else { 0 };
    }
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

// ------------------------------------------------------------------ handles

/// The Mat behind a `nativeObj`.
pub fn mat<'a>(handle: jlong) -> Result<&'a mut Mat> {
    if handle == 0 {
        return Err(Error::Arg("null Mat".into()));
    }
    // SAFETY: OpenCV Java only passes `nativeObj` values this module returned (`into_handle`),
    // freed only by `n_delete` when the Java object is collected.
    Ok(unsafe { &mut *(handle as *mut Mat) })
}

pub fn into_handle(m: Mat) -> jlong {
    Box::into_raw(Box::new(m)) as jlong
}

// ------------------------------------------------------------------ natives

pub fn n_delete(_: &mut JNIEnv, h: jlong) -> Result<()> {
    if h != 0 {
        // SAFETY: `h` came from `into_handle` and the Java Cleaner frees it exactly once.
        drop(unsafe { Box::from_raw(h as *mut Mat) });
    }
    Ok(())
}

pub fn n_mat_empty(_: &mut JNIEnv) -> Result<jlong> {
    Ok(into_handle(Mat::default()))
}

pub fn n_mat_rct(_: &mut JNIEnv, rows: jint, cols: jint, typ: jint) -> Result<jlong> {
    Ok(into_handle(Mat::new(rows, cols, typ)?))
}

pub fn n_mat_size_type(_: &mut JNIEnv, width: jdouble, height: jdouble, typ: jint) -> Result<jlong> {
    Ok(into_handle(Mat::new(height as i32, width as i32, typ)?))
}

pub fn n_mat_rct_scalar(
    _: &mut JNIEnv,
    rows: jint,
    cols: jint,
    typ: jint,
    s0: jdouble,
    s1: jdouble,
    s2: jdouble,
    s3: jdouble,
) -> Result<jlong> {
    let mut m = Mat::new(rows, cols, typ)?;
    set_to(&mut m, [s0, s1, s2, s3]);
    Ok(into_handle(m))
}

pub fn n_mat_size_type_scalar(
    env: &mut JNIEnv,
    width: jdouble,
    height: jdouble,
    typ: jint,
    s0: jdouble,
    s1: jdouble,
    s2: jdouble,
    s3: jdouble,
) -> Result<jlong> {
    n_mat_rct_scalar(env, height as i32, width as i32, typ, s0, s1, s2, s3)
}

fn buffer_mat(env: &mut JNIEnv, rows: jint, cols: jint, typ: jint, buf: jobject, step: Option<usize>) -> Result<jlong> {
    // SAFETY: OpenCV Java passes a java.nio.ByteBuffer here.
    let buf = unsafe { JByteBuffer::from_raw(buf) };
    let ptr = env.get_direct_buffer_address(&buf).map_err(|_| Error::Cv("the ByteBuffer is not direct".into()))?;
    let len = env.get_direct_buffer_capacity(&buf)?;
    let owner = env.new_global_ref(&buf)?;
    let storage = Arc::new(Storage { ptr, len, writable: true, _owner: Owner::Java(owner) });
    let step = step.filter(|s| *s != 0).unwrap_or(cols as usize * elem_size_of(typ));
    Ok(into_handle(Mat::over(storage, rows, cols, typ & 0xFFF, step, 0)?))
}

pub fn n_mat_buffer(env: &mut JNIEnv, rows: jint, cols: jint, typ: jint, buf: jobject) -> Result<jlong> {
    buffer_mat(env, rows, cols, typ, buf, None)
}

pub fn n_mat_buffer_step(env: &mut JNIEnv, rows: jint, cols: jint, typ: jint, buf: jobject, step: jlong) -> Result<jlong> {
    buffer_mat(env, rows, cols, typ, buf, Some(step as usize))
}

/// `Mat(Mat m, Range rowRange)`.
pub fn n_mat_rows_of(_: &mut JNIEnv, h: jlong, start: jint, end: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.row_range(start, end)?))
}

/// `Mat(Mat m, Range rowRange, Range colRange)`.
pub fn n_mat_roi_of(_: &mut JNIEnv, h: jlong, rs: jint, re: jint, cs: jint, ce: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.row_range(rs, re)?.col_range(cs, ce)?))
}

/// `submat(Rect roi)`.
pub fn n_submat(_: &mut JNIEnv, h: jlong, x: jint, y: jint, w: jint, hgt: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.row_range(y, y + hgt)?.col_range(x, x + w)?))
}

/// `submat(rowStart, rowEnd, colStart, colEnd)`.
pub fn n_submat_rr(_: &mut JNIEnv, h: jlong, rs: jint, re: jint, cs: jint, ce: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.row_range(rs, re)?.col_range(cs, ce)?))
}

pub fn n_row(_: &mut JNIEnv, h: jlong, y: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.row_range(y, y + 1)?))
}

pub fn n_col(_: &mut JNIEnv, h: jlong, x: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.col_range(x, x + 1)?))
}

pub fn n_row_range(_: &mut JNIEnv, h: jlong, s: jint, e: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.row_range(s, e)?))
}

pub fn n_col_range(_: &mut JNIEnv, h: jlong, s: jint, e: jint) -> Result<jlong> {
    Ok(into_handle(mat(h)?.col_range(s, e)?))
}

pub fn n_rows(_: &mut JNIEnv, h: jlong) -> Result<jint> {
    Ok(mat(h)?.rows)
}
pub fn n_cols(_: &mut JNIEnv, h: jlong) -> Result<jint> {
    Ok(mat(h)?.cols)
}
pub fn n_type(_: &mut JNIEnv, h: jlong) -> Result<jint> {
    Ok(mat(h)?.typ)
}
pub fn n_depth(_: &mut JNIEnv, h: jlong) -> Result<jint> {
    Ok(mat(h)?.depth())
}
pub fn n_channels(_: &mut JNIEnv, h: jlong) -> Result<jint> {
    Ok(mat(h)?.channels())
}
pub fn n_dims(_: &mut JNIEnv, h: jlong) -> Result<jint> {
    let m = mat(h)?;
    Ok(if m.rows == 0 && m.cols == 0 && m.data.is_none() { 0 } else { 2 })
}
pub fn n_elem_size(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    Ok(mat(h)?.elem_size() as jlong)
}
pub fn n_elem_size1(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    Ok(size1_of(mat(h)?.depth()) as jlong)
}
pub fn n_empty(_: &mut JNIEnv, h: jlong) -> Result<jboolean> {
    Ok(mat(h)?.empty() as jboolean)
}
pub fn n_total(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    Ok(mat(h)?.total() as jlong)
}
pub fn n_is_continuous(_: &mut JNIEnv, h: jlong) -> Result<jboolean> {
    Ok(mat(h)?.is_continuous() as jboolean)
}
pub fn n_is_submatrix(_: &mut JNIEnv, h: jlong) -> Result<jboolean> {
    Ok(mat(h)?.submatrix as jboolean)
}
pub fn n_data_addr(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    Ok(mat(h)?.ptr() as jlong)
}
pub fn n_step1(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    let m = mat(h)?;
    Ok((m.step / size1_of(m.depth())) as jlong)
}
pub fn n_step1_i(_: &mut JNIEnv, h: jlong, i: jint) -> Result<jlong> {
    let m = mat(h)?;
    let step = match i {
        0 => m.step,
        1 => m.elem_size(),
        _ => return cv(format!("step1({i}) of a 2-D Mat")),
    };
    Ok((step / size1_of(m.depth())) as jlong)
}

/// `size()` as `{width, height}`.
pub fn n_size(env: &mut JNIEnv, h: jlong) -> Result<jdoubleArray> {
    let m = mat(h)?;
    let out = env.new_double_array(2)?;
    env.set_double_array_region(&out, 0, &[f64::from(m.cols), f64::from(m.rows)])?;
    Ok(out.into_raw())
}

pub fn n_size_i(_: &mut JNIEnv, h: jlong, i: jint) -> Result<jint> {
    let m = mat(h)?;
    match i {
        0 => Ok(m.rows),
        1 => Ok(m.cols),
        _ => cv(format!("size({i}) of a 2-D Mat")),
    }
}

pub fn n_check_vector(_: &mut JNIEnv, h: jlong, cn: jint) -> Result<jint> {
    Ok(mat(h)?.check_vector(cn, -1, true))
}
pub fn n_check_vector_depth(_: &mut JNIEnv, h: jlong, cn: jint, depth: jint) -> Result<jint> {
    Ok(mat(h)?.check_vector(cn, depth, true))
}
pub fn n_check_vector_full(_: &mut JNIEnv, h: jlong, cn: jint, depth: jint, cont: jboolean) -> Result<jint> {
    Ok(mat(h)?.check_vector(cn, depth, cont != 0))
}

pub fn n_create(_: &mut JNIEnv, h: jlong, rows: jint, cols: jint, typ: jint) -> Result<()> {
    mat(h)?.create(rows, cols, typ)
}
pub fn n_create_size(_: &mut JNIEnv, h: jlong, width: jdouble, height: jdouble, typ: jint) -> Result<()> {
    mat(h)?.create(height as i32, width as i32, typ)
}

pub fn n_release(_: &mut JNIEnv, h: jlong) -> Result<()> {
    let m = mat(h)?;
    *m = Mat::default();
    Ok(())
}

pub fn n_clone(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    Ok(into_handle(mat(h)?.deep_clone()))
}

/// `copyTo(dst)`: `dst.create(size, type)`, then the pixels.
pub fn copy_to(src: &Mat, dst: &mut Mat) -> Result<()> {
    if src.empty() {
        *dst = Mat::default();
        return Ok(());
    }
    if std::ptr::eq(src, dst) {
        return Ok(());
    }
    let snapshot = src.clone();
    dst.create(snapshot.rows, snapshot.cols, snapshot.typ)?;
    if dst.ptr() == snapshot.ptr() && dst.step == snapshot.step {
        return Ok(());
    }
    for r in 0..snapshot.rows as usize {
        dst.row_mut(r).copy_from_slice(snapshot.row(r));
    }
    Ok(())
}

pub fn n_copy_to(_: &mut JNIEnv, h: jlong, dst: jlong) -> Result<()> {
    if h == dst {
        return Ok(());
    }
    let src = mat(h)?.clone();
    copy_to(&src, mat(dst)?)
}

pub fn n_copy_to_masked(_: &mut JNIEnv, h: jlong, dst: jlong, mask: jlong) -> Result<()> {
    let src = mat(h)?.clone();
    let mask = mat(mask)?.clone();
    if mask.empty() {
        return copy_to(&src, mat(dst)?);
    }
    if mask.rows != src.rows || mask.cols != src.cols || mask.depth() != CV_8U {
        return cv("copyTo mask must be CV_8U and the size of the source");
    }
    let dst = mat(dst)?;
    let fresh = !(dst.rows == src.rows && dst.cols == src.cols && dst.typ == src.typ && dst.data.is_some());
    dst.create(src.rows, src.cols, src.typ)?;
    let es = src.elem_size();
    let mcn = mask.channels() as usize;
    for r in 0..src.rows as usize {
        let srow = src.row(r).to_vec();
        let mrow = mask.row(r).to_vec();
        let drow = dst.row_mut(r);
        for c in 0..src.cols as usize {
            let on = mrow[c * mcn] != 0;
            if on {
                drow[c * es..(c + 1) * es].copy_from_slice(&srow[c * es..(c + 1) * es]);
            } else if fresh {
                drow[c * es..(c + 1) * es].fill(0);
            }
        }
    }
    Ok(())
}

/// `convertTo(dst, rtype, alpha, beta)`: `rtype < 0` keeps the depth; channels are kept.
pub fn convert_to(src: &Mat, dst: &mut Mat, rtype: i32, alpha: f64, beta: f64) -> Result<()> {
    let depth = if rtype < 0 { src.depth() } else { depth_of(rtype) };
    let typ = make_type(depth, src.channels());
    if src.empty() {
        *dst = Mat::default();
        return Ok(());
    }
    let snapshot = src.clone();
    let mut out = Mat::new(snapshot.rows, snapshot.cols, typ)?;
    let cn = snapshot.channels() as usize;
    for r in 0..snapshot.rows as usize {
        for c in 0..snapshot.cols as usize {
            for ch in 0..cn {
                out.set_f64(r, c, ch, snapshot.get_f64(r, c, ch) * alpha + beta);
            }
        }
    }
    if dst.rows == out.rows && dst.cols == out.cols && dst.typ == out.typ && dst.data.is_some() {
        copy_to(&out, dst)
    } else {
        *dst = out;
        Ok(())
    }
}

pub fn n_convert_to(_: &mut JNIEnv, h: jlong, dst: jlong, rtype: jint) -> Result<()> {
    let src = mat(h)?.clone();
    convert_to(&src, mat(dst)?, rtype, 1.0, 0.0)
}
pub fn n_convert_to_alpha(_: &mut JNIEnv, h: jlong, dst: jlong, rtype: jint, alpha: jdouble) -> Result<()> {
    let src = mat(h)?.clone();
    convert_to(&src, mat(dst)?, rtype, alpha, 0.0)
}
pub fn n_convert_to_ab(_: &mut JNIEnv, h: jlong, dst: jlong, rtype: jint, alpha: jdouble, beta: jdouble) -> Result<()> {
    let src = mat(h)?.clone();
    convert_to(&src, mat(dst)?, rtype, alpha, beta)
}

pub fn n_assign_to(_: &mut JNIEnv, h: jlong, dst: jlong) -> Result<()> {
    let src = mat(h)?.clone();
    *mat(dst)? = src;
    Ok(())
}
pub fn n_assign_to_type(env: &mut JNIEnv, h: jlong, dst: jlong, typ: jint) -> Result<()> {
    if typ < 0 {
        return n_assign_to(env, h, dst);
    }
    let src = mat(h)?.clone();
    convert_to(&src, mat(dst)?, typ, 1.0, 0.0)
}

pub fn set_to(m: &mut Mat, s: [f64; 4]) {
    if m.empty() {
        return;
    }
    let cn = m.channels() as usize;
    // One element's bytes, then repeated.
    let es = m.elem_size();
    let mut elem = vec![0u8; es];
    let size1 = size1_of(m.depth());
    for ch in 0..cn {
        write_saturate(m.depth(), &mut elem[ch * size1..], if ch < 4 { s[ch] } else { 0.0 });
    }
    for r in 0..m.rows as usize {
        for chunk in m.row_mut(r).chunks_exact_mut(es) {
            chunk.copy_from_slice(&elem);
        }
    }
}

pub fn n_set_to(_: &mut JNIEnv, h: jlong, s0: jdouble, s1: jdouble, s2: jdouble, s3: jdouble) -> Result<jlong> {
    let m = mat(h)?;
    set_to(m, [s0, s1, s2, s3]);
    Ok(into_handle(m.clone()))
}

pub fn n_set_to_masked(_: &mut JNIEnv, h: jlong, s0: jdouble, s1: jdouble, s2: jdouble, s3: jdouble, mask: jlong) -> Result<jlong> {
    let mask = mat(mask)?.clone();
    let m = mat(h)?;
    if mask.empty() {
        set_to(m, [s0, s1, s2, s3]);
    } else {
        if mask.rows != m.rows || mask.cols != m.cols {
            return cv("setTo mask size differs");
        }
        let cn = m.channels() as usize;
        let s = [s0, s1, s2, s3];
        for r in 0..m.rows as usize {
            for c in 0..m.cols as usize {
                if mask.get_f64(r, c, 0) != 0.0 {
                    for ch in 0..cn {
                        m.set_f64(r, c, ch, if ch < 4 { s[ch] } else { 0.0 });
                    }
                }
            }
        }
    }
    Ok(into_handle(m.clone()))
}

pub fn n_zeros(_: &mut JNIEnv, rows: jint, cols: jint, typ: jint) -> Result<jlong> {
    Ok(into_handle(Mat::new(rows, cols, typ)?))
}
pub fn n_zeros_size(_: &mut JNIEnv, w: jdouble, h: jdouble, typ: jint) -> Result<jlong> {
    Ok(into_handle(Mat::new(h as i32, w as i32, typ)?))
}
pub fn n_ones(_: &mut JNIEnv, rows: jint, cols: jint, typ: jint) -> Result<jlong> {
    // OpenCV's ones() sets the first channel to 1 and the others to 0.
    let mut m = Mat::new(rows, cols, typ)?;
    set_to(&mut m, [1.0, 0.0, 0.0, 0.0]);
    Ok(into_handle(m))
}
pub fn n_ones_size(env: &mut JNIEnv, w: jdouble, h: jdouble, typ: jint) -> Result<jlong> {
    n_ones(env, h as i32, w as i32, typ)
}
pub fn n_eye(_: &mut JNIEnv, rows: jint, cols: jint, typ: jint) -> Result<jlong> {
    let mut m = Mat::new(rows, cols, typ)?;
    for i in 0..rows.min(cols) as usize {
        m.set_f64(i, i, 0, 1.0);
    }
    Ok(into_handle(m))
}
pub fn n_eye_size(env: &mut JNIEnv, w: jdouble, h: jdouble, typ: jint) -> Result<jlong> {
    n_eye(env, h as i32, w as i32, typ)
}

/// `push_back(m)`: append `m`'s rows (same type and width); an empty Mat becomes a copy.
pub fn push_back(dst: &mut Mat, src: &Mat) -> Result<()> {
    if src.empty() {
        return Ok(());
    }
    if dst.empty() {
        *dst = src.deep_clone();
        return Ok(());
    }
    if src.typ != dst.typ || src.cols != dst.cols {
        return cv(format!(
            "push_back: {}x{} type {} onto {}x{} type {}",
            src.rows, src.cols, src.typ, dst.rows, dst.cols, dst.typ
        ));
    }
    let mut out = Mat::new(dst.rows + src.rows, dst.cols, dst.typ)?;
    for r in 0..dst.rows as usize {
        out.row_mut(r).copy_from_slice(dst.row(r));
    }
    for r in 0..src.rows as usize {
        out.row_mut(dst.rows as usize + r).copy_from_slice(src.row(r));
    }
    *dst = out;
    Ok(())
}

pub fn n_push_back(_: &mut JNIEnv, h: jlong, m: jlong) -> Result<()> {
    let src = mat(m)?.clone();
    push_back(mat(h)?, &src)
}

/// `reshape(cn, rows)`: same pixels, new channel count and row count (continuous only).
pub fn n_reshape(_: &mut JNIEnv, h: jlong, cn: jint, rows: jint) -> Result<jlong> {
    let m = mat(h)?;
    let cn = if cn == 0 { m.channels() } else { cn };
    let total = m.total() as i32 * m.channels();
    let rows = if rows == 0 { m.rows } else { rows };
    if !m.is_continuous() || rows <= 0 || total % (cn * rows) != 0 {
        return cv(format!("reshape({cn}, {rows}) of {}x{}x{}", m.rows, m.cols, m.channels()));
    }
    let mut out = m.clone();
    out.typ = make_type(m.depth(), cn);
    out.rows = rows;
    out.cols = total / (cn * rows);
    out.step = out.row_bytes();
    Ok(into_handle(out))
}
pub fn n_reshape_cn(env: &mut JNIEnv, h: jlong, cn: jint) -> Result<jlong> {
    n_reshape(env, h, cn, 0)
}

pub fn n_t(_: &mut JNIEnv, h: jlong) -> Result<jlong> {
    let m = mat(h)?;
    let cn = m.channels() as usize;
    let mut out = Mat::new(m.cols, m.rows, m.typ)?;
    for r in 0..m.rows as usize {
        for c in 0..m.cols as usize {
            for ch in 0..cn {
                out.set_f64(c, r, ch, m.get_f64(r, c, ch));
            }
        }
    }
    Ok(into_handle(out))
}

pub fn n_dump(env: &mut JNIEnv, h: jlong) -> Result<jobject> {
    let m = mat(h)?;
    let cn = m.channels() as usize;
    let mut s = String::from("[");
    for r in 0..m.rows as usize {
        if r > 0 {
            s.push_str(";\n ");
        }
        for c in 0..m.cols as usize {
            for ch in 0..cn {
                if c + ch > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!("{}", m.get_f64(r, c, ch)));
            }
        }
    }
    s.push(']');
    Ok(env.new_string(s)?.into_raw())
}

/// `get(row, col)`: one element's channels as doubles (null when out of range).
pub fn n_get(env: &mut JNIEnv, h: jlong, row: jint, col: jint) -> Result<jdoubleArray> {
    let m = mat(h)?;
    if m.empty() || row < 0 || col < 0 || row >= m.rows || col >= m.cols {
        return Ok(std::ptr::null_mut());
    }
    let cn = m.channels() as usize;
    let values: Vec<f64> = (0..cn).map(|ch| m.get_f64(row as usize, col as usize, ch)).collect();
    let out = env.new_double_array(cn as i32)?;
    env.set_double_array_region(&out, 0, &values)?;
    Ok(out.into_raw())
}

/// Bytes from element `(row, col)` to the end, as OpenCV's `mat_get`/`mat_put` walk them: the rest
/// of row `row`, then whole rows.
fn walk(m: &Mat, row: i32, col: i32, mut bytes: usize, mut f: impl FnMut(*mut u8, usize)) -> usize {
    if m.empty() || row < 0 || col < 0 || row >= m.rows || col >= m.cols {
        return 0;
    }
    let es = m.elem_size();
    let rest = ((m.rows - row) as usize * m.cols as usize - col as usize) * es;
    bytes = bytes.min(rest);
    let done = bytes;
    let mut r = row as usize;
    let mut c = col as usize;
    while bytes > 0 {
        let n = ((m.cols as usize - c) * es).min(bytes);
        // SAFETY: element (r, c) and the `n` bytes after it lie in row r.
        f(unsafe { m.ptr().add(r * m.step + c * es) }, n);
        bytes -= n;
        r += 1;
        c = 0;
    }
    done
}

macro_rules! get_put {
    ($get:ident, $put:ident, $arr:ty, $t:ty, $depths:expr) => {
        pub fn $get(env: &mut JNIEnv, h: jlong, row: jint, col: jint, count: jint, out: jobject) -> Result<jint> {
            let m = mat(h)?.clone();
            if !$depths.contains(&m.depth()) {
                return Err(Error::Unsupported(format!("Mat depth {} does not match the array", m.depth())));
            }
            // SAFETY: OpenCV Java passes an array of this element type.
            let arr = unsafe { <$arr>::from_raw(out) };
            let mut buf: Vec<$t> = vec![<$t>::default(); count.max(0) as usize];
            let mut at = 0usize;
            let sz = std::mem::size_of::<$t>();
            let done = walk(&m, row, col, buf.len() * sz, |p, n| {
                // SAFETY: `p..p+n` is pixel memory; `buf` has room for `n` more bytes.
                unsafe { std::ptr::copy_nonoverlapping(p, buf.as_mut_ptr().cast::<u8>().add(at), n) };
                at += n;
            });
            set_region(env, &arr, &buf[..done / sz])?;
            Ok(done as jint)
        }

        pub fn $put(env: &mut JNIEnv, h: jlong, row: jint, col: jint, count: jint, data: jobject) -> Result<jint> {
            let m = mat(h)?;
            if !$depths.contains(&m.depth()) {
                return Err(Error::Unsupported(format!("Mat depth {} does not match the array", m.depth())));
            }
            m.make_writable();
            // SAFETY: as above.
            let arr = unsafe { <$arr>::from_raw(data) };
            let mut buf: Vec<$t> = vec![<$t>::default(); count.max(0) as usize];
            get_region(env, &arr, &mut buf)?;
            let mut at = 0usize;
            let done = walk(m, row, col, buf.len() * std::mem::size_of::<$t>(), |p, n| {
                // SAFETY: as above, writing; the storage is writable.
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>().add(at), p, n) };
                at += n;
            });
            Ok(done as jint)
        }
    };
}

trait Region<T> {
    fn get(env: &mut JNIEnv, arr: &Self, buf: &mut [T]) -> Result<()>;
    fn set(env: &mut JNIEnv, arr: &Self, buf: &[T]) -> Result<()>;
}
macro_rules! region {
    ($arr:ty, $t:ty, $g:ident, $s:ident) => {
        impl Region<$t> for $arr {
            fn get(env: &mut JNIEnv, arr: &Self, buf: &mut [$t]) -> Result<()> {
                let len = env.get_array_length(arr)? as usize;
                let n = buf.len().min(len);
                env.$g(arr, 0, &mut buf[..n])?;
                Ok(())
            }
            fn set(env: &mut JNIEnv, arr: &Self, buf: &[$t]) -> Result<()> {
                env.$s(arr, 0, buf)?;
                Ok(())
            }
        }
    };
}
region!(JByteArray<'_>, i8, get_byte_array_region, set_byte_array_region);
region!(JShortArray<'_>, i16, get_short_array_region, set_short_array_region);
region!(JIntArray<'_>, i32, get_int_array_region, set_int_array_region);
region!(JFloatArray<'_>, f32, get_float_array_region, set_float_array_region);
region!(JDoubleArray<'_>, f64, get_double_array_region, set_double_array_region);

fn get_region<T, A: Region<T>>(env: &mut JNIEnv, arr: &A, buf: &mut [T]) -> Result<()> {
    A::get(env, arr, buf)
}
fn set_region<T, A: Region<T>>(env: &mut JNIEnv, arr: &A, buf: &[T]) -> Result<()> {
    A::set(env, arr, buf)
}

get_put!(n_get_b, n_put_b, JByteArray, i8, [CV_8U, CV_8S]);
get_put!(n_get_s, n_put_s, JShortArray, i16, [CV_16U, CV_16S]);
get_put!(n_get_i, n_put_i, JIntArray, i32, [CV_32S]);
get_put!(n_get_f, n_put_f, JFloatArray, f32, [CV_32F]);
get_put!(n_get_d_raw, n_put_d_raw, JDoubleArray, f64, [CV_64F]);

/// `get(row, col, double[])`: only a CV_64F Mat (OpenCV Java checks the depth first).
pub fn n_get_d(env: &mut JNIEnv, h: jlong, row: jint, col: jint, count: jint, out: jobject) -> Result<jint> {
    n_get_d_raw(env, h, row, col, count, out)
}

/// `put(row, col, double...)`: any depth, each value saturated into it, element by element.
pub fn n_put_d(env: &mut JNIEnv, h: jlong, row: jint, col: jint, count: jint, data: jobject) -> Result<jint> {
    // SAFETY: OpenCV Java passes a double[].
    let arr = unsafe { JPrimitiveArray::<jdouble>::from_raw(data) };
    let mut values = vec![0.0; count.max(0) as usize];
    get_region(env, &arr, &mut values)?;
    let m = mat(h)?;
    if m.empty() || row < 0 || col < 0 || row >= m.rows || col >= m.cols {
        return Ok(0);
    }
    let cn = m.channels() as usize;
    let rest = ((m.rows - row) as usize * m.cols as usize - col as usize) * cn;
    let n = values.len().min(rest);
    let mut it = values[..n].iter();
    let (mut r, mut c) = (row as usize, col as usize);
    'outer: loop {
        for ch in 0..cn {
            let Some(v) = it.next() else { break 'outer };
            m.set_f64(r, c, ch, *v);
        }
        c += 1;
        if c == m.cols as usize {
            c = 0;
            r += 1;
        }
    }
    Ok(n as jint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_views_share_pixels_and_copies_do_not() {
        let mut m = Mat::new(3, 4, make_type(CV_32F, 2)).unwrap();
        let mut row = m.row_range(1, 2).unwrap();
        row.set_f64(0, 3, 1, 7.5);
        assert_eq!(m.get_f64(1, 3, 1), 7.5);
        let copy = m.deep_clone();
        m.set_f64(1, 3, 1, 1.0);
        assert_eq!(copy.get_f64(1, 3, 1), 7.5);
        assert!(row.submatrix && !m.submatrix);
    }

    #[test]
    fn saturates_and_rounds_like_opencv() {
        let mut m = Mat::new(1, 4, CV_8U).unwrap();
        for (i, v) in [-3.0, 2.5, 3.5, 300.0].into_iter().enumerate() {
            m.set_f64(0, i, 0, v);
        }
        assert_eq!(m.to_f64(), vec![0.0, 2.0, 4.0, 255.0]);
    }

    #[test]
    fn check_vector_matches_opencv_for_point_lists() {
        // MatOfPoint2f of 5 points: 5x1 CV_32FC2.
        let m = Mat::new(5, 1, make_type(CV_32F, 2)).unwrap();
        assert_eq!(m.check_vector(2, CV_32F, true), 5);
        assert_eq!(m.check_vector(3, CV_32F, true), -1);
        // A 5x2 single-channel matrix is also 5 two-element vectors.
        let n = Mat::new(5, 2, CV_32F).unwrap();
        assert_eq!(n.check_vector(2, -1, true), 5);
    }

    #[test]
    fn read_only_memory_is_copied_before_a_write() {
        let pixels: &'static [u8] = Box::leak(vec![9u8; 16].into_boxed_slice());
        // SAFETY: a leaked slice lives forever.
        let storage = unsafe { Storage::external(pixels.as_ptr().cast_mut(), 16, false, Box::new(())) };
        let mut m = Mat::over(storage, 4, 4, CV_8U, 4, 0).unwrap();
        let view = m.clone();
        m.set_f64(0, 0, 0, 1.0);
        assert_eq!(m.get_f64(0, 0, 0), 1.0);
        assert_eq!(view.get_f64(0, 0, 0), 9.0);
        assert_eq!(pixels[0], 9);
    }

    #[test]
    fn push_back_appends_rows() {
        let mut a = Mat::from_f64(1, 1, make_type(CV_32F, 2), &[1.0, 2.0]).unwrap();
        let b = Mat::from_f64(2, 1, make_type(CV_32F, 2), &[3.0, 4.0, 5.0, 6.0]).unwrap();
        push_back(&mut a, &b).unwrap();
        assert_eq!(a.rows, 3);
        assert_eq!(a.to_f64(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}
