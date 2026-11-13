//! Borrowed buffer descriptors for the C ABI of native innovation whitening.
//!
//! A descriptor never owns memory. It records where the caller's element
//! sequence starts (`data`) and how many elements it contains (`len`); Rust
//! borrows that memory for the duration of one call and never frees,
//! reallocates, or retains the pointer.
//!
//! `len == 0` is a valid empty buffer, and `data` may then be null. This keeps
//! zero-sized cases expressible without a special sentinel pointer: `D = 0`
//! yields an empty `design`/`g` buffer, and a run with a single observation
//! epoch has no transitions, so `f`, `q`, and `b` are all empty.
//!
//! Empty buffers still need care at the Rust boundary.
//! `slice::from_raw_parts` and `slice::from_raw_parts_mut` require a non-null,
//! aligned pointer even when the length is zero, so conversion must branch on
//! `len` first and build an empty slice without touching `data`.
//!
//! These structs are plain data and perform no validation. Converting a
//! descriptor is `unsafe`: a non-empty one must point to `len` properly aligned
//! elements within one allocation that stays alive for the call. Inputs must
//! be initialized and remain unchanged; output storage may be uninitialized
//! and is initialized before Rust borrows it. Writable ranges, including the
//! error message and scalar output, must be exclusive and must not overlap
//! inputs or one another. Length and dimension consistency is checked only
//! after conversion; status codes cannot make invalid pointers safe.

use std::{
    ffi::c_char,
    panic::{AssertUnwindSafe, catch_unwind},
};

use crate::native_whitening::{WhiteningCotangents, WhiteningInput};

/// Borrowed read-only `f64` input buffer.
///
/// - `len` counts `f64` elements, not bytes.
/// - `data` borrows caller memory for one call; Rust never frees it.
/// - `len == 0` is valid and permits `data == NULL`.
///
/// Before borrowing a nonempty buffer, the caller must provide a non-null,
/// aligned pointer to `len` initialized, readable elements in one allocation.
/// The range must remain alive and unchanged throughout the borrow, occupy at
/// most `isize::MAX` bytes, and not wrap around the address space.
#[repr(C)]
pub struct F64InputBuffer {
    pub(crate) data: *const f64,
    pub(crate) len: usize,
}

impl F64InputBuffer {
    /// # Safety
    ///
    /// The allocation, initialization, and range requirements documented on
    /// `F64InputBuffer` must hold for the entire returned borrow. No code,
    /// including another thread, may mutate the borrowed elements during it.
    pub(crate) unsafe fn as_slice(&self) -> &[f64] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `len > 0`; the caller guarantees the pointer is valid
        // for that many elements.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
}

/// Borrowed read-only `i64` input buffer.
///
/// - `len` counts `i64` elements, not bytes.
/// - `data` borrows caller memory for one call; Rust never frees it.
/// - `len == 0` is valid and permits `data == NULL`.
///
/// Before borrowing a nonempty buffer, the caller must provide a non-null,
/// aligned pointer to `len` initialized, readable elements in one allocation.
/// The range must remain alive and unchanged throughout the borrow, occupy at
/// most `isize::MAX` bytes, and not wrap around the address space.
#[repr(C)]
pub struct I64InputBuffer {
    pub(crate) data: *const i64,
    pub(crate) len: usize,
}

impl I64InputBuffer {
    /// # Safety
    ///
    /// The allocation, initialization, and range requirements documented on
    /// `I64InputBuffer` must hold for the entire returned borrow. No code,
    /// including another thread, may mutate the borrowed elements during it.
    pub(crate) unsafe fn as_slice(&self) -> &[i64] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `len > 0`; the caller guarantees the pointer is valid
        // for that many elements.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
}

/// Borrowed writable `f64` output buffer.
///
/// - `len` counts `f64` elements, not bytes.
/// - `data` points to caller-allocated memory that the callee writes but never
///   frees or reallocates.
/// - `len == 0` is valid and permits `data == NULL`; nothing is written then.
///
/// A nonempty buffer requires a non-null, aligned pointer to storage for `len`
/// `f64` elements in one live allocation, valid for reads and writes. Its byte
/// size must not exceed `isize::MAX`, and the range must not wrap around the
/// address space. Initial contents may be uninitialized: the ABI initializes
/// them before creating a mutable slice. During the call the range must be
/// exclusive, with no overlap with inputs, other outputs, or the error buffer.
#[repr(C)]
pub struct F64OutputBuffer {
    pub(crate) data: *mut f64,
    pub(crate) len: usize,
}

impl F64OutputBuffer {
    /// Initialize the output elements to zero, then borrow them.
    ///
    /// # Safety
    ///
    /// The storage and range requirements documented on `F64OutputBuffer`
    /// must hold for the entire returned borrow. During that borrow the memory
    /// may only be accessed through the returned slice or pointers derived
    /// from it. Initial contents need not be initialized.
    pub(crate) unsafe fn initialize_and_borrow(&mut self) -> &mut [f64] {
        if self.len == 0 {
            return &mut [];
        }
        unsafe {
            for i in 0..self.len {
                self.data.add(i).write(0.0);
            }
            std::slice::from_raw_parts_mut(self.data, self.len)
        }
    }
}

/// Borrowed UTF-8 error message written by the callee.
///
/// - `len` is a byte capacity, not a character count.
/// - `data` receives a NUL-terminated message and is never freed by Rust.
/// - `len == 0` or `data == NULL` means "discard": nothing is written.
///
/// When `data != NULL` and `len > 0`, every returning call writes a message,
/// so a successful call clears `data[0]` to `0`. A message that does not fit
/// is truncated at a UTF-8 character boundary; the NUL-terminated prefix is
/// valid UTF-8. Bytes after that prefix are unspecified. With `len == 1`
/// only the terminating NUL is written.
///
/// Unless discarded, the buffer must provide `len` writable bytes within one
/// live allocation, with at most `isize::MAX` bytes and no address wraparound.
/// The range must be exclusive during the call and must not overlap any input
/// or numerical output. Initial contents need not be initialized.
#[repr(C)]
pub struct ErrorBuffer {
    /// First byte; null discards the message regardless of `len`.
    pub(crate) data: *mut c_char,
    /// Byte capacity, not a character count.
    pub(crate) len: usize,
}

impl ErrorBuffer {
    /// # Safety
    ///
    /// Unless the message is discarded, the writable range must satisfy the
    /// `ErrorBuffer` contract and must not overlap the bytes of `msg`.
    unsafe fn write_message(&self, msg: &str) {
        if self.len == 0 || self.data.is_null() {
            return;
        }
        let limit = self.len - 1;
        let mut end = msg.len().min(limit);
        while !msg.is_char_boundary(end) {
            end -= 1;
        }
        unsafe {
            let dst = self.data.cast::<u8>();
            std::ptr::copy_nonoverlapping(msg.as_ptr(), dst, end);
            *dst.add(end) = 0;
        }
    }
}

/// C ABI status; numerical outputs may only be consumed after `Success`.
///
/// Errors are described through `ErrorBuffer`. `Panicked` reports a caught
/// Rust unwind; it does not cover undefined behavior or process aborts.
#[repr(i32)]
pub enum WhiteningStatus {
    Success = 0,
    InvalidInput = 1,
    Panicked = 2,
}

/// Whiten observations and design columns into caller-owned C-order buffers.
///
/// Inputs follow the shape, epoch, and fixed-padding contract of
/// `WhiteningInput`. `z_out` and `g_out` have the same element counts as `y`
/// and `design`; realized rows are whitened and padded rows are zero.
/// `logdet_out` receives the log determinant for the realized observations.
///
/// On failure, output values are unspecified and must not be consumed.
/// `error_buf` receives the status message, or an empty string on success,
/// subject to its capacity and discard rules.
///
/// # Safety
///
/// - Input descriptors must satisfy the initialization, allocation, range,
///   and immutability requirements of `F64InputBuffer` and `I64InputBuffer`
///   throughout this call. Empty descriptors may use null pointers.
/// - `z_out` and `g_out` must satisfy the `F64OutputBuffer` storage and
///   exclusivity requirements. Their initial contents may be uninitialized.
/// - `logdet_out` may be null, which returns `InvalidInput`. Otherwise it must
///   be aligned and valid for writing one `f64` in a live allocation; its
///   initial contents need not be initialized.
/// - `error_buf` must satisfy the writable-capacity requirements of
///   `ErrorBuffer` unless its pointer is null or its capacity is zero.
/// - All writable ranges, including `logdet_out` and `error_buf`, must be
///   exclusive for the call and disjoint from all inputs and one another.
///
/// These memory requirements also apply to calls that return an error;
/// dimension and length validation cannot establish pointer validity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psrspin_whiten(
    max_obs_dim: usize,
    n_design_cols: usize,
    obs_dim_by_epoch: I64InputBuffer,
    x0: F64InputBuffer,
    p0: F64InputBuffer,
    f: F64InputBuffer,
    q: F64InputBuffer,
    b: F64InputBuffer,
    y: F64InputBuffer,
    h: F64InputBuffer,
    r: F64InputBuffer,
    design: F64InputBuffer,
    mut z_out: F64OutputBuffer,
    mut g_out: F64OutputBuffer,
    logdet_out: *mut f64,
    error_buf: ErrorBuffer,
) -> WhiteningStatus {
    if logdet_out.is_null() {
        unsafe { error_buf.write_message("logdet_out must not be null") };
        return WhiteningStatus::InvalidInput;
    }

    let input = WhiteningInput {
        max_obs_dim,
        n_design_cols,
        obs_dim_by_epoch: unsafe { obs_dim_by_epoch.as_slice() },
        x0: unsafe { x0.as_slice() },
        p0: unsafe { p0.as_slice() },
        f: unsafe { f.as_slice() },
        q: unsafe { q.as_slice() },
        b: unsafe { b.as_slice() },
        y: unsafe { y.as_slice() },
        h: unsafe { h.as_slice() },
        r: unsafe { r.as_slice() },
        design: unsafe { design.as_slice() },
    };

    let ret = catch_unwind(AssertUnwindSafe(|| {
        input.whiten(unsafe { z_out.initialize_and_borrow() }, unsafe {
            g_out.initialize_and_borrow()
        })
    }));

    match ret {
        Ok(Ok(logdet)) => {
            unsafe { *logdet_out = logdet };
            unsafe { error_buf.write_message("") };
            WhiteningStatus::Success
        }
        Ok(Err(msg)) => {
            unsafe { error_buf.write_message(&msg) };
            WhiteningStatus::InvalidInput
        }
        Err(_) => {
            unsafe { error_buf.write_message("panic during whitening") };
            WhiteningStatus::Panicked
        }
    }
}

/// Compute nine input cotangents from seeds for `z`, `G`, and `logdet`.
///
/// Primal inputs follow `WhiteningInput`. The C-order `z_bar` and `g_bar`
/// buffers have the same shapes and element counts as `y` and `design`;
/// `logdet_bar` is passed by value. Each output has the same layout and
/// element count as its corresponding primal input. Padded seeds are ignored
/// and cotangents for fixed input padding are zero. `D = 0` permits empty
/// `design`, `g_bar`, and `design_bar_out` buffers.
///
/// On failure, output values are unspecified and must not be consumed.
/// `error_buf` receives the status message, or an empty string on success,
/// subject to its capacity and discard rules.
///
/// # Safety
///
/// - All primal and seed input descriptors must satisfy the initialization,
///   allocation, range, and immutability requirements of `F64InputBuffer`
///   and `I64InputBuffer` throughout the call. Empty descriptors may be null.
/// - Each of the nine output descriptors must satisfy the storage and
///   exclusivity requirements of `F64OutputBuffer`. Initial contents may be
///   uninitialized; the function initializes them before borrowing.
/// - `error_buf` must satisfy the writable-capacity requirements of
///   `ErrorBuffer` unless its pointer is null or its capacity is zero.
/// - All writable ranges, including `error_buf`, must be exclusive for the
///   call and disjoint from all inputs and one another. No borrowed pointer
///   is retained after the function returns.
///
/// These memory requirements also apply to calls that return an error;
/// dimension and length validation cannot establish pointer validity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn psrspin_whiten_pullback(
    max_obs_dim: usize,
    n_design_cols: usize,
    obs_dim_by_epoch: I64InputBuffer,
    x0: F64InputBuffer,
    p0: F64InputBuffer,
    f: F64InputBuffer,
    q: F64InputBuffer,
    b: F64InputBuffer,
    y: F64InputBuffer,
    h: F64InputBuffer,
    r: F64InputBuffer,
    design: F64InputBuffer,
    z_bar: F64InputBuffer,
    g_bar: F64InputBuffer,
    logdet_bar: f64,
    mut x0_bar_out: F64OutputBuffer,
    mut p0_bar_out: F64OutputBuffer,
    mut f_bar_out: F64OutputBuffer,
    mut q_bar_out: F64OutputBuffer,
    mut b_bar_out: F64OutputBuffer,
    mut y_bar_out: F64OutputBuffer,
    mut h_bar_out: F64OutputBuffer,
    mut r_bar_out: F64OutputBuffer,
    mut design_bar_out: F64OutputBuffer,
    error_buf: ErrorBuffer,
) -> WhiteningStatus {
    let input = WhiteningInput {
        max_obs_dim,
        n_design_cols,
        obs_dim_by_epoch: unsafe { obs_dim_by_epoch.as_slice() },
        x0: unsafe { x0.as_slice() },
        p0: unsafe { p0.as_slice() },
        f: unsafe { f.as_slice() },
        q: unsafe { q.as_slice() },
        b: unsafe { b.as_slice() },
        y: unsafe { y.as_slice() },
        h: unsafe { h.as_slice() },
        r: unsafe { r.as_slice() },
        design: unsafe { design.as_slice() },
    };

    let mut out = WhiteningCotangents {
        x0_bar: unsafe { x0_bar_out.initialize_and_borrow() },
        p0_bar: unsafe { p0_bar_out.initialize_and_borrow() },
        f_bar: unsafe { f_bar_out.initialize_and_borrow() },
        q_bar: unsafe { q_bar_out.initialize_and_borrow() },
        b_bar: unsafe { b_bar_out.initialize_and_borrow() },
        y_bar: unsafe { y_bar_out.initialize_and_borrow() },
        h_bar: unsafe { h_bar_out.initialize_and_borrow() },
        r_bar: unsafe { r_bar_out.initialize_and_borrow() },
        design_bar: unsafe { design_bar_out.initialize_and_borrow() },
    };

    let ret = catch_unwind(AssertUnwindSafe(|| {
        input.pullback(
            unsafe { z_bar.as_slice() },
            unsafe { g_bar.as_slice() },
            logdet_bar,
            &mut out,
        )
    }));

    match ret {
        Ok(Ok(())) => {
            unsafe { error_buf.write_message("") };
            WhiteningStatus::Success
        }
        Ok(Err(msg)) => {
            unsafe { error_buf.write_message(&msg) };
            WhiteningStatus::InvalidInput
        }
        Err(_) => {
            unsafe { error_buf.write_message("panic during whitening pullback") };
            WhiteningStatus::Panicked
        }
    }
}

#[cfg(test)]
mod tests;
