//! XLA FFI target capsules exposed to Python.
use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::ptr::NonNull;

use pyo3::{Bound, PyResult, Python, types::PyCapsule};

unsafe extern "C" {
    /// Defined in `src/ffi/handlers.cc`; hides the XLA handler types from Rust.
    fn psrspin_whiten_ffi_address() -> *mut c_void;
}

unsafe extern "C" {
    /// Defined in `src/ffi/handlers.cc`; hides the XLA handler types from Rust.
    fn psrspin_whiten_pullback_ffi_address() -> *mut c_void;
}

const CUSTOM_CALL_TARGET: &CStr = c"xla._CUSTOM_CALL_TARGET";

#[pyo3::pyfunction]
pub(super) fn ffi_registrations<'py>(
    py: Python<'py>,
) -> PyResult<BTreeMap<&'static str, Bound<'py, PyCapsule>>> {
    // SAFETY: the C++ getter returns the address of the defined handler.
    let targets = unsafe {
        [
            ("psrspin_whiten", psrspin_whiten_ffi_address()),
            (
                "psrspin_whiten_pullback",
                psrspin_whiten_pullback_ffi_address(),
            ),
        ]
    };

    let mut registrations = BTreeMap::new();
    for (name, address) in targets {
        let pointer = NonNull::new(address).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("FFI handler address is null")
        })?;
        // SAFETY: the handler code remains loaded while the capsule is used.
        let capsule = unsafe { PyCapsule::new_with_pointer(py, pointer, CUSTOM_CALL_TARGET)? };
        registrations.insert(name, capsule);
    }

    Ok(registrations)
}
