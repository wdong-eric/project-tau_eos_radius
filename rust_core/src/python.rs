//! Python entry points for JAX callback whitening and XLA FFI registration.
#[cfg(feature = "ffi")]
mod ffi;
mod native_whitening;

#[pyo3::pymodule]
mod psrspin_core {
    #[cfg(feature = "ffi")]
    #[pymodule_export]
    use super::ffi::ffi_registrations;
    #[pymodule_export]
    use super::native_whitening::_native_whiten;
    #[pymodule_export]
    use super::native_whitening::_native_whiten_pullback;
}
