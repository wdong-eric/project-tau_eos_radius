use super::super::tests::valid_input;
use super::super::vjp_tests::{Fixture, input_cotangents};
use super::{
    ErrorBuffer, F64InputBuffer, F64OutputBuffer, I64InputBuffer, WhiteningInput, WhiteningStatus,
    psrspin_whiten, psrspin_whiten_pullback,
};
use std::ffi::{CStr, c_char};
use std::ptr::{NonNull, null, null_mut};

fn input_f64(values: &[f64]) -> F64InputBuffer {
    F64InputBuffer {
        // Exercise the ABI's null-pointer contract for every empty input.
        data: if values.is_empty() {
            null()
        } else {
            values.as_ptr()
        },
        len: values.len(),
    }
}

fn input_i64(values: &[i64]) -> I64InputBuffer {
    I64InputBuffer {
        data: values.as_ptr(),
        len: values.len(),
    }
}

fn output_f64(values: &mut [f64]) -> F64OutputBuffer {
    F64OutputBuffer {
        data: if values.is_empty() {
            null_mut()
        } else {
            values.as_mut_ptr()
        },
        len: values.len(),
    }
}

fn error_buffer(bytes: &mut [c_char]) -> ErrorBuffer {
    ErrorBuffer {
        data: if bytes.is_empty() {
            null_mut()
        } else {
            bytes.as_mut_ptr()
        },
        len: bytes.len(),
    }
}

/// Read the NUL-terminated message written by the entry point.
fn message_text(bytes: &[c_char]) -> &str {
    // SAFETY: both entry points NUL-terminate when the capacity is nonzero.
    unsafe { CStr::from_ptr(bytes.as_ptr()) }.to_str().unwrap()
}

#[test]
fn empty_input_descriptors_with_null_data_convert_to_empty_slices() {
    let buffer = F64InputBuffer {
        data: null(),
        len: 0,
    };
    let counts = I64InputBuffer {
        data: null(),
        len: 0,
    };

    // SAFETY: a null pointer is allowed when `len == 0`.
    let values: &[f64] = unsafe { buffer.as_slice() };
    let counts: &[i64] = unsafe { counts.as_slice() };

    assert!(values.is_empty());
    assert!(counts.is_empty());
}

#[test]
fn zero_length_descriptors_ignore_a_non_null_pointer() {
    let buffer = F64InputBuffer {
        data: NonNull::<f64>::dangling().as_ptr(),
        len: 0,
    };

    // SAFETY: `len == 0`, so `data` is never dereferenced.
    assert!(unsafe { buffer.as_slice() }.is_empty());
}

#[test]
fn input_slices_borrow_the_caller_elements() {
    let values = [1.0, -2.0, 3.5];
    let buffer = F64InputBuffer {
        data: values.as_ptr(),
        len: values.len(),
    };

    // SAFETY: `data` points to `values`, which outlives the slice.
    let slice = unsafe { buffer.as_slice() };

    assert_eq!(slice.len(), 3);
    assert_eq!(slice, &values);
}

#[test]
fn i64_input_slices_borrow_the_caller_elements() {
    let counts = [1i64, 2, 3];
    let buffer = I64InputBuffer {
        data: counts.as_ptr(),
        len: counts.len(),
    };

    // SAFETY: `data` points to `counts`, which outlives the slice.
    assert_eq!(unsafe { buffer.as_slice() }, &counts);
}

#[test]
fn output_slices_write_through_to_caller_memory() {
    let mut values = [f64::NAN; 3];
    let mut buffer = F64OutputBuffer {
        data: values.as_mut_ptr(),
        len: values.len(),
    };

    // SAFETY: `data` points to the exclusive `values` array.
    let slice = unsafe { buffer.initialize_and_borrow() };
    assert_eq!(slice, &[0.0; 3]);
    slice[1] = 2.5;

    assert_eq!(values, [0.0, 2.5, 0.0]);
}

#[test]
fn empty_output_descriptors_with_null_data_convert_to_empty_slices() {
    let mut buffer = F64OutputBuffer {
        data: null_mut(),
        len: 0,
    };

    // SAFETY: a null pointer is allowed when `len == 0`.
    assert!(unsafe { buffer.initialize_and_borrow() }.is_empty());
}

#[test]
fn entry_point_writes_outputs_and_clears_the_message() {
    let input = valid_input();
    let mut z = vec![f64::NAN; input.y.len()];
    let mut g = vec![f64::NAN; input.design.len()];
    let mut logdet = f64::NAN;
    // Nonzero fill: a successful call must clear it to an empty string.
    let mut message = vec![0x7f as c_char; 256];

    // SAFETY: every descriptor points at memory owned by this test and
    // sized by the same lengths; outputs are distinct and do not alias
    // any input.
    let status = unsafe {
        psrspin_whiten(
            input.max_obs_dim,
            input.n_design_cols,
            input_i64(input.obs_dim_by_epoch),
            input_f64(input.x0),
            input_f64(input.p0),
            input_f64(input.f),
            input_f64(input.q),
            input_f64(input.b),
            input_f64(input.y),
            input_f64(input.h),
            input_f64(input.r),
            input_f64(input.design),
            output_f64(&mut z),
            output_f64(&mut g),
            &mut logdet,
            error_buffer(&mut message),
        )
    };

    assert!(
        matches!(status, WhiteningStatus::Success),
        "{}",
        message_text(&message)
    );
    assert_eq!(message_text(&message), "");

    let mut z_expected = vec![0.0; input.y.len()];
    let mut g_expected = vec![0.0; input.design.len()];
    let logdet_expected = input.whiten(&mut z_expected, &mut g_expected).unwrap();
    assert_eq!(z, z_expected);
    assert_eq!(g, g_expected);
    assert_eq!(logdet, logdet_expected);
}

#[test]
fn entry_point_reports_a_length_mismatch() {
    let input = valid_input();
    // One extra element backed by real storage, so the pointer stays valid
    // and the failure comes from length validation rather than an
    // out-of-bounds read.
    let mut y = input.y.to_vec();
    y.push(0.0);

    let mut z = vec![0.0; input.y.len()];
    let mut g = vec![0.0; input.design.len()];
    let mut logdet = 0.0;
    let mut message = vec![0 as c_char; 256];

    // SAFETY: `y` is valid for `y.len()`; every other pointer matches the
    // success case.
    let status = unsafe {
        psrspin_whiten(
            input.max_obs_dim,
            input.n_design_cols,
            input_i64(input.obs_dim_by_epoch),
            input_f64(input.x0),
            input_f64(input.p0),
            input_f64(input.f),
            input_f64(input.q),
            input_f64(input.b),
            input_f64(&y),
            input_f64(input.h),
            input_f64(input.r),
            input_f64(input.design),
            output_f64(&mut z),
            output_f64(&mut g),
            &mut logdet,
            error_buffer(&mut message),
        )
    };

    assert!(matches!(status, WhiteningStatus::InvalidInput));
    assert_eq!(
        message_text(&message),
        "y buffer length mismatch: expected 4, got 5"
    );
}

#[test]
fn entry_point_rejects_a_null_logdet_pointer() {
    let input = valid_input();
    let mut z = vec![0.0; input.y.len()];
    let mut g = vec![0.0; input.design.len()];
    let mut message = vec![0 as c_char; 256];

    // SAFETY: every other pointer is valid; `logdet_out` is null on purpose.
    let status = unsafe {
        psrspin_whiten(
            input.max_obs_dim,
            input.n_design_cols,
            input_i64(input.obs_dim_by_epoch),
            input_f64(input.x0),
            input_f64(input.p0),
            input_f64(input.f),
            input_f64(input.q),
            input_f64(input.b),
            input_f64(input.y),
            input_f64(input.h),
            input_f64(input.r),
            input_f64(input.design),
            output_f64(&mut z),
            output_f64(&mut g),
            null_mut(),
            error_buffer(&mut message),
        )
    };

    assert!(matches!(status, WhiteningStatus::InvalidInput));
    assert_eq!(message_text(&message), "logdet_out must not be null");
}

#[test]
fn entry_point_accepts_null_design_and_output_for_zero_design_columns() {
    let mut input = valid_input();
    input.n_design_cols = 0;
    input.obs_dim_by_epoch = &[2];
    input.f = &[];
    input.q = &[];
    input.b = &[];
    input.y = &[0.0; 2];
    input.h = &[0.0; 4];
    input.r = &[1.0, 0.0, 0.0, 1.0];
    input.design = &[];

    let mut z = vec![f64::NAN; input.y.len()];
    let mut logdet = f64::NAN;
    let mut message = vec![0 as c_char; 256];

    // SAFETY: `design` and `g_out` are null with zero length, which the
    // ABI allows when `D = 0`; every other pointer is valid.
    let status = unsafe {
        psrspin_whiten(
            input.max_obs_dim,
            0,
            input_i64(input.obs_dim_by_epoch),
            input_f64(input.x0),
            input_f64(input.p0),
            input_f64(input.f),
            input_f64(input.q),
            input_f64(input.b),
            input_f64(input.y),
            input_f64(input.h),
            input_f64(input.r),
            F64InputBuffer {
                data: null(),
                len: 0,
            },
            output_f64(&mut z),
            F64OutputBuffer {
                data: null_mut(),
                len: 0,
            },
            &mut logdet,
            error_buffer(&mut message),
        )
    };

    assert!(
        matches!(status, WhiteningStatus::Success),
        "{}",
        message_text(&message)
    );

    let mut z_expected = vec![0.0; input.y.len()];
    let mut g_expected: Vec<f64> = Vec::new();
    let logdet_expected = input.whiten(&mut z_expected, &mut g_expected).unwrap();
    assert_eq!(z, z_expected);
    assert_eq!(logdet, logdet_expected);
}

fn call_pullback(
    input: &WhiteningInput<'_>,
    z_bar: &[f64],
    g_bar: &[f64],
    logdet_bar: f64,
    buffers: &mut [Vec<f64>; 9],
    message: &mut [c_char],
) -> WhiteningStatus {
    let [
        x0_bar,
        p0_bar,
        f_bar,
        q_bar,
        b_bar,
        y_bar,
        h_bar,
        r_bar,
        design_bar,
    ] = buffers;
    // SAFETY: descriptors borrow live slices for exactly their advertised lengths.
    // Outputs have distinct allocations and do not alias inputs or the message.
    unsafe {
        psrspin_whiten_pullback(
            input.max_obs_dim,
            input.n_design_cols,
            input_i64(input.obs_dim_by_epoch),
            input_f64(input.x0),
            input_f64(input.p0),
            input_f64(input.f),
            input_f64(input.q),
            input_f64(input.b),
            input_f64(input.y),
            input_f64(input.h),
            input_f64(input.r),
            input_f64(input.design),
            input_f64(z_bar),
            input_f64(g_bar),
            logdet_bar,
            output_f64(x0_bar),
            output_f64(p0_bar),
            output_f64(f_bar),
            output_f64(q_bar),
            output_f64(b_bar),
            output_f64(y_bar),
            output_f64(h_bar),
            output_f64(r_bar),
            output_f64(design_bar),
            error_buffer(message),
        )
    }
}

#[test]
fn pullback_entry_point_matches_safe_interface_including_null_empty_buffers() {
    for n_states in [2, 3] {
        for n_epochs in [1, 3] {
            for n_design_cols in [0, 2] {
                let fixture = Fixture::new(n_states, n_epochs, n_design_cols, 1.0);
                let input = fixture.input(&fixture.values);
                let z_bar: Vec<_> = (0..input.y.len()).map(|i| ((i + 1) as f64).cos()).collect();
                let g_bar: Vec<_> = (0..input.design.len())
                    .map(|i| ((i + 2) as f64).sin())
                    .collect();
                let expected = input_cotangents(&input, &z_bar, &g_bar, -0.7);
                let mut actual = expected
                    .each_ref()
                    .map(|values| vec![f64::NAN; values.len()]);
                let mut message = [0x7f as c_char; 256];

                // Empty design/seeds/outputs (D=0) and transitions (E=1) use null pointers.
                let status = call_pullback(&input, &z_bar, &g_bar, -0.7, &mut actual, &mut message);
                assert!(
                    matches!(status, WhiteningStatus::Success),
                    "{}",
                    message_text(&message)
                );
                assert_eq!(message_text(&message), "");
                assert_eq!(
                    actual, expected,
                    "S={n_states} E={n_epochs} D={n_design_cols}"
                );
            }
        }
    }
}

#[test]
fn pullback_entry_point_ignores_padded_seeds_and_zeroes_padded_cotangents() {
    for n_states in [2, 3] {
        for n_design_cols in [0, 2] {
            let fixture = Fixture::new(n_states, 3, n_design_cols, 1.0);
            let input = fixture.input(&fixture.values);
            let z_bar: Vec<_> = (0..input.y.len()).map(|i| ((i + 1) as f64).cos()).collect();
            let g_bar: Vec<_> = (0..input.design.len())
                .map(|i| ((i + 2) as f64).sin())
                .collect();
            let expected = input_cotangents(&input, &z_bar, &g_bar, 0.3);
            let padded_rows = [1, 2, 5, 7, 8];
            let m = input.max_obs_dim;
            for padding_seed in [137.0, f64::NAN] {
                let mut changed_z = z_bar.clone();
                let mut changed_g = g_bar.clone();
                for row in padded_rows {
                    changed_z[row] = padding_seed;
                    changed_g[row * n_design_cols..(row + 1) * n_design_cols].fill(padding_seed);
                }
                let mut actual = expected
                    .each_ref()
                    .map(|values| vec![f64::NAN; values.len()]);
                let mut message = [0 as c_char; 256];
                let status = call_pullback(
                    &input,
                    &changed_z,
                    &changed_g,
                    0.3,
                    &mut actual,
                    &mut message,
                );
                assert!(
                    matches!(status, WhiteningStatus::Success),
                    "{}",
                    message_text(&message)
                );
                assert_eq!(actual, expected);
                for row in padded_rows {
                    assert_eq!(actual[5][row], 0.0);
                    assert!(
                        actual[6][row * n_states..(row + 1) * n_states]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                    assert!(
                        actual[8][row * n_design_cols..(row + 1) * n_design_cols]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                    for j in 0..m {
                        assert_eq!(actual[7][row * m + j], 0.0);
                        assert_eq!(actual[7][(row / m * m + j) * m + row % m], 0.0);
                    }
                }

                changed_z.fill(0.0);
                changed_g.fill(0.0);
                for row in padded_rows {
                    changed_z[row] = padding_seed;
                    changed_g[row * n_design_cols..(row + 1) * n_design_cols].fill(padding_seed);
                }
                let status = call_pullback(
                    &input,
                    &changed_z,
                    &changed_g,
                    0.0,
                    &mut actual,
                    &mut message,
                );
                assert!(
                    matches!(status, WhiteningStatus::Success),
                    "{}",
                    message_text(&message)
                );
                assert!(actual.iter().flatten().all(|&value| value == 0.0));
            }
        }
    }
}

#[test]
fn pullback_entry_point_reports_seed_and_output_length_mismatches() {
    let fixture = Fixture::new(2, 3, 2, 1.0);
    let input = fixture.input(&fixture.values);
    let expected = input_cotangents(&input, &[1.0; 9], &[1.0; 18], 0.3);
    for (field, name) in [
        "z_bar",
        "g_bar",
        "x0_bar",
        "p0_bar",
        "f_bar",
        "q_bar",
        "b_bar",
        "y_bar",
        "h_bar",
        "r_bar",
        "design_bar",
    ]
    .into_iter()
    .enumerate()
    {
        let mut z_bar = vec![1.0; input.y.len()];
        let mut g_bar = vec![1.0; input.design.len()];
        let mut actual = expected
            .each_ref()
            .map(|values| vec![f64::NAN; values.len()]);
        let invalid = match field {
            0 => &mut z_bar,
            1 => &mut g_bar,
            _ => &mut actual[field - 2],
        };
        let expected_len = invalid.len();
        invalid.pop().unwrap();
        let mut message = [0 as c_char; 256];

        // The shortened descriptor still points to valid storage; only its length is wrong.
        let status = call_pullback(&input, &z_bar, &g_bar, 0.3, &mut actual, &mut message);
        assert!(matches!(status, WhiteningStatus::InvalidInput), "{name}");
        assert_eq!(
            message_text(&message),
            format!(
                "{name} buffer length mismatch: expected {expected_len}, got {}",
                expected_len - 1
            )
        );
    }
}

#[test]
fn pullback_entry_point_reports_core_errors_and_allows_a_subsequent_valid_call() {
    let fixture = Fixture::new(2, 3, 2, 1.0);
    let valid = fixture.input(&fixture.values);
    let z_bar = vec![1.0; valid.y.len()];
    let g_bar = vec![1.0; valid.design.len()];
    let expected = input_cotangents(&valid, &z_bar, &g_bar, 0.3);
    let mut bad_r = valid.r.to_vec();
    bad_r[0] = -100.0;
    for (input, expected_message) in [
        (
            WhiteningInput {
                y: &valid.y[..valid.y.len() - 1],
                ..fixture.input(&fixture.values)
            },
            "y buffer length mismatch: expected 9, got 8",
        ),
        (
            WhiteningInput {
                obs_dim_by_epoch: &[1, 0, 1],
                ..fixture.input(&fixture.values)
            },
            "epoch 1: observation count must be between 1 and 3, got 0",
        ),
        (
            WhiteningInput {
                r: &bad_r,
                ..fixture.input(&fixture.values)
            },
            "positive definite",
        ),
    ] {
        let mut actual = expected
            .each_ref()
            .map(|values| vec![f64::NAN; values.len()]);
        let mut message = [0 as c_char; 256];
        let status = call_pullback(&input, &z_bar, &g_bar, 0.3, &mut actual, &mut message);
        assert!(matches!(status, WhiteningStatus::InvalidInput));
        assert!(
            message_text(&message).contains(expected_message),
            "{}",
            message_text(&message)
        );

        let status = call_pullback(&valid, &z_bar, &g_bar, 0.3, &mut actual, &mut message);
        assert!(
            matches!(status, WhiteningStatus::Success),
            "{}",
            message_text(&message)
        );
        assert_eq!(message_text(&message), "");
        assert_eq!(actual, expected);
    }
}

#[test]
fn pullback_entry_point_bounds_error_messages_and_accepts_discarding_them() {
    let input = valid_input();
    let expected = input_cotangents(&input, &[1.0; 4], &[1.0; 4], 0.3);
    let expected_message = "z_bar buffer length mismatch: expected 4, got 3";
    for capacity in [0, 1, 9, 128] {
        let mut actual = expected
            .each_ref()
            .map(|values| vec![f64::NAN; values.len()]);
        let mut message = vec![0x7f as c_char; capacity + 1];
        let status = call_pullback(
            &input,
            &[1.0; 3],
            &[1.0; 4],
            0.3,
            &mut actual,
            &mut message[..capacity],
        );
        assert!(matches!(status, WhiteningStatus::InvalidInput));
        // The byte immediately beyond the advertised capacity must remain untouched.
        assert_eq!(message[capacity], 0x7f as c_char);
        if capacity > 0 {
            let end = expected_message.len().min(capacity - 1);
            assert_eq!(message_text(&message[..capacity]), &expected_message[..end]);
        }
    }
}
