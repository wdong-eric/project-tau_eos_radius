use super::*;
use crate::kalman::validate_whitening_inputs;
use crate::{MatrixMxS, VecM};

fn prepared_case(
    columns: usize,
    epoch_count: usize,
    original_coordinates: bool,
    time_scale: f64,
    phase_scale: f64,
) -> PreparedTwoComponentWhitening {
    let epochs: Vec<_> = [1, 3, 2]
        .into_iter()
        .take(epoch_count)
        .enumerate()
        .map(|(epoch_index, m)| {
            EpochObservation::new(
                VecM::from_fn(m, |i, _| {
                    phase_scale * (0.15 + 0.1 * ((i + 2 * epoch_index + 1) as f64).sin())
                }),
                MatrixMxS::from_fn_generic(nalgebra::Dyn(m), Const::<STATE_DIM>, |_, j| {
                    if j == 0 { 1.0 } else { 0.0 }
                }),
                MatrixMxM::from_fn(m, m, |i, j| {
                    phase_scale.powi(2)
                        * if i == j {
                            0.7 + 0.1 * (i + epoch_index) as f64
                        } else {
                            0.03
                        }
                }),
                MatrixMxD::from_fn(m, columns, |i, j| {
                    phase_scale * ((i + 2 * j + epoch_index + 1) as f64).cos()
                }),
            )
            .unwrap()
        })
        .collect();
    let dts: Vec<_> = [0.4, 1.6]
        .into_iter()
        .take(epoch_count - 1)
        .map(|dt| dt * time_scale)
        .collect();
    let transitions: Vec<_> = dts.iter().map(|_| StateTransition::identity()).collect();
    validate_whitening_inputs(&epochs, &transitions).unwrap();
    let r_base = epochs.iter().map(|epoch| epoch.r.clone()).collect();
    PreparedTwoComponentWhitening {
        dts,
        epochs,
        transitions,
        r_base,
        original_coordinates,
        delta_phic_0: 0.1 * phase_scale,
        delta_omgc_0: -0.04 * phase_scale / time_scale,
        delta_omgc_dot: 0.02 * phase_scale / time_scale.powi(2),
        lag: 0.03 * phase_scale / time_scale,
    }
}

#[test]
fn reverse_evaluation_matches_forward_and_finite_differences() {
    // Rescale phase and time consistently, including the driving-noise variance per time cubed.
    for (time_scale, phase_scale) in [(1.0_f64, 1.0_f64), (1e7, 1e-3)] {
        let scales = [
            time_scale,
            0.7,
            phase_scale.powi(2) / time_scale.powi(3),
            0.8,
            1.3,
        ];
        for original_coordinates in [false, true] {
            for epoch_count in [1, 3] {
                for columns in [0, 3, 105] {
                    let base = prepared_case(
                        columns,
                        epoch_count,
                        original_coordinates,
                        time_scale,
                        phase_scale,
                    );
                    let weight = if columns == 0 {
                        0.0
                    } else {
                        0.2 / columns as f64
                    };
                    let mut reverse_data = GradientData::<f64>::new(&base);
                    let mut forward_data = GradientData::<Dual5>::new(&base);
                    let mut value_data = GradientData::<f64>::new(&base);
                    let mut dual_transitions: Vec<_> = base
                        .dts
                        .iter()
                        .map(|_| StateTransition::identity())
                        .collect();

                    // A -> B -> A reuses both caches and catches accumulated noise scaling or stale dynamics.
                    for (point_index, point) in [
                        [2.5, 0.37, 0.8, 0.4, 1.2],
                        [1.7, 0.8, 1.4, 0.65, 0.7],
                        [2.5, 0.37, 0.8, 0.4, 1.2],
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let p = std::array::from_fn(|i| {
                            Dual5::from_re(point[i]).derivative(i) * scales[i]
                        });
                        let (value, gradient) = reverse_data
                            .evaluate_reverse(&base, p, weight, &mut dual_transitions)
                            .unwrap();
                        let forward = forward_data
                            .evaluate::<NalgebraSolver>(&base, p, weight)
                            .unwrap();
                        let expected_gradient = forward.eps.unwrap_generic(Const::<5>, U1);
                        assert!(
                            (value - forward.re).abs() <= 2e-11 * (1.0 + forward.re.abs()),
                            "time_scale={time_scale} original={original_coordinates} epochs={epoch_count} columns={columns} point={point_index} value={value} forward={}",
                            forward.re
                        );
                        assert_eq!(gradient.len(), 5);
                        for parameter in 0..5 {
                            assert!(
                                (gradient[parameter] - expected_gradient[parameter]).abs()
                                    <= 2e-10 * (1.0 + expected_gradient[parameter].abs()),
                                "time_scale={time_scale} original={original_coordinates} epochs={epoch_count} columns={columns} point={point_index} parameter={parameter} reverse={} forward={}",
                                gradient[parameter],
                                expected_gradient[parameter]
                            );
                        }

                        // Finite differences are taken in the normalized input coordinates.
                        if point_index == 0 {
                            for parameter in 0..5 {
                                for step in [1e-4, 1e-5] {
                                    let mut value_at = |offset: f64| {
                                        let physical = std::array::from_fn(|i| {
                                            (point[i] + if i == parameter { offset } else { 0.0 })
                                                * scales[i]
                                        });
                                        value_data
                                            .evaluate::<BlasSolver>(&base, physical, weight)
                                            .unwrap()
                                    };
                                    let finite = (value_at(step) - value_at(-step)) / (2.0 * step);
                                    assert!(
                                        (gradient[parameter] - finite).abs()
                                            <= 2e-7 * (1.0 + gradient[parameter].abs()),
                                        "time_scale={time_scale} original={original_coordinates} epochs={epoch_count} columns={columns} parameter={parameter} step={step} reverse={} finite={finite}",
                                        gradient[parameter]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
