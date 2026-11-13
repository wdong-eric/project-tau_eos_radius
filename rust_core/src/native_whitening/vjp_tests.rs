use super::*;

const MAX_OBS_DIM: usize = 3;
const INPUT_NAMES: [&str; 9] = ["x0", "p0", "f", "q", "b", "y", "h", "r", "design"];

pub(super) struct Fixture {
    counts: Vec<i64>,
    n_states: usize,
    n_design_cols: usize,
    // Both arrays follow INPUT_NAMES; directions preserve fixed padding and covariance symmetry.
    pub(super) values: [Vec<f64>; 9],
    directions: [Vec<f64>; 9],
}

impl Fixture {
    pub(super) fn new(n_states: usize, n_epochs: usize, n_design_cols: usize, scale: f64) -> Self {
        let counts = [1_i64, 2, 1][..n_epochs].to_vec();
        let s = n_states;
        let m = MAX_OBS_DIM;
        let d = n_design_cols;
        let lengths = [
            s,
            s * s,
            (n_epochs - 1) * s * s,
            (n_epochs - 1) * s * s,
            (n_epochs - 1) * s,
            n_epochs * m,
            n_epochs * m * s,
            n_epochs * m * m,
            n_epochs * m * d,
        ];
        let mut values = lengths.map(|len| vec![0.0; len]);
        let mut directions = lengths.map(|len| vec![0.0; len]);
        let root_scale = scale.sqrt();
        for i in 0..s {
            values[0][i] = root_scale * 0.2 * (i + 1) as f64;
            directions[0][i] = root_scale * 0.07 * ((i + 1) as f64).sin();
            for j in 0..s {
                values[1][i * s + j] = scale * if i == j { 1.0 + 0.2 * i as f64 } else { 0.05 };
                directions[1][i * s + j] = scale * 0.03 * ((i + j + 1) as f64).cos();
            }
        }
        for t in 0..n_epochs - 1 {
            for i in 0..s {
                values[4][t * s + i] = root_scale * 0.04 * (i + t + 1) as f64;
                directions[4][t * s + i] = root_scale * -0.06 * ((2 * i + t + 1) as f64).sin();
                for j in 0..s {
                    let k = (t * s + i) * s + j;
                    // Distinct nonsymmetric transitions expose transposition and epoch-offset errors.
                    values[2][k] = if i == j {
                        0.8 + 0.05 * t as f64
                    } else {
                        0.02 * (i + 2 * j + t + 1) as f64
                    };
                    directions[2][k] = 0.04 * ((2 * i + j + 3 * t + 1) as f64).sin();
                    values[3][k] = scale * if i == j { 0.1 + 0.05 * t as f64 } else { 0.01 };
                    directions[3][k] = scale * 0.02 * ((i + j + 2 * t + 1) as f64).cos();
                }
            }
        }
        for (e, &count) in counts.iter().enumerate() {
            for i in 0..m {
                values[7][(e * m + i) * m + i] = 1.0;
            }
            for i in 0..count as usize {
                let row = e * m + i;
                values[5][row] = root_scale * 0.4 * (e + i + 1) as f64;
                directions[5][row] = root_scale * 0.09 * ((e + 2 * i + 1) as f64).cos();
                for j in 0..s {
                    values[6][row * s + j] = 0.3 * (e + i + 2 * j + 1) as f64;
                    directions[6][row * s + j] = 0.05 * ((2 * e + i + 3 * j + 1) as f64).sin();
                }
                for j in 0..count as usize {
                    values[7][row * m + j] = scale
                        * if i == j {
                            0.7 + 0.1 * (e + i) as f64
                        } else {
                            0.02
                        };
                    directions[7][row * m + j] = scale * 0.025 * ((e + i + j + 1) as f64).cos();
                }
                for j in 0..d {
                    values[8][row * d + j] =
                        root_scale * (0.2 + ((e + 2 * i + j + 1) as f64).sin());
                    directions[8][row * d + j] =
                        root_scale * 0.11 * ((3 * e + i + 2 * j + 1) as f64).cos();
                }
            }
        }
        Self {
            counts,
            n_states,
            n_design_cols,
            values,
            directions,
        }
    }

    pub(super) fn input<'a>(&'a self, values: &'a [Vec<f64>; 9]) -> WhiteningInput<'a> {
        let [x0, p0, f, q, b, y, h, r, design] = values;
        WhiteningInput {
            max_obs_dim: MAX_OBS_DIM,
            n_design_cols: self.n_design_cols,
            obs_dim_by_epoch: &self.counts,
            x0,
            p0,
            f,
            q,
            b,
            y,
            h,
            r,
            design,
        }
    }
}

pub(super) fn input_cotangents(
    input: &WhiteningInput<'_>,
    z_bar: &[f64],
    g_bar: &[f64],
    logdet_bar: f64,
) -> [Vec<f64>; 9] {
    let mut buffers = [
        input.x0,
        input.p0,
        input.f,
        input.q,
        input.b,
        input.y,
        input.h,
        input.r,
        input.design,
    ]
    .map(|values| vec![f64::NAN; values.len()]);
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
    ] = &mut buffers;
    input
        .pullback(
            z_bar,
            g_bar,
            logdet_bar,
            &mut WhiteningCotangents {
                x0_bar,
                p0_bar,
                f_bar,
                q_bar,
                b_bar,
                y_bar,
                h_bar,
                r_bar,
                design_bar,
            },
        )
        .unwrap();
    assert!(buffers.iter().flatten().all(|value| value.is_finite()));
    buffers
}

#[test]
fn pullback_matches_directional_finite_differences_for_all_inputs() {
    for n_states in [2, 3] {
        for n_epochs in [1, 3] {
            for n_design_cols in [0, 2] {
                for scale in [1.0, 1e-8] {
                    let fixture = Fixture::new(n_states, n_epochs, n_design_cols, scale);
                    let input = fixture.input(&fixture.values);
                    for (seed, weights) in [
                        [1.0, 0.0, 0.0], // z only
                        [0.0, 1.0, 0.0], // G only
                        [0.0, 0.0, 1.0], // logdet only
                        [0.7, -0.4, 0.6],
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let z_bar: Vec<_> = (0..input.y.len())
                            .map(|i| weights[0] * ((2 * i + 1) as f64).cos())
                            .collect();
                        let g_bar: Vec<_> = (0..input.design.len())
                            .map(|i| weights[1] * ((i + 1) as f64).sin())
                            .collect();
                        let logdet_bar = -0.7 * weights[2];
                        let bars = input_cotangents(&input, &z_bar, &g_bar, logdet_bar);
                        for direction in 0..10 {
                            let active = |field| field == direction || direction == 9;
                            let reverse: f64 = (0..9)
                                .filter(|&field| active(field))
                                .map(|field| {
                                    bars[field]
                                        .iter()
                                        .zip(&fixture.directions[field])
                                        .map(|(bar, delta)| bar * delta)
                                        .sum::<f64>()
                                })
                                .sum();
                            let value_at = |step: f64| {
                                let values = std::array::from_fn(|field| {
                                    fixture.values[field]
                                        .iter()
                                        .zip(&fixture.directions[field])
                                        .map(|(&value, &delta)| {
                                            value + if active(field) { step * delta } else { 0.0 }
                                        })
                                        .collect()
                                });
                                let perturbed = fixture.input(&values);
                                let mut z = vec![f64::NAN; input.y.len()];
                                let mut g = vec![f64::NAN; input.design.len()];
                                let logdet = perturbed.whiten(&mut z, &mut g).unwrap();
                                z.iter()
                                    .zip(&z_bar)
                                    .chain(g.iter().zip(&g_bar))
                                    .map(|(value, bar)| value * bar)
                                    .sum::<f64>()
                                    + logdet_bar * logdet
                            };
                            for step in [1e-4, 1e-5] {
                                let finite = (value_at(step) - value_at(-step)) / (2.0 * step);
                                let name = INPUT_NAMES.get(direction).copied().unwrap_or("all");
                                assert!(
                                    (finite - reverse).abs() <= 2e-7 * (1.0 + reverse.abs()),
                                    "S={n_states} E={n_epochs} D={n_design_cols} scale={scale} seed={seed} input={name} step={step} finite={finite} reverse={reverse}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn pullback_ignores_padded_seeds_and_zeroes_padded_input_cotangents() {
    for n_states in [2, 3] {
        for n_epochs in [1, 3] {
            for n_design_cols in [0, 2] {
                let fixture = Fixture::new(n_states, n_epochs, n_design_cols, 1.0);
                let input = fixture.input(&fixture.values);
                let z_bar: Vec<_> = (0..input.y.len()).map(|i| ((i + 1) as f64).cos()).collect();
                let g_bar: Vec<_> = (0..input.design.len())
                    .map(|i| ((i + 2) as f64).sin())
                    .collect();
                let expected = input_cotangents(&input, &z_bar, &g_bar, 0.3);
                // Explicit padded row indices keep the oracle independent of the scatter loops.
                let padded_rows: &[usize] = if n_epochs == 1 {
                    &[1, 2]
                } else {
                    &[1, 2, 5, 7, 8]
                };
                for &row in padded_rows {
                    assert_eq!(expected[5][row], 0.0);
                    assert!(
                        expected[6][row * fixture.n_states..(row + 1) * fixture.n_states]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                    assert!(
                        expected[8][row * n_design_cols..(row + 1) * n_design_cols]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                    let epoch = row / MAX_OBS_DIM;
                    let channel = row % MAX_OBS_DIM;
                    for j in 0..MAX_OBS_DIM {
                        assert_eq!(expected[7][row * MAX_OBS_DIM + j], 0.0);
                        assert_eq!(
                            expected[7][(epoch * MAX_OBS_DIM + j) * MAX_OBS_DIM + channel],
                            0.0
                        );
                    }
                }
                for padding_seed in [137.0, f64::NAN] {
                    let mut changed_z = z_bar.clone();
                    let mut changed_g = g_bar.clone();
                    let mut padding_only_z = vec![0.0; z_bar.len()];
                    let mut padding_only_g = vec![0.0; g_bar.len()];
                    for &row in padded_rows {
                        changed_z[row] = padding_seed;
                        padding_only_z[row] = padding_seed;
                        changed_g[row * n_design_cols..(row + 1) * n_design_cols]
                            .fill(padding_seed);
                        padding_only_g[row * n_design_cols..(row + 1) * n_design_cols]
                            .fill(padding_seed);
                    }
                    assert_eq!(
                        input_cotangents(&input, &changed_z, &changed_g, 0.3),
                        expected
                    );
                    let zero = input_cotangents(&input, &padding_only_z, &padding_only_g, 0.0);
                    assert!(zero.iter().flatten().all(|&value| value == 0.0));
                }
            }
        }
    }
}
