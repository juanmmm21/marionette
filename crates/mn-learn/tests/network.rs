//! Las redes: cuentas hechas a mano, derivadas contra diferencias finitas y que aprenden de verdad.
#![allow(clippy::unwrap_used)]

use mn_learn::{Adam, Network, NetworkError, Random, Real, Tape, clip_norm};
use proptest::prelude::*;

#[test]
fn a_small_network_gives_what_paper_says() {
    // Dos entradas, dos ocultas y una salida: pesos por entrada y luego sesgos.
    #[rustfmt::skip]
    let parameters = vec![
        0.5, -1.0, // de la primera entrada
        0.25, 2.0, // de la segunda
        0.1, -0.2, // sesgos
        3.0, -2.0, // a la salida
        0.7,
    ];
    let network = Network::from_parameters(&[2, 2, 1], parameters).unwrap();
    let mut tape = Tape::default();
    let out = network.forward(&[1.0, 2.0, 0.0, 0.0], &mut tape).to_vec();
    let expected = [
        3.0 * f64::tanh(1.1) - 2.0 * f64::tanh(2.8) + 0.7,
        3.0 * f64::tanh(0.1) - 2.0 * f64::tanh(-0.2) + 0.7,
    ];
    for (out, expected) in out.iter().zip(expected) {
        assert!((out - expected).abs() < 1e-15);
    }
    // La cinta se puede usar otra vez con menos muestras.
    assert_eq!(network.forward(&[1.0, 2.0], &mut tape), &out[..1]);
}

fn numbers(count: usize, random: &mut Random) -> Vec<f64> {
    (0..count).map(|_| random.normal()).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(60))]

    #[test]
    fn slopes_agree_with_finite_differences(
        sizes in prop::collection::vec(1usize..6, 2..5),
        samples in 1usize..5,
        seed: u64,
    ) {
        let mut random = Random::new(seed, 0);
        let mut network = Network::<f64>::new(&sizes, 1.0, &mut random).unwrap();
        // También con sesgos, que empiezan a cero.
        for parameter in network.parameters_mut() {
            *parameter += 0.3 * random.normal();
        }
        let inputs = numbers(samples * sizes[0], &mut random);
        // Una suma con pesos de lo que da la red: su derivada respecto a la salida son esos pesos.
        let slopes = numbers(samples * sizes.last().unwrap(), &mut random);
        let mut tape = Tape::default();
        let mut gradient = vec![0.0; network.parameters().len()];
        network.forward(&inputs, &mut tape);
        network.backward(&mut tape, &slopes, &mut gradient);

        let mut value = |network: &Network<f64>| -> f64 {
            let out = network.forward(&inputs, &mut tape);
            out.iter().zip(&slopes).map(|(a, b)| a * b).sum()
        };
        // Diferencias centradas: quedan h² ≈ 1e-10 por la curva y 1e-16/h ≈ 1e-11 por el redondeo.
        let h = 1e-5;
        for (index, exact) in gradient.iter().enumerate() {
            let mut moved = network.clone();
            moved.parameters_mut()[index] += h;
            let up = value(&moved);
            moved.parameters_mut()[index] -= 2.0 * h;
            let numeric = (up - value(&moved)) / (2.0 * h);
            prop_assert!(
                (numeric - exact).abs() < 1e-7 * (1.0 + numeric.abs()),
                "parameter {index}: {numeric} against {exact}"
            );
        }
    }

    #[test]
    fn a_batch_is_the_sum_of_its_samples(seed: u64) {
        let mut random = Random::new(seed, 1);
        let network = Network::<f64>::new(&[3, 7, 2], 1.0, &mut random).unwrap();
        let (inputs, slopes) = (numbers(12, &mut random), numbers(8, &mut random));
        let (mut tape, mut whole, mut parts) = (Tape::default(), vec![0.0; 44], vec![0.0; 44]);
        let together = network.forward(&inputs, &mut tape).to_vec();
        network.backward(&mut tape, &slopes, &mut whole);
        for sample in 0..4 {
            let alone = network.forward(&inputs[3 * sample..][..3], &mut tape);
            prop_assert_eq!(alone, &together[2 * sample..][..2]);
            network.backward(&mut tape, &slopes[2 * sample..][..2], &mut parts);
        }
        for (a, b) in whole.iter().zip(&parts) {
            prop_assert!((a - b).abs() < 1e-13 * (1.0 + a.abs()) * 10.0);
        }
    }

    #[test]
    fn single_precision_only_loses_digits(seed: u64) {
        let make = |random: &mut Random| Network::<f64>::new(&[4, 32, 32, 3], 1.0, random).unwrap();
        let exact = make(&mut Random::new(seed, 2));
        let short: Vec<f32> = exact.parameters().iter().map(|&x| f32::from_f64(x)).collect();
        let short = Network::from_parameters(exact.sizes(), short).unwrap();
        prop_assert_eq!(&short, &Network::<f32>::new(&[4, 32, 32, 3], 1.0, &mut Random::new(seed, 2)).unwrap());
        let inputs = numbers(4, &mut Random::new(seed, 3));
        let small: Vec<f32> = inputs.iter().map(|&x| f32::from_f64(x)).collect();
        let (mut tape, mut small_tape) = (Tape::default(), Tape::default());
        let out = exact.forward(&inputs, &mut tape);
        for (a, b) in out.iter().zip(short.forward(&small, &mut small_tape)) {
            // Unas cien sumas de números alrededor de uno, a 6e-8 cada una.
            prop_assert!((a - b.to_f64()).abs() < 1e-5);
        }
    }
}

#[test]
fn weights_start_orthogonal() {
    let mut random = Random::new(0, 0);
    // A lo ancho y a lo alto, con la ganancia de cada capa: √2 las ocultas y la pedida en la última.
    let network = Network::<f64>::new(&[3, 8, 5], 0.01, &mut random).unwrap();
    let (first, rest) = network.parameters().split_at(3 * 8 + 8);
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 2.0 } else { 0.0 };
            let product = dot(&first[8 * i..][..8], &first[8 * j..][..8]);
            assert!((product - expected).abs() < 1e-12);
        }
    }
    let column = |c: usize| -> Vec<f64> { (0..8).map(|row| rest[5 * row + c]).collect() };
    for i in 0..5 {
        for j in 0..5 {
            let expected = if i == j { 1e-4 } else { 0.0 };
            assert!((dot(&column(i), &column(j)) - expected).abs() < 1e-16);
        }
    }
    // Los sesgos, a cero.
    assert!(first[24..].iter().chain(&rest[40..]).all(|x| *x == 0.0));
}

#[test]
fn impossible_networks_are_errors() {
    let mut random = Random::new(0, 0);
    for sizes in [&[][..], &[3], &[3, 0, 1], &[0, 2]] {
        let error = Network::<f32>::new(sizes, 1.0, &mut random).unwrap_err();
        assert_eq!(error, NetworkError::InvalidSizes(sizes.to_vec()));
    }
    let error = Network::from_parameters(&[2, 3], vec![0.0f32; 8]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "a network of sizes [2, 3] has 9 parameters, not 8"
    );
}

#[test]
fn adam_takes_the_steps_of_its_paper() {
    // Las cuentas del artículo, paso a paso y en largo.
    let gradients = [[0.5, -2.0], [0.1, 0.0], [-0.3, 1.0]];
    let mut adam = Adam::<f64>::new(2);
    let mut parameters = [1.0, 1.0];
    let (mut m, mut v, mut expected) = ([0.0; 2], [0.0; 2], [1.0; 2]);
    for (t, gradient) in (1..).zip(gradients) {
        adam.step(&mut parameters, &gradient, 0.01);
        for i in 0..2 {
            m[i] = 0.9 * m[i] + 0.1 * gradient[i];
            v[i] = 0.999 * v[i] + 0.001 * gradient[i] * gradient[i];
            let (m, v): (f64, f64) = (
                m[i] / (1.0 - 0.9f64.powi(t)),
                v[i] / (1.0 - 0.999f64.powi(t)),
            );
            expected[i] -= 0.01 * m / (v.sqrt() + 1e-5);
            assert!((parameters[i] - expected[i]).abs() < 1e-14);
        }
    }
}

#[test]
fn a_long_gradient_is_cut_and_a_short_one_is_not() {
    let mut gradient = [3.0f32, -4.0];
    assert_eq!(clip_norm(&mut gradient, 10.0), 5.0);
    assert_eq!(gradient, [3.0, -4.0]);
    assert_eq!(clip_norm(&mut gradient, 1.0), 5.0);
    assert!((gradient[0] - 0.6).abs() < 1e-7 && (gradient[1] + 0.8).abs() < 1e-7);
}

#[test]
fn a_network_learns_a_curve() {
    for seed in 0..3 {
        let mut random = Random::new(seed, 0);
        let mut network = Network::<f32>::new(&[2, 32, 32, 1], 1.0, &mut random).unwrap();
        let mut adam = Adam::new(network.parameters().len());
        let mut tape = Tape::default();
        let mut gradient = vec![0.0; network.parameters().len()];
        let mut error = 0.0;
        for step in 0..3000 {
            let inputs: Vec<f32> = (0..128).map(|_| random.between(-2.0, 2.0) as f32).collect();
            let out = network.forward(&inputs, &mut tape);
            // sen(x) · y, que ninguna suma de funciones de una sola variable puede dar.
            let misses: Vec<f32> = out
                .iter()
                .zip(inputs.as_chunks::<2>().0)
                .map(|(out, [x, y])| out - x.sin() * y)
                .collect();
            error = misses.iter().map(|x| x * x).sum::<f32>() / 64.0;
            let slopes: Vec<f32> = misses.iter().map(|x| 2.0 * x / 64.0).collect();
            gradient.fill(0.0);
            network.backward(&mut tape, &slopes, &mut gradient);
            let rate = 0.005 * (1.0 - f64::from(step) / 3000.0);
            adam.step(network.parameters_mut(), &gradient, rate);
        }
        // La curva tiene varianza 0,8: queda menos de una milésima.
        assert!(error < 8e-4, "seed {seed}: {error}");
    }
}
