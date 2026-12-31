//! El generador contra lo que se espera de cada reparto.

use mn_learn::Random;

const MANY: usize = 200_000;

fn moments(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut count, mut sum, mut squares) = (0.0, 0.0, 0.0);
    for value in values {
        count += 1.0;
        sum += value;
        squares += value * value;
    }
    let mean = sum / count;
    (mean, squares / count - mean * mean)
}

#[test]
fn a_seed_and_a_stream_are_one_series() {
    let take = |seed, stream| {
        let mut random = Random::new(seed, stream);
        [random.bits(), random.bits(), random.bits()]
    };
    assert_eq!(take(1, 2), take(1, 2));
    let all = [take(0, 0), take(1, 2), take(2, 1), take(1, 1), take(2, 2)];
    for (index, one) in all.iter().enumerate() {
        assert!(all[..index].iter().all(|other| other != one));
    }
}

#[test]
fn numbers_are_spread_evenly() {
    let mut random = Random::new(3, 0);
    // Media 1/2 y varianza 1/12. El error típico de la media es √(1/12/n) = 0,00065: se dejan cinco.
    let (mean, variance) = moments((0..MANY).map(|_| random.unit()));
    assert!((mean - 0.5).abs() < 0.0033, "{mean}");
    assert!((variance - 1.0 / 12.0).abs() < 0.001, "{variance}");
    let (low, high) = (0..MANY).fold((f64::MAX, f64::MIN), |(low, high), _| {
        let x = random.between(-2.0, 6.0);
        (low.min(x), high.max(x))
    });
    assert!((-2.0..-1.99).contains(&low) && (5.99..6.0).contains(&high));

    let mut counts = [0; 7];
    for _ in 0..MANY {
        counts[random.below(7)] += 1;
    }
    // Cada uno espera n/7 con desviación √(n·6/49) = 156.
    for count in counts {
        assert!((f64::from(count) - MANY as f64 / 7.0).abs() < 780.0);
    }
}

#[test]
fn the_bell_has_its_shape() {
    let mut random = Random::new(4, 0);
    let values: Vec<f64> = (0..MANY).map(|_| random.normal()).collect();
    let (mean, variance) = moments(values.iter().copied());
    // Errores típicos: 1/√n = 0,0022 y √(2/n) = 0,0032. Se dejan cinco.
    assert!(mean.abs() < 0.0112, "{mean}");
    assert!((variance - 1.0).abs() < 0.0158, "{variance}");
    // Fuera de dos desviaciones queda el 4,55 %, con un error típico del 0,047 %.
    let outside = values.iter().filter(|x| x.abs() > 2.0).count() as f64 / MANY as f64;
    assert!((outside - 0.0455).abs() < 0.0024, "{outside}");
}

#[test]
fn shuffling_keeps_everything_and_favours_nobody() {
    let mut random = Random::new(5, 0);
    let mut first = [0; 4];
    for _ in 0..40_000 {
        let mut items = [0, 1, 2, 3];
        random.shuffle(&mut items);
        first[items[0]] += 1;
        items.sort_unstable();
        assert_eq!(items, [0, 1, 2, 3]);
    }
    // Diez mil cada uno, con desviación √(40 000 · 3/16) = 87.
    for count in first {
        assert!((i32::abs(count - 10_000)) < 435, "{first:?}");
    }
}
