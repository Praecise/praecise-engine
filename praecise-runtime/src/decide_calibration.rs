//! Calibration of the option probabilities `decide` returns.
//!
//! Three small tools, all pure:
//!
//! * [`fit_temperature`]: temperature scaling. One scalar `T` that divides the
//!   option logits, fitted on a held-out split by minimising the negative
//!   log-likelihood of the right option. Put the result in
//!   `DecideConfig::temperature`; the probabilities `decide` then returns, and
//!   the [`top_probability`] taken from them, are the calibrated confidence.
//! * [`ece`]: expected calibration error over equal-width confidence bins.
//! * [`subset_orders`]: the random option subsets of the opt-in subset
//!   ensemble (`DecideConfig::subset_ensemble`).
//!
//! Temperature scaling keeps the arg-max, so it changes confidence, never the
//! answer. What it buys depends on the model and the split; measure it on data
//! the temperature was not fitted on (see [`split_even_odd`]).

/// Number of confidence bins [`ece`] callers normally use.
pub const DEFAULT_BINS: usize = 10;

/// Softmax of `logits` at temperature `t`, in `f64`. Not finite input gives `None`.
#[must_use]
pub fn softmax(logits: &[f64], t: f64) -> Option<Vec<f64>> {
    if logits.is_empty() || !(t.is_finite() && t > 0.0) || logits.iter().any(|l| !l.is_finite()) {
        return None;
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| ((l - max) / t).exp()).collect();
    let sum: f64 = exps.iter().sum();
    Some(exps.iter().map(|e| e / sum).collect())
}

/// The probability of the most probable option: the confidence in the answer.
#[must_use]
pub fn top_probability(p: &[f64]) -> f64 {
    p.iter().copied().fold(0.0, f64::max)
}

/// Mean negative log-likelihood of the true options at temperature `t`.
#[must_use]
pub fn nll(samples: &[(Vec<f64>, usize)], t: f64) -> f64 {
    let mut total = 0.0;
    let mut n = 0usize;
    for (logits, truth) in samples {
        let Some(p) = softmax(logits, t) else { continue };
        let Some(&pt) = p.get(*truth) else { continue };
        total -= pt.max(1e-12).ln();
        n += 1;
    }
    if n == 0 { f64::INFINITY } else { total / n as f64 }
}

/// Fit the temperature that minimises [`nll`] on `samples` (option logits and
/// the index of the right option). Golden-section search on `ln T` over
/// `[0.05, 20]`; the NLL is convex in `1/T`, so the search finds the minimum.
/// With no usable sample the answer is 1.0.
#[must_use]
pub fn fit_temperature(samples: &[(Vec<f64>, usize)]) -> f64 {
    if samples.iter().all(|(l, t)| softmax(l, 1.0).is_none() || *t >= l.len()) {
        return 1.0;
    }
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (0.05f64.ln(), 20f64.ln());
    let f = |x: f64| nll(samples, x.exp());
    let mut x1 = hi - phi * (hi - lo);
    let mut x2 = lo + phi * (hi - lo);
    let (mut f1, mut f2) = (f(x1), f(x2));
    for _ in 0..80 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = f(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = f(x2);
        }
    }
    ((lo + hi) / 2.0).exp()
}

/// Expected calibration error: the bin-size-weighted mean of
/// `|accuracy - mean confidence|` over `bins` equal-width bins of `[0, 1]`.
/// `items` are `(confidence, answer was right)`. Empty input gives 0.
#[must_use]
pub fn ece(items: &[(f64, bool)], bins: usize) -> f64 {
    let bins = bins.max(1);
    let mut b = vec![(0u32, 0.0f64, 0u32); bins];
    for &(conf, ok) in items {
        let i = ((conf.clamp(0.0, 1.0) * bins as f64) as usize).min(bins - 1);
        b[i].0 += 1;
        b[i].1 += conf;
        b[i].2 += u32::from(ok);
    }
    let n = items.len() as f64;
    if items.is_empty() {
        return 0.0;
    }
    b.iter()
        .filter(|x| x.0 > 0)
        .map(|x| {
            let c = f64::from(x.0);
            c / n * (f64::from(x.2) / c - x.1 / c).abs()
        })
        .sum()
}

/// Whether to abstain (escalate to a bigger model or a person): the
/// confidence is below `threshold`.
#[must_use]
pub fn should_abstain(confidence: f64, threshold: f64) -> bool {
    confidence < threshold
}

/// Split into two halves by position (even indices, odd indices), so that a
/// temperature fitted on one half is scored on the other.
#[must_use]
pub fn split_even_odd<T: Clone>(items: &[T]) -> (Vec<T>, Vec<T>) {
    let a = items.iter().step_by(2).cloned().collect();
    let b = items.iter().skip(1).step_by(2).cloned().collect();
    (a, b)
}

/// Settings of the option-subset ensemble: ask the same question over random
/// subsets of the options and pool the answers. Opt-in; it adds prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubsetEnsemble {
    /// How many subsets at least (raised so that every option is covered).
    pub rounds: usize,
    /// Options per subset (at least 2). A question with no more options than
    /// this is asked as usual.
    pub subset_size: usize,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn shuffle(v: &mut [usize], state: &mut u64) {
    for i in (1..v.len()).rev() {
        let j = (splitmix(state) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

/// The subsets of `0..n` for the ensemble, each in the order its options are
/// listed. The first `ceil(n / size)` subsets partition a shuffle of the
/// options (padded from the rest) so that every option is covered; the others
/// are random. Deterministic in `seed`.
#[must_use]
pub fn subset_orders(n: usize, cfg: &SubsetEnsemble, seed: u64) -> Vec<Vec<usize>> {
    let size = cfg.subset_size.max(2);
    if n <= size {
        return vec![(0..n).collect()];
    }
    let mut st = seed;
    let cover = n.div_ceil(size);
    let rounds = cfg.rounds.max(cover);
    let mut base: Vec<usize> = (0..n).collect();
    shuffle(&mut base, &mut st);
    let mut out = Vec::with_capacity(rounds);
    for r in 0..rounds {
        let mut sub: Vec<usize> = if r < cover { base[r * size..((r + 1) * size).min(n)].to_vec() } else { Vec::new() };
        if sub.len() < size {
            let mut rest: Vec<usize> = (0..n).filter(|i| !sub.contains(i)).collect();
            shuffle(&mut rest, &mut st);
            sub.extend(rest.into_iter().take(size - sub.len()));
        }
        shuffle(&mut sub, &mut st);
        out.push(sub);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic model: logits are the true-option signal times `sharp`, plus
    /// noise, so it is right about as often as `acc` says but far too sure.
    fn synthetic(n: usize, sharp: f64, seed: u64) -> Vec<(Vec<f64>, usize)> {
        let mut st = seed;
        let mut u = || (splitmix(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
        (0..n)
            .map(|_| {
                let truth = (u() * 4.0) as usize % 4;
                let logits: Vec<f64> = (0..4).map(|i| sharp * ((if i == truth { 1.0 } else { 0.0 }) + (u() - 0.5) * 2.4)).collect();
                (logits, truth)
            })
            .collect()
    }

    fn items(samples: &[(Vec<f64>, usize)], t: f64) -> Vec<(f64, bool)> {
        samples
            .iter()
            .map(|(l, truth)| {
                let p = softmax(l, t).unwrap();
                let best = p.iter().enumerate().fold(0, |b, (i, v)| if *v > p[b] { i } else { b });
                (top_probability(&p), best == *truth)
            })
            .collect()
    }

    #[test]
    fn softmax_basics() {
        let p = softmax(&[0.0, 0.0, 0.0], 1.0).unwrap();
        assert!(p.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-12));
        assert!(softmax(&[f64::NAN], 1.0).is_none());
        assert!(softmax(&[1.0], 0.0).is_none());
        let hot = softmax(&[2.0, 0.0], 10.0).unwrap();
        let cold = softmax(&[2.0, 0.0], 0.1).unwrap();
        assert!(hot[0] < cold[0]);
    }

    #[test]
    fn ece_known_values() {
        assert_eq!(ece(&[], 10), 0.0);
        // perfectly calibrated: 0.8 confidence, 4 of 5 right
        let ok = [(0.8, true), (0.8, true), (0.8, true), (0.8, true), (0.8, false)];
        assert!(ece(&ok, 10) < 1e-12);
        // always sure and always wrong
        assert!((ece(&[(1.0, false), (1.0, false)], 10) - 1.0).abs() < 1e-12);
        // 0.9 sure, half right: gap 0.4
        assert!((ece(&[(0.9, true), (0.9, false)], 10) - 0.4).abs() < 1e-12);
    }

    #[test]
    fn fitting_on_a_held_out_split_lowers_ece_on_the_other_half() {
        let data = synthetic(2000, 6.0, 11);
        let (fit, test) = split_even_odd(&data);
        let t = fit_temperature(&fit);
        assert!(t > 1.5, "an over-sharp model needs T well above 1, got {t}");
        let before = ece(&items(&test, 1.0), 10);
        let after = ece(&items(&test, t), 10);
        assert!(after < before * 0.5, "ece {before} -> {after} at T={t}");
        // The arg-max does not move.
        for (l, _) in test.iter().take(50) {
            let a = softmax(l, 1.0).unwrap();
            let b = softmax(l, t).unwrap();
            let am = |p: &[f64]| p.iter().enumerate().fold(0, |m, (i, v)| if *v > p[m] { i } else { m });
            assert_eq!(am(&a), am(&b));
        }
    }

    #[test]
    fn an_under_confident_model_gets_a_temperature_below_one() {
        let data = synthetic(2000, 0.35, 5);
        let t = fit_temperature(&data);
        assert!(t < 1.0, "{t}");
        assert!((fit_temperature(&[]) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn fit_minimises_the_nll() {
        let data = synthetic(500, 4.0, 3);
        let t = fit_temperature(&data);
        let best = nll(&data, t);
        for other in [t * 0.8, t * 1.25, 1.0] {
            assert!(best <= nll(&data, other) + 1e-9);
        }
    }

    #[test]
    fn abstaining_trades_coverage_for_accuracy() {
        let data = synthetic(2000, 3.0, 21);
        let t = fit_temperature(&data);
        let all = items(&data, t);
        let acc = |v: &[(f64, bool)]| v.iter().filter(|x| x.1).count() as f64 / v.len() as f64;
        let kept: Vec<_> = all.iter().filter(|x| !should_abstain(x.0, 0.7)).copied().collect();
        assert!(kept.len() < all.len() && kept.len() > 100);
        assert!(acc(&kept) > acc(&all));
    }

    #[test]
    fn subsets_cover_every_option_and_are_deterministic() {
        let cfg = SubsetEnsemble { rounds: 2, subset_size: 3 };
        for n in 4..=12 {
            let s = subset_orders(n, &cfg, 99);
            assert!(s.len() >= n.div_ceil(3));
            for sub in &s {
                assert_eq!(sub.len(), 3);
                let mut u = sub.clone();
                u.sort_unstable();
                u.dedup();
                assert_eq!(u.len(), 3, "no repeats inside a subset");
            }
            for o in 0..n {
                assert!(s.iter().any(|sub| sub.contains(&o)), "option {o} of {n} uncovered");
            }
            assert_eq!(s, subset_orders(n, &cfg, 99));
        }
        assert_ne!(subset_orders(8, &cfg, 1), subset_orders(8, &cfg, 2));
        // a question with few options is asked whole
        assert_eq!(subset_orders(3, &cfg, 1), vec![vec![0, 1, 2]]);
    }
}
