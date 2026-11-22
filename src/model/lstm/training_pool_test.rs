use super::training::{multiclass_brier_score, pooled_forest_depth, thin_forest_rows};
use std::collections::BTreeSet;

#[test]
fn pooled_forest_depth_scales_with_total_rows() {
	assert_eq!(pooled_forest_depth(10, 26_591, 26_591), 10);
	assert_eq!(pooled_forest_depth(10, 26_591, 132_955), 13);
	assert_eq!(pooled_forest_depth(7, 100, 100), 7);
	// Fewer rows than this symbol has (rows thinned by age, no pool) never make the forest shallower
	assert_eq!(pooled_forest_depth(7, 100, 40), 7);
}

#[test]
fn recency_thinning_is_deterministic_balanced_and_has_no_duplicates() {
	let times = [0, 100, 0, 100, 0, 100, 0, 100, 0, 100];
	let classes = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
	let draws = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.45];
	let first = thin_forest_rows(&times, &classes, &draws, 100, 100.0, 5).unwrap();
	let second = thin_forest_rows(&times, &classes, &draws, 100, 100.0, 5).unwrap();

	assert_eq!(first, second);
	assert!(!first.is_empty());
	assert_eq!(first.len(), first.iter().copied().collect::<BTreeSet<_>>().len());
	let mut counts = [0usize; 5];
	for index in first {
		counts[classes[index]] += 1;
	}
	assert!(counts.iter().all(|count| *count == counts[0]));
}

#[test]
fn very_large_half_life_keeps_every_row_of_balanced_input() {
	let times = [0, 100, 0, 100, 0, 100, 0, 100, 0, 100];
	let classes = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
	let draws = [0.99; 10];

	let kept = thin_forest_rows(&times, &classes, &draws, 100, f64::MAX, 5).unwrap();

	assert_eq!(kept, (0..times.len()).collect::<Vec<_>>());
}

#[test]
fn short_half_life_prefers_newer_rows() {
	let times = [0, 100, 0, 100, 0, 100, 0, 100, 0, 100];
	let classes = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
	let draws = [0.25; 10];

	let kept = thin_forest_rows(&times, &classes, &draws, 100, 10.0, 5).unwrap();

	assert_eq!(kept, vec![1, 3, 5, 7, 9]);
}

#[test]
fn brier_score_is_zero_for_perfect_forecasts() {
	let probabilities = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
	let score = multiclass_brier_score(&probabilities, &[0, 2], 5).unwrap();

	assert!(score.abs() <= f64::EPSILON);
}

#[test]
fn brier_score_is_point_eight_for_uniform_five_class_forecasts() {
	let probabilities = [0.2; 10];
	let score = multiclass_brier_score(&probabilities, &[0, 4], 5).unwrap();

	assert!((score - 0.8).abs() <= f64::EPSILON * probabilities.len() as f64);
}
