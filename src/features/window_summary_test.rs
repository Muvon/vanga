use crate::features::window_summary::{
	add_window_summary_features, is_window_summary_column, tree_input_column_indices,
};
use polars::prelude::*;

const SEQUENCE_BARS: usize = 12;
const ROWS: usize = 32;
const TOLERANCE: f64 = 1e-12;

fn frame(rows: usize) -> DataFrame {
	let close: Vec<f64> = (0..rows).map(|index| 100.0 + (index * index) as f64 * 0.1).collect();
	df!(
		"timestamp" => (0..rows as i64).collect::<Vec<_>>(),
		"open" => close.clone(),
		"high" => close.iter().map(|value| value + 2.0).collect::<Vec<_>>(),
		"low" => close.iter().map(|value| value - 1.0).collect::<Vec<_>>(),
		"close" => close,
		"volume" => (0..rows).map(|index| 50.0 + (index * index) as f64).collect::<Vec<_>>(),
		"signal" => (0..rows).map(|index| (index * index * index) as f64).collect::<Vec<_>>(),
	)
	.unwrap()
}

fn values(df: &DataFrame, name: &str) -> Vec<f64> {
	df.column(name).unwrap().f64().unwrap().into_no_null_iter().collect()
}

fn sample_stats(values: &[f64]) -> (f64, f64) {
	let mean = values.iter().sum::<f64>() / values.len() as f64;
	let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
	(mean, variance.sqrt())
}

#[test]
fn adds_columns_in_order_with_hand_computed_values() {
	let source_columns = vec!["signal".to_string()];
	let input = frame(ROWS);
	let close = values(&input, "close");
	let high = values(&input, "high");
	let low = values(&input, "low");
	let volume = values(&input, "volume");
	let signal = values(&input, "signal");
	let result = add_window_summary_features(input, &source_columns, SEQUENCE_BARS).unwrap();
	let names: Vec<String> = result
		.get_column_names()
		.iter()
		.map(|name| name.to_string())
		.filter(|name| is_window_summary_column(name))
		.collect();
	assert_eq!(
		names,
		vec![
			"win_ret_1",
			"win_ret_3",
			"win_ret_6",
			"win_ret_12",
			"win_range_pos",
			"win_geometry",
			"win_vol_short",
			"win_volume",
			"win_signal",
			"win_signal_short",
		]
		.into_iter()
		.map(str::to_string)
		.collect::<Vec<_>>()
	);
	for name in &names {
		assert!(values(&result, name)[..SEQUENCE_BARS]
			.iter()
			.all(|value| value.is_nan()));
	}

	let end = SEQUENCE_BARS;
	let returns: Vec<f64> = (1..=end)
		.map(|index| close[index].ln() - close[index - 1].ln())
		.collect();
	let (_, volatility) = sample_stats(&returns);
	let expected_return = (close[end].ln() - close[end - 1].ln()) / volatility;
	assert!((values(&result, "win_ret_1")[end] - expected_return).abs() < TOLERANCE);
	let first = end + 1 - SEQUENCE_BARS;
	let window_high = high[first..=end].iter().copied().fold(f64::NEG_INFINITY, f64::max);
	let window_low = low[first..=end].iter().copied().fold(f64::INFINITY, f64::min);
	let expected_range = (close[end] - window_low) / (window_high - window_low);
	assert!((values(&result, "win_range_pos")[end] - expected_range).abs() < TOLERANCE);
	let (volume_mean, volume_std) = sample_stats(&volume[first..=end]);
	let expected_volume = (volume[end] - volume_mean) / volume_std;
	assert!((values(&result, "win_volume")[end] - expected_volume).abs() < TOLERANCE);
	let (signal_mean, signal_std) = sample_stats(&signal[first..=end]);
	let expected_signal = (signal[end] - signal_mean) / signal_std;
	let (short_mean, _) = sample_stats(&signal[end + 1 - SEQUENCE_BARS / 4..=end]);
	let expected_short = (short_mean - signal_mean) / signal_std;
	assert!((values(&result, "win_signal")[end] - expected_signal).abs() < TOLERANCE);
	assert!((values(&result, "win_signal_short")[end] - expected_short).abs() < TOLERANCE);
}

#[test]
fn flat_windows_use_zero_ratios_and_middle_range_position() {
	let input = df!(
		"timestamp" => (0..ROWS as i64).collect::<Vec<_>>(),
		"open" => vec![100.0; ROWS],
		"high" => vec![100.0; ROWS],
		"low" => vec![100.0; ROWS],
		"close" => vec![100.0; ROWS],
		"volume" => vec![10.0; ROWS],
		"signal" => vec![7.0; ROWS],
	)
	.unwrap();
	let result = add_window_summary_features(input, &["signal".to_string()], SEQUENCE_BARS).unwrap();
	for name in [
		"win_ret_1",
		"win_geometry",
		"win_vol_short",
		"win_volume",
		"win_signal",
		"win_signal_short",
	] {
		assert_eq!(values(&result, name)[SEQUENCE_BARS], 0.0, "{name}");
	}
	assert_eq!(values(&result, "win_range_pos")[SEQUENCE_BARS], 0.5);
}

#[test]
fn flat_source_window_is_zero_when_its_mean_does_not_round_to_its_value() {
	// Twelve times 0.1 summed and divided by twelve is not 0.1 in floating point
	let flat_value = 0.1;
	let window: Vec<f64> = vec![flat_value; SEQUENCE_BARS];
	assert_ne!(window.iter().sum::<f64>() / SEQUENCE_BARS as f64, flat_value);

	let mut input = frame(ROWS);
	input
		.with_column(Series::new("signal".into(), vec![flat_value; ROWS]))
		.unwrap();
	let result = add_window_summary_features(input, &["signal".to_string()], SEQUENCE_BARS).unwrap();
	for name in ["win_signal", "win_signal_short"] {
		assert!(
			values(&result, name)[SEQUENCE_BARS..].iter().all(|value| *value == 0.0),
			"{name}"
		);
	}
}

#[test]
fn non_finite_source_window_produces_nan() {
	let mut input = frame(ROWS);
	let mut signal = values(&input, "signal");
	signal[5] = f64::NAN;
	input.with_column(Series::new("signal".into(), signal)).unwrap();
	let result = add_window_summary_features(input, &["signal".to_string()], SEQUENCE_BARS).unwrap();
	assert!(values(&result, "win_signal")[SEQUENCE_BARS].is_nan());
	assert!(values(&result, "win_signal_short")[SEQUENCE_BARS].is_nan());
}

#[test]
fn summaries_do_not_depend_on_rows_before_their_window() {
	let dropped_rows = 5usize;
	let source_columns = vec!["signal".to_string()];
	let input = frame(ROWS);
	let full = add_window_summary_features(input.clone(), &source_columns, SEQUENCE_BARS).unwrap();
	let shortened = add_window_summary_features(
		input.slice(dropped_rows as i64, ROWS - dropped_rows),
		&source_columns,
		SEQUENCE_BARS,
	)
	.unwrap();
	let names: Vec<String> = full
		.get_column_names()
		.iter()
		.map(|name| name.to_string())
		.filter(|name| is_window_summary_column(name))
		.collect();
	for name in names {
		let full_values = values(&full, &name);
		let shortened_values = values(&shortened, &name);
		for row in SEQUENCE_BARS..shortened.height() {
			assert_eq!(
				shortened_values[row],
				full_values[row + dropped_rows],
				"{name} row {row}"
			);
		}
	}
}

#[test]
fn invalid_sequence_length_names_l_in_the_error() {
	let error = add_window_summary_features(frame(ROWS), &["signal".to_string()], 18).unwrap_err();
	assert!(error.to_string().contains("L=18"));
}

#[test]
fn tree_columns_are_selected_only_when_window_summaries_exist() {
	let without = ["close", "ctx_vol_1", "rsi"].map(str::to_string);
	assert!(tree_input_column_indices(&without).is_empty());
	let with = ["close", "ctx_vol_1", "rsi", "win_ret_1", "ctx_hour_sin", "win_volume"].map(str::to_string);
	assert_eq!(tree_input_column_indices(&with), vec![1, 3, 4, 5]);
}
