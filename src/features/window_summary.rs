//! Window summary inputs: what one input sequence window shows, as one row of numbers for the tree model.
//!
//! The trees read one row per call, not a sequence. These columns put the window into that row: how far
//! price moved over several lags in units of the window's own volatility, where the close sits in the
//! window's range, and for every data column where its last value and its recent average sit against the
//! window's mean, in units of the window's spread. All of them are ratios inside one window, so they mean
//! the same on every symbol and need no further scaling.

use crate::features::context::is_context_column;
use crate::utils::error::{Result, VangaError};
use polars::prelude::*;

/// Columns with this prefix are already scaled by their own window.
/// They skip per-window normalisation and outlier capping.
pub const WINDOW_SUMMARY_PREFIX: &str = "win_";

/// The lag ladder includes one twelfth of the sequence length.
const TWELFTH_WINDOW_DIVISOR: usize = 12;
/// The lag ladder and short statistics include one quarter of the sequence length.
const QUARTER_WINDOW_DIVISOR: usize = 4;
/// The lag ladder includes one half of the sequence length.
const HALF_WINDOW_DIVISOR: usize = 2;

pub fn is_window_summary_column(name: &str) -> bool {
	name.starts_with(WINDOW_SUMMARY_PREFIX)
}

/// Positions of the columns the tree reads when window summaries are present.
pub fn tree_input_column_indices(feature_names: &[String]) -> Vec<usize> {
	if !feature_names.iter().any(|name| is_window_summary_column(name)) {
		return Vec::new();
	}
	feature_names
		.iter()
		.enumerate()
		.filter(|(_, name)| is_context_column(name) || is_window_summary_column(name))
		.map(|(index, _)| index)
		.collect()
}

/// Mean and sample standard deviation of a window, `None` when a value in it is not finite.
fn sample_stats(values: &[f64]) -> Option<(f64, f64)> {
	if values.iter().any(|value| !value.is_finite()) {
		return None;
	}
	// The sum of equal values divided by their count can land one rounding step away from them. The deviations
	// from that mean are then all equal and not zero, and a flat window reads as one standard deviation off.
	let first = values[0];
	if values.iter().all(|value| *value == first) {
		return Some((first, 0.0));
	}
	let mean = values.iter().sum::<f64>() / values.len() as f64;
	let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
	Some((mean, variance.max(0.0).sqrt()))
}

fn scaled_ratio(numerator: f64, denominator: f64) -> f64 {
	if !numerator.is_finite() || !denominator.is_finite() {
		f64::NAN
	} else if denominator == 0.0 {
		0.0
	} else {
		numerator / denominator
	}
}

/// Add summaries scaled by the exact sequence window that ends at each row.
///
/// Every window is summed directly over its own bars, without a running sum carried from earlier rows. This makes
/// prediction on a short input compute the same values that training computed for the same window.
pub fn add_window_summary_features(
	mut df: DataFrame,
	source_columns: &[String],
	sequence_bars: usize,
) -> Result<DataFrame> {
	if sequence_bars < TWELFTH_WINDOW_DIVISOR || !sequence_bars.is_multiple_of(TWELFTH_WINDOW_DIVISOR) {
		return Err(VangaError::ConfigError(format!(
			"Window summary features need a sequence length of at least {TWELFTH_WINDOW_DIVISOR} bars that is a \
			 multiple of {TWELFTH_WINDOW_DIVISOR}, got L={sequence_bars}"
		)));
	}

	let rows = crate::utils::market_data::extract_ohlcv_data(&df)?;
	if let Some(index) = rows.iter().position(|row| row.close <= 0.0) {
		return Err(VangaError::DataError(format!(
			"Window summary features need positive close prices, row {index} has {}",
			rows[index].close
		)));
	}

	let total = rows.len();
	let short_bars = sequence_bars / QUARTER_WINDOW_DIVISOR;
	let log_closes: Vec<f64> = rows.iter().map(|row| row.close.ln()).collect();
	let log_returns: Vec<f64> = std::iter::once(f64::NAN)
		.chain(log_closes.windows(2).map(|pair| pair[1] - pair[0]))
		.collect();
	let mut lags = vec![
		1,
		sequence_bars / TWELFTH_WINDOW_DIVISOR,
		sequence_bars / QUARTER_WINDOW_DIVISOR,
		sequence_bars / HALF_WINDOW_DIVISOR,
		sequence_bars,
	];
	lags.dedup();

	let mut columns: Vec<(String, Vec<f64>)> = lags
		.iter()
		.map(|lag| (format!("{WINDOW_SUMMARY_PREFIX}ret_{lag}"), vec![f64::NAN; total]))
		.collect();
	let range_position_index = columns.len();
	columns.push((format!("{WINDOW_SUMMARY_PREFIX}range_pos"), vec![f64::NAN; total]));
	let geometry_index = columns.len();
	columns.push((format!("{WINDOW_SUMMARY_PREFIX}geometry"), vec![f64::NAN; total]));
	let short_volatility_index = columns.len();
	columns.push((format!("{WINDOW_SUMMARY_PREFIX}vol_short"), vec![f64::NAN; total]));
	let volume_index = columns.len();
	columns.push((format!("{WINDOW_SUMMARY_PREFIX}volume"), vec![f64::NAN; total]));

	let weight_sum = (1..=sequence_bars)
		.map(|position| (position as f64 / sequence_bars as f64).powi(2))
		.sum::<f64>();
	for end in sequence_bars..total {
		let first_bar = end + 1 - sequence_bars;
		let return_window = &log_returns[first_bar..=end];
		let Some((_, volatility)) = sample_stats(return_window) else {
			continue;
		};
		for (column, lag) in lags.iter().enumerate() {
			columns[column].1[end] = scaled_ratio(
				log_closes[end] - log_closes[end - *lag],
				volatility * (*lag as f64).sqrt(),
			);
		}

		let range_rows = &rows[first_bar..=end];
		let high = range_rows.iter().map(|row| row.high).fold(f64::NEG_INFINITY, f64::max);
		let low = range_rows.iter().map(|row| row.low).fold(f64::INFINITY, f64::min);
		columns[range_position_index].1[end] = if high == low {
			0.5
		} else {
			(rows[end].close - low) / (high - low)
		};

		let weighted_close = range_rows
			.iter()
			.enumerate()
			.map(|(index, row)| {
				let weight = ((index + 1) as f64 / sequence_bars as f64).powi(2) / weight_sum;
				weight * row.close
			})
			.sum::<f64>();
		columns[geometry_index].1[end] = scaled_ratio(
			rows[end].close / weighted_close - 1.0,
			volatility * (sequence_bars as f64).sqrt(),
		);

		columns[short_volatility_index].1[end] = sample_stats(&log_returns[end + 1 - short_bars..=end])
			.map_or(f64::NAN, |(_, short_volatility)| {
				scaled_ratio(short_volatility, volatility)
			});
		let volume_window: Vec<f64> = range_rows.iter().map(|row| row.volume).collect();
		columns[volume_index].1[end] = sample_stats(&volume_window).map_or(f64::NAN, |(mean, standard_deviation)| {
			scaled_ratio(rows[end].volume - mean, standard_deviation)
		});
	}

	for source_name in source_columns {
		let source = df.column(source_name)?.f64().map_err(|error| {
			VangaError::DataError(format!(
				"Window summary source column '{source_name}' must contain f64 values: {error}"
			))
		})?;
		let values: Vec<f64> = source
			.into_iter()
			.enumerate()
			.map(|(row, value)| {
				value.ok_or_else(|| {
					VangaError::DataError(format!(
						"Window summary source column '{source_name}' has a null at row {row}"
					))
				})
			})
			.collect::<Result<Vec<_>>>()?;
		let mut level = vec![f64::NAN; total];
		let mut short = vec![f64::NAN; total];
		for end in sequence_bars..total {
			let first_bar = end + 1 - sequence_bars;
			let Some((long_mean, standard_deviation)) = sample_stats(&values[first_bar..=end]) else {
				continue;
			};
			let Some((short_mean, _)) = sample_stats(&values[end + 1 - short_bars..=end]) else {
				continue;
			};
			level[end] = scaled_ratio(values[end] - long_mean, standard_deviation);
			short[end] = scaled_ratio(short_mean - long_mean, standard_deviation);
		}
		columns.push((format!("{WINDOW_SUMMARY_PREFIX}{source_name}"), level));
		columns.push((format!("{WINDOW_SUMMARY_PREFIX}{source_name}_short"), short));
	}

	for (name, values) in columns {
		df.with_column(Series::new(name.as_str().into(), values))?;
	}
	Ok(df)
}
