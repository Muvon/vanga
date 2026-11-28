use crate::config::training::TradeDefinition;
use crate::data::structures::MarketDataRow;
use crate::targets::calibration::TradeParams;
use crate::targets::TargetResult;
use crate::utils::error::{Result, VangaError};
use crate::utils::market_data::extract_ohlcv_data;
use polars::prelude::*;
use std::collections::HashMap;

pub const TRADE_NEUTRAL_STRENGTH: f64 = 0.5;
pub const SHORT_WIN_CLASS: i32 = 0;
pub const LONG_STOPPED_CLASS: i32 = 1;
pub const NEITHER_WIN_CLASS: i32 = 2;
pub const SHORT_STOPPED_CLASS: i32 = 3;
pub const LONG_WIN_CLASS: i32 = 4;

/// Ordered outcomes fitted by the trade target's boosted trees: short win, no trade, and long win.
pub const TRADE_CLASS_GROUPS: &[&[usize]] = &[
	&[SHORT_WIN_CLASS as usize],
	&[
		LONG_STOPPED_CLASS as usize,
		NEITHER_WIN_CLASS as usize,
		SHORT_STOPPED_CLASS as usize,
	],
	&[LONG_WIN_CLASS as usize],
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum SideOutcome {
	Open,
	Stopped,
	Won,
}

pub fn trade_anchor_stop_distance(
	sequence: &[MarketDataRow],
	horizon_bars: usize,
	definition: &TradeDefinition,
) -> Result<(f64, f64)> {
	definition.validate()?;
	if horizon_bars == 0 {
		return Err(VangaError::data("Trade horizon must contain at least one bar"));
	}
	let (anchor, volatility) = crate::targets::price_levels::price_level_anchor_volatility(sequence)?;
	let unit = volatility * (horizon_bars as f64).sqrt();
	let stop_distance = definition.stop_moves * unit;
	if !stop_distance.is_finite() || stop_distance <= 0.0 {
		return Err(VangaError::data(
			"Trade stop distance must be finite and greater than zero",
		));
	}
	Ok((anchor, stop_distance))
}

pub(crate) fn classify_trade_with_distance(
	anchor: f64,
	stop_distance: f64,
	future: &[MarketDataRow],
	definition: &TradeDefinition,
) -> Result<(i32, f64)> {
	definition.validate()?;
	if !anchor.is_finite() || anchor <= 0.0 || !stop_distance.is_finite() || stop_distance <= 0.0 {
		return Err(VangaError::data(
			"Trade classification requires a finite positive anchor and stop distance",
		));
	}
	if future.is_empty() {
		return Err(VangaError::data("Trade classification requires future bars"));
	}
	if future.iter().any(|bar| {
		!bar.high.is_finite() || !bar.low.is_finite() || bar.high <= 0.0 || bar.low <= 0.0 || bar.high < bar.low
	}) {
		return Err(VangaError::data(
			"Trade labels require finite, positive future highs and lows with high >= low",
		));
	}

	let long_stop = anchor * (1.0 - stop_distance);
	let long_target = anchor * (1.0 + definition.reward_to_risk * stop_distance);
	let short_stop = anchor * (1.0 + stop_distance);
	let short_target = anchor * (1.0 - definition.reward_to_risk * stop_distance);
	let mut long = SideOutcome::Open;
	let mut short = SideOutcome::Open;

	for bar in future {
		if long == SideOutcome::Open {
			if bar.low <= long_stop {
				long = SideOutcome::Stopped;
			} else if bar.high >= long_target {
				long = SideOutcome::Won;
			}
		}
		if short == SideOutcome::Open {
			if bar.high >= short_stop {
				short = SideOutcome::Stopped;
			} else if bar.low <= short_target {
				short = SideOutcome::Won;
			}
		}
		if long != SideOutcome::Open && short != SideOutcome::Open {
			break;
		}
	}

	let class = if short == SideOutcome::Won {
		SHORT_WIN_CLASS
	} else if long == SideOutcome::Won {
		LONG_WIN_CLASS
	} else {
		match (long, short) {
			(SideOutcome::Stopped, SideOutcome::Open) => LONG_STOPPED_CLASS,
			(SideOutcome::Open, SideOutcome::Stopped) => SHORT_STOPPED_CLASS,
			_ => NEITHER_WIN_CLASS,
		}
	};
	Ok((class, TRADE_NEUTRAL_STRENGTH))
}

pub fn classify_trade(
	sequence: &[MarketDataRow],
	future: &[MarketDataRow],
	horizon_bars: usize,
	definition: &TradeDefinition,
) -> Result<Option<(i32, f64)>> {
	if future.len() < horizon_bars {
		return Ok(None);
	}
	let (anchor, stop_distance) = trade_anchor_stop_distance(sequence, horizon_bars, definition)?;
	classify_trade_with_distance(anchor, stop_distance, &future[..horizon_bars], definition).map(Some)
}

pub fn generate_trade_targets(
	df: &DataFrame,
	horizons: &[String],
	sequence_indices: &[usize],
	sequence_length: usize,
	params_by_horizon: &HashMap<String, TradeParams>,
) -> Result<TargetResult> {
	let ohlcv_data = extract_ohlcv_data(df)?;
	let mut targets = HashMap::new();
	let mut strengths = HashMap::new();

	for horizon in horizons {
		let params = params_by_horizon
			.get(horizon)
			.ok_or_else(|| VangaError::config(format!("No saved trade parameters found for horizon: {horizon}")))?;
		params.definition.validate()?;
		let horizon_bars = params.horizon_bars;
		let mut horizon_targets = vec![-1; sequence_indices.len()];
		let mut horizon_strengths = vec![TRADE_NEUTRAL_STRENGTH; sequence_indices.len()];

		for (position, &sequence_start) in sequence_indices.iter().enumerate() {
			let sequence_end = sequence_start
				.checked_add(sequence_length)
				.ok_or_else(|| VangaError::data("Trade sequence end index overflow"))?;
			let future_end = sequence_end
				.checked_add(horizon_bars)
				.ok_or_else(|| VangaError::data("Trade future end index overflow"))?;
			if sequence_end > ohlcv_data.len() || future_end > ohlcv_data.len() {
				continue;
			}
			let sequence = &ohlcv_data[sequence_start..sequence_end];
			let future = &ohlcv_data[sequence_end..future_end];
			if let Some((class, strength)) = classify_trade(sequence, future, horizon_bars, &params.definition)? {
				horizon_targets[position] = class;
				horizon_strengths[position] = strength;
			}
		}

		targets.insert(horizon.clone(), horizon_targets);
		strengths.insert(horizon.clone(), horizon_strengths);
	}

	Ok((targets, strengths))
}
