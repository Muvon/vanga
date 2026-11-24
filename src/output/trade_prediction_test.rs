use crate::config::training::TradeDefinition;
use crate::output::confidence_calculator::calibrate_5_class_confidence;
use crate::output::prediction_types::{TradePrediction, TradeTake};
use crate::targets::calibration::{TradeParams, TradeTakeCut};
use crate::targets::trade::{LONG_WIN_CLASS, SHORT_WIN_CLASS};
use approx::assert_abs_diff_eq;

const ANCHOR: f64 = 100.0;
const STOP_DISTANCE: f64 = 0.01;

fn params(take_cut: Option<TradeTakeCut>) -> TradeParams {
	TradeParams {
		definition: TradeDefinition {
			reward_to_risk: 3.0,
			stop_moves: 0.5,
			..Default::default()
		},
		horizon_bars: 24,
		take_cut,
	}
}

fn take_prediction(long: f64, short: f64, long_cut: f64, short_cut: f64) -> TradePrediction {
	let mut probabilities = [0.0; crate::config::model::NUM_CLASSES];
	probabilities[LONG_WIN_CLASS as usize] = long;
	probabilities[SHORT_WIN_CLASS as usize] = short;
	probabilities[crate::targets::trade::NEITHER_WIN_CLASS as usize] = 1.0 - long - short;
	let definition = TradeDefinition::default();
	TradePrediction::new(
		probabilities,
		ANCHOR,
		STOP_DISTANCE,
		&TradeParams {
			definition,
			horizon_bars: 24,
			take_cut: Some(TradeTakeCut {
				long_cut,
				short_cut,
				row_count: 100,
			}),
		},
	)
	.unwrap()
}

#[test]
fn trade_output_uses_anchor_and_fractional_stop_distance_for_prices() {
	let params = params(None);
	let probabilities = [0.1, 0.1, 0.1, 0.2, 0.5];
	let prediction = TradePrediction::new(probabilities, ANCHOR, STOP_DISTANCE, &params).unwrap();

	assert_eq!(prediction.probabilities, probabilities);
	assert_eq!(
		prediction.short_win_probability,
		probabilities[SHORT_WIN_CLASS as usize]
	);
	assert_eq!(prediction.long_win_probability, probabilities[LONG_WIN_CLASS as usize]);
	assert_eq!(prediction.reward_to_risk, params.definition.reward_to_risk);
	assert_eq!(prediction.take, None);
	assert_eq!(prediction.long_cut, None);
	assert_eq!(prediction.short_cut, None);
	let json = serde_json::to_value(&prediction).unwrap();
	assert!(json.get("take").is_none());
	assert!(json.get("long_cut").is_none());
	assert!(json.get("short_cut").is_none());
	assert_abs_diff_eq!(prediction.stop_distance_percent, 1.0);
	assert_abs_diff_eq!(prediction.long.stop, 99.0);
	assert_abs_diff_eq!(prediction.long.target, 103.0);
	assert_abs_diff_eq!(prediction.short.stop, 101.0);
	assert_abs_diff_eq!(prediction.short.target, 97.0);
	assert_eq!(prediction.confidence, calibrate_5_class_confidence(0.5));
}

#[test]
fn trade_take_is_none_when_both_margins_are_negative() {
	let prediction = take_prediction(0.3, 0.2, 0.4, 0.3);
	assert_eq!(prediction.take, Some(TradeTake::NoTrade));
	assert_eq!(serde_json::to_value(prediction).unwrap()["take"], "none");
}

#[test]
fn trade_take_is_long_when_long_margin_is_larger() {
	assert_eq!(take_prediction(0.5, 0.3, 0.4, 0.25).take, Some(TradeTake::Long));
}

#[test]
fn trade_take_is_short_when_short_margin_is_larger() {
	assert_eq!(take_prediction(0.3, 0.5, 0.25, 0.35).take, Some(TradeTake::Short));
}

#[test]
fn trade_take_is_long_when_margins_tie() {
	let prediction = take_prediction(0.5, 0.375, 0.25, 0.125);
	assert_eq!(prediction.take, Some(TradeTake::Long));
	assert_eq!(prediction.long_cut, Some(0.25));
	assert_eq!(prediction.short_cut, Some(0.125));
	assert_eq!(serde_json::to_value(prediction).unwrap()["take"], "long");
}

#[test]
fn trade_take_keeps_a_side_whose_score_equals_its_cut() {
	assert_eq!(take_prediction(0.5, 0.25, 0.5, 0.375).take, Some(TradeTake::Long));
	assert_eq!(take_prediction(0.25, 0.5, 0.375, 0.5).take, Some(TradeTake::Short));
}
