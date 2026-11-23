use crate::config::training::TradeDefinition;
use crate::output::confidence_calculator::calibrate_5_class_confidence;
use crate::output::prediction_types::TradePrediction;
use crate::targets::trade::{LONG_WIN_CLASS, SHORT_WIN_CLASS};
use approx::assert_abs_diff_eq;

const ANCHOR: f64 = 100.0;
const STOP_DISTANCE: f64 = 0.01;

#[test]
fn trade_output_uses_anchor_and_fractional_stop_distance_for_prices() {
	let definition = TradeDefinition {
		reward_to_risk: 3.0,
		stop_moves: 0.5,
	};
	let probabilities = [0.1, 0.1, 0.1, 0.2, 0.5];
	let prediction = TradePrediction::new(probabilities, ANCHOR, STOP_DISTANCE, &definition).unwrap();

	assert_eq!(prediction.probabilities, probabilities);
	assert_eq!(prediction.short_win_probability, probabilities[SHORT_WIN_CLASS as usize]);
	assert_eq!(prediction.long_win_probability, probabilities[LONG_WIN_CLASS as usize]);
	assert_eq!(prediction.reward_to_risk, definition.reward_to_risk);
	assert_abs_diff_eq!(prediction.stop_distance_percent, 1.0);
	assert_abs_diff_eq!(prediction.long.stop, 99.0);
	assert_abs_diff_eq!(prediction.long.target, 103.0);
	assert_abs_diff_eq!(prediction.short.stop, 101.0);
	assert_abs_diff_eq!(prediction.short.target, 97.0);
	assert_eq!(prediction.confidence, calibrate_5_class_confidence(0.5));
}
