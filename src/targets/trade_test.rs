use crate::config::training::TradeDefinition;
use crate::data::structures::MarketDataRow;
use crate::targets::trade::{
	classify_trade, trade_anchor_stop_distance, LONG_STOPPED_CLASS, LONG_WIN_CLASS, NEITHER_WIN_CLASS,
	SHORT_STOPPED_CLASS, SHORT_WIN_CLASS, TRADE_NEUTRAL_STRENGTH,
};

// Highs and lows in these tests sit one price unit beyond a level, never on it: a level is a product of floats
// (100 * 1.1 is not exactly 110), so a bar placed on it would test rounding instead of the label.
const ANCHOR: f64 = 100.0;
const STOP_DISTANCE: f64 = 0.1;
const REWARD_TO_RISK: f64 = 2.0;

fn definition() -> TradeDefinition {
	TradeDefinition {
		reward_to_risk: REWARD_TO_RISK,
		stop_moves: 1.0,
		..Default::default()
	}
}

fn sequence() -> Vec<MarketDataRow> {
	let upper_close = ANCHOR * 0.02_f64.exp();
	vec![
		MarketDataRow::new(0, ANCHOR, ANCHOR, ANCHOR, ANCHOR, 1.0),
		MarketDataRow::new(60, ANCHOR, upper_close, ANCHOR, upper_close, 1.0),
		MarketDataRow::new(120, ANCHOR, ANCHOR, ANCHOR, ANCHOR, 1.0),
	]
}

fn future(high: f64, low: f64) -> Vec<MarketDataRow> {
	vec![MarketDataRow::new(180, ANCHOR, high, low, ANCHOR, 1.0)]
}

fn classify(high: f64, low: f64) -> (i32, f64) {
	crate::targets::trade::classify_trade_with_distance(
		ANCHOR,
		STOP_DISTANCE,
		&future(high, low),
		&definition(),
	)
	.unwrap()
}

#[test]
fn trade_label_long_wins() {
	let (class, strength) = classify(121.0, 95.0);
	assert_eq!(class, LONG_WIN_CLASS);
	assert_eq!(strength, TRADE_NEUTRAL_STRENGTH);
}

#[test]
fn trade_label_short_wins() {
	assert_eq!(classify(105.0, 79.0).0, SHORT_WIN_CLASS);
}

#[test]
fn trade_label_only_long_is_stopped() {
	assert_eq!(classify(105.0, 89.0).0, LONG_STOPPED_CLASS);
}

#[test]
fn trade_label_only_short_is_stopped() {
	assert_eq!(classify(111.0, 95.0).0, SHORT_STOPPED_CLASS);
}

#[test]
fn trade_label_both_are_stopped() {
	assert_eq!(classify(111.0, 89.0).0, NEITHER_WIN_CLASS);
}

#[test]
fn trade_label_neither_side_resolves() {
	assert_eq!(classify(105.0, 95.0).0, NEITHER_WIN_CLASS);
}

#[test]
fn trade_label_checks_stop_before_target_inside_a_bar() {
	assert_eq!(classify(121.0, 89.0).0, NEITHER_WIN_CLASS);
}

#[test]
fn trade_label_requires_a_full_future_horizon() {
	assert!(classify_trade(&sequence(), &future(105.0, 95.0), 2, &definition())
		.unwrap()
		.is_none());
}

#[test]
fn trade_distance_scales_input_log_return_volatility_by_horizon() {
	let definition = TradeDefinition::default();
	let (anchor, distance) = trade_anchor_stop_distance(&sequence(), 4, &definition).unwrap();

	assert_eq!(anchor, ANCHOR);
	assert!((distance - definition.stop_moves * 0.02 * 2.0).abs() < 1e-14);
}
