use super::types::{
	CalibratedParameters, CalibrationMetadata, ClassBalance, PriceLevelParams, StopLevelParams, TradeParams,
	TradeTakeCut,
};
use crate::config::training::TradeDefinition;

fn balance_of(counts: [usize; 5]) -> ClassBalance {
	let total: usize = counts.iter().sum();
	ClassBalance {
		class_percentages: counts.map(|count| count as f64 / total as f64 * 100.0),
		total_samples: total,
		..ClassBalance::default()
	}
}

#[test]
fn most_even_split_allows_one_sample_of_difference() {
	assert!(balance_of([180, 180, 180, 180, 180]).is_most_even_split());
	// 901 samples cannot be split evenly: one class with one extra sample is the best possible.
	assert!(balance_of([181, 180, 180, 180, 180]).is_most_even_split());
	assert!(balance_of([181, 181, 180, 181, 181]).is_most_even_split());
}

#[test]
fn most_even_split_rejects_larger_differences_and_empty_input() {
	assert!(!balance_of([182, 180, 180, 180, 179]).is_most_even_split());
	assert!(!balance_of([2, 1, 1, 1, 0]).is_most_even_split());
	assert!(!ClassBalance::default().is_most_even_split());
}

#[test]
fn horizons_do_not_depend_on_direction_being_enabled() {
	let mut parameters = CalibratedParameters::default();
	parameters
		.price_levels
		.insert("3d".to_string(), PriceLevelParams::default());
	parameters
		.stop_levels
		.insert("3d".to_string(), StopLevelParams::default());

	assert_eq!(parameters.get_horizons(), vec!["3d"]);
	assert!(parameters.validate().is_ok());
}

#[test]
fn metadata_preserves_configured_horizon_order_without_duplicates() {
	let parameters = CalibratedParameters {
		metadata: CalibrationMetadata {
			horizons: vec!["3d".to_string(), "1d".to_string(), "3d".to_string()],
			..CalibrationMetadata::default()
		},
		..CalibratedParameters::default()
	};

	assert_eq!(parameters.get_horizons(), vec!["3d", "1d"]);
}

#[test]
fn trade_params_are_saved_per_horizon() {
	let mut parameters = CalibratedParameters::default();
	let definition = TradeDefinition {
		reward_to_risk: 2.5,
		stop_moves: 0.25,
		..Default::default()
	};
	let trade = TradeParams {
		definition,
		horizon_bars: 8,
		take_cut: None,
	};
	parameters.metadata.overall_balance_score = 0.0;
	parameters.trade.insert("8h".to_string(), trade);

	let json = serde_json::to_string(&parameters).unwrap();
	let restored: CalibratedParameters = serde_json::from_str(&json).unwrap();

	assert_eq!(restored.get_trade("8h"), Some(&trade));
}

#[test]
fn trade_params_survive_the_binary_model_record() {
	let mut parameters = CalibratedParameters::default();
	let trade = TradeParams {
		definition: TradeDefinition::default(),
		horizon_bars: 168,
		take_cut: None,
	};
	parameters.trade.insert("168h".to_string(), trade);

	let bytes = bincode::serialize(&parameters).unwrap();
	let restored: CalibratedParameters = bincode::deserialize(&bytes).unwrap();

	assert_eq!(restored.get_trade("168h"), Some(&trade));
}

#[test]
fn trade_take_cut_survives_json_and_binary_model_records() {
	let definition = TradeDefinition {
		take_share: 0.03,
		..Default::default()
	};
	let trade = TradeParams {
		definition,
		horizon_bars: 8,
		take_cut: Some(TradeTakeCut {
			long_cut: 0.61,
			short_cut: 0.57,
			row_count: 2_000,
		}),
	};
	let mut parameters = CalibratedParameters::default();
	// JSON cannot hold the default score, which is not finite
	parameters.metadata.overall_balance_score = 0.0;
	parameters.trade.insert("8h".to_string(), trade);

	let json = serde_json::to_vec(&parameters).unwrap();
	let restored_json: CalibratedParameters = serde_json::from_slice(&json).unwrap();
	let binary = bincode::serialize(&parameters).unwrap();
	let restored_binary: CalibratedParameters = bincode::deserialize(&binary).unwrap();

	assert_eq!(restored_json.get_trade("8h"), Some(&trade));
	assert_eq!(restored_binary.get_trade("8h"), Some(&trade));
}

#[test]
fn calibrated_parameters_without_trade_deserialize_with_empty_trade_map() {
	let mut parameters = CalibratedParameters::default();
	parameters.metadata.overall_balance_score = 0.0;
	let mut json = serde_json::to_value(parameters).unwrap();
	json.as_object_mut().unwrap().remove("trade");

	let restored: CalibratedParameters = serde_json::from_value(json).unwrap();

	assert!(restored.trade.is_empty());
}
