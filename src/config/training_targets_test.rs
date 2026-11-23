use crate::config::model::XGBoostConfig;
use crate::config::training::{
	TradeDefinition, TargetsConfig, TrainingConfig, DEFAULT_TRADE_TAKE_SHARE,
};
use std::io::Write;

fn targets_with_only_stop_level() -> TargetsConfig {
	TargetsConfig {
		price_level: false,
		price_level_definition: Default::default(),
		stop_level_definition: Default::default(),
		stop_level: true,
		trade: false,
		trade_definition: Default::default(),
		direction: false,
		volatility: false,
		sentiment: false,
		volume: false,
	}
}

#[test]
fn stop_level_is_a_valid_enabled_target() {
	let targets = targets_with_only_stop_level();

	assert!(targets.validate().is_ok());
	assert_eq!(targets.get_enabled_targets(), vec!["stop_level"]);
	assert_eq!(targets.count_enabled(), 1);
}

#[test]
fn configured_active_targets_include_stop_level() {
	let targets = TargetsConfig {
		price_level: true,
		price_level_definition: Default::default(),
		stop_level_definition: Default::default(),
		stop_level: true,
		trade: false,
		trade_definition: Default::default(),
		direction: true,
		volatility: false,
		sentiment: false,
		volume: false,
	};

	assert_eq!(
		targets.get_enabled_targets(),
		vec!["price_level", "stop_level", "direction"]
	);
	assert_eq!(targets.count_enabled(), 3);
}

fn targets_toml(trade: &str) -> String {
	format!(
		"price_level = false\nstop_level = false\ntrade = {trade}\ndirection = false\nvolatility = false\nsentiment = false\nvolume = false\n"
	)
}

#[test]
fn trade_bool_form_and_default_are_off_by_default() {
	let enabled: TargetsConfig = toml::from_str(&targets_toml("true")).unwrap();
	let disabled: TargetsConfig = toml::from_str(&targets_toml("false")).unwrap();

	assert!(enabled.trade);
	assert_eq!(enabled.trade_definition, TradeDefinition::default());
	assert!(!disabled.trade);
	assert!(!TargetsConfig::default().trade);
}

#[test]
fn trade_table_form_implies_enabled_and_accepts_explicit_disable() {
	let enabled: TargetsConfig = toml::from_str(&targets_toml(
		"{ reward_to_risk = 2.5, stop_moves = 0.25 }",
	))
	.unwrap();
	let disabled: TargetsConfig = toml::from_str(&targets_toml(
		"{ enabled = false, reward_to_risk = 2.5, stop_moves = 0.25 }",
	))
	.unwrap();

	assert!(enabled.trade);
	assert_eq!(enabled.trade_definition.reward_to_risk, 2.5);
	assert_eq!(enabled.trade_definition.stop_moves, 0.25);
	assert!(!disabled.trade);
	assert_eq!(disabled.trade_definition, enabled.trade_definition);
}

#[test]
fn invalid_trade_definition_values_are_rejected() {
	for trade in [
		"{ reward_to_risk = 0.0, stop_moves = 0.25 }",
		"{ reward_to_risk = 2.5, stop_moves = nan }",
		"{ reward_to_risk = 2.5, stop_moves = 0.25, take_share = 0.0 }",
		"{ reward_to_risk = 2.5, stop_moves = 0.25, take_share = 1.0 }",
		"{ reward_to_risk = 2.5, stop_moves = 0.25, take_share = nan }",
	] {
		assert!(toml::from_str::<TargetsConfig>(&targets_toml(trade)).is_err());
	}
}

#[test]
fn trade_take_share_defaults_when_omitted() {
	let targets: TargetsConfig = toml::from_str(&targets_toml(
		"{ reward_to_risk = 3.0, stop_moves = 0.3333, take_share = 0.02 }",
	))
	.unwrap();
	let defaulted: TargetsConfig = toml::from_str(&targets_toml(
		"{ reward_to_risk = 3.0, stop_moves = 0.3333 }",
	))
	.unwrap();

	assert_eq!(targets.trade_definition.take_share, 0.02);
	assert_eq!(defaulted.trade_definition.take_share, DEFAULT_TRADE_TAKE_SHARE);
}

#[test]
fn targets_config_without_trade_still_loads() {
	let config: TargetsConfig = toml::from_str(
		"price_level = true\nstop_level = false\ndirection = false\nvolatility = false\nsentiment = false\nvolume = false\n",
	)
	.unwrap();

	assert!(!config.trade);
	assert_eq!(config.trade_definition, TradeDefinition::default());
}

#[test]
fn trade_is_a_valid_only_enabled_target() {
	let targets: TargetsConfig = toml::from_str(&targets_toml("true")).unwrap();

	assert!(targets.validate().is_ok());
	assert_eq!(targets.get_enabled_targets(), vec!["trade"]);
	assert_eq!(targets.count_enabled(), 1);
}

#[test]
fn model_targets_trade_only_training_config_is_valid() {
	let mut model = toml::Value::try_from(TrainingConfig::default().model).unwrap();
	model
		.as_table_mut()
		.unwrap()
		.insert("targets".to_string(), toml::from_str(&targets_toml("true")).unwrap());
	let mut config = toml::map::Map::new();
	config.insert("model".to_string(), model);
	let encoded = toml::to_string(&config).unwrap();
	assert!(encoded.contains("[model.targets]"));
	let mut file = tempfile::NamedTempFile::new().unwrap();
	write!(file, "{encoded}").unwrap();
	let config = TrainingConfig::default().with_config_from_file(file.path()).unwrap();

	assert!(config.targets.trade);
	assert_eq!(config.targets.count_enabled(), 1);
	config.validate().unwrap();
}

#[test]
fn config_merge_loads_top_level_horizons() {
	let mut file = tempfile::NamedTempFile::new().unwrap();
	writeln!(file, "horizons = [\"3d\", \"7d\"]").unwrap();

	let config = TrainingConfig::default().with_config_from_file(file.path()).unwrap();

	assert_eq!(config.horizons, vec!["3d", "7d"]);
}

#[test]
fn xgboost_pool_data_and_fit_recency_default_when_absent() {
	let config: toml::Value = toml::from_str(
		r#"
[model.xgboost]
enabled = true
feature_dim = 64
n_estimators = 100
max_depth = 6
objective = "RandomForest"
eval_metric = "multiclass_accuracy"
save_feature_importance = true
importance_method = "permutation"
"#,
	)
	.unwrap();
	let xgboost: XGBoostConfig = config["model"]["xgboost"].clone().try_into().unwrap();

	assert!(xgboost.pool_data.is_empty());
	assert!(!xgboost.fit_recency);
}
