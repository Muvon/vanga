use crate::config::model::{
	BoostedTreesConfig, ModelConfig, XGBoostConfig, DEFAULT_BOOSTED_COLSAMPLE_BYTREE,
	DEFAULT_BOOSTED_EARLY_STOPPING_ROUNDS, DEFAULT_BOOSTED_L2, DEFAULT_BOOSTED_LEARNING_RATE,
	DEFAULT_BOOSTED_MAX_LEAVES, DEFAULT_BOOSTED_SUBSAMPLE, NUM_CLASSES,
};
use crate::model::boosted_backend::{BOOSTED_META_SUFFIX, BOOSTED_MODEL_SUFFIX};
use crate::model::smartcore_backend::{SMARTCORE_META_SUFFIX, SMARTCORE_MODEL_SUFFIX};
use crate::model::xgboost::XGBoostRegressor;
use crate::utils::error::Result;

use candle_core::{Device, Tensor};
use tempfile::tempdir;

const SAMPLES_PER_CLASS: usize = 20;
const BOOSTING_ITERATIONS: usize = 50;
const BOOSTING_DEPTH: usize = 3;
const TEST_LEARNING_RATE: f32 = 0.3;
const PROBABILITY_TOLERANCE: f32 = 1e-5;
const TEST_SEED: u64 = 17;

fn boosted_config() -> XGBoostConfig {
	XGBoostConfig {
		objective: "BoostedTrees".to_string(),
		feature_dim: NUM_CLASSES,
		n_estimators: BOOSTING_ITERATIONS,
		max_depth: BOOSTING_DEPTH,
		save_feature_importance: false,
		boosted: BoostedTreesConfig {
			learning_rate: TEST_LEARNING_RATE,
			l2: 0.0,
			subsample: 1.0,
			colsample_bytree: 1.0,
			..Default::default()
		},
		..Default::default()
	}
}

fn forest_config() -> XGBoostConfig {
	XGBoostConfig {
		objective: "RandomForest".to_string(),
		feature_dim: NUM_CLASSES,
		n_estimators: BOOSTING_ITERATIONS,
		max_depth: BOOSTING_DEPTH,
		save_feature_importance: false,
		..Default::default()
	}
}

fn separable_data(classes: usize, device: &Device) -> Result<(Tensor, Tensor, Vec<usize>)> {
	let mut features = Vec::new();
	let mut targets = Vec::new();
	let mut labels = Vec::new();
	for class in 0..classes {
		for _ in 0..SAMPLES_PER_CLASS {
			for feature in 0..NUM_CLASSES {
				features.push(if feature == class { 1.0f32 } else { 0.0f32 });
			}
			let mut one_hot = vec![0.0f32; NUM_CLASSES];
			one_hot[class] = 1.0;
			targets.extend(one_hot);
			labels.push(class);
		}
	}
	let rows = labels.len();
	Ok((
		Tensor::from_vec(features, (rows, NUM_CLASSES), device)?,
		Tensor::from_vec(targets, (rows, NUM_CLASSES), device)?,
		labels,
	))
}

fn trained_regressor_with_config(config: XGBoostConfig) -> Result<(XGBoostRegressor, Tensor, Vec<usize>)> {
	let device = Device::Cpu;
	let (features, targets, labels) = separable_data(NUM_CLASSES, &device)?;
	let mut regressor = XGBoostRegressor::new(config, device);
	regressor.set_seed(TEST_SEED);
	regressor.train(&features, &targets, None, None)?;
	Ok((regressor, features, labels))
}

fn trained_regressor() -> Result<(XGBoostRegressor, Tensor, Vec<usize>)> {
	trained_regressor_with_config(boosted_config())
}

#[test]
fn boosted_trees_learn_five_separable_classes() -> Result<()> {
	let (regressor, features, labels) = trained_regressor()?;
	let rows = regressor.predict(&features)?.to_vec2::<f32>()?;

	assert!(regressor.get_backend().is_none());
	assert!(regressor.get_feature_importance().is_none());
	for (row, &label) in rows.iter().zip(&labels) {
		assert!(row.iter().all(|probability| probability.is_finite()));
		assert!((row.iter().sum::<f32>() - 1.0).abs() < PROBABILITY_TOLERANCE);
		let predicted = row
			.iter()
			.enumerate()
			.max_by(|left, right| left.1.total_cmp(right.1))
			.map(|(class, _)| class)
			.expect("probability row is not empty");
		assert_eq!(predicted, label);
	}
	Ok(())
}

#[test]
fn boosted_tree_predictions_are_identical_after_save_and_load() -> Result<()> {
	let (regressor, features, _) = trained_regressor()?;
	let before = regressor.predict(&features)?.to_vec2::<f32>()?;
	let directory = tempdir().expect("temp dir");
	let path = directory.path().join("boosted").to_string_lossy().to_string();

	regressor.save_model(&path)?;
	let loaded = XGBoostRegressor::load_model(&path, Device::Cpu)?;

	assert_eq!(loaded.predict(&features)?.to_vec2::<f32>()?, before);
	Ok(())
}

fn artifact_exists(path: &str, suffix: &str) -> bool {
	std::path::Path::new(&format!("{}{}", path, suffix)).exists()
}

#[test]
fn saving_one_tree_model_removes_the_other_model_files() -> Result<()> {
	let (forest, _, _) = trained_regressor_with_config(forest_config())?;
	let (boosted, _, _) = trained_regressor()?;
	let directory = tempdir().expect("temp dir");

	let forest_then_boosted = directory
		.path()
		.join("forest_then_boosted")
		.to_string_lossy()
		.to_string();
	forest.save_model(&forest_then_boosted)?;
	boosted.save_model(&forest_then_boosted)?;
	assert!(!artifact_exists(&forest_then_boosted, SMARTCORE_META_SUFFIX));
	assert!(!artifact_exists(&forest_then_boosted, SMARTCORE_MODEL_SUFFIX));
	assert!(artifact_exists(&forest_then_boosted, BOOSTED_META_SUFFIX));
	assert!(artifact_exists(&forest_then_boosted, BOOSTED_MODEL_SUFFIX));
	assert!(XGBoostRegressor::load_model(&forest_then_boosted, Device::Cpu)?
		.get_backend()
		.is_none());

	let boosted_then_forest = directory
		.path()
		.join("boosted_then_forest")
		.to_string_lossy()
		.to_string();
	boosted.save_model(&boosted_then_forest)?;
	forest.save_model(&boosted_then_forest)?;
	assert!(!artifact_exists(&boosted_then_forest, BOOSTED_META_SUFFIX));
	assert!(!artifact_exists(&boosted_then_forest, BOOSTED_MODEL_SUFFIX));
	assert!(artifact_exists(&boosted_then_forest, SMARTCORE_META_SUFFIX));
	assert!(artifact_exists(&boosted_then_forest, SMARTCORE_MODEL_SUFFIX));
	assert!(XGBoostRegressor::load_model(&boosted_then_forest, Device::Cpu)?
		.get_backend()
		.is_some());
	Ok(())
}

#[test]
fn boosted_tree_training_rejects_a_missing_class() -> Result<()> {
	let device = Device::Cpu;
	let (features, targets, _) = separable_data(NUM_CLASSES - 1, &device)?;
	let mut regressor = XGBoostRegressor::new(boosted_config(), device);

	assert!(regressor.train(&features, &targets, None, None).is_err());
	Ok(())
}

#[test]
fn absent_boosted_config_uses_defaults() {
	let document: toml::Value = toml::from_str(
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
	.expect("legacy XGBoost config should deserialize");
	let config: XGBoostConfig = document["model"]["xgboost"]
		.clone()
		.try_into()
		.expect("XGBoost config should deserialize");

	assert_eq!(config.boosted.learning_rate, DEFAULT_BOOSTED_LEARNING_RATE);
	assert_eq!(config.boosted.max_leaves, DEFAULT_BOOSTED_MAX_LEAVES);
	assert_eq!(config.boosted.l2, DEFAULT_BOOSTED_L2);
	assert_eq!(config.boosted.subsample, DEFAULT_BOOSTED_SUBSAMPLE);
	assert_eq!(config.boosted.colsample_bytree, DEFAULT_BOOSTED_COLSAMPLE_BYTREE);
	assert_eq!(
		config.boosted.early_stopping_rounds,
		DEFAULT_BOOSTED_EARLY_STOPPING_ROUNDS
	);
}

fn assert_invalid_boosted_config(boosted: BoostedTreesConfig) {
	let config = ModelConfig {
		xgboost: XGBoostConfig {
			boosted,
			..Default::default()
		},
		..Default::default()
	};
	assert!(config.validate().is_err());
}

#[test]
fn invalid_boosted_config_values_are_rejected() {
	assert_invalid_boosted_config(BoostedTreesConfig {
		learning_rate: 0.0,
		..Default::default()
	});
	assert_invalid_boosted_config(BoostedTreesConfig {
		max_leaves: 1,
		..Default::default()
	});
	assert_invalid_boosted_config(BoostedTreesConfig {
		l2: -1.0,
		..Default::default()
	});
	assert_invalid_boosted_config(BoostedTreesConfig {
		subsample: 0.0,
		..Default::default()
	});
	assert_invalid_boosted_config(BoostedTreesConfig {
		colsample_bytree: 1.1,
		..Default::default()
	});
	assert_invalid_boosted_config(BoostedTreesConfig {
		early_stopping_rounds: 0,
		..Default::default()
	});
}
