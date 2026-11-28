use crate::config::model::{
	BoostedTreesConfig, ModelConfig, XGBoostConfig, DEFAULT_BOOSTED_COLSAMPLE_BYTREE,
	DEFAULT_BOOSTED_EARLY_STOPPING_ROUNDS, DEFAULT_BOOSTED_L2, DEFAULT_BOOSTED_LEARNING_RATE,
	DEFAULT_BOOSTED_MAX_LEAVES, DEFAULT_BOOSTED_SUBSAMPLE, NUM_CLASSES,
};
use crate::model::boosted_backend::{BoostedTrees, BOOSTED_META_SUFFIX, BOOSTED_MODEL_SUFFIX};
use crate::model::smartcore_backend::{SMARTCORE_META_SUFFIX, SMARTCORE_MODEL_SUFFIX};
use crate::model::xgboost::XGBoostRegressor;
use crate::targets::trade::{
	LONG_STOPPED_CLASS, LONG_WIN_CLASS, SHORT_STOPPED_CLASS, SHORT_WIN_CLASS, TRADE_CLASS_GROUPS,
};
use crate::utils::error::Result;

use candle_core::{Device, Tensor};
use tempfile::tempdir;

const SAMPLES_PER_CLASS: usize = 20;
const BOOSTING_ITERATIONS: usize = 50;
const BOOSTING_DEPTH: usize = 3;
const TEST_LEARNING_RATE: f32 = 0.3;
const PROBABILITY_TOLERANCE: f32 = 1e-5;
const TEST_SEED: u64 = 17;
const ALTERNATE_TEST_SEED: u64 = 29;
const TEST_SUBSAMPLE: f32 = 0.5;
const SAMPLING_TEST_ITERATIONS: usize = 5;
const SAMPLING_TEST_L2: f32 = 1.0;
const NOISE_EARLY_STOPPING_ROUNDS: usize = 3;
const EXPECTED_NOISE_KEPT_ROUNDS: usize = 1;
const GROUPED_WIN_SAMPLES: usize = 20;
const NO_TRADE_CLASS_SAMPLES: [usize; 3] = [10, 20, 30];
const SHORT_WIN_GROUP_INDEX: usize = 0;
const NO_TRADE_GROUP_INDEX: usize = 1;
const LONG_WIN_GROUP_INDEX: usize = 2;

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

fn noise_validation_data(device: &Device) -> Result<(Tensor, Tensor)> {
	let mut features = Vec::new();
	let mut targets = Vec::new();
	for feature_class in 0..NUM_CLASSES {
		for sample in 0..SAMPLES_PER_CLASS {
			for feature in 0..NUM_CLASSES {
				features.push(if feature == feature_class { 1.0f32 } else { 0.0f32 });
			}
			let mut one_hot = vec![0.0f32; NUM_CLASSES];
			one_hot[sample % NUM_CLASSES] = 1.0;
			targets.extend(one_hot);
		}
	}
	let rows = NUM_CLASSES * SAMPLES_PER_CLASS;
	Ok((
		Tensor::from_vec(features, (rows, NUM_CLASSES), device)?,
		Tensor::from_vec(targets, (rows, NUM_CLASSES), device)?,
	))
}

fn grouped_trade_data(device: &Device) -> Result<(Tensor, Tensor, Vec<usize>)> {
	let mut class_samples = [0; NUM_CLASSES];
	class_samples[SHORT_WIN_CLASS as usize] = GROUPED_WIN_SAMPLES;
	class_samples[LONG_STOPPED_CLASS as usize..=SHORT_STOPPED_CLASS as usize].copy_from_slice(&NO_TRADE_CLASS_SAMPLES);
	class_samples[LONG_WIN_CLASS as usize] = GROUPED_WIN_SAMPLES;
	let mut features = Vec::new();
	let mut targets = Vec::new();
	let mut labels = Vec::new();
	for (class, &samples) in class_samples.iter().enumerate() {
		let outcome = if class == SHORT_WIN_CLASS as usize {
			SHORT_WIN_GROUP_INDEX
		} else if class == LONG_WIN_CLASS as usize {
			LONG_WIN_GROUP_INDEX
		} else {
			NO_TRADE_GROUP_INDEX
		};
		for _ in 0..samples {
			for feature in 0..NUM_CLASSES {
				features.push(if feature == outcome { 1.0f32 } else { 0.0f32 });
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

fn trained_grouped_trade_model() -> Result<(BoostedTrees, Tensor, Vec<usize>)> {
	let device = Device::Cpu;
	let (features, targets, labels) = grouped_trade_data(&device)?;
	let mut model = BoostedTrees::new(boosted_config(), device);
	model.set_seed(TEST_SEED);
	model.set_class_groups(TRADE_CLASS_GROUPS);
	model.train(&features, &targets, None, None)?;
	Ok((model, features, labels))
}

fn sampled_predictions(seed: u64, features: &Tensor, targets: &Tensor) -> Result<Vec<Vec<f32>>> {
	let mut config = boosted_config();
	config.n_estimators = SAMPLING_TEST_ITERATIONS;
	config.boosted.l2 = SAMPLING_TEST_L2;
	config.boosted.subsample = TEST_SUBSAMPLE;
	let mut model = BoostedTrees::new(config, Device::Cpu);
	model.set_seed(seed);
	model.train(features, targets, None, None)?;
	Ok(model.predict(features)?.to_vec2::<f32>()?)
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

#[test]
fn grouped_boosted_trees_learn_three_outcomes_and_split_no_trade_by_frequency() -> Result<()> {
	let (model, features, labels) = trained_grouped_trade_model()?;
	let rows = model.predict(&features)?.to_vec2::<f32>()?;
	let no_trade_total = NO_TRADE_CLASS_SAMPLES.iter().sum::<usize>() as f32;

	for (row, &label) in rows.iter().zip(&labels) {
		let no_trade_probability = row[LONG_STOPPED_CLASS as usize..=SHORT_STOPPED_CLASS as usize]
			.iter()
			.sum::<f32>();
		assert!((row.iter().sum::<f32>() - 1.0).abs() < PROBABILITY_TOLERANCE);
		if label == SHORT_WIN_CLASS as usize {
			assert!(row[SHORT_WIN_CLASS as usize] > no_trade_probability);
			assert!(row[SHORT_WIN_CLASS as usize] > row[LONG_WIN_CLASS as usize]);
		} else if label == LONG_WIN_CLASS as usize {
			assert!(row[LONG_WIN_CLASS as usize] > no_trade_probability);
			assert!(row[LONG_WIN_CLASS as usize] > row[SHORT_WIN_CLASS as usize]);
		} else {
			assert!(no_trade_probability > row[SHORT_WIN_CLASS as usize]);
			assert!(no_trade_probability > row[LONG_WIN_CLASS as usize]);
		}
		for (offset, &samples) in NO_TRADE_CLASS_SAMPLES.iter().enumerate() {
			let expected = no_trade_probability * samples as f32 / no_trade_total;
			let class = LONG_STOPPED_CLASS as usize + offset;
			assert!((row[class] - expected).abs() < PROBABILITY_TOLERANCE);
		}
	}
	Ok(())
}

#[test]
fn grouped_boosted_tree_save_load_keeps_groups_and_predictions() -> Result<()> {
	let (model, features, _) = trained_grouped_trade_model()?;
	let before = model.predict(&features)?.to_vec2::<f32>()?;
	let expected_groups: Vec<Vec<usize>> = TRADE_CLASS_GROUPS.iter().map(|group| group.to_vec()).collect();
	let directory = tempdir().expect("temp dir");
	let path = directory.path().join("grouped_boosted").to_string_lossy().to_string();

	model.save_model(&path)?;
	let loaded = BoostedTrees::load_model(&path, Device::Cpu)?;

	assert_eq!(loaded.class_groups(), expected_groups.as_slice());
	assert_eq!(loaded.predict(&features)?.to_vec2::<f32>()?, before);
	Ok(())
}

#[test]
fn grouped_boosted_tree_rejects_a_group_without_training_rows() -> Result<()> {
	let device = Device::Cpu;
	let (features, targets, _) = separable_data(NUM_CLASSES - 1, &device)?;
	let mut model = BoostedTrees::new(boosted_config(), device);
	model.set_class_groups(TRADE_CLASS_GROUPS);

	let error = model.train(&features, &targets, None, None).unwrap_err();
	let expected = format!("no rows for class group {LONG_WIN_GROUP_INDEX}");

	assert!(error.to_string().contains(&expected));
	Ok(())
}

#[test]
fn smartcore_backend_rejects_trade_class_groups() -> Result<()> {
	let device = Device::Cpu;
	let (features, targets, _) = grouped_trade_data(&device)?;
	let mut regressor = XGBoostRegressor::new(forest_config(), device);
	regressor.set_class_groups(TRADE_CLASS_GROUPS);

	let error = regressor.train(&features, &targets, None, None).unwrap_err();

	assert!(error
		.to_string()
		.contains("trade target needs model.xgboost.objective = \"BoostedTrees\""));
	Ok(())
}

#[test]
fn validation_noise_stops_early_and_keeps_the_best_round() -> Result<()> {
	let device = Device::Cpu;
	let (features, targets, _) = separable_data(NUM_CLASSES, &device)?;
	let (validation_features, validation_targets) = noise_validation_data(&device)?;
	let mut config = boosted_config();
	config.boosted.early_stopping_rounds = NOISE_EARLY_STOPPING_ROUNDS;
	let configured_rounds = config.n_estimators;
	let mut model = BoostedTrees::new(config, device);

	model.train(
		&features,
		&targets,
		Some(&validation_features),
		Some(&validation_targets),
	)?;

	assert_eq!(model.kept_rounds(), EXPECTED_NOISE_KEPT_ROUNDS);
	assert!(model.kept_rounds() < configured_rounds);
	Ok(())
}

#[test]
fn row_sampling_is_seeded_and_changes_the_model() -> Result<()> {
	let device = Device::Cpu;
	let (features, targets, _) = separable_data(NUM_CLASSES, &device)?;
	let first = sampled_predictions(TEST_SEED, &features, &targets)?;
	let repeated = sampled_predictions(TEST_SEED, &features, &targets)?;
	let different = sampled_predictions(ALTERNATE_TEST_SEED, &features, &targets)?;

	assert_eq!(first, repeated);
	assert_ne!(first, different);
	Ok(())
}

#[test]
fn old_boosted_model_layout_is_rejected() -> Result<()> {
	let (regressor, _, _) = trained_regressor()?;
	let directory = tempdir().expect("temp dir");
	let path = directory.path().join("old_layout").to_string_lossy().to_string();
	regressor.save_model(&path)?;
	let old_layout = serde_json::to_string(&vec!["old class model"; NUM_CLASSES])
		.expect("old boosted model layout should serialize");
	std::fs::write(format!("{}{}", path, BOOSTED_MODEL_SUFFIX), old_layout)?;

	let error = BoostedTrees::load_model(&path, Device::Cpu)
		.err()
		.expect("old boosted model layout should fail");
	assert!(error.to_string().contains("old model layouts are not supported"));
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
