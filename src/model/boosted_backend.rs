use crate::config::model::{XGBoostConfig, NUM_CLASSES};
use crate::model::smartcore_backend::tensor_to_class_indices;
use crate::utils::error::{Result, VangaError};

use candle_core::{Device, Tensor};
use forust_ml::metric::Metric;
use forust_ml::objective::ObjectiveType;
use forust_ml::{GradientBooster, Matrix};
use serde::{Deserialize, Serialize};

pub(crate) const BOOSTED_META_SUFFIX: &str = ".boosted.meta";
pub(crate) const BOOSTED_MODEL_SUFFIX: &str = ".boosted.model";
const DEFAULT_BOOSTED_SEED: u64 = 0;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoostedMetadata {
	config: XGBoostConfig,
	feature_dim: usize,
	num_classes: usize,
}

struct MatrixData {
	values: Vec<f64>,
	rows: usize,
	cols: usize,
}

pub struct BoostedTrees {
	boosters: Vec<GradientBooster>,
	config: XGBoostConfig,
	device: Device,
	feature_dim: usize,
	seed: u64,
}

impl BoostedTrees {
	pub fn new(config: XGBoostConfig, device: Device) -> Self {
		let feature_dim = config.feature_dim;
		Self {
			boosters: Vec::new(),
			config,
			device,
			feature_dim,
			seed: DEFAULT_BOOSTED_SEED,
		}
	}

	pub fn set_seed(&mut self, seed: u64) {
		self.seed = seed;
	}

	pub fn set_lstm_blend_weight(&mut self, weight: f32) {
		self.config.lstm_blend_weight = weight;
	}

	pub fn set_forest_vote_power(&mut self, power: f32) {
		self.config.forest_vote_power = power;
	}

	pub fn get_config(&self) -> &XGBoostConfig {
		&self.config
	}

	pub fn is_trained(&self) -> bool {
		self.boosters.len() == NUM_CLASSES
	}

	pub fn train(
		&mut self,
		features: &Tensor,
		targets: &Tensor,
		val_features: Option<&Tensor>,
		val_targets: Option<&Tensor>,
	) -> Result<()> {
		self.boosters.clear();
		self.config.boosted.validate().map_err(VangaError::config)?;
		let training = matrix_data(features)?;
		let labels = validated_labels(targets, training.rows)?;
		for class in 0..NUM_CLASSES {
			if !labels.contains(&class) {
				return Err(VangaError::model(format!(
					"Boosted tree training data has no rows for class {}",
					class
				)));
			}
		}

		let validation = match (val_features, val_targets) {
			(Some(validation_features), Some(validation_targets)) => {
				let data = matrix_data(validation_features)?;
				if data.cols != training.cols {
					return Err(VangaError::model(format!(
						"Boosted tree validation feature dimension mismatch: expected {}, got {}",
						training.cols, data.cols
					)));
				}
				let labels = validated_labels(validation_targets, data.rows)?;
				Some((data, labels))
			}
			(None, None) => None,
			_ => {
				return Err(VangaError::model(
					"Boosted tree validation features and targets must be provided together",
				))
			}
		};

		self.feature_dim = training.cols;
		self.config.feature_dim = training.cols;
		let mut boosters = Vec::with_capacity(NUM_CLASSES);
		let validation_weights = validation
			.as_ref()
			.map_or_else(Vec::new, |(data, _)| vec![1.0; data.rows]);

		for class in 0..NUM_CLASSES {
			let binary_labels: Vec<f64> = labels
				.iter()
				.map(|&label| if label == class { 1.0 } else { 0.0 })
				.collect();
			let validation_labels: Option<Vec<f64>> = validation.as_ref().map(|(_, labels)| {
				labels
					.iter()
					.map(|&label| if label == class { 1.0 } else { 0.0 })
					.collect()
			});
			let evaluation_data = match (&validation, &validation_labels) {
				(Some((data, _)), Some(labels)) => Some(vec![(
					Matrix::new(&data.values, data.rows, data.cols),
					labels.as_slice(),
					validation_weights.as_slice(),
				)]),
				_ => None,
			};

			let has_evaluation_data = evaluation_data.is_some();
			let mut booster = GradientBooster::default()
				.set_objective_type(ObjectiveType::LogLoss)
				.set_iterations(self.config.n_estimators)
				.set_learning_rate(self.config.boosted.learning_rate)
				.set_max_leaves(self.config.boosted.max_leaves)
				.set_max_depth(self.config.max_depth)
				.set_l2(self.config.boosted.l2)
				.set_subsample(self.config.boosted.subsample)
				.set_colsample_bytree(self.config.boosted.colsample_bytree)
				.set_seed(self.seed)
				.set_parallel(true)
				.set_evaluation_metric(has_evaluation_data.then_some(Metric::LogLoss))
				.set_early_stopping_rounds(has_evaluation_data.then_some(self.config.boosted.early_stopping_rounds));
			let training_matrix = Matrix::new(&training.values, training.rows, training.cols);
			booster
				.fit_unweighted(&training_matrix, &binary_labels, evaluation_data)
				.map_err(|e| VangaError::model(format!("Failed to train boosted tree for class {}: {}", class, e)))?;
			boosters.push(booster);
		}

		self.boosters = boosters;
		Ok(())
	}

	pub fn predict(&self, features: &Tensor) -> Result<Tensor> {
		if !self.is_trained() {
			return Err(VangaError::model(
				"No trained boosted tree model available for prediction",
			));
		}

		let data = matrix_data(features)?;
		if data.cols != self.feature_dim {
			return Err(VangaError::model(format!(
				"Boosted tree feature dimension mismatch: expected {}, got {}",
				self.feature_dim, data.cols
			)));
		}

		let mut probabilities = vec![0.0f64; data.rows * NUM_CLASSES];
		for (class, booster) in self.boosters.iter().enumerate() {
			let matrix = Matrix::new(&data.values, data.rows, data.cols);
			let scores = booster.predict(&matrix, true);
			if scores.len() != data.rows {
				return Err(VangaError::model(format!(
					"Boosted tree for class {} returned {} rows, expected {}",
					class,
					scores.len(),
					data.rows
				)));
			}
			for (row, score) in scores.into_iter().enumerate() {
				if !score.is_finite() {
					return Err(VangaError::model(format!(
						"Boosted tree for class {} returned a non-finite score",
						class
					)));
				}
				probabilities[row * NUM_CLASSES + class] = logistic(score);
			}
		}

		let power = f64::from(self.config.forest_vote_power);
		for row in probabilities.chunks_mut(NUM_CLASSES) {
			normalize(row)?;
			for probability in row.iter_mut() {
				*probability = probability.powf(power);
			}
			normalize(row)?;
		}
		let probabilities: Vec<f32> = probabilities
			.into_iter()
			.map(|probability| probability as f32)
			.collect();
		if probabilities.iter().any(|probability| !probability.is_finite()) {
			return Err(VangaError::model("Boosted tree probabilities are not finite"));
		}

		Tensor::from_vec(probabilities, (data.rows, NUM_CLASSES), &self.device)
			.map_err(|e| VangaError::model(format!("Failed to create boosted tree probability tensor: {}", e)))
	}

	pub fn save_model(&self, path: &str) -> Result<()> {
		if !self.is_trained() {
			return Err(VangaError::model("Cannot save untrained boosted tree model"));
		}

		let metadata = BoostedMetadata {
			config: self.config.clone(),
			feature_dim: self.feature_dim,
			num_classes: NUM_CLASSES,
		};
		let metadata_json = serde_json::to_string_pretty(&metadata)
			.map_err(|e| VangaError::model(format!("Failed to serialize boosted tree metadata: {}", e)))?;
		std::fs::write(format!("{}{}", path, BOOSTED_META_SUFFIX), metadata_json)
			.map_err(|e| VangaError::IoError(format!("Failed to write boosted tree metadata: {}", e)))?;

		let model_dumps: Vec<String> = self
			.boosters
			.iter()
			.enumerate()
			.map(|(class, booster)| {
				booster.json_dump().map_err(|e| {
					VangaError::model(format!("Failed to serialize boosted tree for class {}: {}", class, e))
				})
			})
			.collect::<Result<_>>()?;
		let model_json = serde_json::to_string(&model_dumps)
			.map_err(|e| VangaError::model(format!("Failed to serialize boosted tree models: {}", e)))?;
		std::fs::write(format!("{}{}", path, BOOSTED_MODEL_SUFFIX), model_json)
			.map_err(|e| VangaError::IoError(format!("Failed to write boosted tree models: {}", e)))?;
		Ok(())
	}

	pub fn load_model(path: &str, device: Device) -> Result<Self> {
		let metadata_path = format!("{}{}", path, BOOSTED_META_SUFFIX);
		let metadata_json = std::fs::read_to_string(&metadata_path)
			.map_err(|e| VangaError::IoError(format!("Failed to read metadata from {}: {}", metadata_path, e)))?;
		let metadata: BoostedMetadata = serde_json::from_str(&metadata_json)
			.map_err(|e| VangaError::model(format!("Failed to deserialize boosted tree metadata: {}", e)))?;
		if metadata.num_classes != NUM_CLASSES {
			return Err(VangaError::model(format!(
				"Boosted tree metadata has {} classes, expected {}",
				metadata.num_classes, NUM_CLASSES
			)));
		}

		let model_path = format!("{}{}", path, BOOSTED_MODEL_SUFFIX);
		let model_json = std::fs::read_to_string(&model_path)
			.map_err(|e| VangaError::IoError(format!("Failed to read model from {}: {}", model_path, e)))?;
		let model_dumps: Vec<String> = serde_json::from_str(&model_json)
			.map_err(|e| VangaError::model(format!("Failed to deserialize boosted tree models: {}", e)))?;
		if model_dumps.len() != NUM_CLASSES {
			return Err(VangaError::model(format!(
				"Boosted tree model file has {} classes, expected {}",
				model_dumps.len(),
				NUM_CLASSES
			)));
		}
		let boosters = model_dumps
			.iter()
			.enumerate()
			.map(|(class, model)| {
				GradientBooster::from_json(model).map_err(|e| {
					VangaError::model(format!("Failed to deserialize boosted tree for class {}: {}", class, e))
				})
			})
			.collect::<Result<_>>()?;

		Ok(Self {
			boosters,
			config: metadata.config,
			device,
			feature_dim: metadata.feature_dim,
			seed: DEFAULT_BOOSTED_SEED,
		})
	}
}

fn matrix_data(tensor: &Tensor) -> Result<MatrixData> {
	let shape = tensor.shape().dims();
	if shape.len() != 2 {
		return Err(VangaError::model(format!("Expected 2D tensor, got shape: {:?}", shape)));
	}
	let rows = shape[0];
	let cols = shape[1];
	if rows == 0 {
		return Err(VangaError::model("No feature rows provided"));
	}
	if cols == 0 {
		return Err(VangaError::model("No features provided"));
	}
	let row_major = tensor
		.to_vec2::<f32>()
		.map_err(|e| VangaError::model(format!("Failed to convert feature tensor: {}", e)))?;
	let mut values = Vec::with_capacity(rows * cols);
	for col in 0..cols {
		for row in &row_major {
			values.push(f64::from(row[col]));
		}
	}
	Ok(MatrixData { values, rows, cols })
}

fn validated_labels(targets: &Tensor, expected_rows: usize) -> Result<Vec<usize>> {
	let labels = tensor_to_class_indices(targets)?;
	if labels.len() != expected_rows {
		return Err(VangaError::model(format!(
			"Feature and target sample count mismatch: {} vs {}",
			expected_rows,
			labels.len()
		)));
	}
	labels
		.iter()
		.map(|&label| {
			if !label.is_finite() || label.fract() != 0.0 || label < 0.0 || label >= NUM_CLASSES as f32 {
				return Err(VangaError::model(format!(
					"Class label {} is outside 0..{}",
					label, NUM_CLASSES
				)));
			}
			Ok(label as usize)
		})
		.collect()
}

fn logistic(score: f64) -> f64 {
	if score >= 0.0 {
		1.0 / (1.0 + (-score).exp())
	} else {
		let exponent = score.exp();
		exponent / (1.0 + exponent)
	}
}

fn normalize(values: &mut [f64]) -> Result<()> {
	let sum: f64 = values.iter().sum();
	if !sum.is_finite() || sum <= 0.0 {
		return Err(VangaError::model("Boosted tree probability row cannot be normalized"));
	}
	for value in values {
		*value /= sum;
	}
	Ok(())
}
