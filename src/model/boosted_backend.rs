use crate::config::model::{XGBoostConfig, NUM_CLASSES};
use crate::model::smartcore_backend::tensor_to_class_indices;
use crate::utils::error::{Result, VangaError};

use candle_core::{Device, Tensor};
use forust_ml::binning::bin_matrix;
use forust_ml::constraints::ConstraintMap;
use forust_ml::gradientbooster::GrowPolicy;
use forust_ml::sampler::SampleMethod;
use forust_ml::splitter::MissingImputerSplitter;
use forust_ml::tree::Tree;
use forust_ml::Matrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

pub(crate) const BOOSTED_META_SUFFIX: &str = ".boosted.meta";
pub(crate) const BOOSTED_MODEL_SUFFIX: &str = ".boosted.model";
const DEFAULT_BOOSTED_SEED: u64 = 0;
// Forust bins continuous features into 256 buckets by default.
const FORUST_DEFAULT_NBINS: u16 = 256;
// Forust applies no L1 regularization by default.
const FORUST_DEFAULT_L1: f32 = 0.0;
// Forust leaves leaf weights unconstrained by default.
const FORUST_DEFAULT_MAX_DELTA_STEP: f32 = 0.0;
// Forust applies no split-gain penalty by default.
const FORUST_DEFAULT_GAMMA: f32 = 0.0;
// Forust requires unit Hessian weight in a leaf by default.
const FORUST_DEFAULT_MIN_LEAF_WEIGHT: f32 = 1.0;
// Forust considers missing-value splits by default.
const FORUST_DEFAULT_ALLOW_MISSING_SPLITS: bool = true;
const MEMBER_SHARE_SUM_TOLERANCE: f64 = 1e-12;
const MIN_SOFTMAX_GROUPS: usize = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoostedMetadata {
	config: XGBoostConfig,
	feature_dim: usize,
	num_classes: usize,
}

#[derive(Serialize)]
struct BoostedModelDocumentRef<'a> {
	base_scores: &'a [f64],
	trees: &'a [Vec<Tree>],
	class_groups: &'a [Vec<usize>],
	member_shares: &'a [Vec<f64>],
}

#[derive(Deserialize)]
struct BoostedModelDocument {
	base_scores: Vec<f64>,
	trees: Vec<Vec<Tree>>,
	class_groups: Vec<Vec<usize>>,
	member_shares: Vec<Vec<f64>>,
}

struct MatrixData {
	values: Vec<f64>,
	rows: usize,
	cols: usize,
}

pub struct BoostedTrees {
	trees: Vec<Vec<Tree>>,
	base_scores: Vec<f64>,
	class_groups: Vec<Vec<usize>>,
	member_shares: Vec<Vec<f64>>,
	config: XGBoostConfig,
	device: Device,
	feature_dim: usize,
	seed: u64,
}

impl BoostedTrees {
	pub fn new(config: XGBoostConfig, device: Device) -> Self {
		let feature_dim = config.feature_dim;
		Self {
			trees: Vec::new(),
			base_scores: Vec::new(),
			class_groups: default_class_groups(),
			member_shares: Vec::new(),
			config,
			device,
			feature_dim,
			seed: DEFAULT_BOOSTED_SEED,
		}
	}

	pub fn set_seed(&mut self, seed: u64) {
		self.seed = seed;
	}

	pub fn set_class_groups(&mut self, groups: &[&[usize]]) {
		self.class_groups = groups.iter().map(|group| group.to_vec()).collect();
		self.trees.clear();
		self.base_scores.clear();
		self.member_shares.clear();
	}

	pub(crate) fn class_groups(&self) -> &[Vec<usize>] {
		&self.class_groups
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

	pub(crate) fn kept_rounds(&self) -> usize {
		self.trees.len()
	}

	pub fn is_trained(&self) -> bool {
		self.kept_rounds() > 0
	}

	pub fn train(
		&mut self,
		features: &Tensor,
		targets: &Tensor,
		val_features: Option<&Tensor>,
		val_targets: Option<&Tensor>,
	) -> Result<()> {
		self.trees.clear();
		self.base_scores.clear();
		self.member_shares.clear();
		self.config.boosted.validate().map_err(VangaError::config)?;
		let class_to_group = validate_class_groups(&self.class_groups)?;
		let group_count = self.class_groups.len();
		let training = matrix_data(features)?;
		let class_labels = validated_labels(targets, training.rows)?;
		let mut class_counts = [0usize; NUM_CLASSES];
		for &label in &class_labels {
			class_counts[label] += 1;
		}
		let labels = grouped_labels(&class_labels, &class_to_group);
		let mut group_counts = vec![0usize; group_count];
		for &label in &labels {
			group_counts[label] += 1;
		}
		for (group, &count) in group_counts.iter().enumerate() {
			if count == 0 {
				return Err(VangaError::model(format!(
					"Boosted tree training data has no rows for class group {}",
					group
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
				let class_labels = validated_labels(validation_targets, data.rows)?;
				let labels = grouped_labels(&class_labels, &class_to_group);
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
		let training_matrix = Matrix::new(&training.values, training.rows, training.cols);
		let sample_weight = vec![1.0; training.rows];
		let binned = bin_matrix(&training_matrix, &sample_weight, FORUST_DEFAULT_NBINS, f64::NAN)
			.map_err(|error| VangaError::model(format!("Failed to bin boosted tree training data: {}", error)))?;
		let binned_matrix = Matrix::new(&binned.binned_data, training.rows, training.cols);
		let base_scores = class_base_scores(&group_counts, training.rows);
		let mut training_scores = vec![base_scores.clone(); training.rows];
		let mut validation_scores = validation
			.as_ref()
			.map(|(data, _)| vec![base_scores.clone(); data.rows]);
		let validation_matrix = validation
			.as_ref()
			.map(|(data, _)| Matrix::new(&data.values, data.rows, data.cols));
		let splitter = MissingImputerSplitter::new(
			FORUST_DEFAULT_L1,
			self.config.boosted.l2,
			FORUST_DEFAULT_MAX_DELTA_STEP,
			FORUST_DEFAULT_GAMMA,
			FORUST_DEFAULT_MIN_LEAF_WEIGHT,
			self.config.boosted.learning_rate,
			FORUST_DEFAULT_ALLOW_MISSING_SPLITS,
			ConstraintMap::new(),
		);
		let mut rng = StdRng::seed_from_u64(self.seed);
		let mut rounds = Vec::with_capacity(self.config.n_estimators);
		let mut best_round = None;
		let mut best_validation_loss = f64::INFINITY;
		let mut rounds_without_improvement = 0usize;
		let lightgbm_multiclass_factor = group_count as f64 / (group_count as f64 - 1.0);

		for round in 0..self.config.n_estimators {
			let probabilities = softmax_scores(&training_scores)?;
			let (row_index, sample_method) = sample_rows(training.rows, self.config.boosted.subsample, &mut rng)?;
			let mut round_trees = Vec::with_capacity(group_count);
			for class in 0..group_count {
				let mut grad = Vec::with_capacity(training.rows);
				let mut hess = Vec::with_capacity(training.rows);
				for (row, probability) in probabilities.iter().enumerate() {
					let target = if labels[row] == class { 1.0 } else { 0.0 };
					let class_probability = probability[class];
					grad.push((class_probability - target) as f32);
					hess.push((lightgbm_multiclass_factor * class_probability * (1.0 - class_probability)) as f32);
				}
				let column_index = sample_columns(training.cols, self.config.boosted.colsample_bytree, &mut rng)?;
				let mut tree = Tree::new();
				tree.fit(
					&binned_matrix,
					row_index.clone(),
					&column_index,
					&binned.cuts,
					&grad,
					&hess,
					&splitter,
					self.config.boosted.max_leaves,
					self.config.max_depth,
					true,
					&sample_method,
					// Level by level. forust's LossGuide splits the leaf with the largest own gain, not the leaf whose
					// split gains most: each tree then peels one small extreme group and leaves most rows in one leaf.
					&GrowPolicy::DepthWise,
				);
				add_tree_scores(&tree, &training_matrix, class, &mut training_scores, "training")?;
				if let (Some(matrix), Some(scores)) = (&validation_matrix, &mut validation_scores) {
					add_tree_scores(&tree, matrix, class, scores, "validation")?;
				}
				round_trees.push(tree);
			}
			rounds.push(round_trees);

			if let (Some((_, validation_labels)), Some(scores)) = (&validation, &validation_scores) {
				let validation_loss = multiclass_log_loss(scores, validation_labels)?;
				if validation_loss < best_validation_loss {
					best_validation_loss = validation_loss;
					best_round = Some(round);
					rounds_without_improvement = 0;
				} else {
					rounds_without_improvement += 1;
					if rounds_without_improvement >= self.config.boosted.early_stopping_rounds {
						break;
					}
				}
			}
		}

		let rounds_run = rounds.len();
		if validation.is_some() {
			let best_round = best_round
				.ok_or_else(|| VangaError::model("Boosted tree validation did not evaluate any training round"))?;
			rounds.truncate(best_round + 1);
		}
		self.trees = rounds;
		self.base_scores = base_scores;
		self.member_shares = member_shares(&self.class_groups, &class_counts, &group_counts);
		if validation.is_some() {
			log::info!(
				"🌲 Boosted trees: {} rounds kept of {} run, validation log loss {:.4}",
				self.kept_rounds(),
				rounds_run,
				best_validation_loss
			);
		} else {
			log::info!(
				"🌲 Boosted trees: {} rounds kept of {} run",
				self.kept_rounds(),
				rounds_run
			);
		}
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

		let matrix = Matrix::new(&data.values, data.rows, data.cols);
		let mut scores = vec![self.base_scores.clone(); data.rows];
		for round in &self.trees {
			for (class, tree) in round.iter().enumerate() {
				add_tree_scores(tree, &matrix, class, &mut scores, "prediction")?;
			}
		}
		let group_probabilities = softmax_scores(&scores)?;
		let mut probabilities = Vec::with_capacity(data.rows);
		for group_row in group_probabilities {
			let mut row = [0.0; NUM_CLASSES];
			for ((group, shares), group_probability) in self.class_groups.iter().zip(&self.member_shares).zip(group_row)
			{
				for (&class, &share) in group.iter().zip(shares) {
					row[class] = group_probability * share;
				}
			}
			probabilities.push(row);
		}
		let power = f64::from(self.config.forest_vote_power);
		for row in &mut probabilities {
			for probability in row.iter_mut() {
				*probability = probability.powf(power);
			}
			normalize(row)?;
		}
		let probabilities: Vec<f32> = probabilities
			.into_iter()
			.flatten()
			.map(|probability| probability as f32)
			.collect();
		if probabilities.iter().any(|probability| !probability.is_finite()) {
			return Err(VangaError::model("Boosted tree probabilities are not finite"));
		}

		Tensor::from_vec(probabilities, (data.rows, NUM_CLASSES), &self.device)
			.map_err(|error| VangaError::model(format!("Failed to create boosted tree probability tensor: {}", error)))
	}

	pub fn save_model(&self, path: &str) -> Result<()> {
		if !self.is_trained() {
			return Err(VangaError::model("Cannot save untrained boosted tree model"));
		}
		validate_class_groups(&self.class_groups)?;
		validate_member_shares(&self.class_groups, &self.member_shares)?;

		let metadata = BoostedMetadata {
			config: self.config.clone(),
			feature_dim: self.feature_dim,
			num_classes: NUM_CLASSES,
		};
		let metadata_json = serde_json::to_string_pretty(&metadata)
			.map_err(|error| VangaError::model(format!("Failed to serialize boosted tree metadata: {}", error)))?;
		std::fs::write(format!("{}{}", path, BOOSTED_META_SUFFIX), metadata_json)
			.map_err(|error| VangaError::IoError(format!("Failed to write boosted tree metadata: {}", error)))?;

		let model = BoostedModelDocumentRef {
			base_scores: &self.base_scores,
			trees: &self.trees,
			class_groups: &self.class_groups,
			member_shares: &self.member_shares,
		};
		let model_json = serde_json::to_string(&model)
			.map_err(|error| VangaError::model(format!("Failed to serialize boosted tree model: {}", error)))?;
		std::fs::write(format!("{}{}", path, BOOSTED_MODEL_SUFFIX), model_json)
			.map_err(|error| VangaError::IoError(format!("Failed to write boosted tree model: {}", error)))?;
		Ok(())
	}

	pub fn load_model(path: &str, device: Device) -> Result<Self> {
		let metadata_path = format!("{}{}", path, BOOSTED_META_SUFFIX);
		let metadata_json = std::fs::read_to_string(&metadata_path).map_err(|error| {
			VangaError::IoError(format!("Failed to read metadata from {}: {}", metadata_path, error))
		})?;
		let metadata: BoostedMetadata = serde_json::from_str(&metadata_json)
			.map_err(|error| VangaError::model(format!("Failed to deserialize boosted tree metadata: {}", error)))?;
		if metadata.num_classes != NUM_CLASSES {
			return Err(VangaError::model(format!(
				"Boosted tree metadata has {} classes, expected {}",
				metadata.num_classes, NUM_CLASSES
			)));
		}

		let model_path = format!("{}{}", path, BOOSTED_MODEL_SUFFIX);
		let model_json = std::fs::read_to_string(&model_path)
			.map_err(|error| VangaError::IoError(format!("Failed to read model from {}: {}", model_path, error)))?;
		let model: BoostedModelDocument = serde_json::from_str(&model_json).map_err(|error| {
			VangaError::model(format!(
				"Failed to deserialize boosted tree model; old model layouts are not supported: {}",
				error
			))
		})?;
		validate_class_groups(&model.class_groups)?;
		validate_member_shares(&model.class_groups, &model.member_shares)?;
		let group_count = model.class_groups.len();
		if model.trees.is_empty() {
			return Err(VangaError::model("Boosted tree model contains no training rounds"));
		}
		for (round, trees) in model.trees.iter().enumerate() {
			if trees.len() != group_count {
				return Err(VangaError::model(format!(
					"Boosted tree model round {} has {} class groups, expected {}",
					round,
					trees.len(),
					group_count
				)));
			}
		}
		if model.base_scores.len() != group_count {
			return Err(VangaError::model(format!(
				"Boosted tree model has {} base scores for {} class groups",
				model.base_scores.len(),
				group_count
			)));
		}
		if model.base_scores.iter().any(|score| !score.is_finite()) {
			return Err(VangaError::model("Boosted tree model base scores are not finite"));
		}

		Ok(Self {
			trees: model.trees,
			base_scores: model.base_scores,
			class_groups: model.class_groups,
			member_shares: model.member_shares,
			config: metadata.config,
			device,
			feature_dim: metadata.feature_dim,
			seed: DEFAULT_BOOSTED_SEED,
		})
	}
}

pub(crate) fn default_class_groups() -> Vec<Vec<usize>> {
	(0..NUM_CLASSES).map(|class| vec![class]).collect()
}

fn validate_class_groups(groups: &[Vec<usize>]) -> Result<Vec<usize>> {
	if groups.len() < MIN_SOFTMAX_GROUPS {
		return Err(VangaError::model(
			"Boosted tree class groups must contain at least two groups",
		));
	}
	let mut class_to_group = vec![usize::MAX; NUM_CLASSES];
	for (group_index, group) in groups.iter().enumerate() {
		if group.is_empty() {
			return Err(VangaError::model(format!(
				"Boosted tree class group {} is empty",
				group_index
			)));
		}
		for &class in group {
			if class >= NUM_CLASSES {
				return Err(VangaError::model(format!(
					"Boosted tree class group {} contains class {}, outside 0..{}",
					group_index, class, NUM_CLASSES
				)));
			}
			if class_to_group[class] != usize::MAX {
				return Err(VangaError::model(format!(
					"Boosted tree class {} appears in more than one group",
					class
				)));
			}
			class_to_group[class] = group_index;
		}
	}
	if let Some(class) = class_to_group.iter().position(|group| *group == usize::MAX) {
		return Err(VangaError::model(format!(
			"Boosted tree class {} is missing from the class groups",
			class
		)));
	}
	Ok(class_to_group)
}

fn grouped_labels(class_labels: &[usize], class_to_group: &[usize]) -> Vec<usize> {
	class_labels.iter().map(|label| class_to_group[*label]).collect()
}

fn member_shares(groups: &[Vec<usize>], class_counts: &[usize; NUM_CLASSES], group_counts: &[usize]) -> Vec<Vec<f64>> {
	groups
		.iter()
		.zip(group_counts)
		.map(|(group, &group_count)| {
			group
				.iter()
				.map(|&class| class_counts[class] as f64 / group_count as f64)
				.collect()
		})
		.collect()
}

fn validate_member_shares(groups: &[Vec<usize>], member_shares: &[Vec<f64>]) -> Result<()> {
	if member_shares.len() != groups.len() {
		return Err(VangaError::model(format!(
			"Boosted tree model has member shares for {} groups, expected {}",
			member_shares.len(),
			groups.len()
		)));
	}
	for (group_index, (group, shares)) in groups.iter().zip(member_shares).enumerate() {
		if shares.len() != group.len() {
			return Err(VangaError::model(format!(
				"Boosted tree class group {} has {} member shares, expected {}",
				group_index,
				shares.len(),
				group.len()
			)));
		}
		if shares.iter().any(|share| !share.is_finite() || *share < 0.0) {
			return Err(VangaError::model(format!(
				"Boosted tree class group {} has invalid member shares",
				group_index
			)));
		}
		let sum: f64 = shares.iter().sum();
		if (sum - 1.0).abs() > MEMBER_SHARE_SUM_TOLERANCE {
			return Err(VangaError::model(format!(
				"Boosted tree class group {} member shares sum to {}, expected 1",
				group_index, sum
			)));
		}
	}
	Ok(())
}

fn class_base_scores(class_counts: &[usize], rows: usize) -> Vec<f64> {
	class_counts
		.iter()
		.map(|&count| (count as f64 / rows as f64).ln())
		.collect()
}

fn sample_rows(rows: usize, subsample: f32, rng: &mut StdRng) -> Result<(Vec<usize>, SampleMethod)> {
	if subsample < 1.0 {
		let row_index: Vec<usize> = (0..rows)
			.filter(|_| rng.random::<f64>() < f64::from(subsample))
			.collect();
		if row_index.is_empty() {
			return Err(VangaError::model(format!(
				"Boosted tree row sample is empty for subsample {}",
				subsample
			)));
		}
		Ok((row_index, SampleMethod::Random))
	} else {
		Ok(((0..rows).collect(), SampleMethod::None))
	}
}

fn sample_columns(cols: usize, colsample_bytree: f64, rng: &mut StdRng) -> Result<Vec<usize>> {
	if colsample_bytree < 1.0 {
		let sampled_columns = (cols as f64 * colsample_bytree).floor() as usize;
		if sampled_columns == 0 {
			return Err(VangaError::model(format!(
				"Boosted tree column sample is empty for {} columns and colsample_bytree {}",
				cols, colsample_bytree
			)));
		}
		let mut column_index: Vec<usize> = (0..cols).collect();
		column_index.shuffle(rng);
		column_index.truncate(sampled_columns);
		column_index.sort_unstable();
		Ok(column_index)
	} else {
		Ok((0..cols).collect())
	}
}

fn add_tree_scores(
	tree: &Tree,
	matrix: &Matrix<f64>,
	class: usize,
	scores: &mut [Vec<f64>],
	dataset: &str,
) -> Result<()> {
	let predictions = tree.predict(matrix, true, &f64::NAN);
	if predictions.len() != scores.len() {
		return Err(VangaError::model(format!(
			"Boosted tree for class {} returned {} {} rows, expected {}",
			class,
			predictions.len(),
			dataset,
			scores.len()
		)));
	}
	for (row, prediction) in predictions.into_iter().enumerate() {
		if !prediction.is_finite() {
			return Err(VangaError::model(format!(
				"Boosted tree for class {} returned a non-finite {} score",
				class, dataset
			)));
		}
		scores[row][class] += prediction;
	}
	Ok(())
}

fn softmax_scores(scores: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
	scores
		.iter()
		.map(|row| {
			if row.iter().any(|score| !score.is_finite()) {
				return Err(VangaError::model("Boosted tree scores are not finite"));
			}
			let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
			let mut probabilities = vec![0.0; row.len()];
			for (probability, &score) in probabilities.iter_mut().zip(row) {
				*probability = (score - maximum).exp();
			}
			normalize(&mut probabilities)?;
			Ok(probabilities)
		})
		.collect()
}

fn multiclass_log_loss(scores: &[Vec<f64>], labels: &[usize]) -> Result<f64> {
	let probabilities = softmax_scores(scores)?;
	let mut loss = 0.0;
	for (row, (&label, probabilities)) in labels.iter().zip(&probabilities).enumerate() {
		let row_loss = -probabilities[label].ln();
		if !row_loss.is_finite() {
			return Err(VangaError::model(format!(
				"Boosted tree validation log loss is not finite at row {}",
				row
			)));
		}
		loss += row_loss;
	}
	Ok(loss / labels.len() as f64)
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
		.map_err(|error| VangaError::model(format!("Failed to convert feature tensor: {}", error)))?;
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
