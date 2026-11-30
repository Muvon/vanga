//! XGBoost integration for hybrid LSTM+XGBoost models
//!
//! This module implements the XGBoost regression component of the hybrid model
//! as described in the paper. It takes LSTM features (z = h_n) and learns
//! the nonlinear mapping ŷ = f(z) = Σ(m=1 to M) f_m(z).
//!
//! The configured objective selects either the SmartCore forest or Forust boosted trees.

use crate::config::model::XGBoostConfig;
use crate::model::boosted_backend::{default_class_groups, BoostedTrees, BOOSTED_META_SUFFIX, BOOSTED_MODEL_SUFFIX};
use crate::model::smartcore_backend::{SmartCoreRegressor, SMARTCORE_META_SUFFIX, SMARTCORE_MODEL_SUFFIX};
use crate::utils::error::{Result, VangaError};

use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub(crate) const TRADE_REQUIRES_BOOSTED_TREES: &str = concat!(
	"The trade target needs model.xgboost.objective = \"BoostedTrees\" because class groups are not supported ",
	"by the SmartCore forest backend"
);

enum TreeModel {
	// Both boxed: the two models differ in size by hundreds of bytes.
	Forest(Box<SmartCoreRegressor>),
	Boosted(Box<BoostedTrees>),
}

fn remove_model_file_if_exists(path: &str, suffix: &str) -> Result<()> {
	let file_path = format!("{}{}", path, suffix);
	match std::fs::remove_file(&file_path) {
		Ok(()) => Ok(()),
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
		Err(error) => Err(VangaError::IoError(format!(
			"Failed to remove stale model file {}: {}",
			file_path, error
		))),
	}
}

/// Hybrid tree regressor selected by the existing XGBoost configuration
pub struct XGBoostRegressor {
	model: TreeModel,
	class_groups: Vec<Vec<usize>>,
}

/// XGBoost model metadata for persistence (backward compatibility)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XGBoostMetadata {
	pub config: XGBoostConfig,
	pub feature_dim: usize,
	pub num_classes: Option<usize>,
	pub feature_importance: Option<HashMap<String, f32>>,
}

impl XGBoostRegressor {
	/// Create a tree regressor selected by objective
	pub fn new(config: XGBoostConfig, device: Device) -> Self {
		let model = if config.objective == "BoostedTrees" {
			log::info!("🔄 Creating XGBoost regressor with boosted trees backend");
			TreeModel::Boosted(Box::new(BoostedTrees::new(config, device)))
		} else {
			log::info!("🔄 Creating XGBoost regressor with SmartCore backend");
			TreeModel::Forest(Box::new(SmartCoreRegressor::new(config, device)))
		};
		Self {
			model,
			class_groups: default_class_groups(),
		}
	}

	/// Train the selected tree model on LSTM features
	///
	/// # Arguments
	/// * `features` - LSTM feature tensor [batch_size, feature_dim]
	/// * `targets` - Target tensor [batch_size, num_classes] or [batch_size, 1]
	/// * `val_features` - Optional validation features for accuracy calculation
	/// * `val_targets` - Optional validation targets for accuracy calculation
	///
	/// # Returns
	/// * `Result<()>` - Success or error
	pub fn train(
		&mut self,
		features: &Tensor,
		targets: &Tensor,
		val_features: Option<&Tensor>,
		val_targets: Option<&Tensor>,
	) -> Result<()> {
		match &mut self.model {
			TreeModel::Forest(model) => {
				if self.class_groups != default_class_groups() {
					return Err(VangaError::ConfigError(TRADE_REQUIRES_BOOSTED_TREES.to_string()));
				}
				model.train(features, targets, val_features, val_targets)
			}
			TreeModel::Boosted(model) => model.train(features, targets, val_features, val_targets),
		}
	}

	/// Make predictions using the trained tree model
	///
	/// # Arguments
	/// * `features` - LSTM feature tensor [batch_size, feature_dim]
	///
	/// # Returns
	/// * `Result<Tensor>` - Predictions tensor [batch_size, output_dim]
	pub fn predict(&self, features: &Tensor) -> Result<Tensor> {
		match &self.model {
			TreeModel::Forest(model) => model.predict(features),
			TreeModel::Boosted(model) => model.predict(features),
		}
	}

	/// Check if model is trained
	pub fn is_trained(&self) -> bool {
		match &self.model {
			TreeModel::Forest(model) => model.is_trained(),
			TreeModel::Boosted(model) => model.is_trained(),
		}
	}

	/// Get feature importance scores
	pub fn get_feature_importance(&self) -> Option<&HashMap<String, f32>> {
		match &self.model {
			TreeModel::Forest(model) => model.get_feature_importance(),
			TreeModel::Boosted(_) => None,
		}
	}

	/// Get XGBoost configuration
	pub fn get_config(&self) -> &XGBoostConfig {
		match &self.model {
			TreeModel::Forest(model) => model.get_config(),
			TreeModel::Boosted(model) => model.get_config(),
		}
	}

	/// Store the LSTM share of the blend chosen on validation data
	pub fn set_lstm_blend_weight(&mut self, weight: f32) {
		match &mut self.model {
			TreeModel::Forest(model) => model.set_lstm_blend_weight(weight),
			TreeModel::Boosted(model) => model.set_lstm_blend_weight(weight),
		}
	}

	/// Store the exponent applied to the forest's vote shares
	pub fn set_forest_vote_power(&mut self, power: f32) {
		match &mut self.model {
			TreeModel::Forest(model) => model.set_forest_vote_power(power),
			TreeModel::Boosted(model) => model.set_forest_vote_power(power),
		}
	}

	pub fn set_seed(&mut self, seed: u64) {
		match &mut self.model {
			TreeModel::Forest(model) => model.set_seed(seed),
			TreeModel::Boosted(model) => model.set_seed(seed),
		}
	}

	pub fn set_class_groups(&mut self, groups: &[&[usize]]) {
		self.class_groups = groups.iter().map(|group| group.to_vec()).collect();
		if let TreeModel::Boosted(model) = &mut self.model {
			model.set_class_groups(groups);
		}
	}

	/// Get access to the SmartCore backend for advanced operations
	pub fn get_backend(&self) -> Option<&SmartCoreRegressor> {
		match &self.model {
			TreeModel::Forest(model) => Some(model.as_ref()),
			TreeModel::Boosted(_) => None,
		}
	}

	/// Extract feature names from trained XGBoost model
	pub fn extract_feature_names(&mut self) -> Result<Vec<String>> {
		let feature_dim = self.get_config().feature_dim;
		let feature_names: Vec<String> = (0..feature_dim).map(|i| format!("lstm_feature_{}", i)).collect();

		log::info!("📊 Generated {} feature names for tree model", feature_names.len());
		Ok(feature_names)
	}

	/// Set feature importance manually (for compatibility)
	pub fn set_feature_importance(&mut self, importance: HashMap<String, f32>) {
		log::info!("📊 Feature importance set manually: {} features", importance.len());
		log::warn!("⚠️ Manual feature importance setting is not supported by tree backends");
	}

	/// Save model to file
	pub fn save_model(&self, path: &str) -> Result<()> {
		match &self.model {
			TreeModel::Forest(model) => {
				model.save_model(path)?;
				remove_model_file_if_exists(path, BOOSTED_META_SUFFIX)?;
				remove_model_file_if_exists(path, BOOSTED_MODEL_SUFFIX)
			}
			TreeModel::Boosted(model) => {
				model.save_model(path)?;
				remove_model_file_if_exists(path, SMARTCORE_META_SUFFIX)?;
				remove_model_file_if_exists(path, SMARTCORE_MODEL_SUFFIX)
			}
		}
	}

	/// Load model from file
	pub fn load_model(path: &str, device: Device) -> Result<Self> {
		let boosted_metadata = format!("{}{}", path, BOOSTED_META_SUFFIX);
		let (model, class_groups) = if std::path::Path::new(&boosted_metadata).exists() {
			let model = BoostedTrees::load_model(path, device)?;
			let class_groups = model.class_groups().to_vec();
			(TreeModel::Boosted(Box::new(model)), class_groups)
		} else {
			(
				TreeModel::Forest(Box::new(SmartCoreRegressor::load_model(path, device)?)),
				default_class_groups(),
			)
		};
		Ok(Self { model, class_groups })
	}

	pub fn model_metadata_exists(path: &str) -> bool {
		std::path::Path::new(&format!("{}{}", path, BOOSTED_META_SUFFIX)).exists()
			|| std::path::Path::new(&format!("{}{}", path, SMARTCORE_META_SUFFIX)).exists()
	}

	pub fn model_files_exist(path: &str) -> bool {
		let boosted = std::path::Path::new(&format!("{}{}", path, BOOSTED_META_SUFFIX)).is_file()
			&& std::path::Path::new(&format!("{}{}", path, BOOSTED_MODEL_SUFFIX)).is_file();
		let forest = std::path::Path::new(&format!("{}{}", path, SMARTCORE_META_SUFFIX)).is_file()
			&& std::path::Path::new(&format!("{}{}", path, SMARTCORE_MODEL_SUFFIX)).is_file();
		boosted || forest
	}

	/// Determine number of classes from target tensor shape
	pub fn determine_num_classes(&self, targets: &Tensor) -> Result<usize> {
		let shape = targets.shape();
		let dims = shape.dims();

		if dims.len() == 1 {
			// 1D targets - regression or binary classification
			Ok(1)
		} else if dims.len() == 2 {
			if dims[1] == 1 {
				// [batch_size, 1] - regression or binary classification
				Ok(1)
			} else {
				// [batch_size, num_classes] - multi-class classification
				Ok(dims[1])
			}
		} else {
			Err(VangaError::model(format!(
				"Invalid target tensor shape: {:?}. Expected 1D or 2D tensor",
				dims
			)))
		}
	}
}

/// Utility functions for XGBoost integration
///
/// Determine appropriate XGBoost objective based on target type
pub fn get_objective_for_target(target_name: &str, num_classes: usize) -> String {
	if target_name.contains("price_level") || target_name.contains("direction") {
		// Classification tasks
		if num_classes == 2 {
			"binary:logistic".to_string()
		} else {
			"multi:softprob".to_string()
		}
	} else if target_name.contains("volatility") {
		// Regression task
		"reg:squarederror".to_string()
	} else {
		// Default to regression
		"reg:squarederror".to_string()
	}
}

/// Determine appropriate evaluation metric based on target type
pub fn get_eval_metric_for_target(target_name: &str, num_classes: usize) -> String {
	if target_name.contains("price_level") || target_name.contains("direction") {
		// Classification tasks
		if num_classes == 2 {
			"logloss".to_string()
		} else {
			"mlogloss".to_string()
		}
	} else if target_name.contains("volatility") {
		// Regression task
		"rmse".to_string()
	} else {
		// Default to regression
		"rmse".to_string()
	}
}
