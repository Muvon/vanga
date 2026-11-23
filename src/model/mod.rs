pub mod attention;
pub mod attention_loss;
#[cfg(test)]
pub mod attention_loss_test;
pub mod attention_moh;
#[cfg(test)]
pub mod attention_moh_test;
pub mod attention_moh_wrapper;
#[cfg(test)]
pub mod attention_moh_wrapper_test;
#[cfg(test)]
pub mod attention_test;
pub mod bias_correction;
#[cfg(test)]
pub mod bias_correction_integration_test;
pub mod calibration;

pub mod boosted_backend;

pub mod lstm;
pub mod lstm_simple;
pub mod multi_target;
pub mod ordinal_smartcore;
pub mod smartcore_backend;
pub mod tft;
pub mod xgboost;

#[cfg(test)]
pub mod smartcore_test;

#[cfg(test)]
pub mod smartcore_backend_test;

#[cfg(test)]
pub mod blend_weight_test;

#[cfg(test)]
pub mod boosted_backend_test;

pub use attention::{AttentionFactory, AttentionModule, MultiHeadAttention};
pub use attention_loss::{AttentionLossConfig, AttentionLossFactory, AttentionWeightedLoss};
pub use attention_moh::MixtureOfHeadAttention;
pub use attention_moh_wrapper::{EnhancedAttentionFactory, MoHAttentionWrapper, MoHMetrics, MoHTrainingLoss};
pub use bias_correction::{BiasCorrection, LinearBiasCorrector};
pub use calibration::{
	AdaptiveLabelSmoothing, AdaptiveMixup, AdaptiveTemperatureScaling, EnsembleCalibrator, ReliabilityDiagram,
};
pub use lstm::{LSTMConfig, LSTMModel}; // Use new modular LSTM
pub use lstm_simple::*; // Backward compatibility
pub use multi_target::MultiTargetLSTMModel;
pub use smartcore_backend::{SmartCoreMetadata, SmartCoreRegressor};
pub use tft::{
	QuantileMultiTargetModel, QuantileOutputConfig, QuantileRegressionHead, VariableSelectionAttention,
	VariableSelectionConfig, VariableSelectionNetwork,
};
pub use xgboost::{get_eval_metric_for_target, get_objective_for_target, XGBoostMetadata, XGBoostRegressor};
