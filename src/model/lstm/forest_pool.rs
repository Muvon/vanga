use ndarray::Array2;

/// Whether a forest pool extends balanced own rows or replaces them with every labelled row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForestPoolKind {
	/// Other symbols' class-balanced rows. The trees train on the own symbol's balanced rows followed by these.
	OtherSymbolsBalanced,
	/// Every labelled row of every symbol, the own symbol first (the trade target). The trees train on these rows
	/// alone; the counts say how many leading training and validation rows are the own symbol's.
	EveryRow {
		own_training_rows: usize,
		own_validation_rows: usize,
	},
}

/// Last-step tree inputs and own-label targets for one head.
#[derive(Debug, Clone)]
pub struct ForestPool {
	pub inputs: Array2<f64>,
	pub targets: Array2<f64>,
	pub validation_inputs: Array2<f64>,
	pub validation_targets: Array2<f64>,
	/// Unix time of the last input bar for each row.
	pub anchor_times: Vec<i64>,
	pub kind: ForestPoolKind,
}

/// Own balanced-row anchors plus an optional pool that either adds other balanced symbols or replaces the
/// tree data with every labelled row.
#[derive(Debug, Clone)]
pub struct ForestInputs {
	pub own_anchor_times: Vec<i64>,
	pub pool: Option<ForestPool>,
}
