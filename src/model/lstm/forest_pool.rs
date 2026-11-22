use ndarray::Array2;

/// Last input step of other symbols' training sequences and their own-label targets for one head.
#[derive(Debug, Clone)]
pub struct ForestPool {
	pub inputs: Array2<f64>,
	pub targets: Array2<f64>,
	/// Unix time of the last input bar for each row.
	pub anchor_times: Vec<i64>,
}

/// What one model's forest trains on besides its own rows: the unix time of the last input bar of every own
/// row, in row order, and the other symbols' rows when pooling is on.
#[derive(Debug, Clone)]
pub struct ForestInputs {
	pub own_anchor_times: Vec<i64>,
	pub pool: Option<ForestPool>,
}
