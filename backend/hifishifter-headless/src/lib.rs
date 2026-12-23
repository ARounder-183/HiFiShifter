//! Headless HiFiShifter runtime and the `hifs` CLI.

pub mod backend;
pub mod batch;
pub mod batch_from_dir;
pub mod cli_completion;
pub mod cli_paths;
pub mod cli_log;
pub mod cli_progress;
pub mod cli_i18n;
pub mod config;
pub mod describe;
pub mod envelope;
pub mod expression;
pub mod models;
pub mod process;
pub mod recipe_templates;
pub mod request;
pub mod session;
pub mod toolcall;
pub mod validate;

pub use config::HeadlessConfig;
pub use session::HeadlessSession;
