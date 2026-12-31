//! stdio MCP bridge bundled inside the VST3/CLAP plug-in resources.
//!
//! It resolves the active plug-in Hub lease and forwards stdio MCP traffic to
//! its Streamable HTTP endpoint. No GUI, kernel, or standalone App install is
//! required.

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let registry = hifishifter_plugin_core::local_data::local_data_dir()
        .map(|root| root.join("mcp").join("instances"));
    if let Err(error) = hifishifter_mcp::bridge::run_stdio_cli(&args, registry.as_deref()) {
        eprintln!("hfs-mcp-bridge: {error}");
        std::process::exit(1);
    }
}
