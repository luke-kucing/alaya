//! Minimal rmcp stdio server for the port (#399): one `recall` tool that returns ~2 KB of text, so a client
//! harness can time process start → `initialize` response and the per-call stdio round trip.
//!
//!     mcp   # speaks MCP on stdin/stdout; see mcp_client.py
use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars, tool, tool_handler, tool_router,
};

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct Recall {
    pub query: String,
}

#[derive(Debug, Clone)]
pub struct Memory {
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl Memory {
    #[tool(description = "Recall memory for a query")]
    fn recall(&self, Parameters(Recall { query }): Parameters<Recall>) -> String {
        format!("{query}\n{}", "lorem ipsum dolor sit amet ".repeat(80))
    }
}

#[tool_handler]
impl ServerHandler for Memory {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let s = Memory { tool_router: Memory::tool_router() }.serve(rmcp::transport::stdio()).await?;
    s.waiting().await?;
    Ok(())
}
