//! Versioned, machine-readable agent-facing protocol contracts.
//!
//! These types are the single source for the optional fields that make a
//! headless failure actionable and a preflight verdict unambiguous. They are
//! deliberately transport-agnostic so the App MCP server and the `hifs` CLI
//! serialize the same shapes.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::Operation;

/// Version of the agent protocol contract carried by `hifs describe`.
pub const AGENT_CONTRACT_VERSION: &str = "hifs-agent-contract/1";
/// Name of the embedded general-purpose agent protocol guide topic.
pub const AGENT_GUIDE_TOPIC: &str = "agent";
/// Command that prints the embedded agent protocol guide.
pub const AGENT_GUIDE_COMMAND: &str = "hifs guide agent";
/// Mode marker used by every semantic preflight report.
pub const SEMANTIC_PREFLIGHT_MODE: &str = "semantic_preflight";

/// Where an agent can read the stable operating loop before acting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentGuideRef {
    pub topic: String,
    pub command: String,
}

/// Names of the fields in a failure details object that carry machine-readable
/// remediation data. Field names are part of the contract, never translated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentFailureContract {
    pub reason_field: String,
    pub remedies_field: String,
}

/// Names of the fields in a semantic preflight report that carry the
/// execution decision. Field names are part of the contract, never translated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentPreflightContract {
    pub verdict_field: String,
    pub action_field: String,
    pub unverified_field: String,
}

/// Top-level `agent_contract` object returned by `hifs describe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentContract {
    pub contract_version: String,
    pub guide: AgentGuideRef,
    /// Ordered, task-neutral loop stages. The entries are names, not commands.
    pub workflow: Vec<String>,
    pub failure: AgentFailureContract,
    /// Where to read the semantic preflight verdict and the action it implies.
    pub preflight: AgentPreflightContract,
}

impl Default for AgentContract {
    fn default() -> Self {
        Self {
            contract_version: AGENT_CONTRACT_VERSION.to_string(),
            guide: AgentGuideRef {
                topic: AGENT_GUIDE_TOPIC.to_string(),
                command: AGENT_GUIDE_COMMAND.to_string(),
            },
            workflow: vec![
                "describe".to_string(),
                "capabilities".to_string(),
                "query".to_string(),
                "dry_run".to_string(),
                "execute".to_string(),
                "verify".to_string(),
            ],
            failure: AgentFailureContract {
                reason_field: "details.reason".to_string(),
                remedies_field: "details.remedies".to_string(),
            },
            preflight: AgentPreflightContract {
                verdict_field: "result.preflight.verdict".to_string(),
                action_field: "result.preflight.action".to_string(),
                unverified_field: "result.preflight.unverified_steps".to_string(),
            },
        }
    }
}

impl AgentContract {
    /// Current contract value for `hifs describe` and contract tests.
    pub fn current() -> Self {
        Self::default()
    }
}

/// One read-only navigation hint shown beside an operation detail.
///
/// Hints answer "where should I look?" only. They never encode a separate
/// precondition table: the validator and dry-run remain the source of truth.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectHint {
    /// Shared MCP tool name, for example `hfs_get_edit_capabilities`.
    pub tool: String,
    /// Equivalent `hifs` command with placeholders for runtime values.
    pub cli: String,
    /// When the agent should use this read-only query.
    pub when: String,
}

/// Shape of an executable remediation item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RemedyKind {
    /// Insert `operations` immediately before the original operation index.
    InsertOperationsBefore,
    /// Replace an argument named by the remedy and retry.
    FixArgument,
    /// Retry the same request after refreshing state.
    Retry,
    /// Ask the user to decide; no automatic change is implied.
    AskUser,
}

impl RemedyKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InsertOperationsBefore => "insert_operations_before",
            Self::FixArgument => "fix_argument",
            Self::Retry => "retry",
            Self::AskUser => "ask_user",
        }
    }
}

/// A concrete, directly usable repair suggestion returned in `details.remedies[]`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Remedy {
    /// Stable, testable identifier such as `param.compose_disabled.enable-compose`.
    pub id: String,
    pub kind: RemedyKind,
    /// Zero-based index in the original request's `operations[]` for
    /// `insert_operations_before`. Other kinds omit this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_index: Option<usize>,
    /// Human-readable summary; machine branches must use `kind` and `operations`.
    pub summary: String,
    /// Concrete operation JSON ready to be merged into the original request.
    #[serde(default)]
    pub operations: Vec<Operation>,
    /// For `fix_argument`: JSON-pointer-like location of the argument to change
    /// (for example `arguments.operations[0].track_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub argument_path: Option<String>,
    /// For `fix_argument`: the concrete replacement value, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_value: Option<serde_json::Value>,
    /// True when adopting the remedy changes permissions, overwrites data or
    /// otherwise needs an explicit human decision before it is applied.
    #[serde(default)]
    pub requires_user_confirmation: bool,
}

impl Remedy {
    /// A pure in-band operation insertion; the caller supplies the index.
    pub fn insert_operations_before(
        id: impl Into<String>,
        summary: impl Into<String>,
        operations: Vec<Operation>,
    ) -> Self {
        Self {
            id: id.into(),
            kind: RemedyKind::InsertOperationsBefore,
            operation_index: None,
            summary: summary.into(),
            operations,
            argument_path: None,
            suggested_value: None,
            requires_user_confirmation: false,
        }
    }

    /// A non-executable suggestion for a failure that needs a user decision.
    pub fn ask_user(id: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: RemedyKind::AskUser,
            operation_index: None,
            summary: summary.into(),
            operations: Vec::new(),
            argument_path: None,
            suggested_value: None,
            requires_user_confirmation: true,
        }
    }

    /// A concrete argument replacement at `argument_path`.
    pub fn fix_argument(
        id: impl Into<String>,
        summary: impl Into<String>,
        argument_path: impl Into<String>,
        suggested_value: Option<serde_json::Value>,
    ) -> Self {
        Self {
            id: id.into(),
            kind: RemedyKind::FixArgument,
            operation_index: None,
            summary: summary.into(),
            operations: Vec::new(),
            argument_path: Some(argument_path.into()),
            suggested_value,
            requires_user_confirmation: false,
        }
    }

    /// Return the same remedy with its original-request insertion index filled in.
    pub fn at_operation_index(mut self, index: usize) -> Self {
        if self.kind == RemedyKind::InsertOperationsBefore {
            self.operation_index = Some(index);
        }
        self
    }
}

/// Three-valued outcome of a semantic preflight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreflightVerdict {
    /// Every step was checked against the same planning path as execution.
    Passed,
    /// At least one step is known to be blocked by the current state or request.
    Blocked,
    /// At least one step could not be verified; this is not a pass.
    Incomplete,
}

impl PreflightVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Blocked => "blocked",
            Self::Incomplete => "incomplete",
        }
    }
}

/// What the caller should do next after reading a semantic preflight.
///
/// `verdict` answers "how completely was this proven"; `action` answers
/// "what may I do now". Only `action` is an execution decision: an
/// `incomplete` preflight may still be submitted, but every unverified step
/// must be checked after execution before success is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreflightAction {
    /// `verdict: passed` — submit directly.
    Execute,
    /// `verdict: incomplete` — submit, then verify every `unverified_steps` entry.
    ExecuteAndVerify,
    /// `verdict: blocked` — do not submit; fix the errors and preflight again.
    FixFirst,
}

impl PreflightAction {
    /// The single source of truth for the verdict → action mapping.
    pub const fn from_verdict(verdict: PreflightVerdict) -> Self {
        match verdict {
            PreflightVerdict::Passed => Self::Execute,
            PreflightVerdict::Incomplete => Self::ExecuteAndVerify,
            PreflightVerdict::Blocked => Self::FixFirst,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Execute => "execute",
            Self::ExecuteAndVerify => "execute_and_verify",
            Self::FixFirst => "fix_first",
        }
    }
}

/// One step that semantic preflight could not prove.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnverifiedStep {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<usize>,
    /// Manifest `id` of the batch job this step belongs to. Present only in batch preflight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    pub step: usize,
    /// Stable reason such as `render_not_simulated` or `unknown_variable`.
    pub reason: String,
}

/// Shared shape of `hifs edit --dry-run` success and `hifs batch --check` results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreflightReport {
    pub mode: String,
    pub verdict: PreflightVerdict,
    /// Derived from `verdict` by `PreflightReport::new`; never set separately.
    pub action: PreflightAction,
    /// Number of `hfs_edit` steps that actually ran through the `draft::apply`
    /// semantic simulation. Read-only tool steps and steps that were not
    /// simulated are not counted.
    pub checked_steps: usize,
    /// Number of steps that received a planning verdict: `hfs_export_audio`
    /// steps accepted by the shared export planner plus `hfs_wait_ready`
    /// steps recorded as explicit assumptions.
    #[serde(default)]
    pub planned_steps: usize,
    /// Number of steps that rely on an explicitly recorded readiness assumption.
    #[serde(default)]
    pub assumed_steps: usize,
    #[serde(default)]
    pub unverified_steps: Vec<UnverifiedStep>,
}

impl PreflightReport {
    /// The only constructor: `action` is always the pure function of `verdict`.
    pub fn new(
        verdict: PreflightVerdict,
        checked_steps: usize,
        unverified_steps: Vec<UnverifiedStep>,
    ) -> Self {
        Self {
            mode: SEMANTIC_PREFLIGHT_MODE.to_string(),
            verdict,
            action: PreflightAction::from_verdict(verdict),
            checked_steps,
            planned_steps: 0,
            assumed_steps: 0,
            unverified_steps,
        }
    }

    /// Attach the plan/assumption counts without changing the verdict.
    pub fn with_plan_counts(mut self, planned_steps: usize, assumed_steps: usize) -> Self {
        self.planned_steps = planned_steps;
        self.assumed_steps = assumed_steps;
        self
    }

    /// A single-step dry-run that ran through the real planner.
    pub fn passed(checked_steps: usize) -> Self {
        Self::new(PreflightVerdict::Passed, checked_steps, Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn agent_contract_round_trips_and_points_at_the_agent_guide() {
        let contract = AgentContract::current();
        let value = serde_json::to_value(&contract).unwrap();
        assert_eq!(value["contract_version"], AGENT_CONTRACT_VERSION);
        assert_eq!(value["guide"]["topic"], AGENT_GUIDE_TOPIC);
        assert_eq!(value["guide"]["command"], AGENT_GUIDE_COMMAND);
        assert!(value["workflow"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "dry_run"));
        assert!(value["workflow"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "capabilities"));
        assert_eq!(value["failure"]["reason_field"], "details.reason");
        assert_eq!(value["failure"]["remedies_field"], "details.remedies");
        assert_eq!(
            value["preflight"]["verdict_field"],
            "result.preflight.verdict"
        );
        assert_eq!(
            value["preflight"]["action_field"],
            "result.preflight.action"
        );
        assert_eq!(
            value["preflight"]["unverified_field"],
            "result.preflight.unverified_steps"
        );
        let back: AgentContract = serde_json::from_value(value).unwrap();
        assert_eq!(back, contract);
    }

    #[test]
    fn remedy_serializes_concrete_operations_and_round_trips() {
        let remedy: Remedy = serde_json::from_value(json!({
            "id": "param.compose_disabled.enable-compose",
            "kind": "insert_operations_before",
            "operation_index": 2,
            "summary": "Enable compose on the root track.",
            "operations": [{
                "kind": "patch_track",
                "track_id": "track_1",
                "patch": { "compose_enabled": true }
            }],
            "requires_user_confirmation": false
        }))
        .unwrap();
        assert_eq!(remedy.kind, RemedyKind::InsertOperationsBefore);
        assert_eq!(remedy.operation_index, Some(2));
        assert_eq!(remedy.operations.len(), 1);
        let value = serde_json::to_value(&remedy).unwrap();
        assert_eq!(value["operations"][0]["kind"], "patch_track");
        let back: Remedy = serde_json::from_value(value).unwrap();
        assert_eq!(
            serde_json::to_value(&back).unwrap(),
            serde_json::to_value(&remedy).unwrap()
        );
    }

    #[test]
    fn remedy_defaults_are_stable_and_unknown_fields_are_rejected() {
        let remedy: Remedy = serde_json::from_value(json!({
            "id": "ask.user",
            "kind": "ask_user",
            "summary": "Ask the user which algorithm to use."
        }))
        .unwrap();
        assert!(remedy.operations.is_empty());
        assert!(!remedy.requires_user_confirmation);
        assert_eq!(remedy.operation_index, None);
        let fix = Remedy::fix_argument(
            "param.unknown.use-capabilities",
            "Use a returned parameter id.",
            "param",
            Some(json!("pitch")),
        );
        let fix_value = serde_json::to_value(&fix).unwrap();
        assert_eq!(fix_value["kind"], "fix_argument");
        assert_eq!(fix_value["argument_path"], "param");
        assert_eq!(fix_value["suggested_value"], "pitch");
        let unknown_field = serde_json::from_value::<Remedy>(json!({
            "id": "x",
            "kind": "retry",
            "summary": "Retry.",
            "operation": {}
        }));
        assert!(unknown_field.is_err());
        let unknown_kind = serde_json::from_value::<Remedy>(json!({
            "id": "x",
            "kind": "auto_magic",
            "summary": "No."
        }));
        assert!(unknown_kind.is_err());
    }

    #[test]
    fn preflight_verdicts_use_the_three_lowercase_names() {
        for (verdict, name) in [
            (PreflightVerdict::Passed, "passed"),
            (PreflightVerdict::Blocked, "blocked"),
            (PreflightVerdict::Incomplete, "incomplete"),
        ] {
            assert_eq!(serde_json::to_value(verdict).unwrap(), json!(name));
            assert_eq!(verdict.as_str(), name);
        }
        let report = PreflightReport::passed(1);
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["mode"], SEMANTIC_PREFLIGHT_MODE);
        assert_eq!(value["verdict"], "passed");
        assert_eq!(value["action"], "execute");
        assert_eq!(value["checked_steps"], 1);
        assert_eq!(value["unverified_steps"], json!([]));
    }

    #[test]
    fn preflight_action_is_the_pure_function_of_the_verdict() {
        for (verdict, action, name) in [
            (
                PreflightVerdict::Passed,
                PreflightAction::Execute,
                "execute",
            ),
            (
                PreflightVerdict::Incomplete,
                PreflightAction::ExecuteAndVerify,
                "execute_and_verify",
            ),
            (
                PreflightVerdict::Blocked,
                PreflightAction::FixFirst,
                "fix_first",
            ),
        ] {
            assert_eq!(PreflightAction::from_verdict(verdict), action);
            assert_eq!(action.as_str(), name);
            assert_eq!(serde_json::to_value(action).unwrap(), json!(name));
            let report = PreflightReport::new(verdict, 1, Vec::new());
            assert_eq!(report.action, action);
            assert_eq!(
                serde_json::to_value(&report).unwrap()["action"],
                json!(name)
            );
        }
    }

    #[test]
    fn inspect_hint_round_trips() {
        let hint = InspectHint {
            tool: "hfs_get_edit_capabilities".into(),
            cli: "hifs capabilities <PROJECT>".into(),
            when: "Before writing a parameter.".into(),
        };
        let value = serde_json::to_value(&hint).unwrap();
        let back: InspectHint = serde_json::from_value(value).unwrap();
        assert_eq!(back, hint);
    }
}
