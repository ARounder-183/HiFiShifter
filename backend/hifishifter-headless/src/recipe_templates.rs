//! Built-in `hifs process` recipe templates.
//!
//! Templates are compiled into the binary as `hifs-recipe-template/1` JSON
//! documents. They are only a data shell around the existing `hifs-process/1`
//! compiler: rendering prepends literal `vars` entries and then hands the
//! resulting recipe to the same parser, preflight and batch runner as a
//! user-authored recipe. There is no second execution path and no template DSL.

use crate::cli_i18n;
use crate::expression::MAX_VARS;
use crate::process::{ProcessRecipe, PROCESS_SCHEMA};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Number, Value};
use std::collections::HashSet;

pub const TEMPLATE_SCHEMA: &str = "hifs-recipe-template/1";

/// One compiled-in template file. The array order is the public `recipe list`
/// order and is deliberately explicit: adding a file without adding it here is
/// caught by the recipe-library gate and the unit tests.
pub struct EmbeddedTemplate {
    pub file: &'static str,
    pub source: &'static str,
}

pub const RECIPE_TEMPLATES: &[EmbeddedTemplate] = &[
    EmbeddedTemplate {
        file: "flatten-to-note.json",
        source: include_str!("../recipe-templates/flatten-to-note.json"),
    },
    EmbeddedTemplate {
        file: "vibrato.json",
        source: include_str!("../recipe-templates/vibrato.json"),
    },
    EmbeddedTemplate {
        file: "flatten-to-note-vibrato.json",
        source: include_str!("../recipe-templates/flatten-to-note-vibrato.json"),
    },
    EmbeddedTemplate {
        file: "pitch-shift.json",
        source: include_str!("../recipe-templates/pitch-shift.json"),
    },
    EmbeddedTemplate {
        file: "parallel-harmony.json",
        source: include_str!("../recipe-templates/parallel-harmony.json"),
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TemplateInputType {
    Number,
    Boolean,
    String,
}

impl TemplateInputType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::String => "string",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateInput {
    pub name: String,
    #[serde(rename = "type")]
    pub input_type: TemplateInputType,
    #[serde(rename = "default")]
    pub default: Value,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub description_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateDefinition {
    pub schema: String,
    pub id: String,
    pub title_key: String,
    pub summary_key: String,
    #[serde(default)]
    pub requires: Vec<String>,
    #[serde(default)]
    pub inputs: Vec<TemplateInput>,
    pub recipe: ProcessRecipe,
}

#[derive(Debug, Clone, Serialize)]
pub struct TemplateInputSummary {
    pub name: String,
    #[serde(rename = "type")]
    pub input_type: TemplateInputType,
    pub default: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TemplateSummary {
    pub id: String,
    pub title: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
    pub inputs: Vec<TemplateInputSummary>,
}

/// A validated, rendered template: the summary used by `recipe list/show/new`
/// and the complete `hifs-process/1` recipe that will be compiled.
#[derive(Debug, Clone)]
pub struct RenderedTemplate {
    pub definition: TemplateDefinition,
    pub summary: TemplateSummary,
    pub inputs: Map<String, Value>,
    pub recipe: ProcessRecipe,
}

#[derive(Debug, Clone)]
pub struct TemplateError {
    pub code: &'static str,
    pub reason: &'static str,
    pub message: String,
    pub details: Value,
}

impl TemplateError {
    fn new(
        code: &'static str,
        reason: &'static str,
        message: impl Into<String>,
        mut details: Value,
    ) -> Self {
        if let Some(object) = details.as_object_mut() {
            object.insert("reason".to_string(), json!(reason));
        }
        Self {
            code,
            reason,
            message: message.into(),
            details,
        }
    }

    fn invalid(reason: &'static str, message: impl Into<String>, details: Value) -> Self {
        Self::new("INVALID_ARGUMENT", reason, message, details)
    }

    fn internal(message: impl Into<String>, details: Value) -> Self {
        Self::new("INTERNAL_ERROR", "template_invalid", message, details)
    }

    pub fn set_requires_template() -> Self {
        let hint = "Use --set only together with --template; edit the recipe file directly when using --recipe.";
        Self::invalid(
            "set_requires_template",
            "--set can only be used with --template",
            json!({ "hint": hint, "next_action": hint }),
        )
    }

    pub fn recipe_template_conflict() -> Self {
        let hint = "Pass exactly one of --recipe <FILE> or --template <ID>.";
        Self::invalid(
            "recipe_template_conflict",
            "--recipe and --template are mutually exclusive",
            json!({ "hint": hint, "next_action": hint }),
        )
    }
}

fn is_valid_input_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn is_valid_template_id(id: &str) -> bool {
    !id.is_empty()
        && id.split('-').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit())
        })
}

fn normalized_number(value: f64) -> Value {
    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64 {
        Value::Number(Number::from(value as i64))
    } else {
        Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

fn numeric_default(input: &TemplateInput) -> Result<f64, TemplateError> {
    match &input.default {
        Value::Number(number) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                TemplateError::internal(
                    format!(
                        "template input '{}' has a non-finite number default",
                        input.name
                    ),
                    json!({ "field": format!("/inputs/{}/default", input.name) }),
                )
            }),
        _ => Err(TemplateError::internal(
            format!("template input '{}' must have a number default", input.name),
            json!({ "field": format!("/inputs/{}/default", input.name) }),
        )),
    }
}

fn validate_input(input: &TemplateInput) -> Result<(), TemplateError> {
    if !is_valid_input_name(&input.name) {
        return Err(TemplateError::internal(
            format!("template input name '{}' is invalid", input.name),
            json!({ "field": "/inputs", "input": input.name }),
        ));
    }
    match input.input_type {
        TemplateInputType::Number => {
            let default = numeric_default(input)?;
            if let Some(min) = input.min {
                if !min.is_finite() {
                    return Err(TemplateError::internal(
                        format!("template input '{}' has a non-finite min", input.name),
                        json!({ "field": "/inputs", "input": input.name }),
                    ));
                }
            }
            if let Some(max) = input.max {
                if !max.is_finite() {
                    return Err(TemplateError::internal(
                        format!("template input '{}' has a non-finite max", input.name),
                        json!({ "field": "/inputs", "input": input.name }),
                    ));
                }
            }
            if let (Some(min), Some(max)) = (input.min, input.max) {
                if min > max {
                    return Err(TemplateError::internal(
                        format!("template input '{}' has min greater than max", input.name),
                        json!({ "field": "/inputs", "input": input.name, "min": min, "max": max }),
                    ));
                }
            }
            if let Some(min) = input.min {
                if default < min {
                    return Err(TemplateError::internal(
                        format!("template input '{}' default is below min", input.name),
                        json!({ "field": "/inputs", "input": input.name, "default": input.default, "min": min }),
                    ));
                }
            }
            if let Some(max) = input.max {
                if default > max {
                    return Err(TemplateError::internal(
                        format!("template input '{}' default is above max", input.name),
                        json!({ "field": "/inputs", "input": input.name, "default": input.default, "max": max }),
                    ));
                }
            }
        }
        TemplateInputType::Boolean => {
            if !input.default.is_boolean() {
                return Err(TemplateError::internal(
                    format!(
                        "template input '{}' must have a boolean default",
                        input.name
                    ),
                    json!({ "field": "/inputs", "input": input.name }),
                ));
            }
            if input.min.is_some() || input.max.is_some() {
                return Err(TemplateError::internal(
                    format!(
                        "template input '{}' boolean cannot have min/max",
                        input.name
                    ),
                    json!({ "field": "/inputs", "input": input.name }),
                ));
            }
        }
        TemplateInputType::String => {
            if !input.default.is_string() {
                return Err(TemplateError::internal(
                    format!("template input '{}' must have a string default", input.name),
                    json!({ "field": "/inputs", "input": input.name }),
                ));
            }
            if input.min.is_some() || input.max.is_some() {
                return Err(TemplateError::internal(
                    format!("template input '{}' string cannot have min/max", input.name),
                    json!({ "field": "/inputs", "input": input.name }),
                ));
            }
        }
    }
    if let Some(unit) = &input.unit {
        if unit.trim().is_empty() {
            return Err(TemplateError::internal(
                format!("template input '{}' has an empty unit", input.name),
                json!({ "field": "/inputs", "input": input.name }),
            ));
        }
    }
    if let Some(key) = &input.description_key {
        if key.trim().is_empty() {
            return Err(TemplateError::internal(
                format!(
                    "template input '{}' has an empty description_key",
                    input.name
                ),
                json!({ "field": "/inputs", "input": input.name }),
            ));
        }
    }
    Ok(())
}

fn validate_definition(definition: &TemplateDefinition) -> Result<(), TemplateError> {
    if definition.schema != TEMPLATE_SCHEMA {
        return Err(TemplateError::internal(
            format!("template schema must be {TEMPLATE_SCHEMA}"),
            json!({ "field": "/schema", "expected": TEMPLATE_SCHEMA, "found": definition.schema }),
        ));
    }
    if !is_valid_template_id(&definition.id) {
        return Err(TemplateError::internal(
            format!(
                "template id '{}' is not lowercase kebab-case",
                definition.id
            ),
            json!({ "field": "/id", "id": definition.id }),
        ));
    }
    if definition.title_key.trim().is_empty() || definition.summary_key.trim().is_empty() {
        return Err(TemplateError::internal(
            "template title_key and summary_key must be non-empty",
            json!({ "field": "/title_key", "id": definition.id }),
        ));
    }
    let mut input_names = HashSet::new();
    for input in &definition.inputs {
        validate_input(input)?;
        if !input_names.insert(input.name.as_str()) {
            return Err(TemplateError::internal(
                format!("duplicate template input '{}'", input.name),
                json!({ "field": "/inputs", "input": input.name }),
            ));
        }
    }
    if definition.recipe.schema != PROCESS_SCHEMA {
        return Err(TemplateError::internal(
            format!("template recipe schema must be {PROCESS_SCHEMA}"),
            json!({ "field": "/recipe/schema", "expected": PROCESS_SCHEMA, "found": definition.recipe.schema }),
        ));
    }
    let mut recipe_names = HashSet::new();
    for (index, spec) in definition.recipe.vars.iter().enumerate() {
        if !is_valid_input_name(&spec.name) {
            return Err(TemplateError::internal(
                format!("recipe var '{}' is invalid", spec.name),
                json!({ "field": format!("/recipe/vars/{index}/name") }),
            ));
        }
        if !recipe_names.insert(spec.name.as_str()) {
            return Err(TemplateError::internal(
                format!("duplicate recipe var '{}'", spec.name),
                json!({ "field": format!("/recipe/vars/{index}/name") }),
            ));
        }
        if input_names.contains(spec.name.as_str()) {
            return Err(TemplateError::internal(
                format!("recipe var '{}' conflicts with a template input", spec.name),
                json!({ "field": format!("/recipe/vars/{index}/name"), "input": spec.name }),
            ));
        }
    }
    if definition.inputs.len() + definition.recipe.vars.len() > MAX_VARS {
        return Err(TemplateError::internal(
            format!("template expands to more than {MAX_VARS} vars"),
            json!({ "field": "/recipe/vars" }),
        ));
    }
    Ok(())
}

/// Parse and validate every compiled-in template in declaration order.
pub fn load_templates() -> Result<Vec<TemplateDefinition>, TemplateError> {
    let mut templates: Vec<TemplateDefinition> = Vec::with_capacity(RECIPE_TEMPLATES.len());
    let mut ids = HashSet::new();
    for embedded in RECIPE_TEMPLATES {
        let definition: TemplateDefinition =
            serde_json::from_str(embedded.source).map_err(|error| {
                TemplateError::internal(
                    format!(
                        "embedded template {} is not valid JSON: {error}",
                        embedded.file
                    ),
                    json!({ "file": embedded.file }),
                )
            })?;
        validate_definition(&definition)?;
        let expected_file = format!("{}.json", definition.id);
        if embedded.file != expected_file {
            return Err(TemplateError::internal(
                format!(
                    "template id '{}' must match file {}",
                    definition.id, embedded.file
                ),
                json!({ "file": embedded.file, "id": definition.id }),
            ));
        }
        if !ids.insert(definition.id.clone()) {
            return Err(TemplateError::internal(
                format!("duplicate template id '{}'", definition.id),
                json!({ "id": definition.id }),
            ));
        }
        templates.push(definition);
    }
    Ok(templates)
}

fn template_ids(templates: &[TemplateDefinition]) -> Vec<String> {
    templates
        .iter()
        .map(|template| template.id.clone())
        .collect()
}

fn unknown_template(id: &str, templates: &[TemplateDefinition]) -> TemplateError {
    let available = template_ids(templates);
    let list = available.join(", ");
    TemplateError::invalid(
        "template_unknown",
        format!("unknown template '{id}'; available: {list}"),
        json!({
            "template": id,
            "available": available,
            "hint": format!("Run hifs recipe list, or use one of: {list}."),
            "next_action": "Run hifs recipe list to see the available template IDs.",
        }),
    )
}

fn summary_for(definition: &TemplateDefinition) -> TemplateSummary {
    let locale = cli_i18n::active_locale();
    TemplateSummary {
        id: definition.id.clone(),
        title: cli_i18n::t(locale, &definition.title_key),
        summary: cli_i18n::t(locale, &definition.summary_key),
        requires: definition.requires.clone(),
        inputs: definition
            .inputs
            .iter()
            .map(|input| TemplateInputSummary {
                name: input.name.clone(),
                input_type: input.input_type,
                default: input.default.clone(),
                min: input.min.map(normalized_number),
                max: input.max.map(normalized_number),
                unit: input.unit.clone(),
                description: input
                    .description_key
                    .as_ref()
                    .map(|key| cli_i18n::t(locale, key)),
            })
            .collect(),
    }
}

/// Return every template summary in the fixed `RECIPE_TEMPLATES` order.
pub fn list() -> Result<Vec<TemplateSummary>, TemplateError> {
    Ok(load_templates()?.iter().map(summary_for).collect())
}

/// Return the IDs of every built-in template, in list order.
pub fn ids() -> Result<Vec<String>, TemplateError> {
    Ok(template_ids(&load_templates()?))
}

fn parse_set_syntax(sets: &[String]) -> Result<Vec<(&str, &str)>, TemplateError> {
    let mut parsed = Vec::with_capacity(sets.len());
    for raw in sets {
        let Some((name, text)) = raw.split_once('=') else {
            return Err(TemplateError::invalid(
                "template_input_malformed",
                format!("--set expects NAME=VALUE, got '{raw}'"),
                json!({
                    "argument": raw,
                    "expected": "NAME=VALUE",
                    "hint": "Use --set NAME=VALUE, for example --set target_midi=62.",
                    "next_action": "Pass --set in NAME=VALUE form.",
                }),
            ));
        };
        if !is_valid_input_name(name) {
            return Err(TemplateError::invalid(
                "template_input_malformed",
                format!(
                    "--set input name '{name}' is invalid; names must match [A-Za-z_][A-Za-z0-9_]*"
                ),
                json!({
                    "argument": raw,
                    "expected": "NAME=VALUE",
                    "hint": "Input names must match [A-Za-z_][A-Za-z0-9_]*.",
                    "next_action": "Fix the input name before the equals sign.",
                }),
            ));
        }
        parsed.push((name, text));
    }
    Ok(parsed)
}

fn parse_input_value(
    definition: &TemplateDefinition,
    input: &TemplateInput,
    text: &str,
) -> Result<Value, TemplateError> {
    match input.input_type {
        TemplateInputType::Number => {
            let value = match text.parse::<f64>() {
                Ok(value) if value.is_finite() => value,
                _ => {
                    return Err(TemplateError::invalid(
                        "template_input_type",
                        format!(
                            "template '{}' input '{}' expects a finite number, got '{text}'",
                            definition.id, input.name
                        ),
                        json!({
                            "template": definition.id,
                            "input": input.name,
                            "expected": "number",
                            "actual": text,
                            "hint": "Pass a finite number, for example --set target_midi=62.",
                            "next_action": "Pass a finite number for this template input.",
                        }),
                    ));
                }
            };
            if let Some(min) = input.min {
                if value < min {
                    return Err(range_error(definition, input, value, Some(min), None));
                }
            }
            if let Some(max) = input.max {
                if value > max {
                    return Err(range_error(definition, input, value, None, Some(max)));
                }
            }
            Ok(normalized_number(value))
        }
        TemplateInputType::Boolean => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(TemplateError::invalid(
                "template_input_type",
                format!(
                    "template '{}' input '{}' expects true or false, got '{text}'",
                    definition.id, input.name
                ),
                json!({
                    "template": definition.id,
                    "input": input.name,
                    "expected": "boolean",
                    "actual": text,
                    "hint": "Use true or false (lowercase).",
                    "next_action": "Pass true or false for this template input.",
                }),
            )),
        },
        TemplateInputType::String => Ok(Value::String(text.to_string())),
    }
}

fn range_error(
    definition: &TemplateDefinition,
    input: &TemplateInput,
    actual: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> TemplateError {
    let range = match (input.min, input.max) {
        (Some(min), Some(max)) => format!("[{min}, {max}]"),
        (Some(min), None) => format!("[{min}, +inf)"),
        (None, Some(max)) => format!("(-inf, {max}]"),
        (None, None) => "the declared range".to_string(),
    };
    TemplateError::invalid(
        "template_input_range",
        format!(
            "template '{}' input '{}' value {actual} is outside {range}",
            definition.id, input.name
        ),
        json!({
            "template": definition.id,
            "input": input.name,
            "min": min.or(input.min).map(normalized_number),
            "max": max.or(input.max).map(normalized_number),
            "actual": normalized_number(actual),
            "hint": format!("Use a value in {range}."),
            "next_action": "Choose a value inside the documented inclusive range.",
        }),
    )
}

fn resolve_inputs(
    definition: &TemplateDefinition,
    sets: &[String],
) -> Result<Map<String, Value>, TemplateError> {
    let parsed = parse_set_syntax(sets)?;
    let mut seen = HashSet::new();
    for (name, _) in &parsed {
        if !definition.inputs.iter().any(|input| input.name == *name) {
            let available: Vec<&str> = definition
                .inputs
                .iter()
                .map(|input| input.name.as_str())
                .collect();
            let list = available.join(", ");
            return Err(TemplateError::invalid(
                "template_input_unknown",
                format!(
                    "template '{}' has no input '{name}'; available: {list}",
                    definition.id
                ),
                json!({
                    "template": definition.id,
                    "input": name,
                    "available": available,
                    "hint": format!("Use one of: {list}."),
                    "next_action": "Run hifs recipe show <ID> to see the template inputs.",
                }),
            ));
        }
        if !seen.insert(*name) {
            return Err(TemplateError::invalid(
                "template_input_duplicate",
                format!(
                    "template '{}' input '{name}' was set more than once",
                    definition.id
                ),
                json!({
                    "template": definition.id,
                    "input": name,
                    "hint": "Pass each template input at most once.",
                    "next_action": "Remove the duplicate --set for this input.",
                }),
            ));
        }
    }
    let mut overrides: Map<String, Value> = Map::new();
    for (name, text) in parsed {
        let input = definition
            .inputs
            .iter()
            .find(|input| input.name == name)
            .expect("input names were checked above");
        overrides.insert(
            name.to_string(),
            parse_input_value(definition, input, text)?,
        );
    }
    let mut inputs = Map::new();
    for input in &definition.inputs {
        let value = overrides
            .get(&input.name)
            .cloned()
            .unwrap_or_else(|| input.default.clone());
        inputs.insert(input.name.clone(), value);
    }
    Ok(inputs)
}

/// Render one template into a complete `hifs-process/1` recipe. This is the
/// only implementation shared by `recipe show/new` and `process --template`.
pub fn render_template(id: &str, sets: &[String]) -> Result<RenderedTemplate, TemplateError> {
    let templates = load_templates()?;
    let definition = templates
        .iter()
        .find(|template| template.id == id)
        .cloned()
        .ok_or_else(|| unknown_template(id, &templates))?;
    let inputs = resolve_inputs(&definition, sets)?;
    let mut recipe = definition.recipe.clone();
    let mut vars = Vec::with_capacity(definition.inputs.len() + recipe.vars.len());
    for input in &definition.inputs {
        let value = inputs
            .get(&input.name)
            .cloned()
            .unwrap_or_else(|| input.default.clone());
        vars.push(crate::expression::VarSpec {
            name: input.name.clone(),
            value: Some(value),
            expr: None,
        });
    }
    vars.extend(recipe.vars.clone());
    recipe.vars = vars;
    let summary = summary_for(&definition);
    Ok(RenderedTemplate {
        definition,
        summary,
        inputs,
        recipe,
    })
}

/// `recipe show` alias; kept explicit so callers read like the CLI verbs.
pub fn show(id: &str, sets: &[String]) -> Result<RenderedTemplate, TemplateError> {
    render_template(id, sets)
}

/// `recipe new` render alias; writing the file is the CLI layer's job.
pub fn new_recipe(id: &str, sets: &[String]) -> Result<RenderedTemplate, TemplateError> {
    render_template(id, sets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_templates_are_valid_and_in_declared_order() {
        let templates = load_templates().expect("built-in templates must be valid");
        assert_eq!(
            templates
                .iter()
                .map(|template| template.id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "flatten-to-note",
                "vibrato",
                "flatten-to-note-vibrato",
                "pitch-shift",
                "parallel-harmony",
            ]
        );
        assert!(templates.iter().all(|template| !template.inputs.is_empty()));
    }

    #[test]
    fn render_prepends_literal_inputs_before_recipe_vars() {
        let rendered = render_template("vibrato", &["depth=0.3".to_string()]).unwrap();
        assert_eq!(rendered.inputs["depth"], json!(0.3));
        let names: Vec<&str> = rendered
            .recipe
            .vars
            .iter()
            .map(|var| var.name.as_str())
            .collect();
        assert_eq!(names[0], "rate_hz");
        assert_eq!(names[1], "depth");
        assert_eq!(names[2], "fade_sec");
        assert!(names.contains(&"vib_fade"));
        assert_eq!(rendered.recipe.vars[1].value, Some(json!(0.3)));
        assert_eq!(rendered.recipe.vars[1].expr, None);
    }

    #[test]
    fn render_reports_stable_input_errors() {
        let unknown = render_template("flatten-to-note", &["nope=1".to_string()]).unwrap_err();
        assert_eq!(unknown.reason, "template_input_unknown");
        assert_eq!(unknown.details["available"], json!(["target_midi"]));
        let duplicate = render_template(
            "flatten-to-note",
            &["target_midi=60".to_string(), "target_midi=61".to_string()],
        )
        .unwrap_err();
        assert_eq!(duplicate.reason, "template_input_duplicate");
        let type_error =
            render_template("flatten-to-note", &["target_midi=abc".to_string()]).unwrap_err();
        assert_eq!(type_error.reason, "template_input_type");
        let range =
            render_template("flatten-to-note", &["target_midi=128".to_string()]).unwrap_err();
        assert_eq!(range.reason, "template_input_range");
        assert_eq!(range.details["min"], json!(0));
        assert_eq!(range.details["max"], json!(127));
        let malformed =
            render_template("flatten-to-note", &["target_midi".to_string()]).unwrap_err();
        assert_eq!(malformed.reason, "template_input_malformed");
    }
}
