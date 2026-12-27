//! Safe, side-effect-free numeric expressions for batch and process recipes.
//!
//! This module deliberately implements a small recursive-descent parser instead
//! of embedding a scripting engine. Expressions can only read the documented
//! `input.*`, `job.*`, `workspace` and prior `vars.*` values; they cannot
//! access files, the environment, the network or save_as results.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use std::collections::HashSet;

/// Maximum number of variable definitions in one job/recipe.
pub const MAX_VARS: usize = 256;
/// Maximum expression size in UTF-8 bytes.
pub const MAX_EXPR_BYTES: usize = 4096;
/// Maximum expression AST depth.
pub const MAX_AST_DEPTH: usize = 32;

/// One ordered variable definition. Exactly one of `value` and `expr` must be
/// present; the validator reports `batch_var_syntax` otherwise.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VarSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<String>,
}

/// Stable error reasons for variable expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarErrorKind {
    Syntax,
    Unknown,
    Type,
    Eval,
    Duplicate,
    Limit,
}

impl VarErrorKind {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Syntax => "batch_var_syntax",
            Self::Unknown => "batch_var_unknown",
            Self::Type => "batch_var_type",
            Self::Eval => "batch_var_eval",
            Self::Duplicate => "batch_var_duplicate",
            Self::Limit => "batch_var_limit",
        }
    }
}

/// A structured expression / variable validation failure.
#[derive(Debug, Clone)]
pub struct VarError {
    pub kind: VarErrorKind,
    pub message: String,
    /// JSON Pointer to the failing recipe field (set by `evaluate_var_specs`).
    pub field: Option<String>,
    /// Source expression text, when the failure belongs to an expression.
    pub expression: Option<String>,
    /// The variable being defined (or the unknown variable name for parser errors).
    pub variable: Option<String>,
    /// Byte offset for syntax errors.
    pub offset: Option<usize>,
}

impl VarError {
    fn new(kind: VarErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            field: None,
            expression: None,
            variable: None,
            offset: None,
        }
    }

    fn at(mut self, offset: usize) -> Self {
        self.offset = Some(offset);
        self
    }

    fn with_field(mut self, field: impl Into<String>) -> Self {
        self.field = Some(field.into());
        self
    }

    fn with_variable(mut self, variable: impl Into<String>) -> Self {
        self.variable = Some(variable.into());
        self
    }

    fn with_expression(mut self, expression: impl Into<String>) -> Self {
        self.expression = Some(expression.into());
        self
    }
}

fn is_valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn scalar_value(value: &Value) -> Option<Value> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .filter(|v| v.is_finite())
            .map(|_| value.clone()),
        Value::String(_) | Value::Bool(_) => Some(value.clone()),
        _ => None,
    }
}

/// Evaluate an ordered variable list against `context`.
///
/// `context` already contains `input.*`, `job.*` and `workspace`; this function
/// adds each successfully evaluated `vars.<name>` as it goes. Forward references
/// are therefore unknown rather than silently recursive.
pub fn evaluate_var_specs(
    specs: &[VarSpec],
    context: &mut Map<String, Value>,
    field_prefix: &str,
) -> Result<Map<String, Value>, VarError> {
    if specs.len() > MAX_VARS {
        return Err(VarError::new(
            VarErrorKind::Limit,
            format!("a job may define at most {MAX_VARS} variables"),
        )
        .with_field(field_prefix.to_string()));
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut resolved = Map::new();
    for (index, spec) in specs.iter().enumerate() {
        let base = format!("{field_prefix}/{index}");
        if !is_valid_name(&spec.name) {
            return Err(VarError::new(
                VarErrorKind::Duplicate,
                format!(
                    "invalid variable name '{}'; names must match [A-Za-z_][A-Za-z0-9_]*",
                    spec.name
                ),
            )
            .with_field(format!("{base}/name"))
            .with_variable(spec.name.clone()));
        }
        if !seen.insert(spec.name.clone()) {
            return Err(VarError::new(
                VarErrorKind::Duplicate,
                format!("duplicate variable '{}'", spec.name),
            )
            .with_field(format!("{base}/name"))
            .with_variable(spec.name.clone()));
        }
        match (&spec.value, &spec.expr) {
            (Some(value), None) => {
                let Some(value) = scalar_value(value) else {
                    return Err(VarError::new(
                        VarErrorKind::Type,
                        format!(
                            "variable '{}' value must be a number, string or boolean",
                            spec.name
                        ),
                    )
                    .with_field(format!("{base}/value"))
                    .with_variable(spec.name.clone()));
                };
                context.insert(format!("vars.{}", spec.name), value.clone());
                resolved.insert(spec.name.clone(), value);
            }
            (None, Some(expression)) => {
                if expression.len() > MAX_EXPR_BYTES {
                    return Err(VarError::new(
                        VarErrorKind::Limit,
                        format!(
                            "variable '{}' expression exceeds {MAX_EXPR_BYTES} bytes",
                            spec.name
                        ),
                    )
                    .with_field(format!("{base}/expr"))
                    .with_variable(spec.name.clone())
                    .with_expression(expression.clone()));
                }
                let value = evaluate_expression(expression, context).map_err(|mut error| {
                    if error.field.is_none() {
                        error.field = Some(format!("{base}/expr"));
                    }
                    if error.variable.is_none() {
                        error.variable = Some(spec.name.clone());
                    }
                    if error.expression.is_none() {
                        error.expression = Some(expression.clone());
                    }
                    error
                })?;
                context.insert(format!("vars.{}", spec.name), value.clone());
                resolved.insert(spec.name.clone(), value);
            }
            (Some(_), Some(_)) => {
                return Err(VarError::new(
                    VarErrorKind::Syntax,
                    format!(
                        "variable '{}' must have exactly one of value or expr, not both",
                        spec.name
                    ),
                )
                .with_field(base)
                .with_variable(spec.name.clone()));
            }
            (None, None) => {
                return Err(VarError::new(
                    VarErrorKind::Syntax,
                    format!(
                        "variable '{}' must have exactly one of value or expr",
                        spec.name
                    ),
                )
                .with_field(base)
                .with_variable(spec.name.clone()));
            }
        }
    }
    Ok(resolved)
}

/// Parse and evaluate one expression against a flat variable map.
pub fn evaluate_expression(
    expression: &str,
    context: &Map<String, Value>,
) -> Result<Value, VarError> {
    if expression.len() > MAX_EXPR_BYTES {
        return Err(VarError::new(
            VarErrorKind::Limit,
            format!("expression exceeds {MAX_EXPR_BYTES} bytes"),
        ));
    }
    let parser = Parser {
        src: expression,
        pos: 0,
    };
    let expr = parser.parse()?;
    let value = eval_expr(&expr, context)?;
    Ok(value.to_json())
}

#[derive(Debug, Clone)]
enum Expr {
    Number(f64),
    Bool(bool),
    String(String),
    Var(String),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Call(Function, Vec<Expr>),
}

#[derive(Debug, Clone, Copy)]
enum UnaryOp {
    Negate,
    Not,
}

#[derive(Debug, Clone, Copy)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy)]
enum Function {
    Min,
    Max,
    Clamp,
    Abs,
    Floor,
    Ceil,
    Round,
    Pow,
    If,
}

impl Function {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "min" => Self::Min,
            "max" => Self::Max,
            "clamp" => Self::Clamp,
            "abs" => Self::Abs,
            "floor" => Self::Floor,
            "ceil" => Self::Ceil,
            "round" => Self::Round,
            "pow" => Self::Pow,
            "if" => Self::If,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Scalar {
    Number(f64),
    Bool(bool),
    String(String),
}

impl Scalar {
    fn to_json(&self) -> Value {
        match self {
            Self::Number(value) => {
                Value::Number(Number::from_f64(*value).unwrap_or_else(|| Number::from(0)))
            }
            Self::Bool(value) => Value::Bool(*value),
            Self::String(value) => Value::String(value.clone()),
        }
    }
}

fn number(value: f64) -> Result<Scalar, VarError> {
    if value.is_finite() {
        Ok(Scalar::Number(value))
    } else {
        Err(VarError::new(
            VarErrorKind::Eval,
            "expression produced a non-finite number",
        ))
    }
}

fn type_error(message: impl Into<String>) -> VarError {
    VarError::new(VarErrorKind::Type, message)
}

fn eval_number(value: Scalar, what: &str) -> Result<f64, VarError> {
    match value {
        Scalar::Number(number) => Ok(number),
        _ => Err(type_error(format!("{what} expects a number"))),
    }
}

fn eval_bool(value: Scalar, what: &str) -> Result<bool, VarError> {
    match value {
        Scalar::Bool(value) => Ok(value),
        _ => Err(type_error(format!("{what} expects a boolean"))),
    }
}

fn eval_var(path: &str, context: &Map<String, Value>) -> Result<Scalar, VarError> {
    let Some(value) = context.get(path) else {
        return Err(VarError::new(
            VarErrorKind::Unknown,
            format!("unknown variable '{path}'"),
        ));
    };
    match value {
        Value::Number(number) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Scalar::Number)
            .ok_or_else(|| type_error(format!("variable '{path}' is not a finite number"))),
        Value::Bool(value) => Ok(Scalar::Bool(*value)),
        Value::String(value) => Ok(Scalar::String(value.clone())),
        _ => Err(type_error(format!("variable '{path}' is not a scalar"))),
    }
}

fn eval_expr(expr: &Expr, context: &Map<String, Value>) -> Result<Scalar, VarError> {
    match expr {
        Expr::Number(value) => Ok(Scalar::Number(*value)),
        Expr::Bool(value) => Ok(Scalar::Bool(*value)),
        Expr::String(value) => Ok(Scalar::String(value.clone())),
        Expr::Var(path) => eval_var(path, context),
        Expr::Unary(op, inner) => {
            let value = eval_expr(inner, context)?;
            match op {
                UnaryOp::Negate => number(-eval_number(value, "unary -")?),
                UnaryOp::Not => Ok(Scalar::Bool(!eval_bool(value, "unary !")?)),
            }
        }
        Expr::Binary(op, left, right) => {
            let left = eval_expr(left, context)?;
            let right = eval_expr(right, context)?;
            match op {
                BinaryOp::Add => number(eval_number(left, "+")? + eval_number(right, "+")?),
                BinaryOp::Sub => number(eval_number(left, "-")? - eval_number(right, "-")?),
                BinaryOp::Mul => number(eval_number(left, "*")? * eval_number(right, "*")?),
                BinaryOp::Div => {
                    let a = eval_number(left, "/")?;
                    let b = eval_number(right, "/")?;
                    if b == 0.0 {
                        return Err(VarError::new(VarErrorKind::Eval, "division by zero"));
                    }
                    number(a / b)
                }
                BinaryOp::Rem => {
                    let a = eval_number(left, "%")?;
                    let b = eval_number(right, "%")?;
                    if b == 0.0 {
                        return Err(VarError::new(VarErrorKind::Eval, "remainder by zero"));
                    }
                    number(a % b)
                }
                BinaryOp::Eq | BinaryOp::Ne => {
                    let equal = match (left, right) {
                        (Scalar::Number(a), Scalar::Number(b)) => a == b,
                        (Scalar::Bool(a), Scalar::Bool(b)) => a == b,
                        (Scalar::String(a), Scalar::String(b)) => a == b,
                        _ => {
                            return Err(type_error(
                                "equality compares values of the same scalar type",
                            ))
                        }
                    };
                    Ok(Scalar::Bool(if matches!(op, BinaryOp::Eq) {
                        equal
                    } else {
                        !equal
                    }))
                }
                BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                    let a = eval_number(left, "comparison")?;
                    let b = eval_number(right, "comparison")?;
                    Ok(Scalar::Bool(match op {
                        BinaryOp::Lt => a < b,
                        BinaryOp::Le => a <= b,
                        BinaryOp::Gt => a > b,
                        BinaryOp::Ge => a >= b,
                        _ => unreachable!(),
                    }))
                }
                BinaryOp::And | BinaryOp::Or => {
                    let a = eval_bool(left, "logical operator")?;
                    let b = eval_bool(right, "logical operator")?;
                    Ok(Scalar::Bool(if matches!(op, BinaryOp::And) {
                        a && b
                    } else {
                        a || b
                    }))
                }
            }
        }
        Expr::Call(function, args) => eval_call(*function, args, context),
    }
}

fn eval_call(
    function: Function,
    args: &[Expr],
    context: &Map<String, Value>,
) -> Result<Scalar, VarError> {
    if matches!(function, Function::If) {
        if args.len() != 3 {
            return Err(VarError::new(
                VarErrorKind::Syntax,
                "if expects exactly 3 arguments",
            ));
        }
        let condition = eval_bool(eval_expr(&args[0], context)?, "if condition")?;
        return if condition {
            eval_expr(&args[1], context)
        } else {
            eval_expr(&args[2], context)
        };
    }
    let values = args
        .iter()
        .map(|arg| eval_expr(arg, context))
        .collect::<Result<Vec<_>, _>>()?;
    match function {
        Function::Min | Function::Max => {
            if values.is_empty() {
                return Err(VarError::new(
                    VarErrorKind::Syntax,
                    "min/max expects at least 1 argument",
                ));
            }
            let mut numbers = Vec::with_capacity(values.len());
            for value in values {
                numbers.push(eval_number(value, "min/max")?);
            }
            let result = if matches!(function, Function::Min) {
                numbers.into_iter().fold(f64::INFINITY, f64::min)
            } else {
                numbers.into_iter().fold(f64::NEG_INFINITY, f64::max)
            };
            number(result)
        }
        Function::Clamp => {
            if values.len() != 3 {
                return Err(VarError::new(
                    VarErrorKind::Syntax,
                    "clamp expects exactly 3 arguments",
                ));
            }
            let mut numbers = Vec::with_capacity(3);
            for value in values {
                numbers.push(eval_number(value, "clamp")?);
            }
            if numbers[1] > numbers[2] {
                return Err(VarError::new(VarErrorKind::Eval, "clamp requires lo <= hi"));
            }
            number(numbers[0].clamp(numbers[1], numbers[2]))
        }
        Function::Abs | Function::Floor | Function::Ceil | Function::Round => {
            if values.len() != 1 {
                return Err(VarError::new(
                    VarErrorKind::Syntax,
                    "numeric function expects exactly 1 argument",
                ));
            }
            let value = eval_number(
                values.into_iter().next().expect("one value"),
                "numeric function",
            )?;
            number(match function {
                Function::Abs => value.abs(),
                Function::Floor => value.floor(),
                Function::Ceil => value.ceil(),
                Function::Round => value.round(),
                _ => unreachable!(),
            })
        }
        Function::Pow => {
            if values.len() != 2 {
                return Err(VarError::new(
                    VarErrorKind::Syntax,
                    "pow expects exactly 2 arguments",
                ));
            }
            let mut numbers = Vec::with_capacity(2);
            for value in values {
                numbers.push(eval_number(value, "pow")?);
            }
            number(numbers[0].powf(numbers[1]))
        }
        Function::If => unreachable!(),
    }
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn parse(mut self) -> Result<Expr, VarError> {
        let expr = self.parse_or(0)?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(self.syntax("unexpected token after expression"));
        }
        if expr_depth(&expr) > MAX_AST_DEPTH {
            return Err(VarError::new(
                VarErrorKind::Limit,
                format!("expression AST exceeds depth {MAX_AST_DEPTH}"),
            ));
        }
        Ok(expr)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.src[self.pos..].chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn syntax(&self, message: impl Into<String>) -> VarError {
        VarError::new(VarErrorKind::Syntax, message).at(self.pos)
    }

    fn expect(&mut self, ch: char) -> Result<(), VarError> {
        self.skip_ws();
        if self.peek() == Some(ch) {
            self.pos += ch.len_utf8();
            Ok(())
        } else {
            Err(self.syntax(format!("expected '{ch}'")))
        }
    }

    fn parse_or(&mut self, depth: usize) -> Result<Expr, VarError> {
        if depth > MAX_AST_DEPTH {
            return Err(VarError::new(
                VarErrorKind::Limit,
                format!("expression nesting exceeds {MAX_AST_DEPTH}"),
            ));
        }
        let mut expr = self.parse_and(depth)?;
        loop {
            self.skip_ws();
            if self.src[self.pos..].starts_with("||") {
                self.pos += 2;
                let right = self.parse_and(depth + 1)?;
                expr = Expr::Binary(BinaryOp::Or, Box::new(expr), Box::new(right));
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_and(&mut self, depth: usize) -> Result<Expr, VarError> {
        let mut expr = self.parse_equality(depth)?;
        loop {
            self.skip_ws();
            if self.src[self.pos..].starts_with("&&") {
                self.pos += 2;
                let right = self.parse_equality(depth + 1)?;
                expr = Expr::Binary(BinaryOp::And, Box::new(expr), Box::new(right));
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_equality(&mut self, depth: usize) -> Result<Expr, VarError> {
        let mut expr = self.parse_comparison(depth)?;
        loop {
            self.skip_ws();
            let op = if self.src[self.pos..].starts_with("==") {
                Some(BinaryOp::Eq)
            } else if self.src[self.pos..].starts_with("!=") {
                Some(BinaryOp::Ne)
            } else {
                None
            };
            let Some(op) = op else { break };
            self.pos += 2;
            let right = self.parse_comparison(depth + 1)?;
            expr = Expr::Binary(op, Box::new(expr), Box::new(right));
        }
        Ok(expr)
    }

    fn parse_comparison(&mut self, depth: usize) -> Result<Expr, VarError> {
        let mut expr = self.parse_additive(depth)?;
        loop {
            self.skip_ws();
            let (op, width) = if self.src[self.pos..].starts_with("<=") {
                (Some(BinaryOp::Le), 2)
            } else if self.src[self.pos..].starts_with(">=") {
                (Some(BinaryOp::Ge), 2)
            } else if self.src[self.pos..].starts_with('<') {
                (Some(BinaryOp::Lt), 1)
            } else if self.src[self.pos..].starts_with('>') {
                (Some(BinaryOp::Gt), 1)
            } else {
                (None, 0)
            };
            let Some(op) = op else { break };
            self.pos += width;
            let right = self.parse_additive(depth + 1)?;
            expr = Expr::Binary(op, Box::new(expr), Box::new(right));
        }
        Ok(expr)
    }

    fn parse_additive(&mut self, depth: usize) -> Result<Expr, VarError> {
        let mut expr = self.parse_multiplicative(depth)?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some('+') => Some(BinaryOp::Add),
                Some('-') => Some(BinaryOp::Sub),
                _ => None,
            };
            let Some(op) = op else { break };
            self.bump();
            let right = self.parse_multiplicative(depth + 1)?;
            expr = Expr::Binary(op, Box::new(expr), Box::new(right));
        }
        Ok(expr)
    }

    fn parse_multiplicative(&mut self, depth: usize) -> Result<Expr, VarError> {
        let mut expr = self.parse_unary(depth)?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some('*') => Some(BinaryOp::Mul),
                Some('/') => Some(BinaryOp::Div),
                Some('%') => Some(BinaryOp::Rem),
                _ => None,
            };
            let Some(op) = op else { break };
            self.bump();
            let right = self.parse_unary(depth + 1)?;
            expr = Expr::Binary(op, Box::new(expr), Box::new(right));
        }
        Ok(expr)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, VarError> {
        if depth > MAX_AST_DEPTH {
            return Err(VarError::new(
                VarErrorKind::Limit,
                format!("expression nesting exceeds {MAX_AST_DEPTH}"),
            ));
        }
        self.skip_ws();
        match self.peek() {
            Some('-') => {
                self.bump();
                Ok(Expr::Unary(
                    UnaryOp::Negate,
                    Box::new(self.parse_unary(depth + 1)?),
                ))
            }
            Some('!') => {
                self.bump();
                Ok(Expr::Unary(
                    UnaryOp::Not,
                    Box::new(self.parse_unary(depth + 1)?),
                ))
            }
            _ => self.parse_primary(depth),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, VarError> {
        self.skip_ws();
        let Some(ch) = self.peek() else {
            return Err(self.syntax("expected expression"));
        };
        if ch == '(' {
            self.bump();
            let expr = self.parse_or(depth + 1)?;
            self.expect(')')?;
            return Ok(expr);
        }
        if ch == '"' {
            return self.parse_string();
        }
        if ch.is_ascii_digit() {
            return self.parse_number();
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            return self.parse_identifier_or_call(depth);
        }
        Err(self.syntax(format!("unexpected character '{ch}'")))
    }

    fn parse_string(&mut self) -> Result<Expr, VarError> {
        let start = self.pos;
        self.bump();
        while let Some(ch) = self.peek() {
            if ch == '\\' {
                self.bump();
                self.bump();
                continue;
            }
            if ch == '"' {
                self.bump();
                let text = &self.src[start..self.pos];
                let value: String = serde_json::from_str(text).map_err(|error| {
                    VarError::new(
                        VarErrorKind::Syntax,
                        format!("invalid string literal: {error}"),
                    )
                    .at(start)
                })?;
                return Ok(Expr::String(value));
            }
            self.bump();
        }
        Err(VarError::new(VarErrorKind::Syntax, "unterminated string literal").at(start))
    }

    fn parse_number(&mut self) -> Result<Expr, VarError> {
        let start = self.pos;
        while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
            self.bump();
        }
        if self.peek() == Some('.') {
            self.bump();
            if !matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                return Err(self.syntax("expected digits after decimal point"));
            }
            while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            if !matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                return Err(self.syntax("expected exponent digits"));
            }
            while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                self.bump();
            }
        }
        let text = &self.src[start..self.pos];
        let value = text.parse::<f64>().map_err(|_| {
            VarError::new(
                VarErrorKind::Syntax,
                format!("invalid number literal '{text}'"),
            )
            .at(start)
        })?;
        if !value.is_finite() {
            return Err(
                VarError::new(VarErrorKind::Eval, "number literal is not finite").at(start),
            );
        }
        Ok(Expr::Number(value))
    }

    fn parse_identifier_or_call(&mut self, depth: usize) -> Result<Expr, VarError> {
        let start = self.pos;
        let mut path = String::new();
        path.push(self.bump().expect("identifier start"));
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
                path.push(ch);
                self.bump();
            } else {
                break;
            }
        }
        let saved = self.pos;
        self.skip_ws();
        if self.peek() == Some('(') {
            if path.contains('.') {
                return Err(VarError::new(
                    VarErrorKind::Unknown,
                    format!("unknown function '{path}'"),
                )
                .at(start));
            }
            let Some(function) = Function::from_name(&path) else {
                return Err(VarError::new(
                    VarErrorKind::Unknown,
                    format!("unknown function '{path}'"),
                )
                .at(start));
            };
            self.bump();
            let mut args = Vec::new();
            self.skip_ws();
            if self.peek() == Some(')') {
                self.bump();
            } else {
                loop {
                    args.push(self.parse_or(depth + 1)?);
                    self.skip_ws();
                    if self.peek() == Some(',') {
                        self.bump();
                        continue;
                    }
                    if self.peek() == Some(')') {
                        self.bump();
                        break;
                    }
                    return Err(self.syntax("expected ',' or ')' in function call"));
                }
            }
            self.validate_call_arity(function, &args, start)?;
            return Ok(Expr::Call(function, args));
        }
        self.pos = saved;
        if path == "true" {
            return Ok(Expr::Bool(true));
        }
        if path == "false" {
            return Ok(Expr::Bool(false));
        }
        if !valid_variable_path(&path) {
            return Err(
                VarError::new(VarErrorKind::Unknown, format!("unknown variable '{path}'"))
                    .at(start),
            );
        }
        Ok(Expr::Var(path))
    }

    fn validate_call_arity(
        &self,
        function: Function,
        args: &[Expr],
        start: usize,
    ) -> Result<(), VarError> {
        let ok = match function {
            Function::Min | Function::Max => !args.is_empty(),
            Function::Clamp | Function::If => args.len() == 3,
            Function::Abs | Function::Floor | Function::Ceil | Function::Round => args.len() == 1,
            Function::Pow => args.len() == 2,
        };
        if ok {
            Ok(())
        } else {
            Err(VarError::new(VarErrorKind::Syntax, "wrong number of function arguments").at(start))
        }
    }
}

fn valid_variable_path(path: &str) -> bool {
    if path == "workspace" {
        return true;
    }
    if let Some(field) = path.strip_prefix("input.") {
        return matches!(
            field,
            "path" | "duration_sec" | "sample_rate" | "channels" | "stem"
        );
    }
    if let Some(field) = path.strip_prefix("job.") {
        return matches!(field, "id" | "index");
    }
    if let Some(name) = path.strip_prefix("vars.") {
        return is_valid_name(name);
    }
    false
}

fn expr_depth(expr: &Expr) -> usize {
    match expr {
        Expr::Number(_) | Expr::Bool(_) | Expr::String(_) | Expr::Var(_) => 1,
        Expr::Unary(_, inner) => 1 + expr_depth(inner),
        Expr::Binary(_, left, right) => 1 + expr_depth(left).max(expr_depth(right)),
        Expr::Call(_, args) => 1 + args.iter().map(expr_depth).max().unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn context() -> Map<String, Value> {
        let mut context = Map::new();
        context.insert("input.duration_sec".into(), json!(1.352));
        context.insert("input.channels".into(), json!(2));
        context.insert("input.path".into(), json!("D:/in/clip.wav"));
        context.insert("job.id".into(), json!("short"));
        context.insert("job.index".into(), json!(0));
        context.insert("workspace".into(), json!("D:/work"));
        context
    }

    #[test]
    fn arithmetic_and_precedence_follow_f64_rules() {
        let value = evaluate_expression("1 + 2 * 3 - 4 / 2", &context()).unwrap();
        assert_eq!(value, json!(5.0));
        assert_eq!(
            evaluate_expression("-(1 + 2) * 3", &context()).unwrap(),
            json!(-9.0)
        );
        assert_eq!(
            evaluate_expression("7 % 4", &context()).unwrap(),
            json!(3.0)
        );
    }

    #[test]
    fn functions_cover_the_documented_set() {
        let ctx = context();
        assert_eq!(
            evaluate_expression("clamp(input.duration_sec * 0.12, 0.08, 0.45)", &ctx).unwrap(),
            json!(0.16224)
        );
        assert_eq!(
            evaluate_expression("min(0.045, input.duration_sec * 0.12)", &ctx).unwrap(),
            json!(0.045)
        );
        assert_eq!(
            evaluate_expression("max(2, 5, 3)", &ctx).unwrap(),
            json!(5.0)
        );
        assert_eq!(
            evaluate_expression("abs(-2) + floor(2.9) + ceil(2.1) + round(2.5)", &ctx).unwrap(),
            json!(10.0)
        );
        assert_eq!(
            evaluate_expression("if(input.channels == 2, 10, 20)", &ctx).unwrap(),
            json!(10.0)
        );
    }

    #[test]
    fn pow_converts_decibels_to_a_linear_multiplier() {
        let value = evaluate_expression("pow(10, -3 / 20)", &context()).unwrap();
        let value = value.as_f64().unwrap();
        assert!((value - 0.7079457843841379).abs() < 1e-12, "{value}");
        assert_eq!(
            evaluate_expression("pow(2, 3)", &context()).unwrap(),
            json!(8.0)
        );
        assert_eq!(
            evaluate_expression("pow(1, 2, 3)", &context())
                .unwrap_err()
                .kind,
            VarErrorKind::Syntax
        );
        assert_eq!(
            evaluate_expression("pow(10, 1000)", &context())
                .unwrap_err()
                .kind,
            VarErrorKind::Eval
        );
    }

    #[test]
    fn if_evaluates_only_the_selected_branch() {
        let value = evaluate_expression("if(false, 1 / 0, 7)", &context()).unwrap();
        assert_eq!(value, json!(7.0));
    }

    #[test]
    fn errors_have_stable_reasons() {
        let ctx = context();
        assert_eq!(
            evaluate_expression("1 / 0", &ctx).unwrap_err().kind,
            VarErrorKind::Eval
        );
        assert_eq!(
            evaluate_expression("vars.nope", &ctx).unwrap_err().kind,
            VarErrorKind::Unknown
        );
        assert_eq!(
            evaluate_expression("nope(1)", &ctx).unwrap_err().kind,
            VarErrorKind::Unknown
        );
        assert_eq!(
            evaluate_expression("1 + true", &ctx).unwrap_err().kind,
            VarErrorKind::Type
        );
        assert_eq!(
            evaluate_expression("clamp(1, 3, 2)", &ctx)
                .unwrap_err()
                .kind,
            VarErrorKind::Eval
        );
        assert_eq!(
            evaluate_expression("1 +", &ctx).unwrap_err().kind,
            VarErrorKind::Syntax
        );
    }

    #[test]
    fn expression_length_and_depth_are_bounded() {
        let ctx = context();
        let too_long = format!("1{}", " + 1".repeat(MAX_EXPR_BYTES));
        assert_eq!(
            evaluate_expression(&too_long, &ctx).unwrap_err().kind,
            VarErrorKind::Limit
        );
        let nested = format!("{}1{}", "(".repeat(40), ")".repeat(40));
        assert_eq!(
            evaluate_expression(&nested, &ctx).unwrap_err().kind,
            VarErrorKind::Limit
        );
    }

    #[test]
    fn var_specs_resolve_in_order_and_reject_forward_refs() {
        let mut ctx = context();
        let specs = vec![
            VarSpec {
                name: "a".into(),
                value: Some(json!(2)),
                expr: None,
            },
            VarSpec {
                name: "b".into(),
                value: None,
                expr: Some("vars.a * 3".into()),
            },
        ];
        let resolved = evaluate_var_specs(&specs, &mut ctx, "/jobs/0/vars").unwrap();
        assert_eq!(resolved["a"], json!(2));
        assert_eq!(resolved["b"], json!(6.0));
        let forward = vec![
            VarSpec {
                name: "a".into(),
                value: None,
                expr: Some("vars.b + 1".into()),
            },
            VarSpec {
                name: "b".into(),
                value: Some(json!(2)),
                expr: None,
            },
        ];
        let mut fresh = context();
        assert_eq!(
            evaluate_var_specs(&forward, &mut fresh, "/jobs/0/vars")
                .unwrap_err()
                .kind,
            VarErrorKind::Unknown
        );
    }

    #[test]
    fn var_specs_reject_duplicates_and_non_scalar_values() {
        let mut ctx = context();
        let duplicate = vec![
            VarSpec {
                name: "a".into(),
                value: Some(json!(1)),
                expr: None,
            },
            VarSpec {
                name: "a".into(),
                value: Some(json!(2)),
                expr: None,
            },
        ];
        assert_eq!(
            evaluate_var_specs(&duplicate, &mut ctx, "/jobs/0/vars")
                .unwrap_err()
                .kind,
            VarErrorKind::Duplicate
        );
        let invalid = vec![VarSpec {
            name: "a".into(),
            value: Some(json!([1])),
            expr: None,
        }];
        assert_eq!(
            evaluate_var_specs(&invalid, &mut ctx, "/jobs/0/vars")
                .unwrap_err()
                .kind,
            VarErrorKind::Type
        );
    }
}
