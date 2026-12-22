//! OSC 508, the Semantic Tree Protocol, passed through zellij.
//!
//! zellij is an aware multiplexer (spec §10.2): a terminal to the program
//! in each pane, and a program to the terminal each client runs in.
//!
//! - [`PaneSession`] is the terminal side, one per pane. It answers the
//!   pane's queries, keeps its session modes and assembles its tree.
//! - [`Mux`] is the program side, one per server. For each client it
//!   composes the trees of the panes that client can see into one tree,
//!   sends it to the client's terminal as OSC 508 alongside the frame,
//!   and routes that terminal's demand and actions back to the panes.
//!
//! Section numbers refer to draft 0.3.12 of the specification,
//! <https://osc508.github.io/spec/>.
//!
//! Trees are text programs wrote, so nothing here logs their content
//! (spec §12.4). Debug logging records counts and ids only.

use crate::panes::PaneId;
use base64::Engine;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MODE_TREES: u16 = 2508;
pub const MODE_ACTIONS: u16 = 2509;
pub const MODE_TEXT_ACTIONS: u16 = 2510;

/// The least a terminal accepts (spec §13), which is what zellij assumes
/// of the terminal its client runs in until it says otherwise.
const MIN_CHUNK_KIB: usize = 4;
const MIN_MSG_KIB: usize = 256;
const MIN_NODES: usize = 2000;

/// What zellij accepts from a pane (spec §5.1, §13).
const CHUNK_KIB: usize = 4;
const MSG_KIB: usize = 1024;
const MAX_NODES: usize = 10_000;
const MAX_DEPTH: usize = 64;
const MAX_CHILDREN: usize = 2000;
const MAX_LABEL: usize = 1024;
const MAX_VALUE: usize = 16 * 1024;
const MAX_ANNOUNCE: usize = 1024;
const MAX_CUSTOM_ACTIONS: usize = 16;
const CHUNK_GAP: Duration = Duration::from_secs(1);
/// Asking again for a full tree after a rejected update (spec §8.4).
const RETRY_FIRST: Duration = Duration::from_secs(2);
const RETRY_LONGEST: Duration = Duration::from_secs(60);
const RETRY_AFTER_REJECTED_FULL: Duration = Duration::from_secs(10);
const MAX_REJECTED_FULL: u8 = 3;
/// numeric actions, text actions, bounds used (spec §5.1).
const FLAGS: u32 = 1 | 2 | 4;

const NUMERIC_ACTIONS: [&str; 12] = [
    "click",
    "focus",
    "expand",
    "collapse",
    "increment",
    "decrement",
    "scroll_into_view",
    "scroll_up",
    "scroll_down",
    "show_context_menu",
    "dismiss",
    "custom",
];
const TEXT_ACTIONS: [&str; 2] = ["set_value", "set_selection"];
/// The code of `custom`, which comes with the id of a custom action.
const CUSTOM_ACTION: u16 = 12;

fn action_name(code: u16) -> Option<&'static str> {
    NUMERIC_ACTIONS
        .get((code as usize).checked_sub(1)?)
        .copied()
}

/// `demand` because a consumer started wanting the tree (reason 0).
fn demand_bytes() -> Vec<u8> {
    b"\x1b[?508;2y".to_vec()
}

/// `demand` to resynchronise after rejecting an update (reason 1, spec §8.4).
fn resync_bytes() -> Vec<u8> {
    b"\x1b[?508;2;1y".to_vec()
}

fn idle_bytes() -> Vec<u8> {
    b"\x1b[?508;3y".to_vec()
}

// ---------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------

/// One program's tree, as the terminal side stores it (spec §7, §8).
#[derive(Debug, Clone, Default)]
pub struct Tree {
    /// Shared between a tree and the one an update makes of it.
    pub nodes: HashMap<u32, Arc<Map<String, Value>>>,
    pub root: u32,
    pub focus: u32,
    pub name: String,
    pub presentation: String,
    /// `{"rows": n, "cursor": k}` for inline programs.
    pub region: Option<(usize, Option<usize>)>,
    pub seq: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    Seq,
    Invalid,
}

/// A JSON number without a fraction, however it's written: `2.0` is 2.
fn integer(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| {
        let n = value.as_f64()?;
        (n.fract() == 0.0 && n.abs() < 2f64.powi(53)).then_some(n as i64)
    })
}

fn count(value: &Value) -> Option<u32> {
    integer(value).and_then(|n| u32::try_from(n).ok())
}

fn node_id(value: &Value) -> Option<u32> {
    count(value).filter(|id| *id >= 1)
}

fn id_list(node: &Map<String, Value>, key: &str) -> Vec<u32> {
    node.get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(node_id).collect())
        .unwrap_or_default()
}

/// Text a program wrote, made safe to pass on, or `None` if it has a
/// control character, which means its message is to be discarded (spec
/// §12.1). Newlines and tabs are fine where text may span lines.
fn clean(text: &str, keep_lines: bool) -> Option<String> {
    let is_allowed = |c: char| !c.is_control() || (keep_lines && matches!(c, '\n' | '\t'));
    text.chars()
        .all(is_allowed)
        .then(|| sanitize(text, keep_lines))
}

/// Text zellij has from elsewhere, such as a title or the contents of a
/// pane, without what a tree may not carry. Bidirectional overrides become
/// U+200B rather than going, so caret offsets still line up.
fn sanitize(text: &str, keep_lines: bool) -> String {
    text.chars()
        .filter(|c| !c.is_control() || (keep_lines && matches!(c, '\n' | '\t')))
        .map(|c| match c {
            '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => '\u{200B}',
            c => c,
        })
        .collect()
}

/// What one field of a node holds (spec §7.3).
#[derive(Debug, Clone, Copy)]
enum Field {
    /// A string of at most this many bytes, on one line.
    Text(usize),
    /// `value`, which may span lines in some nodes.
    Value,
    Bool,
    /// `true`, `false` or `"mixed"`.
    Checked,
    Number,
    /// An integer from 0.
    Count,
    /// An integer from 1, such as `pos` and `level`.
    Ordinal,
    Id,
    Ids,
    Actions,
    CustomActions,
    Live,
    Sel,
    Bounds,
}

fn field(key: &str) -> Option<Field> {
    Some(match key {
        "active" => Field::Id,
        "label" | "description" | "placeholder" | "lang" => Field::Text(MAX_LABEL),
        "value" => Field::Value,
        "labelled_by" | "described_by" | "controls" => Field::Ids,
        "actions" => Field::Actions,
        "custom_actions" => Field::CustomActions,
        "selected" | "expanded" | "pressed" | "busy" | "disabled" | "hidden" | "required"
        | "invalid" | "multiline" | "multiselectable" | "readonly" => Field::Bool,
        "checked" => Field::Checked,
        "num" | "min" | "max" | "step" => Field::Number,
        "size" | "rows" | "cols" | "row" | "col" => Field::Count,
        "pos" | "level" => Field::Ordinal,
        "live" => Field::Live,
        "sel" => Field::Sel,
        "bounds" => Field::Bounds,
        _ => return None,
    })
}

/// A string within `limit` bytes, made safe. `Err` if it breaks a limit or
/// has a control character, which costs the whole update (spec §12.1).
fn clean_text(text: &str, limit: usize, keep_lines: bool) -> Result<Value, Rejection> {
    if text.len() > limit {
        return Err(Rejection::Invalid);
    }
    clean(text, keep_lines)
        .map(Value::String)
        .ok_or(Rejection::Invalid)
}

/// One field of a node as zellij passes it on: `Ok(None)` if it can't be
/// used and is to be left out. The composed tree goes to terminals that
/// reject a whole update for one bad field, so a field zellij can't vouch
/// for must not reach them, or one pane's program would take every pane's
/// tree away. Leaving out just the field keeps the rest of that pane's.
fn check_field(kind: Field, value: &Value, keep_lines: bool) -> Result<Option<Value>, Rejection> {
    let checked = match (kind, value) {
        (Field::Text(limit), Value::String(text)) => Some(clean_text(text, limit, false)?),
        (Field::Value, Value::String(text)) => Some(clean_text(text, MAX_VALUE, keep_lines)?),
        (Field::Bool, Value::Bool(_)) => Some(value.clone()),
        (Field::Checked, Value::Bool(_)) => Some(value.clone()),
        (Field::Checked, Value::String(s)) if s == "mixed" => Some(value.clone()),
        (Field::Number, Value::Number(_)) => Some(value.clone()),
        (Field::Count, _) => count(value).map(Value::from),
        (Field::Ordinal, _) => count(value).filter(|n| *n >= 1).map(Value::from),
        (Field::Id, _) => node_id(value).map(Value::from),
        (Field::Ids, Value::Array(ids)) => Some(ids.iter().filter_map(node_id).collect()),
        (Field::Actions, Value::Array(actions)) => {
            let mut kept = vec![];
            for action in actions {
                if let Value::String(action) = action {
                    let action = clean_text(action, MAX_LABEL, false)?;
                    let known = |name: &str| {
                        NUMERIC_ACTIONS.contains(&name) || TEXT_ACTIONS.contains(&name)
                    };
                    if action.as_str().is_some_and(known) {
                        kept.push(action);
                    }
                }
            }
            Some(Value::Array(kept))
        },
        (Field::CustomActions, Value::Array(actions)) => {
            if actions.len() > MAX_CUSTOM_ACTIONS {
                return Err(Rejection::Invalid);
            }
            let mut kept = vec![];
            for action in actions {
                let id = action
                    .get("id")
                    .and_then(count)
                    .filter(|id| (1..=u16::MAX as u32).contains(id));
                if let (Some(id), Some(Value::String(label))) = (id, action.get("label")) {
                    let label = clean_text(label, MAX_LABEL, false)?;
                    kept.push(serde_json::json!({"id": id, "label": label}));
                }
            }
            Some(Value::Array(kept))
        },
        (Field::Live, Value::String(live)) => ["off", "polite", "assertive"]
            .contains(&live.as_str())
            .then(|| value.clone()),
        (Field::Sel, Value::Object(sel)) => {
            match (
                sel.get("anchor").and_then(count),
                sel.get("focus").and_then(count),
            ) {
                (Some(anchor), Some(focus)) => {
                    Some(serde_json::json!({"anchor": anchor, "focus": focus}))
                },
                _ => None,
            }
        },
        (Field::Bounds, Value::Array(b)) if b.len() == 4 => {
            let at = |i: usize| integer(&b[i]).filter(|n| n.abs() <= 65535);
            let size = |i: usize| integer(&b[i]).filter(|n| (0..=65535).contains(n));
            match (at(0), at(1), size(2), size(3)) {
                (Some(col), Some(row), Some(cols), Some(rows)) => {
                    Some(serde_json::json!([col, row, cols, rows]))
                },
                _ => None,
            }
        },
        _ => None,
    };
    Ok(checked)
}

/// Check one node of an update, and make its text safe. Fields that can't
/// be used are left out, including those the spec doesn't define (§7.3
/// has terminals ignore them anyway). Only what the tree's structure
/// depends on, a limit or a control character rejects the update.
fn clean_node(node: &Map<String, Value>) -> Result<(u32, Map<String, Value>), Rejection> {
    let id = node.get("id").and_then(node_id).ok_or(Rejection::Invalid)?;
    let children = match node.get("children") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(children)) => children
            .iter()
            .map(|child| node_id(child).ok_or(Rejection::Invalid))
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(Rejection::Invalid),
    };
    if children.len() > MAX_CHILDREN {
        return Err(Rejection::Invalid);
    }
    let role = match node.get("role") {
        Some(Value::String(role)) => clean_text(role, MAX_LABEL, false)?,
        _ => Value::from("generic"),
    };
    let keep_lines = node.get("multiline") == Some(&Value::Bool(true))
        || matches!(
            role.as_str(),
            Some("document" | "code" | "log" | "terminal")
        );
    let mut cleaned = Map::new();
    cleaned.insert("id".into(), id.into());
    cleaned.insert("role".into(), role);
    if !children.is_empty() {
        cleaned.insert("children".into(), children.into());
    }
    for (key, value) in node {
        if let Some(kind) = field(key) {
            if let Some(value) = check_field(kind, value, keep_lines)? {
                cleaned.insert(key.clone(), value);
            }
        }
    }
    // Any mistake in `protected` counts as true, so it can't expose a
    // secret (spec §12.3).
    let protected = !matches!(
        node.get("protected"),
        None | Some(Value::Null | Value::Bool(false))
    );
    if protected {
        cleaned.insert("protected".into(), true.into());
        cleaned.remove("value");
        cleaned.remove("sel");
    }
    Ok((id, cleaned))
}

impl Tree {
    /// The rows of its pane an inline program's tree describes, given the
    /// row the pane's cursor is on (spec §7.5). `None` for fullscreen
    /// programs, and for a region that would start above the pane.
    pub fn region_rows(&self, cursor_row: usize) -> Option<std::ops::Range<usize>> {
        let (rows, cursor) = self.region?;
        let top = cursor_row.checked_sub(cursor.unwrap_or(rows.saturating_sub(1)))?;
        Some(top..top + rows)
    }

    /// Apply an update payload (spec §8.3). On error the tree is unchanged.
    pub fn apply(&mut self, update: &Map<String, Value>, full: bool) -> Result<(), Rejection> {
        // What can't be used counts as absent, unless the tree depends on
        // it (spec §8.6 as drafted).
        let get = |key: &str| update.get(key).filter(|v| !v.is_null());
        let seq = get("seq")
            .and_then(integer)
            .and_then(|seq| u64::try_from(seq).ok())
            .ok_or(Rejection::Invalid)?;
        if !full && Some(seq) != self.seq.checked_add(1) {
            return Err(Rejection::Seq);
        }
        let mut next = if full { Tree::default() } else { self.clone() };
        next.seq = seq;
        match get("root") {
            Some(root) => next.root = node_id(root).ok_or(Rejection::Invalid)?,
            None if full => return Err(Rejection::Invalid),
            None => {},
        }
        // A focus that names no node falls back to the root below.
        match get("focus").and_then(integer) {
            Some(focus) => next.focus = u32::try_from(focus).unwrap_or(0),
            None if full => return Err(Rejection::Invalid),
            None => {},
        }
        match get("name") {
            Some(Value::String(name)) => {
                next.name = Some(name.as_str())
                    .filter(|name| name.len() <= MAX_LABEL)
                    .and_then(|name| clean(name, false))
                    .ok_or(Rejection::Invalid)?;
            },
            _ if full => return Err(Rejection::Invalid),
            _ => {},
        }
        match get("presentation").and_then(|p| p.as_str()) {
            Some(p @ ("replace" | "supplement")) => next.presentation = p.to_owned(),
            _ => {},
        }
        match update.get("region") {
            Some(Value::Null) => next.region = None,
            Some(Value::Object(region)) => {
                let rows = region
                    .get("rows")
                    .and_then(count)
                    .filter(|rows| (1..=65535).contains(rows));
                if let Some(rows) = rows {
                    let cursor = region
                        .get("cursor")
                        .and_then(count)
                        .filter(|cursor| *cursor < rows);
                    next.region = Some((rows as usize, cursor.map(|c| c as usize)));
                }
            },
            _ => {},
        }
        let list = |key: &str| match get(key) {
            None => Ok(&[][..]),
            Some(Value::Array(list)) => Ok(list.as_slice()),
            Some(_) => Err(Rejection::Invalid),
        };
        let mut sent = HashSet::new();
        for node in list("nodes")? {
            let (id, node) = clean_node(node.as_object().ok_or(Rejection::Invalid)?)?;
            if !sent.insert(id) {
                return Err(Rejection::Invalid);
            }
            next.nodes.insert(id, Arc::new(node));
        }
        for id in list("removed")? {
            let id = integer(id).ok_or(Rejection::Invalid)?;
            if let Ok(id) = u32::try_from(id) {
                next.nodes.remove(&id);
            }
        }
        // Walk from the root: every child must exist and have one parent,
        // and whatever isn't reached is dropped.
        let mut reached: HashSet<u32> = HashSet::new();
        let mut queue = VecDeque::from([(next.root, 1usize)]);
        if !next.nodes.contains_key(&next.root) {
            return Err(Rejection::Invalid);
        }
        reached.insert(next.root);
        while let Some((id, depth)) = queue.pop_front() {
            if depth > MAX_DEPTH {
                return Err(Rejection::Invalid);
            }
            for child in id_list(&next.nodes[&id], "children") {
                if !next.nodes.contains_key(&child) || !reached.insert(child) {
                    return Err(Rejection::Invalid);
                }
                queue.push_back((child, depth + 1));
            }
        }
        next.nodes.retain(|id, _| reached.contains(id));
        if next.nodes.len() > MAX_NODES {
            return Err(Rejection::Invalid);
        }
        if !next.nodes.contains_key(&next.focus) {
            next.focus = next.root;
        }
        if next.presentation.is_empty() {
            next.presentation = "replace".to_owned();
        }
        *self = next;
        Ok(())
    }
}

// ---------------------------------------------------------------------
// The pane side: zellij as the terminal
// ---------------------------------------------------------------------

/// A message some of whose chunks are in.
#[derive(Debug, Clone)]
struct Assembly {
    group: u32,
    /// The index the next chunk must have.
    next: u32,
    full: bool,
    base64: Vec<u8>,
    last: Instant,
}

#[derive(Debug, Clone)]
pub struct Announcement {
    pub text: String,
    pub assertive: bool,
}

/// OSC 508 state for one pane (spec §6). Lives in the pane's grid.
#[derive(Debug, Clone, Default)]
pub struct PaneSession {
    pub enabled: bool,
    pub actions: bool,
    pub text_actions: bool,
    /// The session started on the alternate screen, so leaving it ends
    /// the session (spec §6.5).
    pub started_in_alt: bool,
    pub tree: Option<Tree>,
    /// Bumped on every change to `tree`, so composition can tell.
    pub generation: u64,
    /// Whether some consumer wants this pane's tree. Set by [`Mux`].
    pub wanted: bool,
    /// A demand is outstanding and incremental updates are ignored until
    /// a full one arrives (spec §8.4).
    awaiting_full: bool,
    /// When to send `demand` again if no full tree has come (spec §8.4).
    retry: Option<Retry>,
    /// Full trees rejected this session.
    rejected_full: u8,
    /// The pane's foreground process group when the session started, so
    /// zellij can tell when the program that enabled it has gone (§6.5).
    process_group: Option<i32>,
    assembly: Option<Assembly>,
    pub announcements: Vec<Announcement>,
}

#[derive(Debug, Clone, Copy)]
struct Retry {
    at: Instant,
    /// How long to wait after `at` for the retry after that.
    then: Duration,
}

impl PaneSession {
    /// DECRQM for one of our modes. `None` for modes that aren't ours.
    pub fn report_mode(&self, mode: u16) -> Option<Vec<u8>> {
        let set = match mode {
            MODE_TREES => self.enabled,
            MODE_ACTIONS => self.enabled && self.actions,
            MODE_TEXT_ACTIONS => self.enabled && self.text_actions,
            _ => return None,
        };
        let ps = if set { 1 } else { 2 };
        Some(format!("\x1b[?{};{}$y", mode, ps).into_bytes())
    }

    /// DECSET / DECRST of one of our modes. Returns replies for the pane,
    /// or `None` if the mode isn't ours.
    pub fn set_mode(&mut self, mode: u16, on: bool, in_alt_screen: bool) -> Option<Vec<Vec<u8>>> {
        let mut replies = vec![];
        match (mode, on) {
            (MODE_TREES, true) => {
                self.end();
                self.enabled = true;
                self.started_in_alt = in_alt_screen;
                replies.push(
                    format!(
                        "\x1b[?508;1;1;{};{};{};{}y",
                        CHUNK_KIB, MSG_KIB, MAX_NODES, FLAGS
                    )
                    .into_bytes(),
                );
                if self.wanted {
                    self.awaiting_full = true;
                    replies.push(demand_bytes());
                }
            },
            (MODE_TREES, false) => self.end(),
            (MODE_ACTIONS, on) => self.actions = on && self.enabled,
            (MODE_TEXT_ACTIONS, on) => self.text_actions = on && self.enabled,
            _ => return None,
        }
        Some(replies)
    }

    /// End the session without telling the program (spec §6.5).
    pub fn end(&mut self) {
        if self.tree.is_some() {
            self.generation += 1;
        }
        let wanted = self.wanted;
        let generation = self.generation;
        *self = PaneSession {
            wanted,
            generation,
            ..Default::default()
        };
    }

    /// Consumers started or stopped wanting this pane's tree. Returns what
    /// to write to the pane.
    pub fn set_wanted(&mut self, wanted: bool) -> Option<Vec<u8>> {
        if wanted == self.wanted {
            return None;
        }
        self.wanted = wanted;
        if !self.enabled {
            return None;
        }
        // Only demands that resynchronise are asked again (spec §8.4).
        self.retry = None;
        if wanted {
            self.awaiting_full = true;
            Some(demand_bytes())
        } else {
            self.awaiting_full = false;
            Some(idle_bytes())
        }
    }

    /// The pane's foreground process group, sampled as its output comes
    /// in. The first one seen is the program's. When another takes over,
    /// such as the shell after the program crashed, the session ends
    /// (spec §6.5), so a dead program's tree can't hide the shell.
    pub fn check_process_group(&mut self, current: Option<i32>) {
        let Some(current) = current.filter(|_| self.enabled) else {
            return;
        };
        match self.process_group {
            None => self.process_group = Some(current),
            Some(owner) if owner != current => {
                log::debug!("osc508: the program that enabled the session has gone");
                self.end();
            },
            Some(_) => {},
        }
    }

    /// When [`Self::poll_retry`] next has something to send.
    pub fn next_retry(&self) -> Option<Instant> {
        self.retry
            .filter(|_| self.enabled && self.wanted)
            .map(|retry| retry.at)
    }

    /// `demand` again, if a full tree is overdue (spec §8.4).
    pub fn poll_retry(&mut self, now: Instant) -> Option<Vec<u8>> {
        let retry = self.retry.filter(|retry| now >= retry.at)?;
        if !self.enabled || !self.wanted {
            self.retry = None;
            return None;
        }
        self.awaiting_full = true;
        self.retry = Some(Retry {
            at: now + retry.then,
            then: (retry.then * 2).min(RETRY_LONGEST),
        });
        Some(resync_bytes())
    }

    /// An `OSC 508` from the pane. `params` are the `;`-separated fields
    /// after `508`. Returns replies for the pane.
    pub fn osc(&mut self, params: &[&[u8]]) -> Vec<Vec<u8>> {
        if !self.enabled {
            return vec![];
        }
        let Some(pairs) = params.first() else {
            return vec![];
        };
        let mut t = "";
        let (mut group, mut index, mut more, mut full) = (None, None, false, false);
        for pair in pairs.split(|b| *b == b':') {
            let Ok(pair) = std::str::from_utf8(pair) else {
                continue;
            };
            let Some((key, value)) = pair.split_once('=') else {
                continue;
            };
            match key {
                "t" => t = value,
                "i" => group = value.parse::<u32>().ok(),
                "n" => index = value.parse::<u32>().ok(),
                "m" => more = value == "1",
                "f" => full = value == "1",
                _ => {},
            }
        }
        let payload = params.get(1).copied().unwrap_or_default();
        match t {
            "clear" => {
                if self.tree.take().is_some() {
                    self.generation += 1;
                }
                vec![]
            },
            "update" => {
                if full {
                    // A full tree is on its way: give it time to arrive.
                    if let Some(retry) = &mut self.retry {
                        retry.at = retry.at.max(Instant::now() + RETRY_FIRST);
                    }
                }
                let Some(base64) = self.reassemble(group, index, more, full, payload) else {
                    return vec![];
                };
                self.receive_update(&base64, full)
            },
            "announce" => {
                if let Some(Value::Object(message)) = decode(payload) {
                    if let Some(text) = message.get("text").and_then(|t| t.as_str()) {
                        if text.len() > MAX_ANNOUNCE || self.announcements.len() >= 8 {
                            return vec![];
                        }
                        if let Some(text) = clean(text, false) {
                            self.announcements.push(Announcement {
                                text,
                                assertive: message.get("priority")
                                    == Some(&Value::String("assertive".into())),
                            });
                        }
                    }
                }
                vec![]
            },
            _ => vec![],
        }
    }

    /// Chunking (spec §3.3). Returns the whole base64 text once the last
    /// chunk is in. A message that loses a chunk is discarded, and so is
    /// the rest of it, since those chunks aren't the next ones any more.
    fn reassemble(
        &mut self,
        group: Option<u32>,
        index: Option<u32>,
        more: bool,
        full: bool,
        payload: &[u8],
    ) -> Option<Vec<u8>> {
        let now = Instant::now();
        // Whatever doesn't continue an unfinished message discards it.
        let unfinished = self.assembly.take().filter(|a| {
            Some(a.group) == group
                && Some(a.next) == index
                && a.full == full
                && now.duration_since(a.last) <= CHUNK_GAP
        });
        if index.is_none() && !more {
            // The whole message is in this one sequence.
            return Some(payload.to_vec());
        }
        let (Some(group), Some(index)) = (group, index) else {
            return None;
        };
        let mut assembly = match unfinished {
            Some(assembly) => assembly,
            None if index == 0 => Assembly {
                group,
                next: 0,
                full,
                base64: vec![],
                last: now,
            },
            None => return None,
        };
        assembly.base64.extend_from_slice(payload);
        if assembly.base64.len() > MSG_KIB * 1024 * 4 / 3 + 4 {
            return None;
        }
        if !more {
            return Some(assembly.base64);
        }
        assembly.next += 1;
        assembly.last = now;
        self.assembly = Some(assembly);
        None
    }

    fn receive_update(&mut self, base64: &[u8], full_flag: bool) -> Vec<Vec<u8>> {
        let Some(Value::Object(update)) = decode(base64) else {
            // Incomplete: an outstanding demand stays unanswered.
            return vec![];
        };
        let full = update.get("full") == Some(&Value::Bool(true));
        if full != full_flag {
            return vec![];
        }
        if !full && self.awaiting_full {
            return vec![];
        }
        let mut tree = self.tree.clone().unwrap_or_default();
        match tree.apply(&update, full) {
            Ok(()) => {
                self.tree = Some(tree);
                self.generation += 1;
                if full {
                    self.awaiting_full = false;
                    self.retry = None;
                }
                vec![]
            },
            Err(reason) if !full => {
                log::debug!("osc508: rejected incremental update ({:?})", reason);
                if !self.wanted {
                    // The next demand gets a full tree anyway.
                    return vec![];
                }
                self.awaiting_full = true;
                self.retry = Some(Retry {
                    at: Instant::now() + RETRY_FIRST,
                    then: RETRY_FIRST * 2,
                });
                vec![resync_bytes()]
            },
            Err(reason) => {
                // Never demand straight back for a rejected full tree
                // (spec §8.4): the program would build the same one.
                log::debug!("osc508: rejected full update ({:?})", reason);
                if self.tree.take().is_some() {
                    self.generation += 1;
                }
                // Ignore the incremental updates that build on it, and ask
                // once more later, at most three times (spec §8.4).
                self.awaiting_full = true;
                self.retry = None;
                if self.wanted && self.rejected_full < MAX_REJECTED_FULL {
                    self.rejected_full += 1;
                    self.retry = Some(Retry {
                        at: Instant::now() + RETRY_AFTER_REJECTED_FULL,
                        then: RETRY_FIRST,
                    });
                }
                vec![]
            },
        }
    }

    /// Whether the pane's program can be sent this action: the node lists
    /// it, and the program set the mode it's delivered with (spec §9).
    pub fn accepts(&self, node: u32, action: &str) -> bool {
        let delivers = if TEXT_ACTIONS.contains(&action) {
            self.text_actions
        } else {
            self.actions
        };
        delivers
            && self
                .list(node, "actions")
                .iter()
                .any(|a| a.as_str() == Some(action))
    }

    /// The same for a custom action.
    fn accepts_custom(&self, node: u32, custom: u16) -> bool {
        self.actions
            && self
                .list(node, "custom_actions")
                .iter()
                .any(|a| a.get("id").and_then(|id| id.as_u64()) == Some(custom.into()))
    }

    fn list(&self, node: u32, key: &str) -> &[Value] {
        self.tree
            .as_ref()
            .and_then(|tree| tree.nodes.get(&node)?.get(key)?.as_array())
            .map_or(&[], |list| list.as_slice())
    }

    /// The bytes that carry out an action from a client's terminal, unless
    /// the program no longer accepts it.
    pub fn act(&self, action: &PaneAction) -> Option<Vec<u8>> {
        let accepted = match action {
            PaneAction::Numeric {
                node,
                code: CUSTOM_ACTION,
                custom,
            } => self.accepts_custom(*node, (*custom)?),
            PaneAction::Numeric { node, code, .. } => self.accepts(*node, action_name(*code)?),
            PaneAction::Text { node, action, .. } => self.accepts(*node, action),
        };
        accepted.then(|| action.to_bytes())
    }
}

fn decode(base64: &[u8]) -> Option<Value> {
    let text: Vec<u8> = base64.iter().copied().filter(|b| *b != b'=').collect();
    let json = base64::engine::general_purpose::STANDARD_NO_PAD
        .decode(text)
        .ok()?;
    if json.len() > MSG_KIB * 1024 {
        return None;
    }
    serde_json::from_slice(&json).ok()
}

fn encode(json: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD_NO_PAD.encode(json)
}

// ---------------------------------------------------------------------
// The client side: zellij as the program
// ---------------------------------------------------------------------

/// What one client can see, gathered by Screen for [`Mux::compose`].
pub struct View<'a> {
    pub session_name: String,
    pub tabs: Vec<TabView>,
    pub panes: Vec<PaneView<'a>>,
    pub focused: Option<PaneId>,
}

pub struct TabView {
    pub id: usize,
    pub name: String,
    pub active: bool,
}

/// A pane's visible text, and where its cursor is in it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PaneText {
    pub text: String,
    /// The cursor, in code points into `text` (spec §7.8).
    pub caret: Option<usize>,
}

pub struct PaneView<'a> {
    pub id: PaneId,
    pub title: String,
    pub x: usize,
    pub y: usize,
    pub cols: usize,
    pub rows: usize,
    pub cursor_row: Option<usize>,
    pub session: Option<&'a PaneSession>,
    /// The pane's text, leaving out these rows. Only called for panes
    /// whose text goes into the tree, since reading it isn't free.
    pub text: Box<dyn Fn(Option<std::ops::Range<usize>>) -> PaneText + 'a>,
}

/// What a composed node stands for, so actions can be routed back.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Key {
    Root,
    TabList,
    Tab(usize),
    TabPanel,
    Pane(PaneId),
    /// The text of a pane whose tree is a `supplement`.
    PaneText(PaneId),
    Node(PaneId, u32),
}

/// An action on a node of one pane's own tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaneAction {
    Numeric {
        node: u32,
        code: u16,
        custom: Option<u16>,
    },
    Text {
        node: u32,
        action: &'static str,
        /// Still in base64.
        payload: Vec<u8>,
    },
}

impl PaneAction {
    fn to_bytes(&self) -> Vec<u8> {
        match self {
            PaneAction::Numeric { node, code, custom } => {
                let custom = custom.map(|id| format!(";{}", id)).unwrap_or_default();
                format!(
                    "\x1b[?508;4;{};{};{}{}y",
                    node >> 16,
                    node & 0xffff,
                    code,
                    custom
                )
                .into_bytes()
            },
            PaneAction::Text {
                node,
                action,
                payload,
            } => {
                let mut bytes =
                    format!("\x1b]508;t=action:node={}:do={};", node, action).into_bytes();
                bytes.extend(payload.iter().filter(|b| b.is_ascii_graphic()));
                bytes.extend_from_slice(b"\x1b\\");
                bytes
            },
        }
    }
}

/// What an action on a composed node turns into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Routed {
    /// Pass it to the program in this pane.
    ToPane(PaneId, PaneAction),
    /// Show the tab with this id to the client.
    GoToTab(usize),
    /// Focus this pane for the client.
    FocusPane(PaneId),
}

#[derive(Debug)]
struct ClientState {
    /// The client's terminal said it supports OSC 508.
    supported: bool,
    /// Its terminal has a consumer that wants trees.
    demand: bool,
    /// The next update must be a full tree.
    need_full: bool,
    sent_tree: bool,
    /// Incremental updates went out since the last full one.
    sent_incremental: bool,
    /// Times the terminal asked to resynchronise after incremental updates.
    resyncs: u8,
    /// Send only full updates from now on (spec §8.4).
    full_only: bool,
    seq: u64,
    focus: u32,
    last: Nodes,
    /// The terminal's limits (spec §5.1), the minimums until it says.
    chunk: usize,
    max_msg: usize,
    max_nodes: usize,
    next_group: u32,
    /// The nodes of the last composed tree, by composed id.
    keys: HashSet<u32>,
}

impl Default for ClientState {
    fn default() -> Self {
        ClientState {
            supported: false,
            demand: false,
            need_full: false,
            sent_tree: false,
            sent_incremental: false,
            resyncs: 0,
            full_only: false,
            seq: 0,
            focus: 0,
            last: Nodes::new(),
            chunk: MIN_CHUNK_KIB * 1024,
            max_msg: MIN_MSG_KIB * 1024,
            max_nodes: MIN_NODES,
            next_group: 0,
            keys: HashSet::new(),
        }
    }
}

/// Composed nodes by composed id. Those that didn't change since the last
/// frame are the same allocation, so comparing two of these is cheap.
type Nodes = HashMap<u32, Arc<Value>>;

/// An update to a client's terminal (spec §8.1).
#[derive(Serialize)]
struct Update<'a> {
    seq: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    full: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    root: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presentation: Option<&'a str>,
    focus: u32,
    nodes: Vec<&'a Value>,
}

/// Everything the nodes of a grafted tree depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraftKey {
    generation: u64,
    actions: bool,
    text_actions: bool,
    /// The pane's column, row, columns and rows.
    area: [usize; 4],
    /// The row the program's bounds count from.
    origin_row: Option<usize>,
}

/// One pane's tree under composed ids. Kept between frames, since most of
/// them change no tree at all.
#[derive(Debug)]
struct Graft {
    key: GraftKey,
    root: u32,
    /// The composed id of the program's focus, if it was kept.
    focus: Option<u32>,
    nodes: Vec<(u32, Arc<Value>)>,
}

/// The composer: one per server.
#[derive(Debug, Default)]
pub struct Mux {
    ids: HashMap<Key, u32>,
    keys: HashMap<u32, Key>,
    next_id: u32,
    clients: HashMap<u32, ClientState>,
    grafts: HashMap<PaneId, Graft>,
}

/// One parsed message from a client's terminal.
#[derive(Debug, Clone, PartialEq)]
pub enum FromHost {
    Capabilities {
        chunk_kib: usize,
        msg_kib: usize,
        nodes: usize,
    },
    Demand {
        /// Reason 1: the terminal rejected an update (spec §8.4).
        resync: bool,
    },
    Idle,
    Action {
        node: u32,
        action: u16,
        custom: Option<u16>,
    },
    TextAction {
        node: u32,
        action: String,
        payload: Vec<u8>,
    },
}

impl FromHost {
    pub fn parse(raw: &[u8]) -> Option<FromHost> {
        if let Some(rest) = raw.strip_prefix(b"\x1b[?508;") {
            let body = std::str::from_utf8(rest.strip_suffix(b"y")?).ok()?;
            let p: Vec<u16> = body
                .split(';')
                .map(|x| x.parse())
                .collect::<Result<_, _>>()
                .ok()?;
            let limit = |i: usize, minimum: usize| {
                p.get(i).map_or(minimum, |n| usize::from(*n).max(minimum))
            };
            return match p.first()? {
                1 => Some(FromHost::Capabilities {
                    chunk_kib: limit(2, MIN_CHUNK_KIB),
                    msg_kib: limit(3, MIN_MSG_KIB),
                    nodes: limit(4, MIN_NODES),
                }),
                2 => Some(FromHost::Demand {
                    resync: p.get(1) == Some(&1),
                }),
                3 => Some(FromHost::Idle),
                4 => Some(FromHost::Action {
                    node: u32::from(*p.get(1)?) << 16 | u32::from(*p.get(2)?),
                    action: *p.get(3)?,
                    custom: p.get(4).copied(),
                }),
                _ => None,
            };
        }
        // OSC 508 ; t=action:node=N:do=NAME ; base64  (mode 2510)
        let body = raw.strip_prefix(b"\x1b]508;")?;
        let body = body
            .strip_suffix(b"\x1b\\")
            .or_else(|| body.strip_suffix(b"\x07"))
            .unwrap_or(body);
        let mut fields = body.splitn(2, |b| *b == b';');
        let pairs = std::str::from_utf8(fields.next()?).ok()?;
        let payload = fields.next().unwrap_or_default().to_vec();
        let (mut t, mut node, mut action) = ("", None, None);
        for pair in pairs.split(':') {
            match pair.split_once('=') {
                Some(("t", v)) => t = v,
                Some(("node", v)) => node = v.parse().ok(),
                Some(("do", v)) => action = Some(v.to_owned()),
                _ => {},
            }
        }
        if t != "action" {
            return None;
        }
        Some(FromHost::TextAction {
            node: node?,
            action: action?,
            payload,
        })
    }
}

/// A pane's text as the `value` of a `terminal` node: the end of it, if
/// it's too long, since that's where the prompt and the newest output are.
fn terminal_value(pane_text: PaneText) -> (String, Option<usize>) {
    // Control characters become spaces rather than going, and overrides
    // become U+200B (spec §12.1), so the caret still lines up.
    let text: Vec<char> = pane_text
        .text
        .chars()
        .map(|c| match c {
            '\n' | '\t' => c,
            c if c.is_control() => ' ',
            '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => '\u{200B}',
            c => c,
        })
        .collect();
    let mut start = text.len();
    let mut bytes = 0;
    while start > 0 && bytes + text[start - 1].len_utf8() <= MAX_VALUE {
        start -= 1;
        bytes += text[start].len_utf8();
    }
    let caret = pane_text
        .caret
        .and_then(|caret| caret.checked_sub(start))
        .filter(|caret| *caret <= text.len() - start);
    (text[start..].iter().collect(), caret)
}

fn terminal_node(id: u32, label: &str, pane_text: PaneText, bounds: Option<[usize; 4]>) -> Value {
    let (value, caret) = terminal_value(pane_text);
    let mut node = serde_json::json!({
        "id": id, "role": "terminal",
        "label": sanitize(label, false),
        "value": value, "multiline": true, "readonly": true,
    });
    if let Some(caret) = caret {
        node["sel"] = serde_json::json!({"anchor": caret, "focus": caret});
    }
    if let Some(bounds) = bounds {
        node["bounds"] = serde_json::json!(bounds);
        node["actions"] = serde_json::json!(["click"]);
    }
    node
}

impl Mux {
    fn id(&mut self, key: Key) -> u32 {
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = self.next_id;
        self.ids.insert(key.clone(), id);
        self.keys.insert(id, key);
        id
    }

    pub fn add_client(&mut self, client: u32) {
        self.clients.entry(client).or_default();
    }

    pub fn remove_client(&mut self, client: u32) {
        self.clients.remove(&client);
    }

    /// Whether any consumer behind this client wants trees.
    pub fn client_wants_trees(&self, client: u32) -> bool {
        self.clients
            .get(&client)
            .is_some_and(|c| c.supported && c.demand)
    }

    /// A message from the client's terminal. Returns an action to carry
    /// out, if it was one.
    pub fn from_host(&mut self, client: u32, message: FromHost) -> Option<Routed> {
        self.add_client(client);
        match message {
            FromHost::Capabilities {
                chunk_kib,
                msg_kib,
                nodes,
            } => {
                let state = self.clients.get_mut(&client)?;
                state.supported = true;
                state.chunk = chunk_kib * 1024;
                state.max_msg = msg_kib * 1024;
                state.max_nodes = nodes;
                None
            },
            FromHost::Demand { resync } => {
                let state = self.clients.get_mut(&client)?;
                if resync && state.sent_incremental {
                    // An incremental update of ours was rejected. After
                    // three of those, send only full trees (spec §8.4).
                    state.resyncs = state.resyncs.saturating_add(1);
                    state.full_only |= state.resyncs >= 3;
                }
                state.supported = true;
                state.demand = true;
                state.need_full = true;
                None
            },
            FromHost::Idle => {
                self.clients.get_mut(&client)?.demand = false;
                None
            },
            FromHost::Action {
                node,
                action,
                custom,
            } => {
                // Only nodes this client was shown (spec §12.8).
                if !self.clients.get(&client)?.keys.contains(&node) {
                    return None;
                }
                match self.keys.get(&node)?.clone() {
                    Key::Node(pane, local) => Some(Routed::ToPane(
                        pane,
                        PaneAction::Numeric {
                            node: local,
                            code: action,
                            custom,
                        },
                    )),
                    Key::Tab(id) => Some(Routed::GoToTab(id)),
                    Key::Pane(pane) => Some(Routed::FocusPane(pane)),
                    _ => None,
                }
            },
            FromHost::TextAction {
                node,
                action,
                payload,
            } => {
                if !self.clients.get(&client)?.keys.contains(&node) {
                    return None;
                }
                let action = *TEXT_ACTIONS.iter().find(|name| **name == action)?;
                match self.keys.get(&node)? {
                    Key::Node(pane, local) => Some(Routed::ToPane(
                        *pane,
                        PaneAction::Text {
                            node: *local,
                            action,
                            payload,
                        },
                    )),
                    _ => None,
                }
            },
        }
    }

    /// Compose the tree `view` describes and return the OSC 508 sequences
    /// that bring the client's terminal up to date with it.
    pub fn compose(&mut self, client: u32, view: &View) -> Vec<u8> {
        if !self.client_wants_trees(client) {
            return vec![];
        }
        // Panes whose trees are left out, so the composed tree stays
        // within the terminal's limits (spec §5.1). They show as text.
        let mut left_out: HashSet<PaneId> = HashSet::new();
        loop {
            let (nodes, focus, grafted) = self.build(client, view, &left_out);
            if grafted.is_empty() {
                // Nothing structured to show: hand the client's terminal
                // back its own cell exposure (spec §4 `clear`).
                return self.clear(client);
            }
            match self.encode(client, nodes, focus) {
                Some(bytes) => return bytes,
                None => {
                    // Too big for one message: leave out the largest tree.
                    let largest = grafted
                        .iter()
                        .max_by_key(|(_, count)| *count)
                        .map(|(pane, _)| *pane);
                    left_out.extend(largest);
                },
            }
        }
    }

    fn clear(&mut self, client: u32) -> Vec<u8> {
        match self.clients.get_mut(&client) {
            Some(state) if state.sent_tree => {
                state.sent_tree = false;
                state.need_full = true;
                state.last.clear();
                state.keys.clear();
                b"\x1b]508;t=clear\x1b\\".to_vec()
            },
            _ => vec![],
        }
    }

    /// The composed tree's nodes and focus, and the panes whose trees are
    /// in it with how many nodes each brought.
    fn build(
        &mut self,
        client: u32,
        view: &View,
        left_out: &HashSet<PaneId>,
    ) -> (Nodes, u32, Vec<(PaneId, usize)>) {
        let max_nodes = self.clients.get(&client).map_or(MIN_NODES, |c| c.max_nodes);
        let mut nodes: Nodes = HashMap::new();
        let root = self.id(Key::Root);
        let tablist = self.id(Key::TabList);
        let tabpanel = self.id(Key::TabPanel);
        let mut focus = root;

        let mut tab_ids = vec![];
        let size = view.tabs.len();
        let mut active_name = String::new();
        for (i, tab) in view.tabs.iter().enumerate() {
            let id = self.id(Key::Tab(tab.id));
            tab_ids.push(Value::from(id));
            if tab.active {
                active_name = tab.name.clone();
            }
            let mut node = Map::new();
            node.insert("id".into(), id.into());
            node.insert("role".into(), "tab".into());
            node.insert("label".into(), sanitize(&tab.name, false).into());
            node.insert("pos".into(), (i + 1).into());
            node.insert("size".into(), size.into());
            node.insert("selected".into(), tab.active.into());
            node.insert("controls".into(), Value::from(vec![tabpanel]));
            node.insert("actions".into(), Value::from(vec!["click"]));
            nodes.insert(id, Arc::new(Value::Object(node)));
        }
        nodes.insert(
            tablist,
            Arc::new(serde_json::json!({"id": tablist, "role": "tablist", "label": "Tabs", "children": tab_ids})),
        );

        // What's left for the panes' own trees once zellij's nodes are in:
        // the root, the tab list, the tabs, the tab panel, and up to two
        // nodes per pane. The focused pane gets the first chance to fit.
        let mut room = max_nodes.saturating_sub(nodes.len() + 2 + 2 * view.panes.len());
        let mut order: Vec<&PaneView> = view.panes.iter().collect();
        order.sort_by_key(|pane| view.focused != Some(pane.id));
        let mut fits: HashSet<PaneId> = HashSet::new();
        let mut grafted = vec![];
        for pane in order {
            if left_out.contains(&pane.id) {
                continue;
            }
            let Some((session, tree)) = pane.session.and_then(|s| Some((s, s.tree.as_ref()?)))
            else {
                continue;
            };
            let count = self.graft(pane, session, tree).nodes.len();
            if count <= room {
                room -= count;
                fits.insert(pane.id);
                grafted.push((pane.id, count));
            } else {
                log::debug!("osc508: a pane's tree of {} nodes doesn't fit", count);
            }
        }

        let mut pane_ids = vec![];
        for pane in &view.panes {
            let wrapper = self.id(Key::Pane(pane.id));
            pane_ids.push(Value::from(wrapper));
            let pane_bounds = [pane.x, pane.y, pane.cols, pane.rows];
            let focused = view.focused == Some(pane.id);
            let tree = pane
                .session
                .and_then(|s| s.tree.as_ref())
                .filter(|_| fits.contains(&pane.id));
            let Some(tree) = tree else {
                let text = (pane.text)(None);
                nodes.insert(
                    wrapper,
                    Arc::new(terminal_node(wrapper, &pane.title, text, Some(pane_bounds))),
                );
                if focused {
                    focus = wrapper;
                }
                continue;
            };
            let Some(graft) = self.grafts.get(&pane.id) else {
                continue;
            };
            let (grafted_root, grafted_focus) = (graft.root, graft.focus);
            nodes.extend(graft.nodes.iter().cloned());
            let mut children = vec![grafted_root];
            if tree.presentation == "supplement" {
                // The program's text still matters as text (spec §11.3),
                // and the composed tree replaces all of zellij's: keep the
                // pane's text beside the tree, less the rows it describes.
                let id = self.id(Key::PaneText(pane.id));
                let skip = pane.cursor_row.and_then(|row| tree.region_rows(row));
                let text = (pane.text)(skip);
                nodes.insert(id, Arc::new(terminal_node(id, "Terminal", text, None)));
                children.insert(0, id);
            }
            let label = if tree.name.is_empty() {
                pane.title.clone()
            } else {
                tree.name.clone()
            };
            nodes.insert(
                wrapper,
                Arc::new(serde_json::json!({
                    "id": wrapper, "role": "group",
                    "label": sanitize(&label, false),
                    "children": children,
                    "bounds": pane_bounds,
                    "actions": ["click"],
                })),
            );
            if focused {
                focus = grafted_focus.unwrap_or(grafted_root);
            }
        }
        nodes.insert(
            tabpanel,
            Arc::new(serde_json::json!({"id": tabpanel, "role": "tabpanel",
                "label": sanitize(&active_name, false), "children": pane_ids})),
        );
        nodes.insert(
            root,
            Arc::new(serde_json::json!({"id": root, "role": "group",
                "label": format!("zellij session {}", sanitize(&view.session_name, false)),
                "children": [tablist, tabpanel]})),
        );
        (nodes, focus, grafted)
    }

    /// The update that brings the client's terminal from the last tree to
    /// `nodes`, or `None` if it's bigger than the terminal takes.
    fn encode(&mut self, client: u32, nodes: Nodes, focus: u32) -> Option<Vec<u8>> {
        let root = self.id(Key::Root);
        let state = self.clients.get_mut(&client)?;
        let full = state.need_full || !state.sent_tree || state.full_only;
        let is_same = |id: &u32, node: &Arc<Value>| {
            state
                .last
                .get(id)
                .is_some_and(|last| Arc::ptr_eq(last, node) || last == node)
        };
        let changed: Vec<&Value> = nodes
            .iter()
            .filter(|(id, node)| full || !is_same(id, node))
            .map(|(_, node)| node.as_ref())
            .collect();
        if changed.is_empty() && focus == state.focus {
            state.keys = nodes.keys().copied().collect();
            return Some(vec![]);
        }
        let seq = if full { 1 } else { state.seq + 1 };
        let update = Update {
            seq,
            full: full.then_some(true),
            root: full.then_some(root),
            name: full.then_some("zellij"),
            presentation: full.then_some("replace"),
            focus,
            nodes: changed,
        };
        let json = serde_json::to_vec(&update).unwrap_or_default();
        if json.len() > state.max_msg {
            log::debug!("osc508: a {} byte update is too big", json.len());
            return None;
        }
        state.keys = nodes.keys().copied().collect();
        state.seq = seq;
        state.focus = focus;
        state.last = nodes;
        state.need_full = false;
        state.sent_tree = true;
        state.sent_incremental = !full;
        let group = state.next_group;
        state.next_group = state.next_group.wrapping_add(1) & 0x7fff_ffff;
        log::debug!(
            "osc508: client {} {} update, {} bytes",
            client,
            if full { "full" } else { "incremental" },
            json.len()
        );
        Some(sequences(
            "update",
            full,
            &encode(&json),
            group,
            state.chunk,
        ))
    }

    /// Copy one pane's tree under remapped ids, unless the copy from an
    /// earlier frame still holds.
    fn graft(&mut self, pane: &PaneView, session: &PaneSession, tree: &Tree) -> &Graft {
        // Where the program's bounds start, in zellij's own cells.
        let origin_row = match tree.region {
            None => Some(pane.y),
            Some(_) => pane
                .cursor_row
                .and_then(|row| tree.region_rows(row))
                .map(|rows| pane.y + rows.start),
        };
        let key = GraftKey {
            generation: session.generation,
            actions: session.actions,
            text_actions: session.text_actions,
            area: [pane.x, pane.y, pane.cols, pane.rows],
            origin_row,
        };
        if self
            .grafts
            .get(&pane.id)
            .is_some_and(|graft| graft.key == key)
        {
            return &self.grafts[&pane.id];
        }
        // zellij's root, tab panel and pane group sit above the program's
        // root, so nodes deeper than this would put the composed tree over
        // the depth every terminal takes (spec §13). They're cut off.
        let mut depth: HashMap<u32, usize> = HashMap::from([(tree.root, 1)]);
        let mut queue = VecDeque::from([tree.root]);
        while let Some(id) = queue.pop_front() {
            if depth[&id] == MAX_DEPTH - 3 {
                continue;
            }
            for child in id_list(&tree.nodes[&id], "children") {
                depth.insert(child, depth[&id] + 1);
                queue.push_back(child);
            }
        }
        let kept = |id: &u32| depth.contains_key(id);
        let mut grafted = Vec::with_capacity(depth.len());
        for (local, node) in tree.nodes.iter().filter(|(id, _)| kept(id)) {
            let id = self.id(Key::Node(pane.id, *local));
            let mut node = Map::clone(node);
            node.insert("id".into(), id.into());
            for key in ["children", "labelled_by", "described_by", "controls"] {
                if node.contains_key(key) {
                    let mapped: Vec<Value> = id_list(&node, key)
                        .into_iter()
                        .filter(kept)
                        .map(|c| Value::from(self.id(Key::Node(pane.id, c))))
                        .collect();
                    node.insert(key.into(), Value::Array(mapped));
                }
            }
            match node.get("active").and_then(node_id) {
                Some(active) if kept(&active) => {
                    node.insert("active".into(), self.id(Key::Node(pane.id, active)).into());
                },
                _ => {
                    node.remove("active");
                },
            }
            // Offer only what this pane can be sent (spec §10.2.7).
            if let Some(Value::Array(actions)) = node.get("actions") {
                let kept: Vec<Value> = actions
                    .iter()
                    .filter(|a| a.as_str().is_some_and(|a| session.accepts(*local, a)))
                    .cloned()
                    .collect();
                node.insert("actions".into(), Value::Array(kept));
            }
            if !session.actions {
                node.remove("custom_actions");
            }
            // Offset bounds by the pane's position and clip them to it.
            let bounds = node
                .remove("bounds")
                .and_then(|b| serde_json::from_value::<[i64; 4]>(b).ok());
            if let (Some([c, r, w, h]), Some(origin_row)) = (bounds, origin_row) {
                let (px, py) = (pane.x as i64, origin_row as i64);
                let (left, top) = ((px + c).max(pane.x as i64), (py + r).max(pane.y as i64));
                let right = (px + c + w).min((pane.x + pane.cols) as i64);
                let bottom = (py + r + h).min((pane.y + pane.rows) as i64);
                if right > left && bottom > top {
                    node.insert(
                        "bounds".into(),
                        serde_json::json!([left, top, right - left, bottom - top]),
                    );
                }
            }
            grafted.push((id, Arc::new(Value::Object(node))));
        }
        let root = self.id(Key::Node(pane.id, tree.root));
        let focus = kept(&tree.focus).then(|| self.id(Key::Node(pane.id, tree.focus)));
        self.grafts.insert(
            pane.id,
            Graft {
                key,
                root,
                focus,
                nodes: grafted,
            },
        );
        &self.grafts[&pane.id]
    }

    /// Forget composed ids no client's tree uses any more, so the maps
    /// don't grow without bound. Ids themselves are never reused.
    pub fn collect_garbage(&mut self) {
        let used: HashSet<u32> = self
            .clients
            .values()
            .flat_map(|c| c.keys.iter().copied())
            .collect();
        self.keys.retain(|id, _| used.contains(id));
        self.ids.retain(|_, id| used.contains(id));
        self.grafts.retain(|_, graft| used.contains(&graft.root));
    }

    /// An announcement from a pane the client can see.
    pub fn announce(&self, client: u32, announcement: &Announcement) -> Vec<u8> {
        if !self.client_wants_trees(client) {
            return vec![];
        }
        let json = serde_json::json!({
            "text": announcement.text,
            "priority": if announcement.assertive { "assertive" } else { "polite" },
        });
        format!(
            "\x1b]508;t=announce;{}\x1b\\",
            encode(json.to_string().as_bytes())
        )
        .into_bytes()
    }
}

/// Split one message into OSC 508 sequences of at most `chunk` bytes.
fn sequences(t: &str, full: bool, base64: &str, group: u32, chunk: usize) -> Vec<u8> {
    let f = if full { ":f=1" } else { "" };
    let single = format!("\x1b]508;t={}{};{}\x1b\\", t, f, base64);
    if single.len() <= chunk {
        return single.into_bytes();
    }
    let room = chunk.saturating_sub(64).max(64);
    let pieces: Vec<&[u8]> = base64.as_bytes().chunks(room).collect();
    let mut out = vec![];
    for (n, piece) in pieces.iter().enumerate() {
        let more = if n + 1 < pieces.len() { ":m=1" } else { "" };
        out.extend_from_slice(
            format!("\x1b]508;t={}{}:i={}:n={}{};", t, f, group, n, more).as_bytes(),
        );
        out.extend_from_slice(piece);
        out.extend_from_slice(b"\x1b\\");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b64(json: &str) -> Vec<u8> {
        encode(json.as_bytes()).into_bytes()
    }

    fn enabled() -> PaneSession {
        let mut s = PaneSession::default();
        s.set_mode(MODE_TREES, true, false);
        s.set_mode(MODE_ACTIONS, true, false);
        s
    }

    const FULL: &str = r#"{"full":true,"seq":1,"root":1,"focus":2,"name":"demo","nodes":[
        {"id":1,"role":"listbox","label":"Results","children":[2,3]},
        {"id":2,"role":"option","label":"one","selected":true,"actions":["click"],"bounds":[0,0,10,1]},
        {"id":3,"role":"option","label":"two","actions":["click","set_value"],"custom_actions":[{"id":7,"label":"Stage"}]}]}"#;

    #[test]
    fn answers_queries_and_demands_when_wanted() {
        let mut s = PaneSession::default();
        assert_eq!(s.report_mode(2508).unwrap(), b"\x1b[?2508;2$y");
        assert_eq!(s.set_wanted(true), None);
        let replies = s.set_mode(2508, true, false).unwrap();
        assert!(replies[0].starts_with(b"\x1b[?508;1;1;"));
        assert_eq!(replies[1], b"\x1b[?508;2y");
        assert_eq!(s.report_mode(2508).unwrap(), b"\x1b[?2508;1$y");
        assert_eq!(s.set_wanted(false).unwrap(), b"\x1b[?508;3y");
    }

    #[test]
    fn applies_full_and_incremental_updates() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        assert_eq!(s.tree.as_ref().unwrap().nodes.len(), 3);
        let delta = r#"{"seq":2,"focus":3,"nodes":[{"id":1,"role":"listbox","children":[3]}]}"#;
        s.osc(&[b"t=update", &b64(delta)]);
        let tree = s.tree.as_ref().unwrap();
        assert_eq!(tree.nodes.len(), 2);
        assert_eq!(tree.focus, 3);
        // A gap in seq asks for a full tree.
        let gap = r#"{"seq":9,"nodes":[]}"#;
        assert!(s.osc(&[b"t=update", &b64(gap)]).is_empty());
        s.set_wanted(true);
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        assert_eq!(s.osc(&[b"t=update", &b64(gap)]), vec![resync_bytes()]);
    }

    #[test]
    fn rejects_unsafe_and_malformed_updates() {
        for (from, to) in [
            (r#""label":"one""#, r#""label":"o\u001bne""#),
            (r#""name":"demo""#, r#""name":"de\nmo""#),
            (r#""name":"demo","#, ""),
            (r#""seq":1,"#, ""),
            (r#""children":[2,3]"#, r#""children":[2,3,4]"#),
            (
                r#""selected":true"#,
                r#""custom_actions":[{"id":1,"label":"\u009b"}]"#,
            ),
        ] {
            let mut s = enabled();
            assert!(FULL.contains(from));
            s.osc(&[b"t=update:f=1", &b64(&FULL.replacen(from, to, 1))]);
            assert!(s.tree.is_none(), "{to}");
        }
        // Text direction overrides are replaced instead.
        let mut s = enabled();
        s.osc(&[
            b"t=update:f=1",
            &b64(&FULL.replacen("one", "o\\u202ene", 1)),
        ]);
        assert_eq!(s.tree.unwrap().nodes[&2]["label"], "o\u{200B}ne");
    }

    #[test]
    fn reassembles_chunks() {
        let mut s = enabled();
        let text = b64(FULL);
        let (a, b) = text.split_at(10);
        s.osc(&[b"t=update:f=1:i=7:n=0:m=1", a]);
        assert!(s.tree.is_none());
        s.osc(&[b"t=update:f=1:i=7:n=1", b]);
        assert!(s.tree.is_some());
    }

    #[test]
    fn discards_messages_that_lost_a_chunk() {
        let text = b64(FULL);
        let (a, b) = text.split_at(100);
        let (b, c) = b.split_at(100);
        let cases: [&[(&[u8], &[u8])]; 5] = [
            // The middle or the start never came.
            &[
                (b"t=update:f=1:i=7:n=0:m=1", a),
                (b"t=update:f=1:i=7:n=2", c),
            ],
            &[
                (b"t=update:f=1:i=7:n=1:m=1", b),
                (b"t=update:f=1:i=7:n=2", c),
            ],
            // Only the end came, and it would do as a whole message.
            &[(b"t=update:f=1:i=7:n=2", &text)],
            // Another message came in between.
            &[
                (b"t=update:f=1:i=7:n=0:m=1", a),
                (b"t=update:f=1:i=8:n=0:m=1", a),
                (b"t=update:f=1:i=7:n=1", &text[100..]),
            ],
            // There's no telling which chunk this is.
            &[
                (b"t=update:f=1:i=7:m=1", a),
                (b"t=update:f=1:i=7:n=1", &text[100..]),
            ],
        ];
        for chunks in cases {
            let mut s = enabled();
            for (params, payload) in chunks {
                s.osc(&[*params, *payload]);
            }
            assert!(s.tree.is_none());
        }
    }

    fn view<'a>(session: &'a PaneSession) -> View<'a> {
        View {
            session_name: "test".into(),
            tabs: vec![
                TabView {
                    id: 0,
                    name: "one".into(),
                    active: true,
                },
                TabView {
                    id: 1,
                    name: "two".into(),
                    active: false,
                },
            ],
            panes: vec![
                PaneView {
                    id: PaneId::Terminal(1),
                    title: "demo".into(),
                    x: 0,
                    y: 1,
                    cols: 40,
                    rows: 10,
                    cursor_row: None,
                    session: Some(session),
                    text: Box::new(|_| PaneText::default()),
                },
                PaneView {
                    id: PaneId::Terminal(2),
                    title: "bash".into(),
                    x: 40,
                    y: 1,
                    cols: 40,
                    rows: 10,
                    cursor_row: None,
                    session: None,
                    text: Box::new(|_| PaneText {
                        text: "$ ls".into(),
                        caret: Some(4),
                    }),
                },
            ],
            focused: Some(PaneId::Terminal(1)),
        }
    }

    fn decode_sequences(bytes: &[u8]) -> Value {
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let mut b64 = String::new();
        for seq in text.split("\x1b\\").filter(|s| !s.is_empty()) {
            b64.push_str(seq.rsplit(';').next().unwrap());
        }
        decode(b64.as_bytes()).unwrap()
    }

    #[test]
    fn places_inline_regions_by_the_cursor_row() {
        let bounds = |region: &str, cursor_row: usize| {
            let mut s = enabled();
            let full = FULL.replacen(
                r#""name":"demo","#,
                &format!(r#""name":"demo","region":{region},"#),
                1,
            );
            s.osc(&[b"t=update:f=1", &b64(&full)]);
            let mut v = view(&s);
            v.panes[0].cursor_row = Some(cursor_row);
            let mut mux = Mux::default();
            mux.from_host(5, FromHost::Demand { resync: false });
            let update = decode_sequences(&mux.compose(5, &v));
            let nodes = update["nodes"].as_array().unwrap().clone();
            let one = nodes
                .iter()
                .find(|n| n["label"] == "one" && n["role"] == "option");
            one.unwrap().get("bounds").cloned()
        };
        // Three rows ending at the cursor on pane row 6 start at row 4,
        // which is row 5 of the screen below the tab bar.
        assert_eq!(
            bounds(r#"{"rows":3}"#, 6),
            Some(serde_json::json!([0, 5, 10, 1]))
        );
        // Drawn down from the cursor, they start at its row.
        assert_eq!(
            bounds(r#"{"rows":3,"cursor":0}"#, 6),
            Some(serde_json::json!([0, 7, 10, 1]))
        );
        // A region that would start above the pane's top is cut off there.
        assert_eq!(bounds(r#"{"rows":3,"cursor":2}"#, 1), None);
    }

    #[test]
    fn composes_and_routes_actions() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        let update = decode_sequences(&mux.compose(5, &view(&s)));
        assert_eq!(update["full"], true);
        let nodes = update["nodes"].as_array().unwrap();
        // root, tablist, 2 tabs, tabpanel, 2 pane wrappers, 3 program nodes
        assert_eq!(nodes.len(), 10);
        let one = nodes
            .iter()
            .find(|n| n["label"] == "one" && n["role"] == "option")
            .unwrap();
        assert_eq!(update["focus"], one["id"]);
        assert_eq!(one["bounds"], serde_json::json!([0, 1, 10, 1]));
        // set_value is dropped because the pane didn't set 2510.
        let two = nodes
            .iter()
            .find(|n| n["label"] == "two" && n["role"] == "option")
            .unwrap();
        assert_eq!(two["actions"], serde_json::json!(["click"]));
        // Unchanged: nothing to send.
        assert!(mux.compose(5, &view(&s)).is_empty());
        // A click on "two" goes to pane 1 as node 3.
        let id = two["id"].as_u64().unwrap() as u32;
        let routed = mux
            .from_host(
                5,
                FromHost::Action {
                    node: id,
                    action: 1,
                    custom: None,
                },
            )
            .unwrap();
        let Routed::ToPane(PaneId::Terminal(1), action) = routed else {
            panic!("routed to {routed:?}");
        };
        assert_eq!(s.act(&action).unwrap(), b"\x1b[?508;4;0;3;1y");
        let tab_two = nodes
            .iter()
            .find(|n| n["label"] == "two" && n["role"] == "tab")
            .unwrap();
        let routed = mux.from_host(
            5,
            FromHost::Action {
                node: tab_two["id"].as_u64().unwrap() as u32,
                action: 1,
                custom: None,
            },
        );
        assert_eq!(routed, Some(Routed::GoToTab(1)));
    }

    #[test]
    fn passes_on_only_what_the_program_accepts() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        let numeric = |node, code, custom| PaneAction::Numeric { node, code, custom };
        assert!(s.act(&numeric(3, 1, None)).is_some());
        assert!(s.act(&numeric(3, 2, None)).is_none());
        assert!(s.act(&numeric(1, 1, None)).is_none());
        assert_eq!(
            s.act(&numeric(3, 12, Some(7))).unwrap(),
            b"\x1b[?508;4;0;3;12;7y"
        );
        assert!(s.act(&numeric(3, 12, Some(8))).is_none());
        assert!(s.act(&numeric(3, 12, None)).is_none());
        let text = PaneAction::Text {
            node: 3,
            action: "set_value",
            payload: b"eyJ9".to_vec(),
        };
        assert!(s.act(&text).is_none());
        s.set_mode(MODE_TEXT_ACTIONS, true, false);
        assert_eq!(
            s.act(&text).unwrap(),
            b"\x1b]508;t=action:node=3:do=set_value;eyJ9\x1b\\"
        );
    }

    #[test]
    fn grafts_are_kept_until_something_changes() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        mux.compose(5, &view(&s));
        mux.collect_garbage();
        let kept = |mux: &Mux| Arc::as_ptr(&mux.grafts[&PaneId::Terminal(1)].nodes[0].1);
        let before = kept(&mux);
        assert!(mux.compose(5, &view(&s)).is_empty());
        assert_eq!(kept(&mux), before);

        // Moving the pane moves the one node with bounds.
        let mut moved = view(&s);
        moved.panes[0].x = 3;
        let update = decode_sequences(&mux.compose(5, &moved));
        let bounds: Vec<_> = update["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n["role"] == "option")
            .map(|n| n["bounds"].clone())
            .collect();
        assert_eq!(bounds, vec![serde_json::json!([3, 1, 10, 1])]);

        // Once the pane is out of sight, nothing is kept for it.
        let mut without = view(&s);
        without.panes.remove(0);
        mux.compose(5, &without);
        mux.collect_garbage();
        assert!(mux.grafts.is_empty());
        assert!(mux.ids.is_empty());
    }

    #[test]
    fn parses_host_messages() {
        assert_eq!(
            FromHost::parse(b"\x1b[?508;2y"),
            Some(FromHost::Demand { resync: false })
        );
        assert_eq!(
            FromHost::parse(b"\x1b[?508;2;1y"),
            Some(FromHost::Demand { resync: true })
        );
        assert_eq!(
            FromHost::parse(b"\x1b[?508;4;1;2;12;3y"),
            Some(FromHost::Action {
                node: 65538,
                action: 12,
                custom: Some(3)
            })
        );
        // Numbers that don't fit are not a message, rather than another one.
        for raw in [
            "4;65536;1;1",
            "4;0;1;65537",
            "4;0;4294967296;1",
            "4;0;;1",
            "4;0;1",
            "2;x",
        ] {
            assert_eq!(
                FromHost::parse(format!("\x1b[?508;{raw}y").as_bytes()),
                None,
                "{raw}"
            );
        }
        assert_eq!(
            FromHost::parse(b"\x1b]508;t=action:node=4:do=set_value;eyJ9\x1b\\"),
            Some(FromHost::TextAction {
                node: 4,
                action: "set_value".into(),
                payload: b"eyJ9".to_vec()
            })
        );
    }

    fn composed(mux: &mut Mux, view: &View) -> Vec<Value> {
        decode_sequences(&mux.compose(5, view))["nodes"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn find<'a>(nodes: &'a [Value], role: &str) -> Vec<&'a Value> {
        nodes.iter().filter(|n| n["role"] == role).collect()
    }

    #[test]
    fn leaves_out_fields_it_cannot_vouch_for() {
        // Each of these makes Ghostty, kitty or Box reject a whole update,
        // so none may reach them in the composed tree.
        for (from, to, field) in [
            (r#""selected":true"#, r#""selected":"yes""#, "selected"),
            (r#""selected":true"#, r#""pos":1.5"#, "pos"),
            (r#""selected":true"#, r#""pos":0"#, "pos"),
            (r#""selected":true"#, r#""live":"loud""#, "live"),
            (r#""selected":true"#, r#""num":"3""#, "num"),
            (r#""selected":true"#, r#""checked":"maybe""#, "checked"),
            (r#""actions":["click"]"#, r#""actions":null"#, "actions"),
            (
                r#""selected":true"#,
                r#""sel":{"anchor":-1,"focus":0}"#,
                "sel",
            ),
            (r#""selected":true"#, r#""later":{"x":1}"#, "later"),
            (
                r#""bounds":[0,0,10,1]"#,
                r#""bounds":[0,0,"10",1]"#,
                "bounds",
            ),
        ] {
            let mut s = enabled();
            s.osc(&[b"t=update:f=1", &b64(&FULL.replacen(from, to, 1))]);
            let node = &s.tree.as_ref().expect(to).nodes[&2];
            assert_eq!(node.get(field), None, "{to}");
            assert_eq!(node["label"], "one");
        }
        // Lists keep their good entries, numbers written with a fraction
        // of zero are integers, and any mistake in `protected` hides the
        // value.
        let mut s = enabled();
        let full = FULL.replacen(
            r#""selected":true"#,
            r#""actions":["click",7,"fly"],"level":2.0,"protected":"no","value":"hunter2""#,
            1,
        );
        s.osc(&[b"t=update:f=1", &b64(&full)]);
        let node = &s.tree.as_ref().unwrap().nodes[&2];
        assert_eq!(node["actions"], serde_json::json!(["click"]));
        assert_eq!(node["level"], serde_json::json!(2));
        assert_eq!(node["protected"], true);
        assert_eq!(node.get("value"), None);
        // A control character still costs the whole update (spec §12.1).
        let mut s = enabled();
        s.osc(&[
            b"t=update:f=1",
            &b64(&FULL.replacen("one", "o\\u0007ne", 1)),
        ]);
        assert!(s.tree.is_none());
    }

    #[test]
    fn cuts_off_trees_too_deep_to_compose() {
        // 64 levels is as deep as a terminal must take, and zellij adds
        // three of its own above the program's root.
        let mut nodes: Vec<String> = (1..64)
            .map(|i| format!(r#"{{"id":{i},"role":"group","children":[{}]}}"#, i + 1))
            .collect();
        nodes.push(r#"{"id":64,"role":"button","label":"deep"}"#.into());
        let full = format!(
            r#"{{"full":true,"seq":1,"root":1,"focus":64,"name":"tower","nodes":[{}]}}"#,
            nodes.join(",")
        );
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(&full)]);
        assert_eq!(s.tree.as_ref().unwrap().nodes.len(), 64);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        let update = decode_sequences(&mux.compose(5, &view(&s)));
        let nodes: HashMap<u64, &Value> = update["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| (n["id"].as_u64().unwrap(), n))
            .collect();
        let mut deepest = 0;
        let mut queue = VecDeque::from([(update["root"].as_u64().unwrap(), 1)]);
        while let Some((id, depth)) = queue.pop_front() {
            deepest = deepest.max(depth);
            for child in nodes[&id]["children"].as_array().into_iter().flatten() {
                assert!(nodes.contains_key(&child.as_u64().unwrap()));
                queue.push_back((child.as_u64().unwrap(), depth + 1));
            }
        }
        assert_eq!(deepest, MAX_DEPTH);
        assert!(nodes.values().all(|n| n["label"] != "deep"));
        // The focus was cut off, so it falls on the program's root.
        assert_eq!(nodes[&update["focus"].as_u64().unwrap()]["role"], "group");
    }

    #[test]
    fn keeps_the_end_of_a_long_pane_text_and_its_caret() {
        let text: String = (0..2000).map(|i| format!("line {i}\n")).collect::<String>() + "$ ls";
        let caret = text.chars().count();
        let (value, sel) = terminal_value(PaneText {
            text: text.clone(),
            caret: Some(caret),
        });
        assert!(value.len() <= MAX_VALUE);
        assert!(value.ends_with("line 1999\n$ ls"));
        assert_eq!(sel, Some(value.chars().count()));
        // A caret in the part that was cut off isn't sent.
        let (_, sel) = terminal_value(PaneText {
            text,
            caret: Some(3),
        });
        assert_eq!(sel, None);
        // Control characters and overrides are replaced, not removed.
        let (value, sel) = terminal_value(PaneText {
            text: "a\u{7}b\u{202e}c".into(),
            caret: Some(5),
        });
        assert_eq!(value, "a b\u{200B}c");
        assert_eq!(sel, Some(5));
    }

    #[test]
    fn gives_panes_without_a_tree_their_text_and_caret() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        let nodes = composed(&mut mux, &view(&s));
        let shell = find(&nodes, "terminal");
        assert_eq!(shell.len(), 1);
        assert_eq!(shell[0]["value"], "$ ls");
        assert_eq!(
            shell[0]["sel"],
            serde_json::json!({"anchor": 4, "focus": 4})
        );
    }

    #[test]
    fn keeps_a_supplement_panes_text_beside_its_tree() {
        let mut s = enabled();
        let full = FULL.replacen(
            r#""name":"demo","#,
            r#""name":"demo","presentation":"supplement","region":{"rows":3},"#,
            1,
        );
        s.osc(&[b"t=update:f=1", &b64(&full)]);
        let skipped = std::cell::RefCell::new(None);
        let mut v = view(&s);
        v.panes[0].cursor_row = Some(6);
        v.panes[0].text = Box::new(|skip| {
            *skipped.borrow_mut() = Some(skip);
            PaneText {
                text: "earlier output".into(),
                caret: None,
            }
        });
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        let update = decode_sequences(&mux.compose(5, &v));
        assert_eq!(update["presentation"], "replace");
        let nodes = update["nodes"].as_array().unwrap();
        let by_id = |id: &Value| nodes.iter().find(|n| n["id"] == *id).unwrap();
        let wrapper = nodes.iter().find(|n| n["label"] == "demo").unwrap();
        let children = wrapper["children"].as_array().unwrap();
        assert_eq!(by_id(&children[0])["value"], "earlier output");
        assert_eq!(by_id(&children[1])["label"], "Results");
        // The rows the tree describes are left out of the text.
        assert_eq!(*skipped.borrow(), Some(Some(4..7)));
    }

    #[test]
    fn stays_within_the_terminals_limits() {
        // A pane may send 10,000 nodes, but the client's terminal said it
        // holds 2,000: that pane shows as text, and the others keep theirs.
        // Three groups of 700 options, since one node holds 2,000 children.
        let mut nodes = vec![r#"{"id":1,"role":"listbox","children":[2,3,4]}"#.to_string()];
        for group in 0..3 {
            let first = 10 + group * 700;
            let children: Vec<String> = (first..first + 700).map(|i| i.to_string()).collect();
            nodes.push(format!(
                r#"{{"id":{},"role":"group","children":[{}]}}"#,
                group + 2,
                children.join(",")
            ));
            nodes.extend((first..first + 700).map(|i| format!(r#"{{"id":{i},"role":"option"}}"#)));
        }
        let big = format!(
            r#"{{"full":true,"seq":1,"root":1,"focus":10,"name":"big","nodes":[{}]}}"#,
            nodes.join(",")
        );
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(&big)]);
        assert!(s.tree.is_some());
        let mut small = enabled();
        small.osc(&[b"t=update:f=1", &b64(FULL)]);
        let mut v = view(&s);
        v.panes[1].session = Some(&small);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::parse(b"\x1b[?508;1;1;4;256;2000;7y").unwrap());
        mux.from_host(5, FromHost::Demand { resync: false });
        let nodes = composed(&mut mux, &v);
        assert!(nodes.len() <= 2000);
        assert_eq!(find(&nodes, "terminal").len(), 1);
        assert_eq!(find(&nodes, "listbox").len(), 1);

        // Too many bytes for one message has the same effect.
        let options: Vec<String> = (2..400)
            .map(|i| {
                format!(
                    r#"{{"id":{i},"role":"option","label":"{}"}}"#,
                    "x".repeat(1000)
                )
            })
            .collect();
        let children: Vec<String> = (2..400).map(|i| i.to_string()).collect();
        let wide = format!(
            r#"{{"full":true,"seq":1,"root":1,"focus":2,"name":"wide","nodes":[{{"id":1,"role":"listbox","children":[{}]}},{}]}}"#,
            children.join(","),
            options.join(",")
        );
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(&wide)]);
        let mut v = view(&s);
        v.panes[1].session = Some(&small);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        let bytes = mux.compose(5, &v);
        assert!(decode_sequences(&bytes).to_string().len() <= MIN_MSG_KIB * 1024);
        assert_eq!(find(&composed_from(&bytes), "terminal").len(), 1);
    }

    fn composed_from(bytes: &[u8]) -> Vec<Value> {
        decode_sequences(bytes)["nodes"].as_array().unwrap().clone()
    }

    #[test]
    fn sends_only_full_trees_after_three_resyncs() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        let mut mux = Mux::default();
        mux.from_host(5, FromHost::Demand { resync: false });
        let mut v = view(&s);
        mux.compose(5, &v);
        for round in 0..4 {
            v.panes[0].x = round + 1;
            let update = decode_sequences(&mux.compose(5, &v));
            if round < 3 {
                assert_eq!(update.get("full"), None, "round {round}");
                mux.from_host(5, FromHost::Demand { resync: true });
                assert_eq!(decode_sequences(&mux.compose(5, &v))["full"], true);
            } else {
                assert_eq!(update["full"], true);
            }
        }
    }

    #[test]
    fn asks_again_for_an_overdue_full_tree() {
        let mut s = enabled();
        s.set_wanted(true);
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        assert_eq!(s.next_retry(), None);
        let start = Instant::now();
        let gap = r#"{"seq":9,"nodes":[]}"#;
        assert_eq!(s.osc(&[b"t=update", &b64(gap)]), vec![resync_bytes()]);
        let at = |secs: u64| start + Duration::from_secs(secs);
        assert_eq!(s.poll_retry(at(1)), None);
        assert_eq!(s.poll_retry(at(3)), Some(resync_bytes()));
        // Then 4 seconds later, then 8.
        assert_eq!(s.poll_retry(at(6)), None);
        assert_eq!(s.poll_retry(at(8)), Some(resync_bytes()));
        assert_eq!(s.poll_retry(at(15)), None);
        assert_eq!(s.poll_retry(at(17)), Some(resync_bytes()));
        // A full tree ends it.
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        assert_eq!(s.next_retry(), None);
        // So does losing the consumer, and no demand is sent for them.
        s.osc(&[b"t=update", &b64(gap)]);
        s.set_wanted(false);
        assert_eq!(s.poll_retry(at(100)), None);
    }

    #[test]
    fn asks_again_after_a_rejected_full_tree_only_three_times() {
        let mut s = enabled();
        s.set_wanted(true);
        let broken = FULL.replacen(r#""children":[2,3]"#, r#""children":[2,3,4]"#, 1);
        let start = Instant::now();
        for _ in 0..3 {
            // Never straight back (spec §8.4), but after 10 seconds.
            assert!(s.osc(&[b"t=update:f=1", &b64(&broken)]).is_empty());
            assert!(s.next_retry().unwrap() >= start + Duration::from_secs(10));
            assert_eq!(
                s.poll_retry(Instant::now() + Duration::from_secs(10)),
                Some(resync_bytes())
            );
        }
        s.osc(&[b"t=update:f=1", &b64(&broken)]);
        assert_eq!(s.next_retry(), None);
    }

    #[test]
    fn ends_the_session_when_its_program_has_gone() {
        let mut s = enabled();
        s.osc(&[b"t=update:f=1", &b64(FULL)]);
        s.check_process_group(Some(100));
        s.check_process_group(Some(100));
        assert!(s.tree.is_some());
        // The shell took the terminal back.
        s.check_process_group(Some(50));
        assert!(!s.enabled);
        assert!(s.tree.is_none());
        // A new session belongs to whoever is in the foreground then.
        s.set_mode(MODE_TREES, true, false);
        s.check_process_group(Some(50));
        s.check_process_group(Some(50));
        assert!(s.enabled);
    }

    #[test]
    fn reads_the_terminals_limits() {
        assert_eq!(
            FromHost::parse(b"\x1b[?508;1;1;8;1024;10000;7y"),
            Some(FromHost::Capabilities {
                chunk_kib: 8,
                msg_kib: 1024,
                nodes: 10000
            })
        );
        // Less than the spec's minimums is taken as the minimums.
        assert_eq!(
            FromHost::parse(b"\x1b[?508;1;1;1;1;1;0y"),
            Some(FromHost::Capabilities {
                chunk_kib: MIN_CHUNK_KIB,
                msg_kib: MIN_MSG_KIB,
                nodes: MIN_NODES
            })
        );
    }
}
