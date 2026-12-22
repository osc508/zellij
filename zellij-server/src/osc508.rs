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

fn node_id(value: &Value) -> Option<u32> {
    value
        .as_u64()
        .filter(|id| *id >= 1 && *id <= u32::MAX as u64)
        .map(|id| id as u32)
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

/// Clean a string of an object in place, if it has it.
fn clean_field(
    object: &mut Map<String, Value>,
    key: &str,
    limit: usize,
    keep_lines: bool,
) -> Option<()> {
    if let Some(Value::String(text)) = object.get_mut(key) {
        if text.len() > limit {
            return None;
        }
        *text = clean(text, keep_lines)?;
    }
    Some(())
}

/// Check one node of an update, and make its text safe.
fn clean_node(mut node: Map<String, Value>) -> Option<(u32, Map<String, Value>)> {
    let id = node_id(node.get("id")?)?;
    if !node.get("role")?.is_string() {
        return None;
    }
    if id_list(&node, "children").len() > MAX_CHILDREN {
        return None;
    }
    let keep_lines = node.get("multiline") == Some(&Value::Bool(true))
        || matches!(
            node.get("role").and_then(|r| r.as_str()),
            Some("document" | "code" | "log" | "terminal")
        );
    for key in ["label", "description", "placeholder", "lang"] {
        clean_field(&mut node, key, MAX_LABEL, false)?;
    }
    clean_field(&mut node, "value", MAX_VALUE, keep_lines)?;
    if let Some(Value::Array(actions)) = node.get_mut("custom_actions") {
        if actions.len() > MAX_CUSTOM_ACTIONS {
            return None;
        }
        for action in actions {
            clean_field(action.as_object_mut()?, "label", MAX_LABEL, false)?;
        }
    }
    if node.get("protected") == Some(&Value::Bool(true)) {
        node.remove("value");
        node.remove("sel");
    }
    Some((id, node))
}

impl Tree {
    /// Apply an update payload (spec §8.3). On error the tree is unchanged.
    pub fn apply(&mut self, update: &Map<String, Value>, full: bool) -> Result<(), Rejection> {
        let seq = update
            .get("seq")
            .and_then(|s| s.as_u64())
            .ok_or(Rejection::Invalid)?;
        if !full && Some(seq) != self.seq.checked_add(1) {
            return Err(Rejection::Seq);
        }
        if full
            && !["root", "focus", "name"]
                .iter()
                .all(|k| update.contains_key(*k))
        {
            return Err(Rejection::Invalid);
        }
        let mut next = if full { Tree::default() } else { self.clone() };
        next.seq = seq;
        if let Some(root) = update.get("root") {
            next.root = node_id(root).ok_or(Rejection::Invalid)?;
        }
        if let Some(focus) = update.get("focus") {
            next.focus = node_id(focus).ok_or(Rejection::Invalid)?;
        }
        if let Some(name) = update.get("name").and_then(|n| n.as_str()) {
            next.name = Some(name)
                .filter(|name| name.len() <= MAX_LABEL)
                .and_then(|name| clean(name, false))
                .ok_or(Rejection::Invalid)?;
        }
        if let Some(presentation) = update.get("presentation").and_then(|p| p.as_str()) {
            next.presentation = presentation.to_owned();
        }
        match update.get("region") {
            Some(Value::Null) => next.region = None,
            Some(Value::Object(region)) => {
                let rows = region
                    .get("rows")
                    .and_then(|r| r.as_u64())
                    .ok_or(Rejection::Invalid)?;
                let cursor = region.get("cursor").and_then(|c| c.as_u64());
                next.region = Some((rows as usize, cursor.map(|c| c as usize)));
            },
            _ => {},
        }
        for node in update
            .get("nodes")
            .and_then(|n| n.as_array())
            .into_iter()
            .flatten()
        {
            let node = node.as_object().ok_or(Rejection::Invalid)?.clone();
            let (id, node) = clean_node(node).ok_or(Rejection::Invalid)?;
            next.nodes.insert(id, Arc::new(node));
        }
        for id in update
            .get("removed")
            .and_then(|r| r.as_array())
            .into_iter()
            .flatten()
            .filter_map(node_id)
        {
            next.nodes.remove(&id);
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
    assembly: Option<Assembly>,
    pub announcements: Vec<Announcement>,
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
        if wanted {
            self.awaiting_full = true;
            Some(demand_bytes())
        } else {
            self.awaiting_full = false;
            Some(idle_bytes())
        }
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
                vec![resync_bytes()]
            },
            Err(reason) => {
                // Never demand straight back for a rejected full tree
                // (spec §8.4): the program would build the same one.
                log::debug!("osc508: rejected full update ({:?})", reason);
                if self.tree.take().is_some() {
                    self.generation += 1;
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

pub struct PaneView<'a> {
    pub id: PaneId,
    pub title: String,
    pub x: usize,
    pub y: usize,
    pub cols: usize,
    pub rows: usize,
    pub cursor_row: Option<usize>,
    pub session: Option<&'a PaneSession>,
    /// The pane's visible text, for panes without a tree.
    pub text: Option<String>,
}

/// What a composed node stands for, so actions can be routed back.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Key {
    Root,
    TabList,
    Tab(usize),
    TabPanel,
    Pane(PaneId),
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

#[derive(Debug, Default)]
struct ClientState {
    /// The client's terminal said it supports OSC 508.
    supported: bool,
    /// Its terminal has a consumer that wants trees.
    demand: bool,
    /// The next update must be a full tree.
    need_full: bool,
    sent_tree: bool,
    seq: u64,
    focus: u32,
    last: Nodes,
    chunk: usize,
    next_group: u32,
    /// The nodes of the last composed tree, by composed id.
    keys: HashSet<u32>,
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
    },
    Demand,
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
            return match p.first()? {
                1 => Some(FromHost::Capabilities {
                    chunk_kib: p.get(2).map_or(CHUNK_KIB, |kib| usize::from(*kib)),
                }),
                2 => Some(FromHost::Demand),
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
        self.clients.entry(client).or_insert_with(|| ClientState {
            chunk: CHUNK_KIB * 1024,
            ..Default::default()
        });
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
            FromHost::Capabilities { chunk_kib } => {
                let state = self.clients.get_mut(&client)?;
                state.supported = true;
                state.chunk = chunk_kib.max(CHUNK_KIB) * 1024;
                None
            },
            FromHost::Demand => {
                let state = self.clients.get_mut(&client)?;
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
        let any_tree = view
            .panes
            .iter()
            .any(|p| p.session.is_some_and(|s| s.tree.is_some()));
        if !any_tree {
            // Nothing structured to show: hand the client's terminal back
            // its own cell exposure (spec §4 `clear`).
            return match self.clients.get_mut(&client) {
                Some(state) if state.sent_tree => {
                    state.sent_tree = false;
                    state.need_full = true;
                    state.last.clear();
                    state.keys.clear();
                    b"\x1b]508;t=clear\x1b\\".to_vec()
                },
                _ => vec![],
            };
        }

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

        let mut pane_ids = vec![];
        for pane in &view.panes {
            let wrapper = self.id(Key::Pane(pane.id));
            pane_ids.push(Value::from(wrapper));
            let pane_bounds = [pane.x, pane.y, pane.cols, pane.rows];
            let focused = view.focused == Some(pane.id);
            match pane.session.and_then(|s| s.tree.as_ref().map(|t| (s, t))) {
                Some((session, tree)) => {
                    let grafted = self.graft(pane, session, tree, &mut nodes);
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
                            "children": [grafted],
                            "bounds": pane_bounds,
                            "actions": ["click"],
                        })),
                    );
                    if focused {
                        focus = self.id(Key::Node(pane.id, tree.focus));
                    }
                },
                None => {
                    let value = pane.text.clone().unwrap_or_default();
                    let value: String =
                        sanitize(&value, true).chars().take(MAX_VALUE / 4).collect();
                    nodes.insert(
                        wrapper,
                        Arc::new(serde_json::json!({
                            "id": wrapper, "role": "terminal",
                            "label": sanitize(&pane.title, false),
                            "value": value, "multiline": true, "readonly": true,
                            "bounds": pane_bounds,
                            "actions": ["click"],
                        })),
                    );
                    if focused {
                        focus = wrapper;
                    }
                },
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

        let Some(state) = self.clients.get_mut(&client) else {
            return vec![];
        };
        state.keys = nodes.keys().copied().collect();
        let full = state.need_full || !state.sent_tree;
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
            return vec![];
        }
        state.seq = if full { 1 } else { state.seq + 1 };
        let update = Update {
            seq: state.seq,
            full: full.then_some(true),
            root: full.then_some(root),
            name: full.then_some("zellij"),
            presentation: full.then_some("replace"),
            focus,
            nodes: changed,
        };
        let json = serde_json::to_vec(&update).unwrap_or_default();
        state.focus = focus;
        state.last = nodes;
        state.need_full = false;
        state.sent_tree = true;
        let group = state.next_group;
        state.next_group = state.next_group.wrapping_add(1) & 0x7fff_ffff;
        log::debug!(
            "osc508: client {} {} update, {} bytes",
            client,
            if full { "full" } else { "incremental" },
            json.len()
        );
        sequences("update", full, &encode(&json), group, state.chunk)
    }

    /// Copy one pane's tree into the composed tree under remapped ids.
    /// Returns the composed id of the pane's root.
    fn graft(
        &mut self,
        pane: &PaneView,
        session: &PaneSession,
        tree: &Tree,
        nodes: &mut Nodes,
    ) -> u32 {
        // Where the program's bounds start, in zellij's own cells.
        let origin_row = match tree.region {
            None => Some(pane.y),
            Some((rows, cursor)) => pane.cursor_row.and_then(|row| {
                let k = cursor.unwrap_or(rows.saturating_sub(1));
                (pane.y + row).checked_sub(k)
            }),
        };
        let key = GraftKey {
            generation: session.generation,
            actions: session.actions,
            text_actions: session.text_actions,
            area: [pane.x, pane.y, pane.cols, pane.rows],
            origin_row,
        };
        if let Some(graft) = self.grafts.get(&pane.id).filter(|graft| graft.key == key) {
            nodes.extend(graft.nodes.iter().cloned());
            return graft.root;
        }
        // Programs can send any number; what doesn't fit isn't a position.
        let cells = |v: &Value| v.as_i64().filter(|n| i32::try_from(*n).is_ok());
        let mut grafted = Vec::with_capacity(tree.nodes.len());
        for (local, node) in &tree.nodes {
            let id = self.id(Key::Node(pane.id, *local));
            let mut node = Map::clone(node);
            node.insert("id".into(), id.into());
            for key in ["children", "labelled_by", "described_by", "controls"] {
                if node.contains_key(key) {
                    let mapped: Vec<Value> = id_list(&node, key)
                        .into_iter()
                        .map(|c| Value::from(self.id(Key::Node(pane.id, c))))
                        .collect();
                    node.insert(key.into(), Value::Array(mapped));
                }
            }
            if let Some(active) = node.get("active").and_then(node_id) {
                node.insert("active".into(), self.id(Key::Node(pane.id, active)).into());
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
            let bounds = node.get("bounds").and_then(|b| b.as_array()).and_then(|b| {
                let b: Vec<i64> = b.iter().filter_map(cells).collect();
                (b.len() == 4).then(|| (b[0], b[1], b[2], b[3]))
            });
            node.remove("bounds");
            if let (Some((c, r, w, h)), Some(origin_row)) = (bounds, origin_row) {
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
        nodes.extend(grafted.iter().cloned());
        self.grafts.insert(
            pane.id,
            Graft {
                key,
                root,
                nodes: grafted,
            },
        );
        root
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
                    text: None,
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
                    text: Some("$ ls".into()),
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
            mux.from_host(5, FromHost::Demand);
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
        mux.from_host(5, FromHost::Demand);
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
        mux.from_host(5, FromHost::Demand);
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
        assert_eq!(FromHost::parse(b"\x1b[?508;2y"), Some(FromHost::Demand));
        assert_eq!(FromHost::parse(b"\x1b[?508;2;1y"), Some(FromHost::Demand));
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
}
