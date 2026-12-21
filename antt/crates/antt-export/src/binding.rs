// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Cryptographic binding manifest for whole-session `"antt stored items 2"` exports.
//!
//! Each item's exported fields—kind, name, ordinal place, admission status, declared digests,
//! hashed message payloads, and hashed `beside` metadata (level names, mentions, and data
//! signatures)—are committed together with the header (`build`, `made_by`) and the session's
//! trust-report byte under a single domain-separated SHA-256 root.
//!
//! What this proves: any post-export tampering, reordering, truncation, renaming, admission
//! flip, digest/message swap, or `beside` edit fails [`verify_file`] against the recorded
//! [`Manifest`]. It also catches files whose `session_clean` byte contradicts an item's
//! admission status, whose `place` field disagrees with item order, or whose message payload
//! does not hash to its declared SHA-256 digest.
//!
//! What remains in the live-process trusted base: that [`crate::lister::list`] copies the
//! kernel's true name, admission, and trust-report byte in the first place. Inside AnTT,
//! `tests/asks_the_kernel.rs` checks that boundary directly.

use crate::file::{Header, messages};
use crate::lister::{kind_byte, list, session_byte};
use crate::stream::Bytes;
use antt_terms::Globals;
use antt_terms::globals::ItemRef;
use antt_text::hash::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Format tag of the whole-session export stream covered by this manifest.
pub const FORMAT_TAG: &str = "antt stored items 2";

/// Domain-separation tag for the manifest root hash.
const ROOT_DOMAIN: &[u8] = b"antt export binding root 1\0";

/// Domain-separation tag for each per-item commitment hash.
const ITEM_DOMAIN: &[u8] = b"antt export binding item 1\0";

/// Header line emitted by [`Manifest::to_text`].
const TEXT_HEADER: &str = "antt-export-binding 1";

/// Cryptographic commitment to a single exported item.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BoundItem {
    pub kind: u8,
    pub name: String,
    pub place: u32,
    pub admission: u8,
    pub digests: Vec<Digest>,
    pub message_hashes: Vec<Digest>,
    pub beside_hash: Digest,
    pub commitment: Digest,
}

/// Cryptographic binding manifest for a whole-session export.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Manifest {
    pub build_hash: Digest,
    pub made_by_hash: Digest,
    pub session_clean: u8,
    pub items: Vec<BoundItem>,
    pub root: Digest,
}

/// Error returned when parsing or verifying an export file or manifest.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BindingError {
    UnexpectedEof,
    TrailingBytes(usize),
    InvalidUtf8,
    InvalidFormatTag(String),
    InvalidSessionByte(u8),
    InvalidKindByte(u8),
    InvalidAdmissionByte(u8),
    PlaceMismatch {
        expected: u32,
        found: u32,
    },
    CleanFlagContradiction {
        item: String,
        admission: u8,
    },
    DuplicateItemName(String),
    InvalidDeclarationAdmission {
        item: String,
        kind: u8,
        admission: u8,
    },
    InvalidMessageTag {
        item: String,
        tag: String,
    },
    AdmissionMessageMismatch {
        item: String,
        admission: u8,
        body_tag: String,
    },
    DeclarationNameMismatch {
        item: String,
        inner: String,
    },
    MessageDigestMismatch {
        item: String,
        index: usize,
        declared: Digest,
        computed: Digest,
    },
    RootMismatch {
        expected: Digest,
        computed: Digest,
    },
    ManifestMismatch(String),
    MalformedManifestText(String),
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindingError::UnexpectedEof => write!(f, "unexpected end of export stream"),
            BindingError::TrailingBytes(n) => {
                write!(f, "export stream has {n} trailing byte(s)")
            }
            BindingError::InvalidUtf8 => write!(f, "export stream contains invalid UTF-8"),
            BindingError::InvalidFormatTag(tag) => {
                write!(f, "expected format tag `{FORMAT_TAG}`, found `{tag}`")
            }
            BindingError::InvalidSessionByte(b) => {
                write!(f, "session_clean byte must be 0 or 1, found {b}")
            }
            BindingError::InvalidKindByte(b) => {
                write!(f, "item kind byte must be 1, 2, or 3, found {b}")
            }
            BindingError::InvalidAdmissionByte(b) => {
                write!(f, "item admission byte must be 1, 2, or 3, found {b}")
            }
            BindingError::PlaceMismatch { expected, found } => {
                write!(f, "item place mismatch: expected {expected}, found {found}")
            }
            BindingError::CleanFlagContradiction { item, admission } => write!(
                f,
                "session_clean is 1 but item `{item}` has non-checked admission {admission}"
            ),
            BindingError::DuplicateItemName(name) => {
                write!(f, "duplicate item name `{name}` in export stream")
            }
            BindingError::InvalidDeclarationAdmission {
                item,
                kind,
                admission,
            } => write!(
                f,
                "declaration `{item}` (kind {kind}) cannot have admission {admission}"
            ),
            BindingError::InvalidMessageTag { item, tag } => {
                write!(f, "invalid message tag `{tag}` for item `{item}`")
            }
            BindingError::AdmissionMessageMismatch {
                item,
                admission,
                body_tag,
            } => write!(
                f,
                "item `{item}` has admission {admission} which contradicts body tag `{body_tag}`"
            ),
            BindingError::DeclarationNameMismatch { item, inner } => write!(
                f,
                "declaration outer name `{item}` does not match inner message name `{inner}`"
            ),
            BindingError::MessageDigestMismatch {
                item,
                index,
                declared,
                computed,
            } => write!(
                f,
                "message {index} of item `{item}` hashes to {}, declared {}",
                computed.to_hex(),
                declared.to_hex()
            ),
            BindingError::RootMismatch { expected, computed } => write!(
                f,
                "binding root mismatch: expected {}, computed {}",
                expected.to_hex(),
                computed.to_hex()
            ),
            BindingError::ManifestMismatch(reason) => write!(f, "manifest mismatch: {reason}"),
            BindingError::MalformedManifestText(reason) => {
                write!(f, "malformed manifest text: {reason}")
            }
        }
    }
}

impl std::error::Error for BindingError {}

fn feed_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn feed_str(h: &mut Sha256, text: &str) {
    feed_bytes(h, text.as_bytes());
}

fn item_commitment(
    kind: u8,
    name: &str,
    place: u32,
    admission: u8,
    digests: &[Digest],
    message_hashes: &[Digest],
    beside_hash: Digest,
) -> Digest {
    let mut h = Sha256::new();
    h.update(ITEM_DOMAIN);
    h.update(&[kind]);
    feed_str(&mut h, name);
    h.update(&place.to_le_bytes());
    h.update(&[admission]);
    h.update(&(digests.len() as u32).to_le_bytes());
    for d in digests {
        h.update(&d.0);
    }
    h.update(&(message_hashes.len() as u32).to_le_bytes());
    for mh in message_hashes {
        h.update(&mh.0);
    }
    h.update(&beside_hash.0);
    h.finish()
}

fn compute_root(
    build_hash: Digest,
    made_by_hash: Digest,
    session_clean: u8,
    items: &[BoundItem],
) -> Digest {
    let mut h = Sha256::new();
    h.update(ROOT_DOMAIN);
    feed_str(&mut h, FORMAT_TAG);
    h.update(&build_hash.0);
    h.update(&made_by_hash.0);
    h.update(&[session_clean]);
    h.update(&(items.len() as u64).to_le_bytes());
    for item in items {
        h.update(&item.commitment.0);
    }
    h.finish()
}

/// Compute the cryptographic binding manifest directly from a live kernel session.
pub fn manifest_of(g: &Globals, header: &Header<'_>) -> Manifest {
    manifest_of_under::<Globals>(g, header)
}

/// Compute the cryptographic binding manifest for a session checked under kernel marker `K`.
pub fn manifest_of_under<K: 'static>(g: &Globals, header: &Header<'_>) -> Manifest {
    write_with_manifest_under::<K>(g, header).1
}

/// Write a whole-session `"antt stored items 2"` export together with its cryptographic binding
/// manifest in a single serialization pass.
pub fn write_with_manifest_under<K: 'static>(
    g: &Globals,
    header: &Header<'_>,
) -> (Vec<u8>, Manifest) {
    let mut out = Vec::new();
    out.str(FORMAT_TAG);
    out.str(header.build);
    out.str(header.made_by);
    let session_clean = session_byte::<K>(g);
    out.u8(session_clean);

    let build_hash = Sha256::digest(header.build.as_bytes());
    let made_by_hash = Sha256::digest(header.made_by.as_bytes());
    let listed = list(g);
    let places: HashMap<ItemRef, u32> =
        (listed.iter().zip(0u32..)).map(|(l, n)| (l.item, n)).collect();
    out.count(listed.len());

    let mut items = Vec::with_capacity(listed.len());
    for l in &listed {
        let kind = kind_byte(l.item);
        let place = places[&l.item];
        let admission = l.admission_byte();
        out.u8(kind);
        out.str(&l.name);
        out.u32(place);
        out.u8(admission);

        let msgs = messages::<Vec<u8>>(g, l.item);
        let mut message_hashes = Vec::with_capacity(msgs.len());
        assert_eq!(
            l.digests.len(),
            msgs.len(),
            "lister digest count must match message count for `{}`",
            l.name
        );
        for (digest, m) in l.digests.iter().zip(&msgs) {
            let mh = Sha256::digest(m);
            assert_eq!(
                *digest, mh,
                "lister digest mismatch for message of `{}`",
                l.name
            );
            out.extend_from_slice(&digest.0);
            out.bytes(m);
            message_hashes.push(mh);
        }

        let mut beside = Vec::new();
        let mentions = Vec::from_iter(g.mentions_of(l.item).iter().map(|m| places[m]));
        crate::beside::write(g, l.item, &mentions, &mut beside);
        let beside_hash = Sha256::digest(&beside);
        out.bytes(&beside);

        let commitment = item_commitment(
            kind,
            &l.name,
            place,
            admission,
            &l.digests,
            &message_hashes,
            beside_hash,
        );
        items.push(BoundItem {
            kind,
            name: l.name.to_string(),
            place,
            admission,
            digests: l.digests.clone(),
            message_hashes,
            beside_hash,
            commitment,
        });
    }
    let root = compute_root(build_hash, made_by_hash, session_clean, &items);
    let manifest = Manifest {
        build_hash,
        made_by_hash,
        session_clean,
        items,
        root,
    };
    (out, manifest)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], BindingError> {
        let end = self.at.checked_add(n).ok_or(BindingError::UnexpectedEof)?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(BindingError::UnexpectedEof)?;
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, BindingError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, BindingError> {
        let raw = self.take(4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn u64(&mut self) -> Result<u64, BindingError> {
        let raw = self.take(8)?;
        Ok(u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]))
    }

    fn digest(&mut self) -> Result<Digest, BindingError> {
        let raw = self.take(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(raw);
        Ok(Digest(out))
    }

    fn bytes(&mut self) -> Result<&'a [u8], BindingError> {
        let len_u64 = self.u64()?;
        let len = usize::try_from(len_u64).map_err(|_| BindingError::UnexpectedEof)?;
        self.take(len)
    }

    fn str(&mut self) -> Result<&'a str, BindingError> {
        std::str::from_utf8(self.bytes()?).map_err(|_| BindingError::InvalidUtf8)
    }

    fn finish(self) -> Result<(), BindingError> {
        let remaining = self.bytes.len().saturating_sub(self.at);
        if remaining == 0 {
            Ok(())
        } else {
            Err(BindingError::TrailingBytes(remaining))
        }
    }
}

/// Independently parse a serialized `"antt stored items 2"` file, validate internal framing,
/// message digests, item ordering, and trust-report consistency, and return its [`Manifest`].
pub fn manifest_from_file_bytes(bytes: &[u8]) -> Result<Manifest, BindingError> {
    let mut c = Cursor { bytes, at: 0 };
    let tag = c.str()?;
    if tag != FORMAT_TAG {
        return Err(BindingError::InvalidFormatTag(tag.to_string()));
    }
    let build_hash = Sha256::digest(c.str()?.as_bytes());
    let made_by_hash = Sha256::digest(c.str()?.as_bytes());
    let session_clean = c.u8()?;
    if session_clean > 1 {
        return Err(BindingError::InvalidSessionByte(session_clean));
    }
    let count = c.u32()?;
    let mut seen_names = HashSet::with_capacity(usize::try_from(count).unwrap_or(0).min(1024));
    let mut items = Vec::with_capacity(usize::try_from(count).unwrap_or(0).min(1024));
    for idx in 0..count {
        let kind = c.u8()?;
        let expected_digests = match kind {
            1 => 2,
            2 | 3 => 1,
            other => return Err(BindingError::InvalidKindByte(other)),
        };
        let name = c.str()?.to_string();
        if !seen_names.insert(name.clone()) {
            return Err(BindingError::DuplicateItemName(name));
        }
        let place = c.u32()?;
        if place != idx {
            return Err(BindingError::PlaceMismatch {
                expected: idx,
                found: place,
            });
        }
        let admission = c.u8()?;
        if !matches!(admission, 1..=3) {
            return Err(BindingError::InvalidAdmissionByte(admission));
        }
        if kind != 1 && admission == 2 {
            return Err(BindingError::InvalidDeclarationAdmission {
                item: name,
                kind,
                admission,
            });
        }
        if session_clean == 1 && admission != 1 {
            return Err(BindingError::CleanFlagContradiction { item: name, admission });
        }
        let mut digests = Vec::with_capacity(expected_digests);
        let mut message_hashes = Vec::with_capacity(expected_digests);
        let mut raw_messages = Vec::with_capacity(expected_digests);
        for msg_idx in 0..expected_digests {
            let declared = c.digest()?;
            let msg = c.bytes()?;
            let computed = Sha256::digest(msg);
            if computed != declared {
                return Err(BindingError::MessageDigestMismatch {
                    item: name,
                    index: msg_idx,
                    declared,
                    computed,
                });
            }
            digests.push(declared);
            message_hashes.push(computed);
            raw_messages.push(msg);
        }
        validate_item_messages(kind, &name, admission, &raw_messages)?;
        let beside = c.bytes()?;
        let beside_hash = Sha256::digest(beside);
        let commitment = item_commitment(
            kind,
            &name,
            place,
            admission,
            &digests,
            &message_hashes,
            beside_hash,
        );
        items.push(BoundItem {
            kind,
            name,
            place,
            admission,
            digests,
            message_hashes,
            beside_hash,
            commitment,
        });
    }
    c.finish()?;
    let root = compute_root(build_hash, made_by_hash, session_clean, &items);
    Ok(Manifest {
        build_hash,
        made_by_hash,
        session_clean,
        items,
        root,
    })
}

/// Validate inner message tags, declaration outer-vs-inner names, and `admission` vs assumed body.
fn validate_item_messages(
    kind: u8,
    name: &str,
    admission: u8,
    msgs: &[&[u8]],
) -> Result<(), BindingError> {
    match kind {
        1 => {
            let mut iface = Cursor { bytes: msgs[0], at: 0 };
            let mut body = Cursor { bytes: msgs[1], at: 0 };
            let iface_tag = iface.str()?;
            let body_tag = body.str()?;
            let pair_ok = matches!(
                (iface_tag, body_tag),
                ("antt def iface", "antt def body" | "antt def assumed")
                    | ("antt sealed iface", "antt sealed body")
                    | ("antt symbol iface", "antt def symbol")
            );
            if !pair_ok {
                return Err(BindingError::InvalidMessageTag {
                    item: name.to_string(),
                    tag: format!("{iface_tag} / {body_tag}"),
                });
            }
            if (admission == 1 && body_tag == "antt def assumed")
                || (admission == 2 && body_tag != "antt def assumed")
            {
                return Err(BindingError::AdmissionMessageMismatch {
                    item: name.to_string(),
                    admission,
                    body_tag: body_tag.to_string(),
                });
            }
        }
        2 => {
            let mut data = Cursor { bytes: msgs[0], at: 0 };
            let tag = data.str()?;
            if tag != "antt data decl" {
                return Err(BindingError::InvalidMessageTag {
                    item: name.to_string(),
                    tag: tag.to_string(),
                });
            }
            // level_params: u32, level: (u64, u32, params * (u32, u64)), sorts_count: u32, first_sort_name: str
            let _ = data.u32()?;
            let _ = data.u64()?;
            let lparams = data.u32()?;
            for _ in 0..lparams {
                let _ = data.u32()?;
                let _ = data.u64()?;
            }
            let sorts_count = data.u32()?;
            if sorts_count == 0 {
                return Err(BindingError::InvalidMessageTag {
                    item: name.to_string(),
                    tag: "antt data decl (no sorts)".to_string(),
                });
            }
            let first_sort = data.str()?;
            if first_sort != name {
                return Err(BindingError::DeclarationNameMismatch {
                    item: name.to_string(),
                    inner: first_sort.to_string(),
                });
            }
        }
        3 => {
            let mut rec = Cursor { bytes: msgs[0], at: 0 };
            let tag = rec.str()?;
            if tag != "antt record decl" {
                return Err(BindingError::InvalidMessageTag {
                    item: name.to_string(),
                    tag: tag.to_string(),
                });
            }
            let inner_name = rec.str()?;
            if inner_name != name {
                return Err(BindingError::DeclarationNameMismatch {
                    item: name.to_string(),
                    inner: inner_name.to_string(),
                });
            }
        }
        other => return Err(BindingError::InvalidKindByte(other)),
    }
    Ok(())
}

/// Verify an exported `"antt stored items 2"` file against an expected [`Manifest`].
pub fn verify_file(bytes: &[u8], expected: &Manifest) -> Result<(), BindingError> {
    let computed = manifest_from_file_bytes(bytes)?;
    if computed.root != expected.root {
        return Err(BindingError::RootMismatch {
            expected: expected.root,
            computed: computed.root,
        });
    }
    if computed.build_hash != expected.build_hash {
        return Err(BindingError::ManifestMismatch("build_hash differs".into()));
    }
    if computed.made_by_hash != expected.made_by_hash {
        return Err(BindingError::ManifestMismatch("made_by_hash differs".into()));
    }
    if computed.session_clean != expected.session_clean {
        return Err(BindingError::ManifestMismatch(
            "session_clean differs".into(),
        ));
    }
    if computed.items != expected.items {
        return Err(BindingError::ManifestMismatch("items differ".into()));
    }
    Ok(())
}

impl Manifest {
    /// Serialize the manifest root and metadata into a stable, line-oriented sidecar text format.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(TEXT_HEADER);
        out.push('\n');
        out.push_str(&format!("root {}\n", self.root.to_hex()));
        out.push_str(&format!("build_hash {}\n", self.build_hash.to_hex()));
        out.push_str(&format!("made_by_hash {}\n", self.made_by_hash.to_hex()));
        out.push_str(&format!("session_clean {}\n", self.session_clean));
        out.push_str(&format!("item_count {}\n", self.items.len()));
        for item in &self.items {
            out.push_str(&format!(
                "item {} {} {} {}\n",
                item.place,
                item.kind,
                item.admission,
                item.commitment.to_hex()
            ));
        }
        out
    }

    /// Parse a manifest root summary emitted by [`Manifest::to_text`].
    pub fn parse_summary(text: &str) -> Result<ManifestSummary, BindingError> {
        let mut lines = text.lines();
        match lines.next() {
            Some(TEXT_HEADER) => {}
            _ => return Err(BindingError::MalformedManifestText("bad header".into())),
        }
        let root = parse_digest_line(lines.next(), "root")?;
        let build_hash = parse_digest_line(lines.next(), "build_hash")?;
        let made_by_hash = parse_digest_line(lines.next(), "made_by_hash")?;
        let session_clean = parse_u8_line(lines.next(), "session_clean")?;
        if session_clean > 1 {
            return Err(BindingError::InvalidSessionByte(session_clean));
        }
        let item_count = parse_usize_line(lines.next(), "item_count")?;
        let mut item_commitments = Vec::with_capacity(item_count.min(1024));
        for idx in 0..item_count {
            let line = lines
                .next()
                .ok_or_else(|| BindingError::MalformedManifestText("truncated items".into()))?;
            let mut parts = line.split_ascii_whitespace();
            if parts.next() != Some("item") {
                return Err(BindingError::MalformedManifestText("expected item line".into()));
            }
            let place = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or_else(|| BindingError::MalformedManifestText("bad item place".into()))?;
            if place as usize != idx {
                return Err(BindingError::MalformedManifestText(
                    "item place out of sequence".into(),
                ));
            }
            let kind = parts
                .next()
                .and_then(|s| s.parse::<u8>().ok())
                .filter(|k| matches!(k, 1..=3))
                .ok_or_else(|| BindingError::MalformedManifestText("bad item kind".into()))?;
            let admission = parts
                .next()
                .and_then(|s| s.parse::<u8>().ok())
                .filter(|a| matches!(a, 1..=3))
                .ok_or_else(|| BindingError::MalformedManifestText("bad item admission".into()))?;
            let commitment = parse_hex_digest(parts.next())?;
            if parts.next().is_some() {
                return Err(BindingError::MalformedManifestText("extra item field".into()));
            }
            if session_clean == 1 && admission != 1 {
                return Err(BindingError::CleanFlagContradiction {
                    item: format!("#{place}"),
                    admission,
                });
            }
            item_commitments.push((kind, place, admission, commitment));
        }
        if lines.next().is_some() {
            return Err(BindingError::MalformedManifestText("trailing lines".into()));
        }
        let mut h = Sha256::new();
        h.update(ROOT_DOMAIN);
        feed_str(&mut h, FORMAT_TAG);
        h.update(&build_hash.0);
        h.update(&made_by_hash.0);
        h.update(&[session_clean]);
        h.update(&(item_commitments.len() as u64).to_le_bytes());
        for &(_, _, _, commitment) in &item_commitments {
            h.update(&commitment.0);
        }
        let computed = h.finish();
        if computed != root {
            return Err(BindingError::RootMismatch {
                expected: root,
                computed,
            });
        }
        Ok(ManifestSummary {
            root,
            build_hash,
            made_by_hash,
            session_clean,
            item_commitments,
        })
    }
}

/// Parsed summary of a sidecar manifest text file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ManifestSummary {
    pub root: Digest,
    pub build_hash: Digest,
    pub made_by_hash: Digest,
    pub session_clean: u8,
    pub item_commitments: Vec<(u8, u32, u8, Digest)>,
}

impl ManifestSummary {
    /// Verify a serialized export file against this parsed sidecar manifest.
    pub fn verify_file(&self, bytes: &[u8]) -> Result<(), BindingError> {
        let computed = manifest_from_file_bytes(bytes)?;
        if computed.root != self.root {
            return Err(BindingError::RootMismatch {
                expected: self.root,
                computed: computed.root,
            });
        }
        if computed.build_hash != self.build_hash
            || computed.made_by_hash != self.made_by_hash
            || computed.session_clean != self.session_clean
            || computed.items.len() != self.item_commitments.len()
        {
            return Err(BindingError::ManifestMismatch("header differs".into()));
        }
        for (item, &(kind, place, admission, commitment)) in
            computed.items.iter().zip(&self.item_commitments)
        {
            if (item.kind, item.place, item.admission, item.commitment)
                != (kind, place, admission, commitment)
            {
                return Err(BindingError::ManifestMismatch(format!(
                    "item `{}` differs from summary",
                    item.name
                )));
            }
        }
        Ok(())
    }
}

fn parse_digest_line(line: Option<&str>, key: &str) -> Result<Digest, BindingError> {
    let line = line.ok_or_else(|| BindingError::MalformedManifestText(format!("missing {key}")))?;
    let mut parts = line.split_ascii_whitespace();
    if parts.next() != Some(key) {
        return Err(BindingError::MalformedManifestText(format!("expected {key}")));
    }
    let digest = parse_hex_digest(parts.next())?;
    if parts.next().is_some() {
        return Err(BindingError::MalformedManifestText(format!(
            "extra field on {key}"
        )));
    }
    Ok(digest)
}

fn parse_u8_line(line: Option<&str>, key: &str) -> Result<u8, BindingError> {
    let line = line.ok_or_else(|| BindingError::MalformedManifestText(format!("missing {key}")))?;
    let mut parts = line.split_ascii_whitespace();
    if parts.next() != Some(key) {
        return Err(BindingError::MalformedManifestText(format!("expected {key}")));
    }
    let value = parts
        .next()
        .and_then(|s| s.parse::<u8>().ok())
        .ok_or_else(|| BindingError::MalformedManifestText(format!("bad {key}")))?;
    if parts.next().is_some() {
        return Err(BindingError::MalformedManifestText(format!(
            "extra field on {key}"
        )));
    }
    Ok(value)
}

fn parse_usize_line(line: Option<&str>, key: &str) -> Result<usize, BindingError> {
    let line = line.ok_or_else(|| BindingError::MalformedManifestText(format!("missing {key}")))?;
    let mut parts = line.split_ascii_whitespace();
    if parts.next() != Some(key) {
        return Err(BindingError::MalformedManifestText(format!("expected {key}")));
    }
    let value = parts
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| BindingError::MalformedManifestText(format!("bad {key}")))?;
    if parts.next().is_some() {
        return Err(BindingError::MalformedManifestText(format!(
            "extra field on {key}"
        )));
    }
    Ok(value)
}

fn parse_hex_digest(hex: Option<&str>) -> Result<Digest, BindingError> {
    let hex = hex.ok_or_else(|| BindingError::MalformedManifestText("missing digest".into()))?;
    if hex.len() != 64 || !hex.is_ascii() {
        return Err(BindingError::MalformedManifestText("digest must be 64 hex chars".into()));
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(Digest(out))
}

fn hex_nibble(b: u8) -> Result<u8, BindingError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(BindingError::MalformedManifestText("digest must be lowercase hex".into())),
    }
}
