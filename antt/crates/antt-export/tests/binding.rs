// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

//! Tamper-evidence, structural validation, and CLI safety tests for `antt_export::binding`.

use antt_export::binding::{
    BindingError, FORMAT_TAG, Manifest, manifest_from_file_bytes, verify_file,
};
use antt_export::stream::Bytes;
use antt_text::hash::Sha256;
use std::path::PathBuf;
use std::process::Command;

struct TestItem {
    kind: u8,
    name: String,
    place: u32,
    admission: u8,
    messages: Vec<Vec<u8>>,
    bad_digest: Option<[u8; 32]>,
    beside: Vec<u8>,
}

fn def_iface_msg(tag: &str, payload: &[u8]) -> Vec<u8> {
    let mut m = Vec::new();
    m.str(tag);
    m.extend_from_slice(payload);
    m
}

fn def_body_msg(tag: &str, payload: &[u8]) -> Vec<u8> {
    let mut m = Vec::new();
    m.str(tag);
    m.extend_from_slice(payload);
    m
}

fn data_msg(first_sort: &str) -> Vec<u8> {
    let mut m = Vec::new();
    m.str("antt data decl");
    m.u32(0); // level_params
    m.u64(0); // level constant
    m.u32(0); // level params count
    m.u32(1); // sorts count
    m.str(first_sort);
    m
}

fn record_msg(name: &str) -> Vec<u8> {
    let mut m = Vec::new();
    m.str("antt record decl");
    m.str(name);
    m
}

fn encode_export(build: &str, made_by: &str, session_clean: u8, items: &[TestItem]) -> Vec<u8> {
    let mut out = Vec::new();
    out.str(FORMAT_TAG);
    out.str(build);
    out.str(made_by);
    out.u8(session_clean);
    out.count(items.len());
    for item in items {
        out.u8(item.kind);
        out.str(&item.name);
        out.u32(item.place);
        out.u8(item.admission);
        for (i, msg) in item.messages.iter().enumerate() {
            let digest = if i == 0 && item.bad_digest.is_some() {
                item.bad_digest.unwrap()
            } else {
                Sha256::digest(msg).0
            };
            out.extend_from_slice(&digest);
            out.bytes(msg);
        }
        out.bytes(&item.beside);
    }
    out
}

fn sample_items() -> Vec<TestItem> {
    vec![
        TestItem {
            kind: 1,
            name: "id".into(),
            place: 0,
            admission: 1,
            messages: vec![
                def_iface_msg("antt def iface", b"iface-id"),
                def_body_msg("antt def body", b"body-id"),
            ],
            bad_digest: None,
            beside: b"beside-id".to_vec(),
        },
        TestItem {
            kind: 2,
            name: "Nat".into(),
            place: 1,
            admission: 1,
            messages: vec![data_msg("Nat")],
            bad_digest: None,
            beside: b"beside-nat".to_vec(),
        },
    ]
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("antt-binding-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn export_bin() -> PathBuf {
    std::path::absolute(env!("CARGO_BIN_EXE_antt-export")).expect("binary path")
}

#[test]
fn valid_export_verifies_and_round_trips_summary() {
    let bytes = encode_export("src-1", "test-run", 1, &sample_items());
    let manifest = manifest_from_file_bytes(&bytes).expect("valid export parses");
    assert_eq!(manifest.items.len(), 2);
    assert_eq!(manifest.session_clean, 1);
    verify_file(&bytes, &manifest).expect("manifest verifies unchanged export");

    let text = manifest.to_text();
    let summary = Manifest::parse_summary(&text).expect("summary parses");
    summary
        .verify_file(&bytes)
        .expect("summary verifies unchanged export");
}

#[test]
fn detects_tampering_across_every_bound_field() {
    let base = encode_export("src-1", "test-run", 1, &sample_items());
    let expected = manifest_from_file_bytes(&base).expect("base valid");
    let summary = Manifest::parse_summary(&expected.to_text()).expect("summary valid");

    // Header build changed.
    let changed_build = encode_export("src-2", "test-run", 1, &sample_items());
    assert!(matches!(
        verify_file(&changed_build, &expected),
        Err(BindingError::RootMismatch { .. })
    ));

    // Header made_by changed.
    let changed_made = encode_export("src-1", "other-run", 1, &sample_items());
    assert!(matches!(
        verify_file(&changed_made, &expected),
        Err(BindingError::RootMismatch { .. })
    ));

    // Session clean flipped 1 -> 0.
    let flipped_clean = encode_export("src-1", "test-run", 0, &sample_items());
    assert!(matches!(
        verify_file(&flipped_clean, &expected),
        Err(BindingError::RootMismatch { .. })
    ));
    assert!(matches!(
        summary.verify_file(&flipped_clean),
        Err(BindingError::RootMismatch { .. })
    ));

    // Item renamed.
    let mut renamed = sample_items();
    renamed[0].name = "di".into();
    let renamed_bytes = encode_export("src-1", "test-run", 1, &renamed);
    assert!(matches!(
        verify_file(&renamed_bytes, &expected),
        Err(BindingError::RootMismatch { .. })
    ));

    // Admission flipped (Checked -> Assumed with matching assumed body), session_clean = 0.
    let mut assumed = sample_items();
    assumed[0].admission = 2;
    assumed[0].messages[1] = def_body_msg("antt def assumed", b"");
    let assumed_bytes = encode_export("src-1", "test-run", 0, &assumed);
    assert!(matches!(
        verify_file(&assumed_bytes, &expected),
        Err(BindingError::RootMismatch { .. })
    ));

    // Message replaced with recomputed matching digest.
    let mut replaced_msg = sample_items();
    replaced_msg[0].messages[1] = def_body_msg("antt def body", b"body-swapped");
    let replaced_bytes = encode_export("src-1", "test-run", 1, &replaced_msg);
    assert!(matches!(
        verify_file(&replaced_bytes, &expected),
        Err(BindingError::RootMismatch { .. })
    ));

    // Beside metadata altered.
    let mut altered_beside = sample_items();
    altered_beside[1].beside = b"beside-forged".to_vec();
    let beside_bytes = encode_export("src-1", "test-run", 1, &altered_beside);
    assert!(matches!(
        verify_file(&beside_bytes, &expected),
        Err(BindingError::RootMismatch { .. })
    ));

    // Items reordered (even with rewritten place indices).
    let reordered = vec![
        TestItem {
            kind: 2,
            name: "Nat".into(),
            place: 0,
            admission: 1,
            messages: vec![data_msg("Nat")],
            bad_digest: None,
            beside: b"beside-nat".to_vec(),
        },
        TestItem {
            kind: 1,
            name: "id".into(),
            place: 1,
            admission: 1,
            messages: vec![
                def_iface_msg("antt def iface", b"iface-id"),
                def_body_msg("antt def body", b"body-id"),
            ],
            bad_digest: None,
            beside: b"beside-id".to_vec(),
        },
    ];
    let reordered_bytes = encode_export("src-1", "test-run", 1, &reordered);
    assert!(matches!(
        verify_file(&reordered_bytes, &expected),
        Err(BindingError::RootMismatch { .. })
    ));
}

#[test]
fn rejects_structural_semantic_and_trust_contradictions() {
    // session_clean = 1 with Assumed item.
    let mut bad_clean = sample_items();
    bad_clean[0].admission = 2;
    bad_clean[0].messages[1] = def_body_msg("antt def assumed", b"");
    let bytes = encode_export("src-1", "test-run", 1, &bad_clean);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::CleanFlagContradiction { .. })
    ));

    // Checked admission (1) claiming an assumed body tag.
    let mut assumed_as_checked = sample_items();
    assumed_as_checked[0].messages[1] = def_body_msg("antt def assumed", b"");
    let bytes = encode_export("src-1", "test-run", 1, &assumed_as_checked);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::AdmissionMessageMismatch { .. })
    ));

    // Mismatched iface/body tags.
    let mut bad_tags = sample_items();
    bad_tags[0].messages[0] = def_iface_msg("antt sealed iface", b"");
    let bytes = encode_export("src-1", "test-run", 1, &bad_tags);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::InvalidMessageTag { .. })
    ));

    // Declaration with admission = 2 (Assumed).
    let mut bad_decl_adm = sample_items();
    bad_decl_adm[1].admission = 2;
    let bytes = encode_export("src-1", "test-run", 0, &bad_decl_adm);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::InvalidDeclarationAdmission { .. })
    ));

    // Data outer name disagrees with inner first sort name.
    let mut bad_data_name = sample_items();
    bad_data_name[1].messages[0] = data_msg("Int");
    let bytes = encode_export("src-1", "test-run", 1, &bad_data_name);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::DeclarationNameMismatch { .. })
    ));

    // Record outer name disagrees with inner name.
    let bad_record = vec![TestItem {
        kind: 3,
        name: "Pair".into(),
        place: 0,
        admission: 1,
        messages: vec![record_msg("Other")],
        bad_digest: None,
        beside: b"".to_vec(),
    }];
    let bytes = encode_export("src-1", "test-run", 1, &bad_record);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::DeclarationNameMismatch { .. })
    ));

    // Duplicate item name.
    let mut dup = sample_items();
    dup[1].name = "id".into();
    dup[1].messages[0] = data_msg("id");
    let bytes = encode_export("src-1", "test-run", 1, &dup);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::DuplicateItemName(_))
    ));

    // Declared digest does not match message SHA-256.
    let mut bad_digest = sample_items();
    bad_digest[0].bad_digest = Some([0x11; 32]);
    let bytes = encode_export("src-1", "test-run", 1, &bad_digest);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::MessageDigestMismatch { .. })
    ));

    // Wrong place index.
    let mut bad_place = sample_items();
    bad_place[1].place = 9;
    let bytes = encode_export("src-1", "test-run", 1, &bad_place);
    assert!(matches!(
        manifest_from_file_bytes(&bytes),
        Err(BindingError::PlaceMismatch {
            expected: 1,
            found: 9
        })
    ));

    // Trailing byte.
    let mut trailing = encode_export("src-1", "test-run", 1, &sample_items());
    trailing.push(0);
    assert!(matches!(
        manifest_from_file_bytes(&trailing),
        Err(BindingError::TrailingBytes(1))
    ));

    // Truncated stream.
    let truncated = encode_export("src-1", "test-run", 1, &sample_items());
    assert!(matches!(
        manifest_from_file_bytes(&truncated[..truncated.len() - 1]),
        Err(BindingError::UnexpectedEof)
    ));

    // Wrong format tag.
    let mut wrong_tag = Vec::new();
    wrong_tag.str("antt stored items 1");
    assert!(matches!(
        manifest_from_file_bytes(&wrong_tag),
        Err(BindingError::InvalidFormatTag(_))
    ));

    // Tampered manifest text root.
    let manifest = manifest_from_file_bytes(&encode_export("src-1", "test-run", 1, &sample_items()))
        .expect("valid");
    let tampered_text = manifest
        .to_text()
        .replace(&manifest.root.to_hex(), &"0".repeat(64));
    assert!(matches!(
        Manifest::parse_summary(&tampered_text),
        Err(BindingError::RootMismatch { .. })
    ));
}

#[test]
fn cli_rejects_binding_aliasing_source_tree_and_header_spoofing_paths() {
    let dir = temp_dir("cli");
    let good = dir.join("good.core.antt");
    std::fs::write(&good, "a : Type 1\na = Type 0\n").expect("write core file");

    // 1. First create a valid export + binding pair.
    let out = dir.join("out");
    let bind = dir.join("out.binding");
    let status = Command::new(export_bin())
        .current_dir(&dir)
        .args(["-o", "out", "--binding", "out.binding", "good.core.antt"])
        .status()
        .expect("run antt-export");
    assert!(status.success());
    let orig_out = std::fs::read(&out).expect("read out");
    let orig_bind = std::fs::read(&bind).expect("read bind");

    // 2. Aliasing `-o out --binding ./out` must fail without modifying `out`.
    let res = Command::new(export_bin())
        .current_dir(&dir)
        .args(["-o", "out", "--binding", "./out", "good.core.antt"])
        .output()
        .expect("run aliased");
    assert_eq!(res.status.code(), Some(2));
    assert_eq!(std::fs::read(&out).expect("read out"), orig_out);

    // 3. Aliasing `-o out --binding out.partial` must fail without touching `out` or `out.binding`.
    let res = Command::new(export_bin())
        .current_dir(&dir)
        .args(["-o", "out", "--binding", "out.partial", "good.core.antt"])
        .output()
        .expect("run partial alias");
    assert_eq!(res.status.code(), Some(2));
    assert_eq!(std::fs::read(&out).expect("read out"), orig_out);
    assert_eq!(std::fs::read(&bind).expect("read bind"), orig_bind);

    // 4. `--binding` under a library's `src/` tree must be rejected (exit 2).
    let proj = dir.join("proj");
    let src = proj.join("src");
    std::fs::create_dir_all(&src).expect("create proj/src");
    std::fs::write(
        proj.join("antt-project.json"),
        r#"{"libraries":[{"name":"Demo","src":"src"}]}"#,
    )
    .expect("write project json");
    std::fs::write(src.join("Main.antt"), "a : Type 1\na = Type 0\n").expect("write module");
    let inside_src = src.join("Manifest.antt");
    let res = Command::new(export_bin())
        .current_dir(&dir)
        .args([
            "-o",
            "lib.export",
            "--binding",
            inside_src.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("run binding inside src");
    assert_eq!(
        res.status.code(),
        Some(2),
        "stderr: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(!inside_src.exists());

    // 5. Input filename containing Unicode line separator or bidi override must be rejected (exit 2).
    for bad_name in ["bad\u{2028}file.antt", "bad\u{202a}file.antt"] {
        let res = Command::new(export_bin())
            .current_dir(&dir)
            .args(["-o", "bad.export", bad_name])
            .output()
            .expect("run spoofing path");
        assert_eq!(res.status.code(), Some(2));
    }

    let _ = std::fs::remove_dir_all(&dir);
}
