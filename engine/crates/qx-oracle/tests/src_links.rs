//! The `short` dump's optional `src` links parse and resolve (CPU only, manifest only).

use qx_oracle::Dump;
use std::path::Path;

#[test]
#[ignore = "needs bench_results/engine/oracle/short"]
fn short_dump_src_links_resolve() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    // `Dump::open` already rejects links that point at missing, later or mismatched entries.
    let dump = Dump::open(root.join("bench_results/engine/oracle/short")).unwrap();
    let (mut links, mut resolved) = (0usize, 0usize);
    for t in dump.tensors() {
        for (s, e) in dump.srcs(t) {
            links += 1;
            if let Some(e) = e {
                resolved += 1;
                assert_eq!((e.name.as_str(), e.ne), (s.name.as_str(), s.ne));
                assert!(e.key() < t.key());
            }
        }
    }
    println!("{links} src links, {resolved} resolve to dumped entries");
    assert!(links > 0, "dump has no src links (pre-0030 dump?)");
    assert!(resolved > 0);
}
