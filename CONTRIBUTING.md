# Releasing

release-plz keeps a release PR open. The Conventional Commits on `master` decide its version.

1. If `Human audits` fails on it, a person in `.countersign/signers` runs `just countersign` on
   `master` and lands `.countersign/` there, not on the release PR.
2. Merge the release PR. CI runs again, then both crates, their tags, and the `iqa-cli` archives
   are published.

If that run fails:

- **Before publishing:** re-run the failed jobs, or land a fix on `master`.
- **`Plan binaries` failed**, because `master` had changes that the PR lacked: land another change.
- **`Attach binaries` failed:** re-run the failed jobs of the same run.
- **`iqa-cli` is on crates.io without a tag:** create the release at the commit that the crate
  names, then re-run the failed jobs of the run that published it, within 30 days:

```sh
version=2.0.0
commit=$(curl -sSf "https://static.crates.io/crates/iqa-cli/iqa-cli-$version.crate" |
  tar -xzO "iqa-cli-$version/.cargo_vcs_info.json" | jq -r .git.sha1)
gh release create "iqa-cli-v$version" --target "$commit" --title "iqa-cli-v$version" --notes ""
merge=$(gh api "repos/visualcommons/iqa-rs/commits/$commit/pulls" --jq '.[0].merge_commit_sha // empty')
gh run list --workflow release-plz.yml --commit "${merge:-$commit}"    # prints the ID of the run
gh run rerun RUN_ID --failed
```
