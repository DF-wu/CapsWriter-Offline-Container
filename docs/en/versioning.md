# Fork versions and release channels

> [Documentation home](README.md) · [繁體中文](../zh-TW/versioning.md) · English

V4 is the development track. See the [V3 to V4 migration guide](migration-v3-to-v4.md) for upgrade and rollback steps. The latest published release is `fork-v3.0.1`. Fork versions are independent of upstream v2.6.

## Tracks and authoritative refs

| Track | Reference | Policy |
|---|---|---|
| V4 | `v4` | Integrate desktop, server and client changes here before merging to `master`. |
| V3 | `fork-v3.*` | Use release tags to reproduce a published build. |
| V2 | `fork-v2.*` | Historical releases for reproduction and rollback. |
| V1 (Legacy, EOL) | `maintenance/v1` | Historical source only. No fixes, security updates, backports, upstream syncs or new releases. |

PR #5 completed the final V1 upstream refresh through `84912d5` and migrated the integration to `core/`. The earlier snapshot `archive/v1-legacy` and tag `fork-pre-reset-20260525-1411` remain immutable at `b46ca74`. The V1 retirement applies to the fork generation only. The HTTP `/v1` API remains supported.

## Version and image names

- v2 and v3 release tags use `fork-v2.<minor>.<patch>` and `fork-v3.<minor>.<patch>`
- release candidates append the SemVer pre-release suffix `-rc.<n>` and are
  marked as GitHub pre-releases; a final tag never reuses an RC tag
- image workflows on `master` publish immutable `sha-<full-git-sha>` plus a
  guarded `latest` promotion for the current `master` tip
- the current workflows publish no moving major-version channel tags

Upstream tags remain upstream identifiers and are never recreated as fork
release tags.

### Current release and publication boundary

In `fork-v3.0.1`, both the package and server runtime identify as `3.0.1`. The `/health` and `/ready` responses expose this as `fork_version` and retain upstream `version: "2.6"`. V2.2.0 used `fork_version: "2.2.0"`. [V3 release notes](release-notes.md) · [V2 → V3 migration and rollback](migration-v2-to-v3.md)

Merging to `master` starts both GHCR image workflows. Use the immutable image references from the release to deploy that version. Its `VALIDATION.md` attachment records the tag commit, CI and packaging runs, ZIP checksums and image digests. Updating an external Portainer stack is a separate deployment. [Release downloads](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.1) · [Release procedure](releasing.md)

## Moving from v1 to v2

Treat migration as a parallel deployment, not an in-place Git merge:

1. Back up `.env`, hotword files, role files, and any local model cache.
2. Start v2 on different WebSocket and HTTP ports.
3. Run `/health`, `/ready`, model listing, and a known Chinese and English audio
   transcription.
4. Point one CLI/TUI client at v2 and verify the required response formats.
5. Move clients gradually; keep v1 stopped but recoverable until the rollback
   window closes.

Configuration names and capability differences are documented in the paired
release notes. Never copy a v1 Python source tree over v2.

## Upstream synchronization

Only commits merged into upstream `master` are candidates for the regular fork
sync. Large unmerged pull requests are reviewed as design input, not treated
as releases. The fork retains Python 3.10–3.12 and the pinned
llama.cpp b7798 ABI compatibility; upstream's Python 3.14 and b10621 runtime
assumptions are not adopted automatically. See
[the upstream synchronization guide](../upstream-sync-guide.md)
for the divergence guard and merge procedure.
