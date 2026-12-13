- Both shipped workbenches eliminate the `alice.one` / `alice@one` storage-key collision through percent-encoded IDs.
- Switching identities resets answers and revealed gold; collision regression passes for both workbenches.
- Both complete shipped HTML files match in-memory regeneration.
- Export, state-machine, and scorer regressions pass; shipped JavaScript also passes the state-machine checks.
- No P0/P1 findings remain within the four-file scope. No files written.

VERDICT: PASS