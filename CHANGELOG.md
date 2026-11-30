# Changelog

## 1.0.0 (2026-11-30)

First public release. Protocol-identical to internal release v0.2.26; version references such as
"v0.2.24" in code comments and test names refer to that internal history.

- Package renamed from `benchmark` to `harness2`; the 55-task OSWorld suite is bundled under
  `suites/osworld55/` and used by default.
- Action interfaces use the paper's names: `unified_schema`, `code_as_action`, `primitive`
  (legacy XML contract: `xml_tool_call`).
- Plan IDs and remote job tags now carry the package version (`harness2-1.0.0-...`).
- `harness2/metrics.py` and `python -m harness2 metrics`: the paper's HI, Mean, Worst, Best, SD,
  P10 and P90; `report` adds them per model once its harness × task matrix is complete.

### Internal history relevant to the paper

- v0.2.22: formal output protocols are native tool calls, Python blocks and JSON blocks
  (an XML tool-call contract kept only as a legacy contract outside the 126-configuration matrix).
- v0.2.24: completion judge for call-free completion statements that the deterministic rules miss.
- v0.2.25: prompt wording clarifications (code-as-action query helpers, Python-block literal scope).
- v0.2.26: transport retry waits changed to 2 s then 6 s. No other protocol change.

The paper's evaluations were run with internal versions v0.2.22–v0.2.25. Release 1.0.0 differs
from v0.2.25 only in the v0.2.26 retry waits and the packaging changes listed above.
