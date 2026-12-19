# BBW for iPhone

**Agreed architecture (user, 2026-12-19):** a native SwiftUI app built on ixOS, in
`GeneralKnowledge/ixOS` at `examples/bbw` (made with `forge init`). Native screens throughout,
no web views. The first release covers both **reading** and **contributing**.

| Repository | Owns |
|---|---|
| 1060 (`bbw/`) | the newsroom (Python agents), the website, the API contracts (`api/`), the API service (`apiserver/`), design tokens, editorial policy |
| ixOS (`examples/bbw`) | the native app: Rust client core, SwiftUI screens, ixOS integration |

```
SwiftUI (ForgeUI, ForgeAppKit)            examples/bbw/Sources/AppHost
   │ UniFFI
Rust client core (forge-app, forge-net,   examples/bbw/rust
forge-storage)                             reading, offline copy, saved, follows, drafts
   │ HTTPS, API v1
BBW API service (1060 apiserver/)          public reads over the published exports,
                                           accounts, disputes, reports, evidence, editors
   │ reads only published JSON; hands contributions over as untrusted input
Python newsroom (1060 bbw/bbw)             Reader, Researcher, Auditor, Skeptic, Writer, Verifier
```

The Rust core is the app's own logic, not a second newsroom: nothing in the app analyses news.

## What 1060 generates for the app

`python bbw/scripts/sync_ixos.py <ixos checkout>` writes, and `--check` verifies:
- `Sources/AppHost/BBWTheme.swift`: the ForgeUI theme from `design/tokens.json` (the same
  tokens as the website's CSS; WCAG AA checked on every build).
- `rust/fixtures/demo.json`: the fictional demo publication, so the app works with no server
  and its tests use the website's data. Only stories marked demo are bundled.

## Tabs

- **Discover:** latest UK stories by subject (12) and nation, with stories still waiting for
  analysis on request; follow a subject or nation.
- **Investigate:** search stories, claims and places; investigations (a deeper look at one or
  more analyses).
- **Report:** challenge a claim (from any analysis, "Challenge" beside each claim), your
  drafts; proposing an investigation.
- **Saved:** saved stories (kept for offline reading), follows, and new stories in them.
- Account and settings sit in the toolbar, not a fifth tab.

The article reader is native: BBW's headline and version, the original's headline and link
(never its text), findings with the Skeptic's verdict and their basis, credits where the
original got it right, claims, evidence with exact passages and fetch dates, and revisions.

## Milestones

| | Scope | State |
|---|---|---|
| M0 | App in ixOS via `forge init`, Rust core, generated theme, four tabs, screen models | built; Rust tested on Linux, Swift not compiled yet |
| M1 | Reading on API v1: feed, article, investigations, search, offline copy, errors | built against the demo and the API (Rust tests with a fake server) |
| M2 | Accounts (Sign in with Apple, Keychain), saved and follows synced, community service | service built in 1060 (`apiserver/`, tested); app side next |
| M3 | Native reporting: send disputes, evidence uploads (signed URLs), investigation builder, clarifications | drafts on the phone built; sending needs M2 |
| M4 | Editorial review screen, Auditor/Skeptic on submissions, appeals, public outcomes, website | service endpoints built; reviewer screen and newsroom inbox next |
| M5 | xtool build and install, physical iPhone tests, accessibility, offline, security | not started |

What is proven where follows ixOS's rule: compiling is not the same as working on a phone, and
nothing is recorded as working on iPhone until a person has run it there.
