# BBW for iPhone (plan; not built)

**Approach: hybrid, the ixOS way.** A native SwiftUI app built from Linux with ixOS/xtool (the
same pipeline as the other apps on the user's iPhone), reading the same BBW API v1 as the
website. Native where it matters (navigation, reading, saved stories, follows, notifications,
offline), and the website's rich pages (long investigations, evidence tables) shown in a web
view at first, replaced by native screens one by one. A Capacitor wrapper was ruled out
because building it needs Xcode on a Mac; ixOS builds on the Linux laptop.

- **One design system.** `design/build_tokens.py` writes `design/swift/BBWTheme.swift`, a
  ForgeUI theme generated from the same tokens as the website's CSS (colours light and dark,
  status tones, spacing, radii, type roles). Headlines use the system serif (New York) so
  Dynamic Type works; the web uses Playfair Display.
- **One API.** The app reads `registry.json` for navigation and `stories.json` / `articles/*` /
  `investigations.json` for content. Rust (ixOS app crate) owns fetching, caching, follows and
  saved items; SwiftUI presents them.
- **Tabs:** Discover (12 subjects, UK-wide and the four nations, latest investigations and
  corrections, follow subjects/regions/stories), Investigate (search stories, claims and
  evidence; original vs BBW; follow investigations), Report (later: challenge a claim, submit
  evidence, suggest a story, build a submission), Saved (bookmarks, your submissions,
  updates on what you follow).
- **First release: reading, discovery and following.** Report arrives with the dispute service.
- **Where it lives:** an app under `ixOS/examples/bbw` hosted in Device Lab (the one app tested
  on the phone), until BBW has its own repository.

Steps: 1 app shell and navigation from `registry.json`; 2 story list and article reader on
the API; 3 follow and save (Rust state, local storage); 4 notifications for followed
stories (needs a server or background fetch; decide then); 5 Report tab after disputes exist.
