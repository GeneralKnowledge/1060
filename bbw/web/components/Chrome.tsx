import Link from "next/link";
import { getRegistry } from "@/lib/articles";

export function Masthead({ compact = false, date, current }: { compact?: boolean; date: string; current?: string }) {
  const { categories } = getRegistry();
  const main = categories.filter((c) => c.main_nav);
  const more = categories.filter((c) => !c.main_nav);
  const nav: [string, string, string][] = [["home", "Home", "/"], ...main.map((c) => [c.id, c.nav, `/${c.id}/`] as [string, string, string]),
    ["regions", "Regions", "/regions/"], ["investigations", "Investigations", "/investigations/"]];
  return (
    <>
      <div className="topline">
        <span>Independent news analysis</span>
        <span>UK edition <i /> {date}</span>
      </div>
      <header className={`masthead${compact ? " masthead-compact" : ""}`}>
        <Link href="/" className="brand" aria-label="BBW home">
          <span className="brand-mark">BBW</span>
          <span className="brand-name">BRITISH BROADCASTING WATCH</span>
        </Link>
        <p className="brand-promise">The news. The evidence. The other side.</p>
      </header>
      <nav className="nav nav-main" aria-label="Main navigation">
        {nav.map(([id, label, href]) => <Link key={id} href={href} aria-current={current === id ? "page" : undefined}>{label}</Link>)}
      </nav>
      <nav className="nav-sub" aria-label="More">
        {more.map((c) => <Link key={c.id} href={`/${c.id}/`} aria-current={current === c.id ? "page" : undefined}>{c.nav}</Link>)}
        <Link href="/articles/">All stories</Link>
        <Link href="/briefing/">The briefing</Link>
        <Link href="/sources/">Sources & corrections</Link>
        <Link href="/about/">About BBW</Link>
      </nav>
      <p className="parody-line">A parody watchdog with a serious method. Not affiliated with, endorsed by or connected to the BBC.</p>
    </>
  );
}

export function Footer() {
  return (
    <footer className="footer">
      <Link href="/" className="footer-brand">BBW<span> / </span>BRITISH BROADCASTING WATCH</Link>
      <span>Automated analysis, checked by gates and a skeptic. It can be wrong; when it is, we log it.</span>
      <span>Not affiliated with the BBC. We quote short excerpts for criticism and review, and link every original.</span>
    </footer>
  );
}
