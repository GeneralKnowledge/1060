import Link from "next/link";

const NAV = [
  ["Latest", "/"], ["All articles", "/articles/"], ["Sources & corrections", "/sources/"], ["About BBW", "/about/"]
];

export function Masthead({ compact = false, date }: { compact?: boolean; date: string }) {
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
      <nav className="nav" aria-label="Main navigation">
        {NAV.map(([label, href]) => <Link key={href} href={href}>{label}</Link>)}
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
