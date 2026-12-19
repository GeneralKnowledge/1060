import Link from "next/link";

export default function NotFound() {
  return (
    <main className="not-found">
      <p className="eyebrow">404 / Missing from the record</p>
      <h1>This page hasn't made the headlines.</h1>
      <Link className="text-link" href="/">Return to BBW homepage ↗</Link>
    </main>
  );
}
