import Link from "next/link";

export default function NotFound() {
  return (
    <div className="answer-page">
      <header className="answer">
        <h1>This page isn&apos;t here</h1>
        <p className="answer-line">
          PatchPulse only has pages for the games it follows. <Link href="/">See all games</Link>
        </p>
      </header>
    </div>
  );
}
