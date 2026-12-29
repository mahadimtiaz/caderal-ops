"use client";
import { useRouter } from "next/navigation";
import { FormEvent, useEffect, useState } from "react";
import { isPreview, post, saveSession, User } from "@/lib/api";

export default function LoginPage() {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(true);

  // Demo mode: if the backend has OPEN_ACCESS on, skip the sign-in form.
  useEffect(() => {
    if (isPreview()) {
      saveSession("preview", { id: 0, email: "No sign-in needed", name: "Guest", role: "admin" });
      router.replace("/conversations");
      return;
    }
    post<{ token: string; user: User }>("/api/auth/open", {})
      .then((r) => { saveSession(r.token, r.user); router.replace("/conversations"); })
      .catch(() => setChecking(false));
  }, [router]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const r = await post<{ token: string; user: User }>("/api/auth/login", { email, password });
      saveSession(r.token, r.user);
      router.replace("/conversations");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sign-in failed");
    } finally {
      setBusy(false);
    }
  }

  if (checking) return <div className="center-page muted">Loading…</div>;

  return (
    <div className="center-page">
      <form className="card card-pad login-card stack" onSubmit={submit}>
        <div>
          <h1>Thistle &amp; Pine</h1>
          <div className="muted">Staff sign-in for the AI operations dashboard</div>
        </div>
        <label className="stack" style={{ gap: 4 }}>
          <span className="faint">Email</span>
          <input className="input" type="email" autoComplete="username" value={email}
                 onChange={(e) => setEmail(e.target.value)} required />
        </label>
        <label className="stack" style={{ gap: 4 }}>
          <span className="faint">Password</span>
          <input className="input" type="password" autoComplete="current-password" value={password}
                 onChange={(e) => setPassword(e.target.value)} required />
        </label>
        {error && <div className="error">{error}</div>}
        <button className="btn primary" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
        <div className="faint">Admins also approve refunds and change settings. Agents review chats and escalations.</div>
      </form>
    </div>
  );
}
