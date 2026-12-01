// Missing vs matched skills differ by shape and icon as well as color,
// so they stay distinguishable in grayscale and for colorblind users.
type Kind = "missing" | "matched" | "extra";

const styles: Record<Kind, string> = {
  missing: "border-[1.5px] border-dashed border-gap-line bg-gap-soft text-gap font-semibold",
  matched: "bg-brand-soft text-brand-dark font-semibold",
  extra: "bg-subtle text-body",
};

function Icon({ kind }: { kind: Kind }) {
  if (kind === "missing")
    return <svg aria-hidden="true" width="12" height="12" viewBox="0 0 12 12"><path d="M2 6h8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>;
  if (kind === "matched")
    return <svg aria-hidden="true" width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M2 6.5l2.5 2.5L10 3.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>;
  return null;
}

export default function SkillChips({ skills, kind, prefix }: { skills: string[]; kind: Kind; prefix?: string }) {
  if (skills.length === 0) return <p className="m-0 text-sm text-muted">None</p>;
  return (
    <ul className="m-0 flex list-none flex-wrap gap-2 p-0">
      {skills.map((s) => (
        <li key={s} className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-sm ${styles[kind]}`}>
          <Icon kind={kind} />{prefix ? `${prefix} ${s}` : s}
        </li>
      ))}
    </ul>
  );
}
