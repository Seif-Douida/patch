import type { AspectModel } from "@/lib/types";

export const REPO_URL = "https://github.com/Seif-Douida/patch";
export const EVAL_REPORT_URL = `${REPO_URL}/blob/main/reports/aspects/topics-v2-model.md`;

/** Which model found the aspects and how well it did on the test set; nothing without one. */
export function MethodNote({ model }: { model: AspectModel | null | undefined }) {
  if (!model) return null;
  const f1 = model.test_macro_f1;
  const score =
    f1 === null
      ? ""
      : `, macro-F1 ${f1.toFixed(2)} on English and French reviews labelled by an AI, not by people`;
  return (
    <p className="method-note">
      Aspects are detected by a model ({model.family.toUpperCase()} {model.version}
      {score}). <a href={EVAL_REPORT_URL}>How the model was evaluated</a>
    </p>
  );
}
