import type { AspectModel } from "@/lib/types";

export const REPO_URL = "https://github.com/Seif-Douida/patch";
export const EVAL_REPORT_URL = `${REPO_URL}/blob/main/reports/aspects/topics-v2-model.md`;

/** How well the model that finds the topics did on the test set; nothing without one. */
export function MethodNote({ model }: { model: AspectModel | null | undefined }) {
  if (!model) return null;
  const f1 = model.test_macro_f1;
  return (
    <p className="method-note">
      A small model finds the topics in each review.{" "}
      {f1 !== null &&
        `It scores ${f1.toFixed(2)} out of 1 (macro-F1) on English and French reviews it never ` +
          "trained on. An AI labelled those reviews, and no person has checked the labels. "}
      <a href={EVAL_REPORT_URL}>How the model was evaluated</a>
    </p>
  );
}
